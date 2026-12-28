"""Unified isolated activity HTTP server for durable `pg_durable` workflows.

Routes `df.http()` calls to focused handlers under `substrate/activities/`:
    GET  /health   Liveness + Postgres connectivity check
    POST /execute  {exec_id}   At-most-once motion claim, MediaMTX record + atomic segment ingest
    POST /extract  {exec_id}   Single-call SQL extraction_plan + bounded seek/decode of target_t
                   {fragments, samples, windows}  Stateless decode + stillness extraction
    POST /detect   {exec_id}   Green-tip detection & offline post-grasp verification
    POST /embed    {data_b64|still_sha}  Isolated frame embedding
"""
from __future__ import annotations

import argparse
import hmac
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LIB = ROOT / "lib"
for _path in (str(HERE), str(LIB)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import embed as embed_mod  # noqa: E402
import vlm_boundary  # noqa: E402
from activities import (  # noqa: E402
    ActivityConfig,
    BadRequestError,
    NotFoundError,
    ServiceUnavailableError,
    detect as _detect,
    embed_frame as _embed_frame,
    execute as _execute,
    extract as _extract,
    extract_stateless,
    first_grasp_release_pair as _first_grasp_release_pair,
)
from store import SubstrateStore  # noqa: E402

CFG = ActivityConfig.from_env(ROOT)
STORE = SubstrateStore(CFG.dsn) if CFG.dsn else None
_RECORDER_LOCK = threading.Lock()
_EMBED_LOCK = threading.Lock()
_EMBEDDER = embed_mod.HistogramEmbedder()


def execute(exec_id: str) -> dict:
    return _execute(STORE, CFG, exec_id, _RECORDER_LOCK)


def extract(exec_id: str) -> dict:
    return _extract(STORE, exec_id)


def detect(exec_id: str) -> dict:
    return _detect(STORE, CFG, exec_id)


def embed_frame(body: dict) -> dict:
    return _embed_frame(STORE, body, _EMBEDDER, _EMBED_LOCK)


def _db_ok() -> bool:
    if STORE is None:
        return False
    try:
        return STORE.ping()
    except Exception:  # noqa: BLE001
        return False


def make_handler():
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_csrf(self) -> bool:
            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
                return False
            # Backend-only pg_durable activity worker: reject any browser Origin header.
            if (self.headers.get("Origin") or "").strip():
                return False
            return True

        def _authorized(self) -> bool:
            if not CFG.activity_token:
                return True
            return hmac.compare_digest(self.headers.get("X-Rebot-Token", ""), CFG.activity_token)

        def _read_json(self) -> dict:
            if (self.headers.get("Transfer-Encoding") or "").strip():
                raise BadRequestError("chunked transfer encoding is not supported")
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise BadRequestError("invalid Content-Length") from exc
            if length < 0 or length > CFG.max_body_bytes:
                raise BadRequestError("payload size %d out of bounds" % length)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = vlm_boundary.strict_json_loads(raw, max_bytes=CFG.max_body_bytes)
            except (json.JSONDecodeError, ValueError) as exc:
                raise BadRequestError("body is not valid JSON: %s" % exc) from exc
            if not isinstance(parsed, dict):
                raise BadRequestError("JSON body must be an object")
            return parsed

        def do_GET(self):
            if self.path == "/health":
                ok = _db_ok() if CFG.dsn else True
                self._send(200 if ok else 503, {
                    "ok": ok, "dry": CFG.dry, "execute": CFG.execute,
                    "dsn": bool(CFG.dsn), "db": ok, "planner": CFG.planner,
                })
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._check_csrf():
                self._send(403, {"error": "forbidden cross-origin request"})
                return
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            try:
                body = self._read_json()
                if self.path == "/embed":
                    self._send(200, embed_frame(body))
                    return
                if self.path == "/extract" and "fragments" in body:
                    self._send(200, extract_stateless(body))
                    return
                if STORE is None:
                    raise ServiceUnavailableError("REBOT_PG_DSN is required for %s" % self.path)
                exec_id = body.get("exec_id")
                if not isinstance(exec_id, str) or not exec_id:
                    raise BadRequestError("exec_id is required")
                if self.path == "/execute":
                    self._send(200, execute(exec_id))
                elif self.path == "/extract":
                    self._send(200, extract(exec_id))
                elif self.path == "/detect":
                    self._send(200, detect(exec_id))
                else:
                    self._send(404, {"error": "not found"})
            except BadRequestError as exc:
                self._send(400, {"error": str(exc)})
            except NotFoundError as exc:
                self._send(404, {"error": str(exc)})
            except ServiceUnavailableError as exc:
                self._send(503, {"error": str(exc)})
            except Exception as exc:  # 5xx -> durable retry/dead-letter
                self._send(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

        def log_message(self, fmt, *args):
            pass

    return Handler


class _ActivityServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    return h in ("127.0.0.1", "localhost", "::1")


def _stop_planner_on_shutdown() -> bool:
    stopped = False
    active_exec_id = None
    try:
        from activities.execute import active_execution_id, stop_active_execution
        active_exec_id = active_execution_id()
        if stop_active_execution():
            stopped = True
    except Exception:  # noqa: BLE001
        pass
    if not stopped and not CFG.dry and CFG.planner:
        try:
            from activities.common import http_json
            status, payload = http_json(
                CFG.planner.rstrip("/") + "/stop",
                {"arm": "all"},
                timeout=3.0,
                token=CFG.planner_token,
            )
            stopped = (status == 200 and isinstance(payload, dict) and payload.get("ok") is not False)
            if not stopped:
                print(
                    f"workflow_service shutdown: E-Stop failed ({status}): {payload}",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"workflow_service shutdown: E-Stop error: {exc}", file=sys.stderr, flush=True)
    if active_exec_id and STORE is not None:
        if stopped:
            try:
                STORE.execution_fail(active_exec_id, "workflow_service shutdown")
            except Exception:  # noqa: BLE001
                pass
        else:
            print(
                f"workflow_service shutdown: keeping execution {active_exec_id} locked 'playing' because E-Stop was unverified",
                file=sys.stderr,
                flush=True,
            )
    return stopped


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    if not _is_loopback_host(args.host) and not CFG.activity_token:
        raise SystemExit(
            f"Refusing to bind workflow_service on non-loopback host {args.host!r} without REBOT_ACTIVITY_TOKEN"
        )
    srv = _ActivityServer((args.host, args.port), make_handler())

    def _shutdown(_sig, _frame):
        def _stop_and_close():
            _stop_planner_on_shutdown()
            srv.shutdown()

        threading.Thread(target=_stop_and_close, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print("workflow activity on %s:%d (dsn=%s dry=%s execute=%s)" %
          (args.host, args.port, bool(STORE), CFG.dry, CFG.execute), flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        if STORE is not None:
            STORE.close()


if __name__ == "__main__":
    main()
