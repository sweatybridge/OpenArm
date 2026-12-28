#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The arm gateway: pose, plan, execute -- one HTTP service, no web framework.

Runs inside the Pinocchio image (see Dockerfile.pinocchio). Domain logic lives
under `apps/host/gateway/planner/`:
  - `planner/state.py`     — options schema, config, PG/file plan & telemetry store
  - `planner/edge.py`      — arm registry, edge HTTP transport, CAN gate, /pose, /stop
  - `planner/planning.py`  — /fk, /plan, /move, /home
  - `planner/execution.py` — /execute, shadow audit, grasp/probe telemetry summary
  - `planner/groups.py`    — /check_inter_arm, /plan_group, /execute_group
  - `planner/priors.py`    — /priors GET/POST

Routes:
    GET  /health              what is configured, and whether the edge answers
    GET  /pose                proxy of the edge's pose
    GET  /priors              lookup or list calibrated physical object priors
    GET  /telemetry/{id}      the persisted playback log of one execution
    POST /plan                {targets, tip_offset_m, gripper, pose?, options?}
    POST /plan_group          coordinated multi-arm planning + inter-arm clearance
    POST /execute             {id, kp?, kd?} -> POST /play on the edge
    POST /execute_group       synchronized multi-arm execution
    POST /check_inter_arm     read-only B601 <-> SO-101 clearance check
    POST /priors              upsert a calibrated physical object prior
    POST /stop                interrupt edge playback
    POST /home                safe lift-then-fold return-home for SO-101
    POST /move                {q, seconds?, gripper?} -> joint-space move, no IK
    POST /fk                  {q: [7 floats]} -> tool tip and joint origins, read-only

`/execute` refuses unless REBOT_EXECUTE=1. The file it sends was produced by the
same `plan()` the CLI uses, and the edge re-checks limits and steps before any
frame is sent -- this service adds convenience, not a new way to bypass the gate.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "lib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multi_arm  # noqa: E402
from planner import (  # noqa: E402, F401
    GRIPPER_FORCE_PROFILES,
    GatewayError,
    PLAN_ID,
    _GatewayOptions,
    _PLAN_PARTNER_ARM,
    _PLAN_PARTNER_LOCK,
    _audit_plan_for_shadow,
    _b601_play_query,
    _check_edge_can_up,
    _check_partner_static_clearance,
    _clean_plan_error,
    _file_planner,
    _get_plan_partner,
    _is_db_outage,
    _load_plan_payload,
    _options_json,
    _persist_group_record,
    _prior_store,
    _remember_plan_partner,
    _save_plan_payload,
    acquire_arm_locks,
    bump_stop_epoch,
    check_inter_arm_request,
    check_stop_epoch,
    compact_targets,
    dump_pose,
    edge_request,
    execute_group_request,
    execute_one,
    fk_one,
    get_arm_registry,
    get_arm_spec,
    get_plan_partner_spec,
    get_stop_epoch,
    home_arm_request,
    is_plan_consumed,
    is_plan_dry_run_only,
    is_plan_rejected,
    mark_plan_dry_run_only,
    mark_plan_rejected,
    move_one,
    new_id,
    parse_ik_advice,
    parse_optional_bool,
    parse_shadow_flag,
    pg_mirror,
    plan_group_request,
    plan_targets,
    priors_get_request,
    priors_upsert_request,
    read_telemetry,
    remember_plan_partner_spec,
    request_options,
    request_tip_offset,
    save_telemetry,
    stop_playback,
    summarize_grasp_telemetry,
    try_consume_group,
    try_consume_plan,
)
from planner.state import (  # noqa: E402
    CALIB_DIR,
    EDGE_TOKEN,
    EDGE_URL,
    EXECUTE,
    KD,
    KP,
    MAX_AGE_S,
    OUT_DIR,
    PG_ARM,
    PG_CALIB_CACHE,
    PG_DSN,
    PG_WORKSPACE,
    PLAY_TIMEOUT,
    ROOT,
    SHADOW,
    TELEMETRY_DIR,
    TOKEN,
    WORK,
    _pg_mirror,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")


class Handler(BaseHTTPRequestHandler):
    server_version = "rebot-arm-gateway/1"

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        logging.info("%s %s", self.address_string(), format % args)

    def _check_csrf(self):
        """Block cross-origin browser CSRF (including CORS simple text/plain requests on loopback)."""
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
            raise GatewayError("forbidden cross-origin request", 403)
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            parsed = urllib.parse.urlsplit(origin)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise GatewayError("forbidden cross-origin request", 403)
            host_header = (self.headers.get("Host") or "").strip()
            if not host_header:
                raise GatewayError("forbidden cross-origin request", 403)
            req_parsed = urllib.parse.urlsplit("http://" + host_header)
            try:
                orig_port = parsed.port or (443 if parsed.scheme == "https" else 80)
                req_port = req_parsed.port or (443 if parsed.scheme == "https" else 80)
            except ValueError as exc:
                raise GatewayError("forbidden cross-origin request", 403) from exc
            if (
                (parsed.hostname or "").lower() != (req_parsed.hostname or "").lower()
                or orig_port != req_port
            ):
                raise GatewayError("forbidden cross-origin request", 403)

    def _authorised(self):
        if not TOKEN:
            return True
        # Constant-time compare: a timing side channel on the token is a real
        # risk for a server that can move the arm.
        return hmac.compare_digest(self.headers.get("X-Rebot-Token", ""), TOKEN)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 1_000_000:
            raise GatewayError("body too large", 413)
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise GatewayError("Content-Type must be application/json", 415)
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GatewayError("body is not JSON: %s" % error) from error

    def _send(self, status, payload):
        blob = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self):  # noqa: N802 - stdlib signature
        try:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if path == "/health":
                reg = get_arm_registry()
                arms_health = {}
                for arm_id, spec in reg.items():
                    info = {
                        "kind": spec.kind,
                        "url": spec.edge_url,
                        "base_pose": list(spec.base_pose),
                        "ok": False,
                    }
                    try:
                        st, payload = multi_arm.arm_edge_request(spec, "GET", "/health", timeout=3)
                        info["ok"] = st == 200
                        for key in ("version", "can_up", "allow_execute", "playing", "mock"):
                            if key in payload:
                                info[key] = payload.get(key)
                    except RuntimeError as error:
                        info["error"] = str(error)
                    arms_health[arm_id] = info
                edge = dict(arms_health.get("b601", {"url": EDGE_URL, "ok": False}))
                mirror = pg_mirror()
                if mirror is not None:
                    try:
                        plans = mirror.store.count_plans()
                    except Exception:  # noqa: BLE001
                        plans = -1
                    stores = {"out": "pg:evidence.plan", "telemetry": "pg:evidence.telemetry"}
                else:
                    plans = len(list(OUT_DIR.glob("*.json"))) if OUT_DIR.is_dir() else 0
                    stores = {"out": str(OUT_DIR), "telemetry": str(TELEMETRY_DIR)}
                self._send(200, {
                    "ok": True,
                    "execute": EXECUTE,
                    "edge": edge,
                    "arms": arms_health,
                    "out": stores["out"],
                    "telemetry": stores["telemetry"],
                    "plans": plans,
                })
            elif path == "/pose":
                arm = (query.get("arm") or [None])[0]
                self._send(200, {"ok": True, "arm": arm or PG_ARM, "pose": dump_pose(arm=arm)})
            elif path == "/priors":
                self._send(200, priors_get_request(query))
            elif path.startswith("/telemetry/"):
                # GET is open on the other routes, but a playback log carries
                # the whole motion record: the token is checked here explicitly.
                if not self._authorised():
                    raise GatewayError("missing or wrong X-Rebot-Token", 401)
                entry_id = path[len("/telemetry/"):]
                if not PLAN_ID.match(entry_id):
                    raise GatewayError("not a plan or move id", 404)
                self._send(200, {"ok": True, "id": entry_id,
                                 "telemetry": read_telemetry(entry_id)})
            else:
                self._send(404, {"ok": False, "error": "no such route"})
        except GatewayError as error:
            self._send(error.status, error.payload())

    def do_POST(self):  # noqa: N802 - stdlib signature
        try:
            self._check_csrf()
            if not self._authorised():
                raise GatewayError("missing or wrong X-Rebot-Token", 401)
            path = urllib.parse.urlsplit(self.path).path
            if path == "/plan":
                self._send(200, plan_targets(self._body()))
            elif path == "/plan_group":
                self._send(200, plan_group_request(self._body()))
            elif path == "/plan-sequence":
                raise GatewayError(
                    "/plan-sequence is deprecated; POST /plan with targets and gripper", 410)
            elif path == "/execute":
                self._send(200, execute_one(self._body()))
            elif path == "/execute_group":
                self._send(200, execute_group_request(self._body()))
            elif path == "/priors":
                self._send(200, priors_upsert_request(self._body()))
            elif path == "/check_inter_arm":
                self._send(200, check_inter_arm_request(self._body()))
            elif path == "/stop":
                self._send(200, stop_playback(self._body()))
            elif path == "/home":
                self._send(200, home_arm_request(self._body()))
            elif path == "/move":
                self._send(200, move_one(self._body()))
            elif path == "/fk":
                self._send(200, fk_one(self._body()))
            else:
                self._send(404, {"ok": False, "error": "no such route"})
        except GatewayError as error:
            logging.warning("%s -> %s: %s", self.path, error.status, error)
            self._send(error.status, error.payload())
        except Exception as error:  # noqa: BLE001 - never kill the server on one request
            logging.exception("unhandled error on %s", self.path)
            self._send(500, {"ok": False, "error": "%s: %s" % (type(error).__name__, error)})


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _validate_startup_auth(host: str, execute: bool, token: str, allow_no_token: bool = False) -> None:
    if execute and not token and not allow_no_token and not _is_loopback_host(host):
        raise RuntimeError(
            "refusing to start planner with REBOT_EXECUTE=1 on non-loopback host "
            f"{host!r} without REBOT_PLANNER_TOKEN (set REBOT_PLANNER_TOKEN, "
            "bind REBOT_PLANNER_HOST=127.0.0.1, or pass REBOT_ALLOW_NO_TOKEN=1 to override)"
        )


def main():
    host = os.environ.get("REBOT_PLANNER_HOST", "0.0.0.0")
    port = int(os.environ.get("REBOT_PLANNER_PORT", "8000"))
    allow_no_token = os.environ.get("REBOT_ALLOW_NO_TOKEN", "0") == "1"
    try:
        _validate_startup_auth(host, EXECUTE, TOKEN, allow_no_token)
    except RuntimeError as exc:
        logging.error("%s", exc)
        sys.exit(2)
    if pg_mirror() is None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.info("arm gateway on %s:%d, edge=%s, execute=%s, edge_token=%s, store=%s",
                 host, port, EDGE_URL, "on" if EXECUTE else "off (REBOT_EXECUTE=1 to enable)",
                 "set" if EDGE_TOKEN else "none",
                 "substrate" if PG_DSN else "work/ (file mode)")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
