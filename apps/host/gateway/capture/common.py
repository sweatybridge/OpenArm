"""Shared constants, middleware, camera/calibration helpers, planner client, and runtime hooks."""
from __future__ import annotations

from pathlib import Path
import asyncio
import hashlib
import hmac
import json
import logging
import math
import mimetypes
import re
import socket
import sys
import threading
import time
import urllib.parse
import uuid

from aiohttp import web
import numpy as np

from aiohttp import ClientTimeout
from datetime import datetime
from datetime import timezone
from urllib.parse import urlparse
import auto_calibrate
import base_marker
import calib as calib_mod
import camera as camera_mod
import identify as identify_mod
import locate_target as locator
import stat

def _hook(name: str, default):
    """Resolve a patchable helper from `capture_server` if loaded, else `default`."""
    facade = sys.modules.get("capture_server")
    if facade is not None and hasattr(facade, name):
        return getattr(facade, name)
    return default


VERSION = "0.2.0"


HERE = Path(__file__).resolve().parent.parent  # app/


ROOT = HERE.parent                          # the host directory


WEB_DIR = ROOT / "web"


# Flattened layout (§8): no state/. Authoritative data lives in the substrate
# (PG); work/ holds only disposable scratch — cv2 materializations, the MediaMTX
# spool, and file-mode artifacts when no substrate is configured (offline tests).
WORK = ROOT / "work"


CAPTURE_ID = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$")


SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


PURPOSES = {"plan", "calib", "extrinsics", "debug"}


RESERVED_META = {"id", "frame", "server"}


# Structural sanity cap on /agent messages; real payload & context size are
# governed by body_size_middleware and the page's 4-tier token-budget compactor.
AGENT_MAX_MESSAGES = 256


# One page flush of trace events: a frame is ~100 KiB of base64, so 8 MiB is
# generous for 64 events and still refuses a runaway page in one request.
TRACE_MAX_BODY = 8 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_capture_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def lan_ip() -> str:
    """Best-effort LAN address for the banner; no packet is sent."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def capture_dirs(root: Path):
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.is_dir() and CAPTURE_ID.match(p.name)),
                  key=lambda p: p.name, reverse=True)


def read_meta(directory: Path) -> dict:
    path = directory / "meta.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def capture_frame_bytes(app, capture_id):
    """The capture's JPEG: the PG blob in PG mode, the file otherwise. None if absent."""
    store = app.get("pg_store")
    if store is not None:
        return store.read_capture_frame(capture_id)
    path = Path(app["captures"]) / capture_id / "frame.jpg"
    return path.read_bytes() if path.is_file() else None


def materialize_capture_frame(app, capture_id):
    """A file path for cv2. PG mode materializes the blob into the scratch cache
    (captures are content-addressed and immutable, so a cached copy is exact)."""
    directory = Path(app["captures"]) / capture_id
    path = directory / "frame.jpg"
    if path.is_file():
        return path
    data = capture_frame_bytes(app, capture_id)
    if data is None:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# Strict inline media allowlist & security headers (P1.3): never serve HTML,
# SVG, XHTML, or script files inline from capture/artifact directories.
MEDIA_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
}


_INLINE_SERVABLE_MEDIA_TYPES = frozenset({
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
    "video/mp4",
    "video/webm",
    "application/json",
    "text/plain",
})


def resolve_contained_file(root: Path, *parts: str) -> Path | None:
    """Resolve ``root / parts`` strictly inside ``root``; return None on escape or non-file."""
    try:
        root_resolved = root.resolve(strict=False)
        raw = root_resolved.joinpath(*parts)
        if raw.is_symlink():
            return None
        candidate = raw.resolve(strict=True)
        if not candidate.is_relative_to(root_resolved):
            return None
        st = candidate.stat()
        if not stat.S_ISREG(st.st_mode):
            return None
        return candidate
    except OSError:
        return None


def safe_media_response_meta(
    name: str,
    *,
    content_type: str | None = None,
    cache_control: str = "no-store",
) -> tuple[str, dict[str, str], bool]:
    """Return ``(content_type, headers, forced_attachment)`` for served capture/media files.

    Blocks inline rendering of HTML, SVG, XHTML, and script MIME types by
    downgrading them to ``application/octet-stream`` with
    ``Content-Disposition: attachment`` and sandboxed CSP headers.
    """
    guessed = content_type
    if not guessed:
        guessed, _enc = mimetypes.guess_type(str(name))
    normalized = (guessed or "application/octet-stream").split(";", 1)[0].strip().lower()
    headers = {
        "Cache-Control": cache_control,
        **MEDIA_SECURITY_HEADERS,
    }
    if normalized in _INLINE_SERVABLE_MEDIA_TYPES:
        return normalized, headers, False
    safe_filename = re.sub(r'[^A-Za-z0-9._-]', "_", Path(str(name)).name) or "download"
    headers["Content-Disposition"] = f'attachment; filename="{safe_filename}"'
    return "application/octet-stream", headers, True


class _BoundedStreamProxy:
    """Zero-copy streaming wrapper enforcing a hard byte cap on chunked/streamed bodies."""

    def __init__(self, inner, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = int(max_bytes)
        self._seen = 0

    def _account(self, data: bytes) -> bytes:
        self._seen += len(data)
        if self._seen > self._max_bytes:
            raise web.HTTPRequestEntityTooLarge(
                max_size=self._max_bytes,
                actual_size=self._seen,
            )
        return data

    async def read(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.read(*args, **kwargs))

    async def readany(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.readany(*args, **kwargs))

    async def readexactly(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.readexactly(*args, **kwargs))

    async def readline(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.readline(*args, **kwargs))

    async def readchunk(self, *args, **kwargs):
        chunk, end_of_http_chunk = await self._inner.readchunk(*args, **kwargs)
        return self._account(chunk), end_of_http_chunk

    def readnowait(self, *args, **kwargs) -> bytes:
        return self._account(self._inner.readnowait(*args, **kwargs))

    def unread_data(self, data: bytes) -> None:
        self._seen = max(0, self._seen - len(data))
        self._inner.unread_data(data)

    def iter_chunked(self, *args, **kwargs):
        async def _gen():
            async for chunk in self._inner.iter_chunked(*args, **kwargs):
                yield self._account(chunk)
        return _gen()

    def iter_any(self, *args, **kwargs):
        async def _gen():
            async for chunk in self._inner.iter_any(*args, **kwargs):
                yield self._account(chunk)
        return _gen()

    def __aiter__(self):
        return self.iter_any()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def body_size_middleware(max_bytes: int):
    """Enforce request body size cap on both Content-Length and chunked transfers."""
    limit = int(max_bytes)

    @web.middleware
    async def middleware(request: web.Request, handler):
        if request.method in ("POST", "PUT", "PATCH"):
            raw_len = request.headers.get("Content-Length")
            if raw_len is not None:
                try:
                    clen = int(raw_len)
                except ValueError:
                    return web.json_response(
                        {"ok": False, "error": "invalid Content-Length header"},
                        status=400,
                    )
                if clen < 0:
                    return web.json_response(
                        {"ok": False, "error": "negative Content-Length header"},
                        status=400,
                    )
                if clen > limit:
                    return web.json_response(
                        {"ok": False, "error": "request body exceeds size limit"},
                        status=413,
                    )
            if request._payload is not None and not isinstance(request._payload, _BoundedStreamProxy):
                request._payload = _BoundedStreamProxy(request._payload, limit)
        return await handler(request)

    return middleware


@web.middleware
async def json_errors(request: web.Request, handler):
    """Every error leaves as JSON, with its reason in `error`.

    aiohttp's `HTTPUnprocessableEntity(text=...)` answers `text/plain`, and the
    panel parses JSON -- so a 422 with a perfectly good explanation ("no
    calibration in /app/work/calib: run calibrate_intrinsics.py once") arrived
    as the useless "server said 422". JSON is the contract for this API.
    """
    try:
        return await handler(request)
    except web.HTTPException as error:
        if error.headers.get("Content-Type", "").startswith("application/json"):
            raise
        message = (error.text or "").strip() or error.reason or ("HTTP %d" % error.status)
        return web.json_response({"ok": False, "error": message}, status=error.status)


_NON_JSON_MUTATING_PREFIXES = ("/capture", "/whip", "/whep", "/trace")


def _check_mutating_csrf(request: web.Request) -> web.Response | None:
    """Block cross-origin browser CSRF on mutating routes (including loopback without token)."""
    sec_fetch_site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
    if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
        return web.json_response({"ok": False, "error": "forbidden cross-origin request"}, status=403)
    origin = (request.headers.get("Origin") or "").strip()
    if origin:
        parsed = urllib.parse.urlsplit(origin)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return web.json_response({"ok": False, "error": "forbidden cross-origin request"}, status=403)
        host_header = (request.host or "").strip()
        if not host_header:
            return web.json_response({"ok": False, "error": "forbidden cross-origin request"}, status=403)
        req_parsed = urllib.parse.urlsplit(f"{request.scheme}://{host_header}")
        try:
            orig_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            req_port = req_parsed.port or (443 if request.scheme == "https" else 80)
        except ValueError:
            return web.json_response({"ok": False, "error": "forbidden cross-origin request"}, status=403)
        if (
            (parsed.hostname or "").lower() != (req_parsed.hostname or "").lower()
            or orig_port != req_port
        ):
            return web.json_response({"ok": False, "error": "forbidden cross-origin request"}, status=403)
    path = request.path or ""
    is_non_json = (
        path == "/capture"
        or path == "/trace"
        or path.startswith("/whip")
        or path.startswith("/whep")
    )
    if not is_non_json:
        has_body = (
            (request.content_length is not None and request.content_length > 0)
            or "chunked" in (request.headers.get("Transfer-Encoding") or "").lower()
        )
        if has_body and (request.content_type or "").strip().lower() != "application/json":
            return web.json_response({"ok": False, "error": "Content-Type must be application/json"}, status=415)
    return None


def token_middleware(token: str):
    """Reject cross-origin CSRF and writes without the shared token; reads stay open on the LAN."""
    @web.middleware
    async def middleware(request, handler):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            csrf_denied = _check_mutating_csrf(request)
            if csrf_denied is not None:
                return csrf_denied
            if token:
                provided = request.headers.get("X-Rebot-Token", "")
                if not hmac.compare_digest(provided, token):
                    return web.json_response({"ok": False, "error": "missing or wrong X-Rebot-Token"},
                                             status=401)
        return await handler(request)
    return middleware


async def trace_event(app, sid, type, **fields):
    """Record one server event; §8.4: a broken collector never fails a request.

    Every recorder call in the chat and arm paths goes through here (or the
    equally wrapped handle_trace), so a full disk degrades to "no trace for
    this session", never to a failed /agent, /sequence or /execute.
    """
    recorder = app.get("traces")
    if recorder is None or not sid:
        return None
    try:
        return await recorder.event(sid, "server", type, **fields)
    except Exception as exc:  # noqa: BLE001 - tracing is strictly additive
        logging.warning("trace %s for %s failed: %s", type, sid, exc)
        return None


def _normalize_cam(value) -> str:
    """Normalize a camera selector into 'cam1' or 'cam2'."""
    text = str(value or "").strip().lower()
    if text in ("cam2", "2", "phone2", "secondary", "b"):
        return "cam2"
    return "cam1"


def _is_camera_url(value) -> bool:
    text = str(value or "").strip().lower()
    return "://" in text or text.startswith("device:")


def _serialize_marker(marker) -> dict:
    return {
        "size_m": float(marker["size_m"]),
        "at": [float(v) for v in marker["at"]],
        "yaw_deg": math.degrees(float(marker.get("yaw", 0.0))),
        "id": 0 if marker.get("id") is None else int(marker["id"]),
        "mode": str(marker.get("mode") or "vertical"),
        "dictionary": "4x4_50",
    }


def _app_markers(app) -> list[dict]:
    markers = app.get("markers")
    if isinstance(markers, list) and markers:
        return markers
    marker = app.get("marker")
    return [marker] if isinstance(marker, dict) else []


def _cam_slot(app, cam_key: str) -> dict:
    cam_key = _normalize_cam(cam_key)
    if cam_key == "cam2":
        return {
            "key": "cam2",
            "rig": app.get("rig2"),
            "witness": app.get("witness2"),
            "extrinsics_path": app.get("extrinsics_path2", ""),
            "camera": app.get("camera2", ""),
            "calib_file": app.get("calib_file2", ""),
            "stream_orientation": app.get("stream_orientation2"),
            "measured_turn": app.get("measured_turn2"),
            "whip_url": app.get("whip2_url", ""),
            "whep_url": app.get("whep2_url", ""),
            "whip_path": app.get("whip_path2", "phone2"),
            "mount": "cam2",
            "configured_mode": app.get("camera2_mode", ""),
        }
    return {
        "key": "cam1",
        "rig": app.get("rig"),
        "witness": app.get("witness"),
        "extrinsics_path": app.get("extrinsics_path", ""),
        "camera": app.get("camera", ""),
        "calib_file": app.get("calib_file", ""),
        "stream_orientation": app.get("stream_orientation"),
        "measured_turn": app.get("measured_turn"),
        "whip_url": app.get("whip_url", ""),
        "whep_url": app.get("whep_url", ""),
        "whip_path": app.get("whip_path", "phone"),
        "mount": "fixed",
        "configured_mode": app.get("camera_mode", ""),
    }


def _cam_effective_mode(app, cam_key: str = "cam1") -> str:
    slot = _cam_slot(app, cam_key)
    configured = slot.get("configured_mode")
    if configured in ("fixed", "handheld"):
        return configured
    return "fixed" if slot["rig"] is not None else "handheld"


def _resolve_cam_calibration(app, cam_key: str = "cam1", requested=None) -> Path:
    cam_key = _normalize_cam(cam_key)
    if requested:
        return _hook("resolve_calibration", resolve_calibration)(app, requested)
    if cam_key == "cam2":
        calib2 = app.get("calib_file2")
        if calib2:
            candidate = Path(calib2)
            if not candidate.is_absolute():
                candidate = app["calib"] / candidate
            if candidate.is_file():
                return candidate
    return _hook("resolve_calibration", resolve_calibration)(app, None)


def _serialize_calibration(calibration) -> dict:
    return {
        "K": np.asarray(calibration.K, dtype=float).tolist(),
        "dist": np.asarray(calibration.dist, dtype=float).reshape(-1).tolist(),
        "image_size": [int(v) for v in calibration.image_size],
        "fingerprint": calibration.fingerprint,
        "rms": calibration.rms,
        # The screen angle the board was shot at, when the phone told us: the
        # page pairs it with the published stream angle to work out the turn.
        "orientation_deg": (calibration.raw or {}).get("orientation_deg"),
    }


DEFAULT_ARMS_FALLBACK = {
    "b601": {
        "kind": "b601",
        "base_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "ok": False,
    }
}


async def _planner_arms(app, *, force: bool = False) -> dict:
    """Query planner_server `/health` for registered arms (cached briefly)."""
    now = time.monotonic()
    cached = app.get("_arms_cache")
    if not force and isinstance(cached, dict) and (now - float(cached.get("at", 0.0))) < 2.0:
        return cached["arms"]
    arms = None
    if app.get("planner"):
        try:
            st, payload = await _hook("planner_call", planner_call)(app, "/health", None, timeout=2.0, method="GET")
            if st == 200 and isinstance(payload, dict) and isinstance(payload.get("arms"), dict) and payload["arms"]:
                arms = payload["arms"]
        except Exception as exc:  # noqa: BLE001 - health must survive planner hiccup
            logging.debug("planner /health arm discovery failed: %s", exc)
    if not arms:
        if isinstance(cached, dict) and isinstance(cached.get("arms"), dict):
            arms = cached["arms"]
        else:
            arms = json.loads(json.dumps(DEFAULT_ARMS_FALLBACK))
    app["_arms_cache"] = {"at": now, "arms": arms}
    return arms


def _accuracy_health(app):
    try:
        map_doc = _accuracy_map(app)
    except Exception:  # noqa: BLE001 - health must survive a broken map file
        return {"cells": 0, "validated": 0, "validated_fraction": 0.0}
    cells = map_doc.get("cells") or {}
    validated = sum(1 for cell in cells.values() if cell.get("validated_at"))
    return {"cells": len(cells), "validated": validated,
            "validated_fraction": round(identify_mod.validated_fraction(map_doc), 4)}


def resolve_calibration(app, requested=None) -> Path:
    """The calibration for this phone: explicit, the active rig's, else newest."""
    folder = app["calib"]
    if requested is not None and requested != "":
        if not isinstance(requested, str) or not SAFE_NAME.match(requested):
            raise web.HTTPBadRequest(text="invalid calibration name")
        candidate = resolve_contained_file(folder, requested)
        if candidate is None:
            bundled = ROOT / "config" / "calib"
            if folder.resolve(strict=False) == (WORK / "calib").resolve(strict=False):
                candidate = resolve_contained_file(bundled, requested)
        if candidate is None:
            raise web.HTTPUnprocessableEntity(text="no calibration %s" % requested)
        return candidate
    if app["calib_file"]:
        candidate = Path(app["calib_file"])
        if candidate.is_file():
            return candidate
    # The calib dir also holds the rig, the witness, the learned sag map and
    # the accuracy envelope: none of them is an intrinsics calibration, and
    # "the newest json" must not hand one of those to calib.load.
    options = sorted(p for p in folder.glob("*.json")
                     if not p.name.startswith(("extrinsics-", "witness-", "sag-",
                                               "accuracy-map"))) \
        if folder.is_dir() else []
    # Durable bench default: config/calib survives a wiped work/ directory and a
    # fresh checkout. Only for the default work/calib dir -- a test or caller
    # with its own --calib-dir must keep its own fixtures. An explicit --calib,
    # REBOT_CALIB, or the active rig's device file still wins above.
    bundled = ROOT / "config" / "calib"
    if bundled.is_dir() and folder.resolve() == (ROOT / "work" / "calib").resolve():
        options += [p for p in bundled.glob("*.json")
                    if not p.name.startswith(("extrinsics-", "witness-", "sag-",
                                              "accuracy-map"))]
    if not options:
        raise web.HTTPUnprocessableEntity(
            text="no calibration in %s: run calibrate_intrinsics.py once for this phone" % folder)
    # A synthetic fixture must never outrank a real device calibration just
    # because its name sorts later. Within the real ones, the newest file wins;
    # the active rig is the strongest tie to the intended camera.
    real = [p for p in options if p.stem.lower() != "synthetic"]
    pool = real or options
    rig = app.get("rig")
    if rig is not None:
        store = app.get("pg_store")
        if store is not None:
            try:
                device = store.calibration_device_for(rig.calib_fingerprint)
                if device:
                    candidate = folder / ("%s.json" % device)
                    if candidate.is_file():
                        return candidate
            except Exception:  # noqa: BLE001 - fall back to the file pool
                pass
    return max(pool, key=lambda p: p.stat().st_mtime)


def effective_mode(app):
    """The mode a request that does not name one gets."""
    return _cam_effective_mode(app, "cam1")


def check_camera_override(app, url):
    """Refuse a camera override that points away from the configured camera's host."""
    configured_urls = [u for u in (app.get("camera") or "", app.get("camera2") or "") if u]
    if not url or url in configured_urls or str(url).startswith("device:"):
        return
    target = urlparse(str(url))
    allowed_hosts = {urlparse(str(u)).hostname.lower() for u in configured_urls if urlparse(str(u)).hostname}
    if target.scheme not in ("rtsp", "rtmps", "http", "https") or not allowed_hosts:
        raise web.HTTPUnprocessableEntity(
            text="camera override must use the configured camera's host (%s)"
                 % (", ".join(sorted(allowed_hosts)) or "none configured"))
    if (target.hostname or "").lower() not in allowed_hosts:
        raise web.HTTPUnprocessableEntity(
            text="camera override may not point at %s (configured host: %s)"
                 % (target.hostname, ", ".join(sorted(allowed_hosts))))


def locate_options(app, body):
    """The locator's options: a rig for a fixed camera, the base marker for a handheld one."""
    cam_key = _normalize_cam(body.get("camera"))
    slot = _cam_slot(app, cam_key)
    explicit = str(body.get("mode") or "").strip().lower()
    mode = explicit or _cam_effective_mode(app, cam_key)
    plane_z = float(body.get("plane_z", app["plane_z"]))
    if mode.startswith("hand"):
        markers = _app_markers(app)
        if not markers:
            raise locator.LocateError(
                "handheld mode needs the base marker: print docs/base-marker.pdf at 100%, "
                "paste it on the base, and set REBOT_MARKER_AT")
        marker = markers[0]
        at = marker["at"]
        return locator.Options(
            tag_size=float(marker["size_m"]),
            tag_x=float(at[0]), tag_y=float(at[1]), tag_z=float(at[2]),
            tag_yaw=math.degrees(float(marker.get("yaw", 0.0))),
            tag_id=marker.get("id"),
            plane_z=plane_z,
            annotate="",
            extrinsics=None,
            witness=None,
            witness_max_px=app["witness_max_px"],
        )
    if slot["rig"] is None:
        raise locator.LocateError(
            "fixed mode needs a rig (%s): fit a rig once, or switch to handheld "
            "with the base marker" % cam_key)
    return locator.Options(
        plane_z=plane_z,
        annotate="",
        extrinsics=slot["rig"],
        witness=slot["witness"],
        witness_max_px=app["witness_max_px"],
    )


async def capture_pose(app):
    """`GET /pose` twice, 120 ms apart, so a moving arm is caught at upload time.

    A calibration click is only useful if the arm was still when the shutter
    opened. The two reads cannot prove that, but they do catch the common case
    -- the arm still settling from the move that put it there.
    """
    status, payload = await _hook("planner_call", planner_call)(app, "/pose", {}, timeout=10, method="GET")
    if status != 200:
        return {"error": payload.get("error", "the arm gateway refused /pose")}
    first = payload.get("pose") or {}
    if not isinstance(first.get("q"), list):
        return {"error": "the arm gateway returned no joint angles"}
    await asyncio.sleep(0.12)
    second_status, second_payload = await _hook("planner_call", planner_call)(app, "/pose", {}, timeout=10, method="GET")
    second = (second_payload.get("pose") or {}) if second_status == 200 else {}
    record = dict(first)
    if isinstance(second.get("q"), list) and len(second["q"]) == len(first["q"]):
        moved = max(abs(float(a) - float(b)) for a, b in zip(first["q"], second["q"]))
        record["moved_rad"] = moved
        record["settled"] = moved < 0.005
    else:
        record["settled"] = None
    return record


async def planner_call(app, path, body, timeout=120, method="POST", sid=None):
    """Call the arm gateway; returns (status, payload).

    The method matters: `/pose` is a GET on the gateway and a POST gets a 404.
    The capture server used to POST everything, which made the panel report "the
    arm is not reachable" on a gateway that was answering fine.

    With a session id this is also the response tape (§4.2): every gateway
    interaction flows through here, so one hook records them all. The key is
    the sha256 of method|path|canonical-JSON request, the replay lookup key.
    """
    headers = {"X-Rebot-Token": app["planner_token"]} if app["planner_token"] else {}
    url = app["planner"].rstrip("/") + path
    started = time.monotonic()
    try:
        async with app["client"].request(method, url, json=body, headers=headers,
                                         timeout=ClientTimeout(total=timeout)) as answer:
            payload = await answer.json(content_type=None)
            status = answer.status
    except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
        logging.warning("planner %s %s failed: %s", method, url, exc)
        status = 502
        payload = {"ok": False,
                   "error": "cannot reach the arm gateway at %s (%s)" % (url, exc),
                   "unreachable": True}
    if sid:
        canonical = json.dumps(body, sort_keys=True, ensure_ascii=False)
        await trace_event(app, sid, "gateway_call", path=path, method=method,
                          request=body, response=payload, status=status,
                          ms=round((time.monotonic() - started) * 1000),
                          key=hashlib.sha256(("%s|%s|%s" % (method, path, canonical))
                                             .encode("utf-8")).hexdigest())
    return status, payload


async def trace_blob(app, data):
    """Content-address one frame; §8.4: a bad blob write degrades to no ref."""
    recorder = app.get("traces")
    if recorder is None:
        return None
    try:
        return await asyncio.to_thread(recorder.blob, data)
    except Exception as exc:  # noqa: BLE001 - tracing is strictly additive
        logging.warning("trace blob failed: %s", exc)
        return None


def new_plan_id():
    """An id in the gateway's plan shape, so its telemetry store accepts it."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]


def measure_stream_turn(app, calibration, frame=None, camera_key="cam1"):
    """Measure the turn against any configured base tag: the correction, in quarter turns.

    Returns `{"turns", "error_px", "size"}` or `None` when there is no rig, no
    marker, no visible tag, or the camera cannot be read.
    """
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)
    markers = _app_markers(app)
    rig = slot["rig"]
    if not markers or rig is None:
        return None
    import cv2  # noqa: F401  (the camera sources need it, and so does the detector)

    cache_key = "measured_turn2" if cam_key == "cam2" else "measured_turn"
    if frame is None:
        cache = app.get(cache_key)
        if cache and (time.time() - cache.get("at", 0.0)) < 30.0:
            return cache
        if not slot["camera"]:
            return None
        try:
            eye = camera_mod.open_source(slot["camera"])
            try:
                frame = eye.read()
            finally:
                eye.close()
        except Exception as error:  # a hint must never break the caller
            logging.info("stream turn (%s) not measured: %s", cam_key, error)
            return None

    by_id = {(base_marker.MARKER_ID if m.get("id") is None else int(m["id"])): m for m in markers}
    size = (int(frame.shape[1]), int(frame.shape[0]))
    if calib_mod.turns_for_shapes(calibration.image_size, size) == 0:
        measured = {"turns": 0, "error_px": 0.0, "size": list(size), "at": time.time()}
        if size != (int(calibration.image_size[0]), int(calibration.image_size[1])):
            try:
                scaled = calibration.rescaled(size)
                hits = base_marker.detect_all(frame, marker_ids=list(by_id.keys()))
                if hits:
                    hit = hits[0]
                    matched = by_id[hit["id"]]
                    centre = np.asarray(hit["corners"], dtype=float).reshape(-1, 2).mean(axis=0)
                    predicted = np.asarray(locator.project(scaled.K, rig.T_base_cam,
                                                           np.asarray(matched["at"], dtype=float)),
                                           dtype=float)
                    measured["error_px"] = float(np.linalg.norm(predicted - centre))
            except Exception as error:      # noqa: BLE001 - a hint must never break the caller
                logging.info("stream turn (%s) tag check skipped: %s", cam_key, error)
        app[cache_key] = measured
        return measured
    try:
        hits = base_marker.detect_all(frame, marker_ids=list(by_id.keys()))
        if not hits:
            raise base_marker.MarkerError("no configured base marker detected")
        hit = hits[0]
        matched = by_id[hit["id"]]
        centre = np.asarray(hit["corners"], dtype=float).reshape(-1, 2).mean(axis=0)
        upright_size = (size[1], size[0])
        scaled = calibration.rescaled(upright_size)
        predicted = np.asarray(locator.project(scaled.K, rig.T_base_cam,
                                               np.asarray(matched["at"], dtype=float)),
                               dtype=float)
    except Exception as error:
        logging.info("stream turn (%s) not measured: %s", cam_key, error)
        return None
    best = None
    for turn in (1, 3):
        placed = np.asarray(calib_mod.map_pixel(predicted[0], predicted[1],
                                                upright_size,
                                                (4 - turn) % 4),
                            dtype=float)
        error = float(np.linalg.norm(placed - centre))
        if best is None or error < best["error_px"]:
            best = {"turns": turn, "error_px": error}
    best["size"] = list(size)
    best["at"] = time.time()
    app[cache_key] = best
    logging.info("stream turn (%s) measured: %d quarter turn(s), tag error %.1f px",
                 cam_key, best["turns"], best["error_px"])
    return best


def stream_turn(app, calibration, frame_size=None, camera_key="cam1"):
    """Quarter turns to apply to the stream to reach the calibration grid."""
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)

    def consistent(turn):
        if frame_size is None:
            return True
        swapped = calib_mod.swapped_shape(calibration.image_size, frame_size)
        return swapped == (int(turn) % 2 == 1)

    measured = slot["measured_turn"]
    if measured and measured.get("turns") is not None:
        turn = int(measured["turns"]) % 4
        return turn if consistent(turn) else None
    orientation = slot["stream_orientation"] or {}
    angle = orientation.get("angle")
    calib_deg = (calibration.raw or {}).get("orientation_deg")
    if angle is None or calib_deg is None:
        return None
    turn = int(round((float(angle) - float(calib_deg)) / 90.0)) % 4
    return turn if consistent(turn) else None


def marker_from_still(app, frame, q=None, commit=True, camera_key="cam1", turn_override=None):
    """Solve a fixed camera (`cam1` or `cam2`) from any configured base tag(s) in one still."""
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)
    if app.get("calibrating") and cam_key == "cam1":
        return {"marker": {"detected": None,
                           "error": "a calibration sweep is running; the tag was not read"}}
    try:
        calibration_path = _resolve_cam_calibration(app, cam_key)
        base = calib_mod.load(calibration_path)
        frame_size = (frame.shape[1], frame.shape[0])
        if turn_override is not None and calib_mod.swapped_shape(base.image_size, frame_size) == (int(turn_override) % 2 == 1):
            turn = int(turn_override) % 4
        else:
            turn = _hook("stream_turn", stream_turn)(app, base, frame_size, camera_key=cam_key)
        frame, calibration, turn = locator.upright_frame(
            calibration_path, frame, turn)
    except (calib_mod.CalibError, web.HTTPException) as error:
        return {"marker": {
            "detected": None,
            "error": "the tag needs intrinsics at this size: %s"
                     % (getattr(error, "text", None) or error)}}
    markers = _app_markers(app)
    if not markers:
        return {"marker": {"detected": None, "error": "no base marker configured"}}
    try:
        run = auto_calibrate.solve_marker(
            frame, calibration, markers, plane_z=float(app["plane_z"]),
            mount=slot["mount"])
    except base_marker.MarkerError as error:
        return {"marker": {"detected": False, "error": str(error)}}
    except auto_calibrate.AutoError as error:
        return {"marker": {"detected": None, "error": str(error)}}

    if commit:
        rig_path = app["calib"] / ("extrinsics-%s.json" % run.rig.mount)
        _rig, _verdict, written = auto_calibrate.commit_marker(
            run, calibration, rig_path, frame=frame, q=q)
    else:
        written = None
    report = auto_calibrate.marker_report(run, written)
    report["camera"] = cam_key
    report["turns"] = turn                    # what the solve had to undo
    if turn:
        report["note"] = ("the still was turned back by %d quarter turn(s) before "
                          "the solve" % turn)
    return report


class UprightEye:
    """A camera source whose frames are turned back to the calibration's grid.

    The sweep reads many frames and measures tip pixels and the tag in all of
    them; if the stream is a quarter turn from the calibration, they all have to
    be turned the same way, or the fit mixes two grids.
    """

    def __init__(self, eye, turns):
        self.eye = eye
        self.turns = int(turns) % 4

    def read(self, *args, **kwargs):
        frame = self.eye.read(*args, **kwargs)
        return locator.rotate_image(frame, self.turns) if self.turns else frame

    def close(self):
        self.eye.close()


def _pg_mirror_rig(app, rig):
    mirror = app.get("pg_mirror")
    if mirror is not None and rig is not None:
        try:
            # The witness reference frame is evidence too: store it as a blob so
            # the scratch cache can be rematerialized after a wipe (§8 flatten).
            witness_sha = None
            record = getattr(rig, "witness", None) or {}
            image = record.get("image")
            base = Path(app.get("extrinsics_path") or ".").resolve().parent
            if image:
                wpath = Path(image)
                if not wpath.is_absolute():
                    wpath = base / wpath
                if wpath.is_file():
                    witness_sha = mirror.store.put_blob(wpath.read_bytes(), "still")
            mirror.mirror_rig(rig, witness_sha=witness_sha)
        except Exception as exc:  # noqa: BLE001 - mirror never breaks the rig path (§8.4)
            logging.warning("rig mirror failed: %s", exc)


def _accuracy_map(app):
    """The accuracy envelope: PG-only in PG mode (the cells are the record);
    the file map only in file mode."""
    store = app.get("pg_store")
    rig = app.get("rig")
    if store is not None and rig is not None:
        try:
            return store.read_accuracy_map(app.get("arm_id", "b601"), rig.fingerprint)
        except Exception as exc:  # noqa: BLE001
            logging.warning("accuracy map PG read failed: %s", exc)
            return {}
    return identify_mod.load_accuracy_map(app["accuracy_map_path"])


def grab_one(app, camera_url=None, commit=True, camera_key="cam1", frame=None, turn_override=None):
    """One still from a fixed camera (`cam1` or `cam2`), plus the pose the click path needs."""
    import cv2

    cam_key = _normalize_cam(camera_key)
    if frame is None:
        eye = camera_mod.open_source(camera_url)
        try:
            frame = eye.read()
        finally:
            eye.close()
    size = [int(frame.shape[1]), int(frame.shape[0])]

    def save_capture(pose):
        capture_id = new_capture_id()
        record = {"id": capture_id, "pose": pose, "captured_at": utc_now(),
                  "source": "capture-pose", "camera": cam_key}
        if pose is None:
            record["pose_note"] = "not read: the base tag solved the camera"
        meta = {"purpose": "extrinsics", "camera": cam_key, "image_size": size, "server": record}
        mirror = app.get("pg_mirror")
        if mirror is not None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise auto_calibrate.AutoError("cannot encode the capture frame")
            mirror.mirror_capture(capture_id, meta, buf.tobytes(),
                                  kind="calibration", image_size=size)
            return capture_id
        directory = Path(app["captures"]) / capture_id
        directory.mkdir(parents=True, exist_ok=False)
        cv2.imwrite(str(directory / "frame.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return capture_id

    marker_payload = None
    if _app_markers(app):
        # The tag path first: no arm pose, no motor read, no sweep.
        marker_payload = marker_from_still(
            app, frame, q=None, commit=commit, camera_key=cam_key,
            turn_override=turn_override)
        if marker_payload.get("written") or (
                not commit and (marker_payload.get("marker") or {}).get("detected")):
            capture_id = save_capture(None)
            payload = {"ok": True, "id": capture_id, "camera": cam_key,
                       "image_url": "/captures/%s/frame.jpg" % capture_id,
                       "image_size": size, "pose": None}
            payload.update(marker_payload)
            payload["ok"] = True
            return payload

    # For a browser-supplied still that didn't see the tag, report cleanly without stalling on /pose.
    if camera_url is None:
        payload = {"ok": False, "camera": cam_key, "image_size": size}
        if marker_payload is not None:
            payload.update(marker_payload)
        payload["error"] = ((marker_payload or {}).get("marker") or {}).get("error") or (
            "base tag not detected in frame")
        return payload

    # The tap path: record where the arm actually was, and that it held still.
    arm = auto_calibrate.ArmGateway(app["planner"], app["planner_token"])
    first = arm.pose()
    time.sleep(0.2)
    second = arm.pose()
    moved = max(abs(float(a) - float(b)) for a, b in zip(first["q"], second["q"]))
    if moved > 0.01:
        raise auto_calibrate.AutoError(
            "the arm moved while the frame was taken (%.0f mrad): hold it still and capture "
            "again" % (1000.0 * moved))

    capture_id = save_capture(first)
    payload = {"ok": True, "id": capture_id, "camera": cam_key,
               "image_url": "/captures/%s/frame.jpg" % capture_id,
               "image_size": size, "pose": first}
    if marker_payload is not None:
        payload.update(marker_payload)
        payload["ok"] = True
    return payload


def _current_rig_fingerprint(app) -> str | None:
    rig = app.get("rig")
    if rig is None:
        return None
    fp = getattr(rig, "fingerprint", None) or getattr(rig, "calib_fingerprint", None)
    return str(fp) if fp else None


def _remember_plan(app, plan_id: str, targets, options, *, arm_id: str | None = None,
                   rig_mismatch: bool = False) -> None:
    cache = app.get("recent_plans")
    if cache is None:
        return
    cache[plan_id] = {
        "targets": json.loads(json.dumps(targets)),
        "options": json.loads(json.dumps(options)),
        "rig_fingerprint": _current_rig_fingerprint(app),
        "arm_id": str(arm_id or app.get("arm_id", "b601")),
        "rig_mismatch": bool(rig_mismatch),
    }
    while len(cache) > 64:
        cache.pop(next(iter(cache)))


def _remember_plan_group(app, group_id: str, sync_mode: str, frame: str,
                         prepared_by_arm: dict, payload: dict, *,
                         rig_mismatch: bool = False) -> None:
    cache = app.get("recent_plan_groups")
    if cache is None:
        return
    arms_spec = {}
    for aid, prep in prepared_by_arm.items():
        arms_spec[aid] = {
            "targets": json.loads(json.dumps(prep["planner_targets"])),
            "options": json.loads(json.dumps(prep["plan_options"])),
            "gripper": prep["plan_req"].get("gripper", "alternate"),
        }
    plans_map = dict(payload.get("plans") or {})
    cache[group_id] = {
        "group_id": group_id,
        "sync": sync_mode,
        "frame": frame,
        "arms": arms_spec,
        "plans": plans_map,
        "rig_fingerprint": _current_rig_fingerprint(app),
        "rig_mismatch": bool(rig_mismatch),
    }
    if rig_mismatch:
        plan_cache = app.get("recent_plans")
        if plan_cache is not None:
            for aid, pid in plans_map.items():
                if pid:
                    prep = prepared_by_arm.get(aid) or {}
                    _remember_plan(
                        app,
                        str(pid),
                        prep.get("planner_targets") or [],
                        prep.get("plan_options") or {},
                        arm_id=str(aid),
                        rig_mismatch=True,
                    )
    while len(cache) > 64:
        cache.pop(next(iter(cache)))


def _remember_execution(app, exec_id: str, *, ok: bool, executed: bool,
                        effect=None, verdict=None, thumbnail_bytes=None) -> None:
    cache = app.get("recent_executions")
    if cache is None or not exec_id:
        return
    cache[exec_id] = {
        "exec_id": exec_id,
        "ok": bool(ok),
        "executed": bool(executed),
        "effect": effect,
        "verdict": verdict,
        "thumbnail_bytes": thumbnail_bytes,
    }
    while len(cache) > 64:
        cache.pop(next(iter(cache)))


_CAPTURE_STOP_LOCK = threading.Lock()


def get_stop_epoch(app) -> int:
    """Return the monotonic E-Stop epoch counter on `app` (incremented on every /stop, never cleared)."""
    with _CAPTURE_STOP_LOCK:
        return int(app.get("stop_epoch", 0))


def bump_stop_epoch(app) -> int:
    """Atomically increment `app['stop_epoch']`, set legacy `task_stop_event`, and wake per-run waiters."""
    with _CAPTURE_STOP_LOCK:
        nxt = int(app.get("stop_epoch", 0)) + 1
        app["stop_epoch"] = nxt
        waiters = list(app.get("stop_waiters") or ())
    stop_ev = app.get("task_stop_event")
    if stop_ev is not None:
        try:
            stop_ev.set()
        except Exception:  # noqa: BLE001
            pass
    for ev in waiters:
        try:
            ev.set()
        except Exception:  # noqa: BLE001
            pass
    return nxt


def register_stop_waiter(app, ev) -> None:
    with _CAPTURE_STOP_LOCK:
        waiters = app.get("stop_waiters")
        if waiters is None:
            waiters = set()
            app["stop_waiters"] = waiters
        waiters.add(ev)


def unregister_stop_waiter(app, ev) -> None:
    with _CAPTURE_STOP_LOCK:
        waiters = app.get("stop_waiters")
        if waiters is not None:
            waiters.discard(ev)


def parse_strict_bool(body, key: str, default: bool = False) -> bool:
    """Strictly parse an optional JSON boolean (reject strings/ints with HTTP 400)."""
    if not isinstance(body, dict) or key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, bool):
        raise web.HTTPBadRequest(text="'%s' must be a boolean (true or false)" % key)
    return val is True

