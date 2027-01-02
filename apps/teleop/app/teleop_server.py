#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone low-latency SO-101 teleoperation server (Web Serial + WebRTC + WebCodecs).

Runs completely independently of the capture/planner/Postgres/MediaMTX stack:
- Control: Browser Web Serial -> unordered WebRTC DataChannel -> in-process TeleopManager
  (pure-NumPy SO-101 / B601 kinematics) -> direct HTTP to `rebot-edge` / `so101-edge`.
- Video: Direct host USB UVC camera (`ffmpeg` Annex-B stdout -> `AnnexBSplitter` ->
  binary WebRTC DataChannel -> Browser WebCodecs `<canvas>`), with optional `rtsp://`
  source fallback or `none` (audio/video disabled).

Usage:
    REBOT_EXECUTE=1 SO101_EDGE_URL=http://192.168.1.50:8082 \\
        python apps/teleop/app/teleop_server.py --port 8444
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hmac
import json
import logging
import os
import secrets
import ssl
import stat
import sys
import urllib.parse
from pathlib import Path
from typing import Any

from aiohttp import web

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB_DIR = ROOT / "web"
HOST_LIB = ROOT.parent / "host" / "lib"
for _p in (HERE, HOST_LIB):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import multi_arm  # noqa: E402
import teleop  # noqa: E402
import teleop_video  # noqa: E402
import teleop_webrtc  # noqa: E402

VERSION = "0.1.0"
OFFER_MAX_BYTES = 256 * 1024
DEFAULT_MAX_PEERS = 16
IDLE_REAPER_INTERVAL_S = 2.0
STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/teleop.js": ("teleop.js", "application/javascript; charset=utf-8"),
    "/webcodecs-player.js": ("webcodecs-player.js", "application/javascript; charset=utf-8"),
}

APP_TOKEN = web.AppKey("token", str)
APP_EXECUTE_FN = web.AppKey("is_execute_enabled", object)
APP_ARMS_FN = web.AppKey("get_arms", object)
APP_DEFAULT_ARM = web.AppKey("default_arm", str)
APP_MANAGER = web.AppKey("teleop_manager", teleop.TeleopManager)
APP_PEERS = web.AppKey("teleop_peers", dict)
APP_MAX_PEERS = web.AppKey("max_peers", int)
APP_REAPER_TASK = web.AppKey("idle_reaper_task", object)
APP_VIDEO_HUBS = web.AppKey("video_hubs", teleop_video.VideoHubRegistry)
APP_ICE_SERVERS = web.AppKey("ice_servers", str)
APP_DEFAULT_VIDEO = web.AppKey("default_video_source", teleop_video.VideoSourceSpec)


def _env_truthy(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _extract_token(request: web.Request) -> str:
    tok = request.headers.get("X-Rebot-Token", "").strip()
    if tok:
        return tok
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _check_origin(request: web.Request) -> web.Response | None:
    """Block cross-origin browser CSRF on mutating endpoints (including loopback without token)."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return None
    origin = request.headers.get("Origin", "").strip()
    if not origin:
        return None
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
    return None


def _check_auth(request: web.Request) -> web.Response | None:
    origin_denied = _check_origin(request)
    if origin_denied is not None:
        return origin_denied
    expected: str = request.app[APP_TOKEN]
    if not expected:
        return None
    provided = _extract_token(request)
    if not provided or not hmac.compare_digest(provided, expected):
        return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
    return None


def _broadcast_control_status(app: web.Application, *, reason: str = "", detail: str = "") -> None:
    manager: teleop.TeleopManager = app[APP_MANAGER]
    peers: dict[str, teleop_webrtc.WebRTCTeleopPeer] = app[APP_PEERS]
    st = manager.status()
    sess = st.get("session") if st.get("active") else None
    event: dict[str, Any] = {
        "type": "control_status",
        "active": bool(st.get("active")),
        "arm": sess.get("arm") if sess else None,
        "mode": sess.get("mode") if sess else None,
        "owner_peer_id": sess.get("owner_peer_id") if sess else None,
        "viewers": len(peers),
    }
    if reason:
        event["reason"] = reason
    if detail:
        event["detail"] = detail
    for peer in list(peers.values()):
        peer.send_event(event)


_STATIC_ASSET_CACHE: dict[Path, tuple[int, int, str, bytes, bytes]] = {}
_GZIP_MIN_BYTES = 1024


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    """RFC 9110 §13.1.2 weak entity-tag comparison for If-None-Match."""
    if not if_none_match:
        return False
    target = etag[2:] if etag.startswith("W/") else etag
    for raw_item in if_none_match.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if item == "*":
            return True
        if item.startswith("W/"):
            item = item[2:]
        if item == target:
            return True
    return False


def _accepts_gzip(accept_encoding: str | None) -> bool:
    if not accept_encoding or "gzip" not in accept_encoding.lower():
        return False
    for part in accept_encoding.split(","):
        tokens = [t.strip().lower() for t in part.split(";") if t.strip()]
        if not tokens or tokens[0] != "gzip":
            continue
        q = 1.0
        for param in tokens[1:]:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if q > 0.0:
            return True
    return False


def _load_static_asset(path: Path) -> tuple[str, bytes, bytes] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    cached = _STATIC_ASSET_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2], cached[3], cached[4]
    raw = path.read_bytes()
    etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
    gz = gzip.compress(raw, compresslevel=6) if len(raw) >= _GZIP_MIN_BYTES else b""
    _STATIC_ASSET_CACHE[path] = (st.st_mtime_ns, st.st_size, etag, raw, gz)
    return etag, raw, gz


def _build_asset_handler(filename: str, content_type: str):
    ctype = content_type.split(";")[0]

    async def _serve(request: web.Request) -> web.Response:
        asset = await asyncio.to_thread(_load_static_asset, WEB_DIR / filename)
        if asset is None:
            return web.json_response({"ok": False, "error": f"asset {filename} not found"}, status=404)
        etag, raw, gz = asset
        headers = {"Cache-Control": "no-cache", "ETag": etag, "Vary": "Accept-Encoding"}
        if _etag_matches(request.headers.get("If-None-Match"), etag):
            return web.Response(status=304, headers=headers)
        if gz and _accepts_gzip(request.headers.get("Accept-Encoding")):
            headers["Content-Encoding"] = "gzip"
            return web.Response(body=gz, content_type=ctype, charset="utf-8", headers=headers)
        return web.Response(body=raw, content_type=ctype, charset="utf-8", headers=headers)

    return _serve


async def handle_health(request: web.Request) -> web.Response:
    arms: dict[str, multi_arm.ArmSpec] = request.app[APP_ARMS_FN]()
    manager: teleop.TeleopManager = request.app[APP_MANAGER]
    peers: dict[str, teleop_webrtc.WebRTCTeleopPeer] = request.app[APP_PEERS]
    default_vid: teleop_video.VideoSourceSpec = request.app[APP_DEFAULT_VIDEO]
    return web.json_response({
        "ok": True,
        "service": "rebot-teleop",
        "version": VERSION,
        "execute": bool(request.app[APP_EXECUTE_FN]()),
        "auth_required": bool(request.app[APP_TOKEN]),
        "arms": [
            {"id": spec.arm_id, "kind": spec.kind}
            for spec in arms.values()
        ],
        "video": default_vid.public_summary(),
        "active": manager.active_arm_id() is not None,
        "active_arm": manager.active_arm_id(),
        "owner_peer_id": manager.owner_peer_id(),
        "viewers": len(peers),
    })


async def handle_teleop_ice(request: web.Request) -> web.Response:
    denied = _check_auth(request)
    if denied is not None:
        return denied
    return web.json_response({
        "ok": True,
        "ice_servers": teleop_webrtc.parse_ice_servers(request.app[APP_ICE_SERVERS]),
    })


async def handle_teleop_status(request: web.Request) -> web.Response:
    denied = _check_auth(request)
    if denied is not None:
        return denied
    manager: teleop.TeleopManager = request.app[APP_MANAGER]
    peers: dict[str, teleop_webrtc.WebRTCTeleopPeer] = request.app[APP_PEERS]
    default_vid: teleop_video.VideoSourceSpec = request.app[APP_DEFAULT_VIDEO]
    out = manager.status()
    out["webrtc_peers"] = len(peers)
    out["video"] = default_vid.public_summary()
    return web.json_response(out)


async def handle_teleop_start(request: web.Request) -> web.Response:
    """Claim the exclusive robot control lease for a connected WebRTC peer (or direct API caller)."""
    denied = _check_auth(request)
    if denied is not None:
        return denied
    body: dict[str, Any] = {}
    if request.can_read_body:
        try:
            raw = await request.read()
            if len(raw) > OFFER_MAX_BYTES:
                return web.json_response({"ok": False, "error": "request payload too large"}, status=413)
            if raw:
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    return web.json_response({"ok": False, "error": "JSON object required"}, status=400)
                body = parsed
        except Exception:  # noqa: BLE001
            return web.json_response({"ok": False, "error": "invalid JSON body"}, status=400)

    peer_id = str(body.get("peer_id") or "").strip() or None
    peers: dict[str, teleop_webrtc.WebRTCTeleopPeer] = request.app[APP_PEERS]
    if peer_id is not None and peer_id not in peers:
        return web.json_response({"ok": False, "error": "unknown or disconnected peer_id"}, status=404)

    # Safety-critical motion parameters (hz, watchdog_ms, max_step_rad, pos_scale, min_z,
    # allow_unverified_partner) are owned by server configuration/env, never loosened by
    # untrusted client requests.
    start_body: dict[str, Any] = {
        "arm": body.get("arm") or request.app[APP_DEFAULT_ARM],
        "allow_unverified_partner": _env_truthy("REBOT_TELEOP_ALLOW_NO_PARTNER", "0"),
    }
    for env_name, key in (
        ("REBOT_TELEOP_HZ", "hz"),
        ("REBOT_TELEOP_WATCHDOG_MS", "watchdog_ms"),
        ("REBOT_TELEOP_MAX_STEP_RAD", "max_step_rad"),
        ("REBOT_TELEOP_POS_SCALE", "pos_scale"),
        ("REBOT_TELEOP_MIN_Z", "min_z"),
    ):
        raw_env = os.environ.get(env_name, "").strip()
        if raw_env:
            start_body[key] = raw_env

    manager: teleop.TeleopManager = request.app[APP_MANAGER]
    try:
        started = await asyncio.to_thread(manager.start, start_body, owner_peer_id=peer_id)
    except PermissionError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=403)
    except KeyError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except ValueError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    except RuntimeError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=409)
    except teleop.EdgeStopError as exc:
        _broadcast_control_status(request.app, reason="stop_failed", detail=str(exc))
        return web.json_response({"ok": False, "edge_ok": False, "error": str(exc)}, status=502)
    except ConnectionError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=502)

    # Guard against the owning peer disconnecting right as manager.start() committed.
    if peer_id is not None and peer_id not in peers:
        res = await asyncio.to_thread(manager.stop, started["session_id"])
        edge_failed = (res.get("edge_ok") is False) or bool(res.get("edge_errors"))
        if edge_failed:
            detail = str(res.get("edge_error") or res.get("edge_errors") or "edge stop failed")
            _broadcast_control_status(request.app, reason="stop_failed", detail=detail)
            return web.json_response(
                {"ok": False, "edge_ok": False, "error": f"peer disconnected during start; {detail}"},
                status=502,
            )
        _broadcast_control_status(request.app, reason="controller_disconnected")
        return web.json_response({"ok": False, "error": "peer disconnected during start"}, status=409)

    _broadcast_control_status(request.app, reason="started")
    return web.json_response(started)


async def handle_teleop_stop(request: web.Request) -> web.Response:
    """Release exclusive robot control (or trigger global emergency stop) without disconnecting viewers."""
    denied = _check_auth(request)
    if denied is not None:
        return denied
    body: dict[str, Any] = {}
    if request.can_read_body:
        try:
            raw = await request.read()
            if raw:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict):
                    body = parsed
        except Exception:  # noqa: BLE001
            body = {}
    session_id = str(body.get("session_id") or "").strip() or None
    owner_peer_id = str(body.get("peer_id") or "").strip() or None
    is_estop = bool(body.get("emergency", False) or body.get("force", False))

    manager: teleop.TeleopManager = request.app[APP_MANAGER]
    try:
        result = await asyncio.to_thread(
            manager.stop,
            None if is_estop else session_id,
            owner_peer_id=None if is_estop else owner_peer_id,
            emergency=is_estop,
        )
    except PermissionError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=403)

    edge_failed = (result.get("edge_ok") is False) or bool(result.get("edge_errors"))
    if result.get("stopped") or (is_estop and edge_failed):
        if edge_failed:
            detail = str(result.get("edge_error") or result.get("edge_errors") or "edge stop failed")
            _broadcast_control_status(
                request.app,
                reason="emergency_stop_failed" if is_estop else "stop_failed",
                detail=detail,
            )
        else:
            _broadcast_control_status(
                request.app,
                reason="emergency_stop" if is_estop else "stopped",
            )
    return web.json_response(result, status=502 if edge_failed else 200)


async def handle_teleop_webrtc_offer(request: web.Request) -> web.Response:
    """Connect a WebRTC Peer for shared live video viewing + optional later control claim."""
    denied = _check_auth(request)
    if denied is not None:
        return denied
    peers: dict[str, teleop_webrtc.WebRTCTeleopPeer] = request.app[APP_PEERS]
    max_peers = int(request.app[APP_MAX_PEERS])
    if len(peers) >= max_peers:
        return web.json_response(
            {"ok": False, "error": f"too many connected viewers (limit {max_peers})"},
            status=503,
        )
    try:
        raw = await request.read()
        if len(raw) > OFFER_MAX_BYTES:
            return web.json_response({"ok": False, "error": "offer payload too large"}, status=413)
        body = json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return web.json_response({"ok": False, "error": "invalid JSON body"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"ok": False, "error": "JSON object required"}, status=400)

    offer_sdp = str(body.get("sdp") or "")
    offer_type = str(body.get("type") or "offer")
    if not offer_sdp:
        return web.json_response({"ok": False, "error": "missing 'sdp'"}, status=400)

    default_vid: teleop_video.VideoSourceSpec = request.app[APP_DEFAULT_VIDEO]
    try:
        video_spec = teleop_video.resolve_video_source(body.get("video_source"), default=default_vid)
    except ValueError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

    peer_id = secrets.token_hex(8)
    manager: teleop.TeleopManager = request.app[APP_MANAGER]
    video_hubs: teleop_video.VideoHubRegistry = request.app[APP_VIDEO_HUBS]

    async def _forward_frame(frame_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            reply = await asyncio.to_thread(manager.frame, frame_payload, peer_id=peer_id)
            if reply.get("session_released") or reply.get("fault") or reply.get("edge_ok") is False:
                # Edge fault/abort released control; notify viewers while keeping video alive.
                detail = str(reply.get("fault") or reply.get("edge_error") or "")
                logging.warning(
                    "teleop edge error (released=%s, edge_ok=%s): %s",
                    bool(reply.get("session_released")),
                    reply.get("edge_ok"),
                    detail or "unknown",
                )
                if manager.active_arm_id() is None:
                    _broadcast_control_status(request.app, reason="fault", detail=detail)
            return 200, reply
        except RuntimeError as exc:
            return 409, {"ok": False, "error": str(exc)}
        except PermissionError as exc:
            return 403, {"ok": False, "error": str(exc)}
        except KeyError as exc:
            return 404, {"ok": False, "error": str(exc)}
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        except ConnectionError as exc:
            logging.warning("teleop edge connection error: %s", exc)
            if manager.active_arm_id() is None:
                _broadcast_control_status(request.app, reason="fault", detail=str(exc))
            return 502, {"ok": False, "error": str(exc), "session_released": True}

    async def _on_stop_control(pid: str, is_estop: bool) -> None:
        res = await asyncio.to_thread(
            manager.stop,
            owner_peer_id=None if is_estop else pid,
            emergency=is_estop,
        )
        edge_failed = (res.get("edge_ok") is False) or bool(res.get("edge_errors"))
        if res.get("stopped") or (is_estop and edge_failed):
            if edge_failed:
                detail = str(res.get("edge_error") or res.get("edge_errors") or "edge stop failed")
                _broadcast_control_status(
                    request.app,
                    reason="emergency_stop_failed" if is_estop else "stop_failed",
                    detail=detail,
                )
            else:
                _broadcast_control_status(
                    request.app,
                    reason="emergency_stop" if is_estop else "stopped",
                )

    async def _on_peer_close(pid: str) -> None:
        peers.pop(pid, None)
        res = await asyncio.to_thread(manager.stop, owner_peer_id=pid)
        edge_failed = (res.get("edge_ok") is False) or bool(res.get("edge_errors"))
        if edge_failed:
            detail = str(res.get("edge_error") or res.get("edge_errors") or "edge stop failed")
            _broadcast_control_status(request.app, reason="stop_failed", detail=detail)
        elif res.get("stopped"):
            _broadcast_control_status(request.app, reason="controller_disconnected")

    try:
        peer, answer = await teleop_webrtc.accept_webrtc_offer(
            offer_sdp=offer_sdp,
            offer_type=offer_type,
            peer_id=peer_id,
            forward_fn=_forward_frame,
            on_close=_on_peer_close,
            on_stop_control=_on_stop_control,
            ice_servers_raw=request.app[APP_ICE_SERVERS],
            video_source=video_spec,
            video_hubs=video_hubs,
        )
    except ImportError:
        return web.json_response(
            {"ok": False, "error": "aiortc is not installed on the teleop server"},
            status=503,
        )
    except Exception as exc:  # noqa: BLE001
        logging.exception("WebRTC offer failed")
        return web.json_response({"ok": False, "error": f"webrtc offer failed: {exc}"}, status=500)

    if peer._closed:
        return web.json_response({"ok": False, "error": "WebRTC peer closed during handshake"}, status=503)

    peers[peer_id] = peer
    st = manager.status()
    sess = st.get("session") if st.get("active") else None
    return web.json_response({
        "ok": True,
        "sdp": answer["sdp"],
        "type": answer["type"],
        "peer_id": peer_id,
        "video": video_spec.public_summary(),
        "active": bool(st.get("active")),
        "active_arm": sess.get("arm") if sess else None,
        "owner_peer_id": sess.get("owner_peer_id") if sess else None,
    })


async def _idle_reaper_loop(app: web.Application) -> None:
    manager: teleop.TeleopManager = app[APP_MANAGER]
    try:
        while True:
            await asyncio.sleep(IDLE_REAPER_INTERVAL_S)
            try:
                res = await asyncio.to_thread(manager.reap_idle_session)
                if res:
                    edge_failed = (res.get("edge_ok") is False) or bool(res.get("edge_errors"))
                    if edge_failed:
                        detail = str(res.get("edge_error") or res.get("edge_errors") or "edge stop failed")
                        logging.error("idle reaper stop failed on edge: %s", detail)
                        _broadcast_control_status(app, reason="stop_failed", detail=detail)
                    elif res.get("stopped"):
                        logging.warning("reaped idle teleop control session")
                        _broadcast_control_status(app, reason="idle_timeout")
            except Exception as exc:  # noqa: BLE001
                logging.debug("idle reaper check error: %s", exc)
    except asyncio.CancelledError:
        raise


async def _on_startup(app: web.Application) -> None:
    app[APP_REAPER_TASK] = asyncio.create_task(_idle_reaper_loop(app))


async def _on_shutdown(app: web.Application) -> None:
    reaper = app.get(APP_REAPER_TASK)
    if reaper is not None:
        reaper.cancel()
        try:
            await reaper
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
    manager: teleop.TeleopManager = app[APP_MANAGER]
    try:
        await asyncio.to_thread(manager.stop, emergency=True)
    except Exception:  # noqa: BLE001
        pass
    peers: dict[str, teleop_webrtc.WebRTCTeleopPeer] = app[APP_PEERS]
    for peer in list(peers.values()):
        try:
            await peer.close()
        except Exception:  # noqa: BLE001
            pass
    peers.clear()
    video_hubs: teleop_video.VideoHubRegistry = app[APP_VIDEO_HUBS]
    await video_hubs.close_all()


def _is_loopback_host(host: str) -> bool:
    h = host.strip().strip("[]").lower()
    return h in ("localhost", "::1") or h.startswith("127.")


def create_app(
    *,
    token: str | None = None,
    execute: bool | None = None,
    arms: dict[str, multi_arm.ArmSpec] | None = None,
    manager: teleop.TeleopManager | None = None,
    ice_servers: str | None = None,
    default_video_source: teleop_video.VideoSourceSpec | None = None,
    default_arm: str | None = None,
    max_peers: int | None = None,
) -> web.Application:
    app = web.Application(client_max_size=1024 * 1024)
    app[APP_TOKEN] = (os.environ.get("REBOT_TOKEN", "") if token is None else token).strip()
    execute_flag = _env_truthy("REBOT_EXECUTE", "0") if execute is None else bool(execute)
    app[APP_EXECUTE_FN] = lambda: execute_flag
    if arms is not None:
        resolved_arms = arms
    else:
        explicit_b601 = os.environ.get("REBOT_EDGE_URL", "").strip()
        default_b601_url = explicit_b601 or "http://127.0.0.1:8081"
        default_b601_token = os.environ.get("REBOT_EDGE_TOKEN", "").strip()
        resolved_arms = multi_arm.load_arm_registry(default_b601_url, default_b601_token)
        # Avoid registering an unconfigured default b601 when only SO101_EDGE_URL is set,
        # so single-arm SO-101 setups don't fail closed waiting for a non-existent partner.
        if (
            not explicit_b601
            and "so101" in resolved_arms
            and not os.environ.get("REBOT_ARMS_JSON", "").strip()
        ):
            resolved_arms.pop("b601", None)
    app[APP_ARMS_FN] = lambda: resolved_arms
    app[APP_DEFAULT_ARM] = default_arm or ("so101" if "so101" in resolved_arms else next(iter(resolved_arms), "b601"))
    app[APP_MANAGER] = manager or teleop.TeleopManager(
        get_arms=app[APP_ARMS_FN],
        is_execute_enabled=app[APP_EXECUTE_FN],
    )
    app[APP_PEERS] = {}
    raw_max_peers = os.environ.get("REBOT_MAX_PEERS", "").strip()
    resolved_max_peers = max_peers if max_peers is not None else (int(raw_max_peers) if raw_max_peers else DEFAULT_MAX_PEERS)
    app[APP_MAX_PEERS] = max(1, int(resolved_max_peers))
    app[APP_REAPER_TASK] = None
    app[APP_VIDEO_HUBS] = teleop_video.VideoHubRegistry()
    app[APP_ICE_SERVERS] = os.environ.get("REBOT_ICE_SERVERS", "") if ice_servers is None else ice_servers
    app[APP_DEFAULT_VIDEO] = default_video_source or teleop_video.default_video_source()

    for route, (fname, ctype) in STATIC_ASSETS.items():
        app.router.add_get(route, _build_asset_handler(fname, ctype))
    app.router.add_get("/health", handle_health)
    app.router.add_get("/teleop/ice", handle_teleop_ice)
    app.router.add_get("/teleop/status", handle_teleop_status)
    app.router.add_post("/teleop/start", handle_teleop_start)
    app.router.add_post("/teleop/stop", handle_teleop_stop)
    app.router.add_post("/teleop/webrtc/offer", handle_teleop_webrtc_offer)
    app.on_startup.append(_on_startup)
    app.on_shutdown.append(_on_shutdown)
    return app


def _build_ssl_context(cert_path: str, key_path: str) -> ssl.SSLContext | None:
    cert = cert_path.strip()
    key = key_path.strip()
    if not cert and not key:
        return None
    if not cert or not key:
        raise ValueError("both --cert and --key must be provided to enable TLS")
    if not Path(cert).is_file() or not Path(key).is_file():
        raise FileNotFoundError(f"TLS cert/key not found ({cert}, {key}); refusing plaintext fallback")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=cert, keyfile=key)
    return ctx


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone low-latency SO-101 teleoperation server")
    p.add_argument("--host", default=os.environ.get("REBOT_TELEOP_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("REBOT_TELEOP_PORT") or "8444"))
    p.add_argument("--cert", default=os.environ.get("REBOT_CERT", ""))
    p.add_argument("--key", default=os.environ.get("REBOT_KEY", ""))
    p.add_argument("--log-level", default=os.environ.get("REBOT_LOG_LEVEL", "INFO"))
    p.add_argument(
        "--allow-no-token",
        action="store_true",
        default=_env_truthy("REBOT_ALLOW_NO_TOKEN", "0"),
        help="Allow REBOT_EXECUTE=1 on a non-loopback address without REBOT_TOKEN (trusted LAN only)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(message)s",
    )
    app = create_app()
    if app[APP_EXECUTE_FN]() and not app[APP_TOKEN] and not _is_loopback_host(args.host):
        if not args.allow_no_token:
            logging.error(
                "refusing REBOT_EXECUTE=1 on non-loopback %s without REBOT_TOKEN "
                "(set REBOT_TOKEN, bind 127.0.0.1, or pass --allow-no-token on a trusted LAN)",
                args.host,
            )
            return 2
        logging.warning(
            "REBOT_EXECUTE=1 on non-loopback %s without REBOT_TOKEN (--allow-no-token enabled)",
            args.host,
        )
    try:
        ssl_ctx = _build_ssl_context(args.cert, args.key)
    except (FileNotFoundError, ValueError, ssl.SSLError, OSError) as exc:
        logging.error("TLS configuration error: %s", exc)
        return 2
    scheme = "https" if ssl_ctx else "http"
    vid = app[APP_DEFAULT_VIDEO].public_summary()
    logging.info(
        "reBot standalone teleop server v%s listening on %s://%s:%d (arms=%s, execute=%s, video=%s)",
        VERSION,
        scheme,
        args.host,
        args.port,
        list(app[APP_ARMS_FN]().keys()),
        app[APP_EXECUTE_FN](),
        vid,
    )
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_ctx, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
