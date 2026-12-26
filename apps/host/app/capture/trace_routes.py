"""Session trace manifest, event ingestion/read endpoints, and retention pruning loop."""
from __future__ import annotations

from pathlib import Path
import asyncio
import hashlib
import hmac
import json
import logging
import urllib.parse
import math

from aiohttp import web

from urllib.parse import urlparse
import calib as calib_mod
import trace as trace_mod

from .common import (
    CAPTURE_ID,
    TRACE_MAX_BODY,
    VERSION,
    WEB_DIR,
    resolve_calibration,
    utc_now,
)


def trace_manifest(app, sid):
    """The environment snapshot frozen at first sight of a session (§4.2).

    The rig and calib *file bytes* are copied into the session dir, not just
    fingerprinted: the live files may be refitted later, and a replay must see
    the geometry this session actually ran with.
    """
    is_pg = bool(getattr(app["traces"], "is_pg", False))
    directory = None if is_pg else app["traces"].session_dir(sid)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    live = WEB_DIR / "live.html"
    measured = app.get("measured_turn")
    marker = app.get("marker")
    snapshot = {
        "version": VERSION,
        "created": utc_now(),
        "live_html_sha256": (hashlib.sha256(live.read_bytes()).hexdigest()
                             if live.is_file() else None),
        "rig": (None if app["rig"] is None else
                dict(app["rig"].provenance(), fingerprint=app["rig"].fingerprint)),
        "rig_file": None,
        "calib_fingerprint": None,
        "calib_file": None,
        "plane_z": app["plane_z"],
        "tip_m": app["tip_m"],
        "min_z": app["min_z"],
        "hover_m": app["hover_m"],
        "execute": app["execute"],
        "planner_host": urlparse(app["planner"]).hostname,
        "stream_turn": ({"turns": int(measured["turns"]), "source": "measured",
                         "error_px": round(float(measured["error_px"]), 2),
                         "size": measured["size"]}
                        if measured else {"turns": None, "source": "shape"}),
        "stream_orientation": app["stream_orientation"],
        "marker": (None if marker is None else
                   {"size_m": float(marker["size_m"]),
                    "at": [float(v) for v in marker["at"]],
                    "yaw_deg": math.degrees(float(marker.get("yaw", 0.0)))}),
        # The model config minus every secret: the recorder redacts keys too,
        # but the URL never enters the snapshot in full in the first place.
        "llm": {"model": app["llm_model"],
                "temperature": app["llm_temperature"],
                "max_tokens": app["llm_max_tokens"],
                "url_host": urlparse(app["llm_url"]).hostname,
                "context_tokens": app["llm_context"]["tokens"]},
        # Pinned by the first /agent turn that carries tools; null until then.
        "tool_schemas_sha256": app.get("tool_schemas_sha256"),
    }
    try:
        calib_path = resolve_calibration(app)
        snapshot["calib_fingerprint"] = calib_mod.load(calib_path).fingerprint
        if directory is not None:
            (directory / "calib.json").write_bytes(calib_path.read_bytes())
            snapshot["calib_file"] = "calib.json"
    except Exception as exc:  # noqa: BLE001 - a session without calib still traces
        logging.warning("trace manifest for %s has no calibration: %s", sid, exc)
    if directory is not None and app["rig"] is not None and app["extrinsics_path"]:
        try:
            (directory / "rig.json").write_bytes(Path(app["extrinsics_path"]).read_bytes())
            snapshot["rig_file"] = "rig.json"
        except OSError as exc:
            logging.warning("trace manifest for %s has no rig copy: %s", sid, exc)
    return snapshot


async def handle_trace(request: web.Request) -> web.Response:
    """`POST /trace` -- one batch of page events for a sidebar session.

    Fire-and-forget from the page: the answer carries the assigned seqs, but a
    failure here only costs trace evidence, never a chat turn (§8.4).
    """
    app = request.app
    recorder = app.get("traces")
    if recorder is None:
        return web.json_response({"ok": False,
                                  "error": "tracing is disabled on this host (--no-trace)"},
                                 status=503)
    if (request.content_length or 0) > TRACE_MAX_BODY:
        raise web.HTTPRequestEntityTooLarge(max_size=TRACE_MAX_BODY,
                                            actual_size=request.content_length)
    body = await request.read()
    if len(body) > TRACE_MAX_BODY:
        raise web.HTTPRequestEntityTooLarge(max_size=TRACE_MAX_BODY, actual_size=len(body))
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    sid = str(data.get("session") or "")
    if not CAPTURE_ID.match(sid):
        raise web.HTTPBadRequest(text="'session' must be a session id (stamp-hex6)")
    items = data.get("events")
    if not isinstance(items, list) or not items:
        raise web.HTTPBadRequest(text="'events' must be a non-empty list")
    if len(items) > trace_mod.MAX_BATCH:
        raise web.HTTPBadRequest(text="a trace batch is limited to %d events"
                                 % trace_mod.MAX_BATCH)
    try:
        seqs = await recorder.events(sid, items)
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - the page drops the batch and moves on
        logging.warning("trace write for %s failed: %s", sid, exc)
        return web.json_response({"ok": False, "error": "the trace could not be written"},
                                 status=500)
    return web.json_response({"ok": True, "seqs": seqs})


async def handle_trace_read(request: web.Request) -> web.Response:
    """`GET /trace/{sid}/events|manifest` -- read a session back.

    token_middleware exempts GET so the LAN can read captures, but a trace
    carries prompts and kitchen frames: the token is checked explicitly here.
    """
    app = request.app
    token = app["token"]
    if token and not hmac.compare_digest(request.headers.get("X-Rebot-Token", ""), token):
        return web.json_response({"ok": False, "error": "missing or wrong X-Rebot-Token"},
                                 status=401)
    recorder = app.get("traces")
    if recorder is None:
        return web.json_response({"ok": False,
                                  "error": "tracing is disabled on this host (--no-trace)"},
                                 status=503)
    sid = request.match_info["sid"]
    if not CAPTURE_ID.match(sid):
        raise web.HTTPNotFound()
    kind = request.path.rsplit("/", 1)[-1]
    try:
        if getattr(recorder, "is_pg", False):
            exists = await asyncio.to_thread(recorder.store.episode_exists, sid)
            if not exists:
                raise FileNotFoundError(sid)
        if kind == "manifest":
            manifest = await recorder.read_manifest(sid)
            if manifest is None:
                raise FileNotFoundError(sid)
            return web.json_response({"ok": True, "session": sid, "manifest": manifest})
        events = await recorder.read_events(sid)
        return web.json_response({"ok": True, "session": sid, "events": events})
    except FileNotFoundError:
        raise web.HTTPNotFound(text="no trace %s for %s" % (kind, sid))


def _trace_session_count(app) -> int:
    recorder = app.get("traces")
    if recorder is None:
        return 0
    try:
        return len(recorder.session_ids())
    except Exception:  # noqa: BLE001 - health must survive an unreadable store/dir
        return 0


async def trace_prune_loop(app):
    """Retention sweep once a day (§3); off the loop, and never fatal."""
    while True:
        try:
            await asyncio.to_thread(app["traces"].prune)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - retention must not kill the server
            logging.warning("trace prune failed: %s", exc)
        await asyncio.sleep(86400)
