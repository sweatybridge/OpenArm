"""Health, reach envelope, stream orientation, capture upload/listing, and live arm pose routes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import urllib.parse

from aiohttp import web
import numpy as np

import calib as calib_mod
import identify as identify_mod

from .agent import ensure_llm_context
from .common import (
    PURPOSES,
    RESERVED_META,
    VERSION,
    _accuracy_health,
    _app_markers,
    _cam_effective_mode,
    _cam_slot,
    _hook,
    _normalize_cam,
    _planner_arms,
    _resolve_cam_calibration,
    _serialize_calibration,
    _serialize_marker,
    capture_dirs,
    capture_pose,
    effective_mode,
    measure_stream_turn,
    new_capture_id,
    planner_call,
    read_meta,
    stream_turn,
    utc_now,
)
from .trace_routes import _trace_session_count


async def handle_health(request: web.Request) -> web.Response:
    app = request.app
    await ensure_llm_context(app)
    fresh = str(request.query.get("fresh") or "").strip().lower() in ("1", "true", "yes")
    arms = await _planner_arms(app, force=fresh)
    store = app.get("pg_store")
    pg_summary = None
    if store is not None:
        try:
            pg_summary = await asyncio.to_thread(
                store.health_summary, app.get("pg_workspace", "default"),
                app.get("arm_id", "b601"))
        except Exception as exc:  # noqa: BLE001 - health must survive DB hiccup
            logging.warning("health_summary failed: %s", exc)
    if pg_summary is not None:
        cap_count = int(pg_summary.get("captures") or 0)
        latest_cap = pg_summary.get("latest")
        trace_sessions = int(pg_summary.get("trace_sessions") or 0) if app.get("traces") is not None else 0
        acc_map = pg_summary.get("accuracy_map") or {"version": 1, "cells": {}}
        cells = acc_map.get("cells") or {}
        validated = sum(1 for cell in cells.values() if cell.get("validated_at"))
        accuracy_info = {"cells": len(cells), "validated": validated,
                         "validated_fraction": round(identify_mod.validated_fraction(acc_map), 4)}
    else:
        captures = capture_dirs(app["captures"])
        cap_count = len(captures)
        latest_cap = captures[0].name if captures else None
        trace_sessions = _trace_session_count(app)
        accuracy_info = _accuracy_health(app)
    markers = _app_markers(app)
    rig1 = app.get("rig")
    rig2 = app.get("rig2")
    return web.json_response({
        "ok": True,
        "version": VERSION,
        "server_time": utc_now(),
        "arms": arms,
        "multi_arm": len(arms) > 1,
        "captures": cap_count,
        "latest": latest_cap,
        "whip": app["whip_url"],
        "whep": app["whep_url"],
        "whip2": app.get("whip2_url", ""),
        "whep2": app.get("whep2_url", ""),
        "tls": app["tls"],
        "auth": bool(app["token"]),
        "planner": app["planner"],
        "workflow": app.get("workflow_url") or None,
        "substrate": store is not None,
        "execute": app["execute"],
        "calib": sorted(p.name for p in app["calib"].glob("*.json")
                        if not p.name.startswith(("extrinsics-", "witness-", "sag-",
                                                  "accuracy-map"))),
        "mode": effective_mode(app),
        "rig": (None if rig1 is None else
                dict(rig1.provenance(), path=str(app["extrinsics_path"]),
                     witness=bool(app["witness"]))),
        "rig2": (None if rig2 is None else
                 dict(rig2.provenance(), path=str(app.get("extrinsics_path2", "")),
                      witness=bool(app.get("witness2")))),
        "cameras": {
            "cam1": {
                "mode": _cam_effective_mode(app, "cam1"),
                "whip": "/whip" if app["whip_url"] else "",
                "whep": "/whep" if app["whep_url"] else "",
                "rig": rig1 is not None,
                "stream_orientation": app.get("stream_orientation"),
            },
            "cam2": {
                "mode": _cam_effective_mode(app, "cam2"),
                "whip": "/whip2" if app.get("whip2_url") else "",
                "whep": "/whep2" if app.get("whep2_url") else "",
                "rig": rig2 is not None,
                "stream_orientation": app.get("stream_orientation2"),
            },
        },
        "tag": (None if not markers else
                {"size_m": markers[0]["size_m"], "at": list(markers[0]["at"]),
                 "yaw_deg": math.degrees(markers[0]["yaw"]),
                 "id": int(markers[0].get("id") or 0),
                 "mode": str(markers[0].get("mode") or "vertical")}),
        "markers": [_serialize_marker(m) for m in markers],
        "markers_count": len(markers),
        "plane_z": app["plane_z"],
        "hover_m": app["hover_m"],
        "vertical_hover_m": app["vertical_hover_m"],
        "tip_m": app["tip_m"],
        "min_z": app["min_z"],
        "vertical_min_z": app["vertical_min_z"],
        "stream_orientation": app["stream_orientation"],
        "stream_turn": ({"turns": int(app["measured_turn"]["turns"]),
                         "source": "measured", "error_px":
                         round(float(app["measured_turn"]["error_px"]), 2),
                         "size": app["measured_turn"]["size"]}
                        if app.get("measured_turn") else None),
        "agent": {
            "configured": bool(app["llm_url"]),
            "model": app["llm_model"] if app["llm_url"] else "",
            "auth": bool(app["llm_token"]),
            "max_tokens": app["llm_max_tokens"],
            "context_tokens": app["llm_context"]["tokens"],
            "context_source": app["llm_context"]["source"],
            "context_error": app["llm_context"]["error"],
        },
        "traces": {
            "enabled": app.get("traces") is not None,
            "sessions": trace_sessions,
            "retention_days": app.get("trace_retention_days", 30),
        },
        "accuracy": accuracy_info,
    })


async def _build_cam_reach(app, cam_key: str, requested_calib=None) -> dict:
    slot = _cam_slot(app, cam_key)
    calibration = calib_mod.load(_resolve_cam_calibration(app, cam_key, requested_calib))
    rig = slot["rig"]
    markers = _app_markers(app)
    if rig is not None and markers and slot["camera"]:
        await asyncio.to_thread(_hook("measure_stream_turn", measure_stream_turn), app, calibration, None, cam_key)
        slot = _cam_slot(app, cam_key)
    mt = slot["measured_turn"]
    turn = _hook("stream_turn", stream_turn)(app, calibration,
                       tuple(mt["size"]) if mt and mt.get("size") else None,
                       camera_key=cam_key)
    if turn is None:
        turns, source = None, "shape"
    else:
        turns = int(turn)
        source = "measured" if mt else "phone"
    return {
        "mode": _cam_effective_mode(app, cam_key),
        "whep": "/whep2" if cam_key == "cam2" else "/whep",
        "whip": "/whip2" if cam_key == "cam2" else "/whip",
        "calibration": _serialize_calibration(calibration),
        "stream_orientation": slot["stream_orientation"],
        "stream_turn": {"turns": turns, "source": source},
        "T_base_cam": (None if rig is None
                       else np.asarray(rig.T_base_cam, dtype=float).tolist()),
        "rig": None if rig is None else rig.provenance(),
    }


async def handle_reach(request: web.Request) -> web.Response:
    """The numbers the browser overlay needs, and nothing it can compute itself.

    `web/reach.js` owns the arm model, the reach search and the projection, so
    this route only hands it what lives on the host: the camera calibration and
    -- when a fixed rig was fitted -- `T_base_cam`. Supports both single-camera
    top-level fields (for `?cam=cam1|cam2`, default `cam1`) and dual-camera
    metadata under `cameras: {cam1, cam2}` plus multi-tag `markers`.
    """
    app = request.app
    cam_req = _normalize_cam(request.query.get("cam"))
    requested_calib = request.query.get("calib")
    cam1 = await _build_cam_reach(app, "cam1", requested_calib if cam_req == "cam1" else None)
    cam2 = await _build_cam_reach(app, "cam2", requested_calib if cam_req == "cam2" else None)
    primary = cam2 if cam_req == "cam2" else cam1
    markers = _app_markers(app)
    serialized_markers = [_serialize_marker(m) for m in markers]
    return web.json_response({
        "ok": True,
        "camera": cam_req,
        "mode": primary["mode"],
        "tool_axis": app["tool_axis"],
        "plane_z": app["plane_z"],
        "hover_m": app["hover_m"],
        "vertical_hover_m": app["vertical_hover_m"],
        "min_z": app["min_z"],
        "vertical_min_z": app["vertical_min_z"],
        "tip_m": app["tip_m"],
        "marker": serialized_markers[0] if serialized_markers else None,
        "markers": serialized_markers,
        "calibration": primary["calibration"],
        "stream_orientation": primary["stream_orientation"],
        "stream_turn": primary["stream_turn"],
        "T_base_cam": primary["T_base_cam"],
        "rig": primary["rig"],
        "cameras": {
            "cam1": cam1,
            "cam2": cam2,
        },
    }, headers={"Cache-Control": "no-store"})


async def handle_orientation(request: web.Request) -> web.Response:
    """`POST /orientation` -- the phone says which way up its stream is.

    Accepts optional `camera: "cam1" | "cam2"` (default `"cam1"`).
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    try:
        angle = int(round(float(body.get("angle")))) % 360
    except (TypeError, ValueError) as exc:
        raise web.HTTPBadRequest(text="'angle' must be a number of degrees") from exc
    if angle not in (0, 90, 180, 270):
        raise web.HTTPBadRequest(text="'angle' must be 0, 90, 180 or 270")
    width = height = None
    size = body.get("size")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            width, height = int(size[0]), int(size[1])
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text="'size' must be [width, height]") from exc
    cam_key = _normalize_cam(body.get("camera"))
    record = {"angle": angle, "width": width, "height": height, "at": utc_now()}
    if cam_key == "cam2":
        app["stream_orientation2"] = record
    else:
        app["stream_orientation"] = record
    logging.info("stream orientation (%s): %d deg (%sx%s)", cam_key, angle, width, height)
    return web.json_response({"ok": True, "camera": cam_key, "stream_orientation": record})


async def handle_captures(request: web.Request) -> web.Response:
    app = request.app
    try:
        limit = max(1, min(200, int(request.query.get("limit", "20"))))
    except ValueError:
        limit = 20
    store = app.get("pg_store")
    if store is not None:
        rows = await asyncio.to_thread(store.list_captures, limit)
        items = []
        for row in rows:
            snap = row["snapshot"] or {}
            items.append({
                "id": row["episode_id"],
                "created": snap.get("capturedAt") or (snap.get("server") or {}).get("received_at"),
                "purpose": snap.get("purpose"),
                "tap": snap.get("tap"),
                "image_size": snap.get("image_size"),
                "bytes": row["size_bytes"] or 0,
                "has_target": False,
            })
        return web.json_response({"ok": True, "captures": items})
    items = []
    for directory in capture_dirs(app["captures"])[:limit]:
        meta = read_meta(directory)
        frame = directory / "frame.jpg"
        items.append({
            "id": directory.name,
            "created": meta.get("capturedAt") or meta.get("server", {}).get("received_at"),
            "purpose": meta.get("purpose"),
            "tap": meta.get("tap"),
            "image_size": meta.get("image_size"),
            "bytes": frame.stat().st_size if frame.is_file() else 0,
            "has_target": (directory / "target.json").is_file(),
        })
    return web.json_response({"ok": True, "captures": items})


async def handle_capture(request: web.Request) -> web.Response:
    app = request.app
    if not request.content_type.startswith("multipart/"):
        raise web.HTTPBadRequest(text="expected multipart/form-data")

    limit = app["max_bytes"]
    directory = app["captures"] / new_capture_id()
    directory.mkdir(parents=True, exist_ok=False)
    frame_path = directory / "frame.jpg"
    partial = directory / "frame.part"

    meta = None
    size = 0
    digest = hashlib.sha256()
    try:
        reader = await request.multipart()
        part = await reader.next()
        while part is not None:
            if part.name == "meta":
                # Read with a running cap so an oversized part cannot buffer
                # unbounded memory before the size check rejects it.
                chunks = []
                meta_size = 0
                while True:
                    chunk = await part.read_chunk(64 * 1024)
                    if not chunk:
                        break
                    meta_size += len(chunk)
                    if meta_size > 65536:
                        raise web.HTTPBadRequest(text="meta is larger than 64 KiB")
                    chunks.append(chunk)
                body = b"".join(chunks)
                try:
                    meta = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise web.HTTPBadRequest(text="meta is not JSON: %s" % exc) from exc
            elif part.name == "frame":
                content_type = (part.headers.get("Content-Type") or "image/jpeg").lower()
                if not content_type.startswith("image/"):
                    raise web.HTTPBadRequest(text="frame must be an image, got %s" % content_type)
                with partial.open("wb") as handle:
                    while True:
                        chunk = await part.read_chunk(256 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > limit:
                            raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=size)
                        digest.update(chunk)
                        handle.write(chunk)
            part = await reader.next()

        if meta is None:
            raise web.HTTPBadRequest(text="no 'meta' part")
        if size == 0:
            raise web.HTTPBadRequest(text="no 'frame' part")
        if not isinstance(meta, dict):
            raise web.HTTPBadRequest(text="meta must be a JSON object")

        reserved = RESERVED_META & set(meta)
        if reserved:
            raise web.HTTPBadRequest(text="meta must not set %s" % sorted(reserved))
        purpose = meta.get("purpose", "plan")
        if purpose not in PURPOSES:
            raise web.HTTPBadRequest(text="purpose must be one of %s" % sorted(PURPOSES))

        tap = meta.get("tap")
        if tap is not None:
            if (not isinstance(tap, dict) or "u" not in tap or "v" not in tap
                    or not all(isinstance(tap[k], (int, float)) for k in "uv")):
                raise web.HTTPBadRequest(text="tap must be {u: number, v: number}")

        record = dict(meta)
        record["frame"] = "frame.jpg"
        record["server"] = {
            "id": directory.name,
            "received_at": utc_now(),
            "remote": request.remote,
            "bytes": size,
            "sha256": digest.hexdigest(),
            "content_type": "image/jpeg",
            "server_version": VERSION,
        }
        if purpose in ("extrinsics", "calib"):
            # The pose is taken here, not by the client: a calibration click is
            # only worth anything if the joints are the ones the arm had.
            record["server"]["pose"] = await capture_pose(app)
        mirror = app.get("pg_mirror")
        if mirror is not None:
            # PG mode: the substrate is the only capture store. The streamed
            # partial is scratch — persist it, then remove it. A capture that
            # cannot be persisted is refused, not stranded on disk.
            kind = "calibration" if purpose in ("extrinsics", "calib") else "execution"
            try:
                frame_bytes = await asyncio.to_thread(partial.read_bytes)
                await asyncio.to_thread(
                    mirror.mirror_capture, directory.name, record, frame_bytes,
                    kind=kind, image_size=meta.get("image_size"))
            except Exception as exc:  # noqa: BLE001
                partial.unlink(missing_ok=True)
                try:
                    directory.rmdir()
                except OSError:
                    pass
                raise web.HTTPServiceUnavailable(text="capture store unavailable: %s" % exc)
            partial.unlink(missing_ok=True)
            try:
                directory.rmdir()
            except OSError:
                pass
        else:
            partial.replace(frame_path)
            (directory / "meta.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    except Exception:
        (directory / "meta.json").unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        frame_path.unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass
        raise

    logging.info("capture %s: %d bytes, purpose=%s, tap=%s", directory.name, size, purpose, tap)
    return web.json_response({
        "ok": True,
        "id": directory.name,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "url": "/captures/%s/frame.jpg" % directory.name,
        "target_url": "/captures/%s/target.json" % directory.name,
    }, status=201)


async def handle_pose(request: web.Request) -> web.Response:
    app = request.app
    arm = str(request.query.get("arm") or "").strip()
    if arm == "all":
        arms_cfg = await _planner_arms(app)
        arm_ids = list(arms_cfg.keys()) or ["b601"]

        async def _fetch_one(aid: str):
            q = "?" + urllib.parse.urlencode({"arm": aid})
            st, pay = await _hook("planner_call", planner_call)(app, "/pose" + q, None, timeout=15, method="GET")
            info = dict(arms_cfg.get(aid) or {})
            if st == 200 and isinstance(pay, dict) and pay.get("ok"):
                return aid, {
                    "ok": True,
                    "arm": aid,
                    "kind": info.get("kind", "so101" if "so101" in aid else "b601"),
                    "base_pose": info.get("base_pose"),
                    "pose": pay.get("pose"),
                }
            return aid, {
                "ok": False,
                "arm": aid,
                "kind": info.get("kind", "so101" if "so101" in aid else "b601"),
                "base_pose": info.get("base_pose"),
                "error": (pay.get("error") if isinstance(pay, dict) else None) or ("pose failed (%d)" % st),
            }

        pairs = await asyncio.gather(*(_fetch_one(aid) for aid in arm_ids))
        arms_out = dict(pairs)
        any_ok = any(v.get("ok") for v in arms_out.values())
        primary = arms_out.get("b601") or next(iter(arms_out.values()), {})
        return web.json_response({
            "ok": any_ok,
            "arms": arms_out,
            "pose": primary.get("pose") if primary.get("ok") else None,
        }, status=200 if any_ok else 502)

    if arm:
        q = "?" + urllib.parse.urlencode({"arm": arm})
        status, payload = await _hook("planner_call", planner_call)(app, "/pose" + q, None, timeout=30, method="GET")
        return web.json_response(payload, status=status)

    status, payload = await _hook("planner_call", planner_call)(app, "/pose", {}, timeout=30, method="GET")
    return web.json_response(payload, status=status)
