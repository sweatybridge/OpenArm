"""Single/dual-camera object measurement and heightfield reconstruction endpoints."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import math

from aiohttp import web
import numpy as np

from types import SimpleNamespace
import calib as calib_mod
import camera as camera_mod
import oracle_vision
import witness

from .common import (
    _cam_slot,
    _hook,
    _normalize_cam,
    _resolve_cam_calibration,
    planner_call,
    stream_turn,
)


def _rotate_uv_cw(u, v, width, height, turns):
    """Map pixel (u, v) through `turns` 90-deg clockwise rotations."""
    t = int(turns) % 4
    if t == 1:
        return height - 1.0 - v, u
    if t == 2:
        return width - 1.0 - u, height - 1.0 - v
    if t == 3:
        return v, width - 1.0 - u
    return u, v


async def _prep_vision_cam(app, cam_key, frame_b64=None, turn_raw=None, T_raw=None, q_now=None):
    """Decode/grab one camera frame, orient it into the calibration grid, and
    prepare intrinsics, extrinsics, witness background, and kinematic arm mask.

    Returns a dict or None if no frame is available. Raises ValueError if
    `frame_b64` is supplied but malformed.
    """
    import cv2

    slot = _cam_slot(app, cam_key)
    frame = None
    if isinstance(frame_b64, str) and frame_b64.strip():
        payload_b64 = frame_b64.split(",", 1)[1] if "," in frame_b64 else frame_b64
        try:
            raw_bytes = base64.b64decode(payload_b64)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("invalid frame_b64: %s" % exc) from exc
        if frame is None:
            raise ValueError("invalid frame_b64: could not decode image")
    elif slot["camera"]:
        def _grab_slot():
            eye = camera_mod.open_source(slot["camera"])
            try:
                return eye.read()
            finally:
                eye.close()
        try:
            frame = await asyncio.to_thread(_grab_slot)
        except Exception as exc:  # noqa: BLE001
            logging.warning("vision camera grab (%s) failed: %s", cam_key, exc)
            frame = None

    if frame is None:
        return None

    orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])

    calibration = None
    rig = slot["rig"]
    caller_T = None
    if isinstance(T_raw, list) and len(T_raw) == 4:
        try:
            cand = np.asarray(T_raw, dtype=float)
            if cand.shape == (4, 4) and np.all(np.isfinite(cand)):
                caller_T = cand
        except Exception:  # noqa: BLE001
            caller_T = None

    if rig is not None or caller_T is not None:
        try:
            calib_path = _resolve_cam_calibration(app, cam_key)
            calibration = calib_mod.load(calib_path)
        except Exception as exc:  # noqa: BLE001
            logging.warning("vision calibration load (%s) failed: %s", cam_key, exc)

    turns = None
    if turn_raw is not None:
        cand = int(turn_raw) % 4
        if calibration is None or calib_mod.swapped_shape(calibration.image_size, (orig_w, orig_h)) == (cand % 2 == 1):
            turns = cand
    if turns is None:
        if calibration is not None:
            st = _hook("stream_turn", stream_turn)(app, calibration, (orig_w, orig_h), camera_key=cam_key)
            if st is not None:
                turns = int(st) % 4
            elif calib_mod.swapped_shape(calibration.image_size, (orig_w, orig_h)):
                turns = 1
            else:
                turns = 0
        else:
            turns = 0

    work_frame = frame
    if turns == 1:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif turns == 2:
        work_frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif turns == 3:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    work_h, work_w = int(work_frame.shape[0]), int(work_frame.shape[1])

    K = dist = T_base_cam = arm_mask_img = bg_img = None
    if (rig is not None or caller_T is not None) and calibration is not None:
        try:
            K_raw = np.asarray(calibration.K, dtype=float)
            dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
            calib_size = calibration.image_size
            K = K_raw
            if calib_size and len(calib_size) >= 2 and (
                work_w != int(calib_size[0]) or work_h != int(calib_size[1])
            ):
                K = calib_mod.scale_K(
                    K_raw, (int(calib_size[0]), int(calib_size[1])), (work_w, work_h))
            T_base_cam = caller_T if caller_T is not None else np.asarray(rig.T_base_cam, dtype=float)
            if q_now is not None and len(q_now) >= 6:
                try:
                    arm_pad = max(10, int(round(26.0 * min(work_w, work_h) / 1080.0)))
                    arm_mask_img = witness.arm_mask(
                        (work_w, work_h), SimpleNamespace(T_base_cam=T_base_cam),
                        q_now[:6], K, dist, padding=arm_pad)
                except Exception:  # noqa: BLE001 - arm mask is best-effort
                    pass
        except Exception as exc:  # noqa: BLE001
            logging.warning("vision calibration prep (%s) failed: %s", cam_key, exc)

    wit = slot["witness"] if caller_T is None else None
    if wit is not None and getattr(wit, "gray", None) is not None:
        bg_img = wit.gray

    return {
        "cam_key": cam_key,
        "work_frame": work_frame,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "work_w": work_w,
        "work_h": work_h,
        "turns": turns,
        "K": K,
        "dist": dist,
        "T_base_cam": T_base_cam,
        "arm_mask": arm_mask_img,
        "bg": bg_img,
    }


async def _fetch_arm_q_best_effort(app, body_q=None, timeout=2.0):
    """Return current 6-joint angles from caller body or planner /pose, or None."""
    if isinstance(body_q, list) and len(body_q) >= 6:
        try:
            vals = [float(v) for v in body_q[:6]]
            if all(math.isfinite(v) for v in vals):
                return vals
        except (TypeError, ValueError):
            pass
    try:
        p_status, p_body = await _hook("planner_call", planner_call)(app, "/pose", {}, timeout=timeout, method="GET")
        if p_status == 200 and isinstance((p_body.get("pose") or {}).get("q"), list):
            return [float(v) for v in p_body["pose"]["q"][:6]]
    except Exception:  # noqa: BLE001
        pass
    return None


async def handle_measure_object(request: web.Request) -> web.Response:
    """Classical sub-pixel object geometry around a rough pixel seed (u, v).

    Accepts optional `frame_b64` (raw JPEG/data-URL from the browser video) or
    grabs a fresh frame from the configured camera. Reuses the rig's witness
    background frame and kinematic `arm_mask` so colorless/pale objects work
    without hardcoded HSV ranges and the arm itself is never measured.

    When a second calibrated camera view is available (via `frame2_b64` or the
    other camera's fixed rig + RTSP stream), automatically runs dual-camera 3D
    visual-hull carving to resolve true `object_height_mm`, zero-parallax
    footprint width/length, and `suggested_grasp_height_m`.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    try:
        u = float(body.get("u"))
        v = float(body.get("v"))
    except (TypeError, ValueError) as exc:
        raise web.HTTPBadRequest(text="'u' and 'v' must be numeric image pixels") from exc
    if not (math.isfinite(u) and math.isfinite(v)):
        raise web.HTTPBadRequest(text="'u' and 'v' must be finite")

    raw_h = body.get("height_m")
    height_m = float(app.get("hover_m", 0.0)) if raw_h is None else float(raw_h)
    search_radius_px = int(body.get("search_radius_px") or 120)
    cam_key = _normalize_cam(body.get("camera"))
    plane_z = float(app.get("plane_z", 0.0))

    q_now = await _fetch_arm_q_best_effort(app, body.get("q"), timeout=2.5)
    try:
        c1 = await _prep_vision_cam(
            app, cam_key,
            frame_b64=body.get("frame_b64"),
            turn_raw=body.get("turn"),
            T_raw=body.get("T_base_cam"),
            q_now=q_now,
        )
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc

    if c1 is None:
        return web.json_response(
            {"ok": False, "found": False, "camera": cam_key,
             "error": "no camera frame available to measure"},
            status=503)

    turns = c1["turns"]
    su, sv = _rotate_uv_cw(u, v, c1["orig_w"], c1["orig_h"], turns)

    measured = await asyncio.to_thread(
        oracle_vision.measure_object,
        c1["work_frame"],
        (su, sv),
        background=c1["bg"],
        arm_mask=c1["arm_mask"],
        K=c1["K"],
        dist=c1["dist"],
        T_base_cam=c1["T_base_cam"],
        plane_z=plane_z,
        height_m=height_m,
        search_radius_px=search_radius_px,
    )
    measured["camera"] = cam_key

    # Dual-camera 3D height & zero-parallax footprint when the other camera is available.
    if measured.get("found") and c1["K"] is not None and c1["T_base_cam"] is not None:
        other_key = "cam2" if cam_key == "cam1" else "cam1"
        other_slot = _cam_slot(app, other_key)
        has_frame2 = isinstance(body.get("frame2_b64"), str) and bool(body["frame2_b64"].strip())
        has_rtsp2 = other_slot["rig"] is not None and bool(other_slot["camera"])
        if has_frame2 or has_rtsp2:
            try:
                c2 = await _prep_vision_cam(
                    app, other_key,
                    frame_b64=body.get("frame2_b64") if has_frame2 else None,
                    turn_raw=body.get("turn2"),
                    T_raw=body.get("T2_base_cam"),
                    q_now=q_now,
                )
            except ValueError as exc:
                logging.warning("measure_object secondary frame (%s) invalid: %s", other_key, exc)
                c2 = None
            if c2 is not None and c2["K"] is not None and c2["T_base_cam"] is not None:
                try:
                    dh = await asyncio.to_thread(
                        oracle_vision.measure_object_height_dual,
                        c1["work_frame"],
                        (su, sv),
                        K1=c1["K"],
                        dist1=c1["dist"],
                        T1=c1["T_base_cam"],
                        frame2=c2["work_frame"],
                        K2=c2["K"],
                        dist2=c2["dist"],
                        T2=c2["T_base_cam"],
                        background1=c1["bg"],
                        background2=c2["bg"],
                        arm_mask1=c1["arm_mask"],
                        arm_mask2=c2["arm_mask"],
                        plane_z=plane_z,
                        search_radius_px=max(search_radius_px, 140),
                        m1=measured,
                    )
                except Exception as exc:  # noqa: BLE001 - dual height is additive
                    logging.warning("measure_object dual height failed: %s", exc)
                    dh = {"ok": False, "reason": str(exc)}
                if c2["turns"] != 0:
                    inv2 = (4 - c2["turns"]) % 4
                    for uv_k in ("cam2_grasp_uv", "cam2_center_uv"):
                        pt2 = dh.get(uv_k)
                        if isinstance(pt2, list) and len(pt2) == 2:
                            u2, v2 = _rotate_uv_cw(pt2[0], pt2[1], c2["work_w"], c2["work_h"], inv2)
                            dh[uv_k] = [round(u2, 1), round(v2, 1)]
                measured["dual_height"] = dh
                if dh.get("ok"):
                    for k in (
                        "object_height_mm", "top_z_m", "base_center_m", "centroid_3d_m",
                        "suggested_grasp_height_m", "grasp_tip_3d_m",
                        "cam1_grasp_uv", "cam2_grasp_uv", "cam1_center_uv", "cam2_center_uv",
                    ):
                        if k in dh:
                            measured[k] = dh[k]
                    for k in (
                        "major_length_mm", "minor_width_mm", "elongated",
                        "grasp_yaw_deg", "suggested_close_width_mm", "exceeds_jaw_max",
                    ):
                        if k in dh and dh[k] is not None:
                            measured[k] = dh[k]
                    measured["parallax_corrected"] = False

    # Map Cam-1 pixel coordinates back into caller's original frame orientation if rotated.
    if turns != 0 and measured.get("found"):
        inv = (4 - turns) % 4
        work_w, work_h = c1["work_w"], c1["work_h"]
        for key in ("centroid_uv", "lower_third_uv", "seed_uv", "cam1_grasp_uv", "cam1_center_uv"):
            pt = measured.get(key)
            if isinstance(pt, list) and len(pt) == 2:
                ru, rv = _rotate_uv_cw(pt[0], pt[1], work_w, work_h, inv)
                measured[key] = [round(ru, 1), round(rv, 1)]
                if isinstance(measured.get("dual_height"), dict) and key in measured["dual_height"]:
                    measured["dual_height"][key] = measured[key]
        bb = measured.get("bbox_uv")
        if isinstance(bb, list) and len(bb) == 4:
            bx, by, bw, bh = bb
            corners = [
                _rotate_uv_cw(bx, by, work_w, work_h, inv),
                _rotate_uv_cw(bx + bw, by, work_w, work_h, inv),
                _rotate_uv_cw(bx, by + bh, work_w, work_h, inv),
                _rotate_uv_cw(bx + bw, by + bh, work_w, work_h, inv),
            ]
            xs = [c[0] for c in corners]
            ys = [c[1] for c in corners]
            measured["bbox_uv"] = [
                int(round(min(xs))), int(round(min(ys))),
                int(round(max(xs) - min(xs))), int(round(max(ys) - min(ys))),
            ]

    return web.json_response(measured)


async def handle_heightmap(request: web.Request) -> web.Response:
    """Full-bench dual-camera 3D visual-hull heightfield reconstruction.

    Accepts optional JSON with `frame1_b64`, `frame2_b64`, `turn1`, `turn2`,
    `T1_base_cam`, `T2_base_cam`, `q`, `nx`, `ny`, `nz`, `z_max_m`, `bounds`.
    Missing frames fall back to the configured RTSP cameras on cam1/cam2.
    """
    app = request.app
    try:
        raw_text = await request.text()
        body = json.loads(raw_text) if raw_text.strip() else {}
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    q_now = await _fetch_arm_q_best_effort(app, body.get("q"), timeout=1.5)
    try:
        c1 = await _prep_vision_cam(
            app, "cam1",
            frame_b64=body.get("frame1_b64"),
            turn_raw=body.get("turn1"),
            T_raw=body.get("T1_base_cam"),
            q_now=q_now,
        )
        c2 = await _prep_vision_cam(
            app, "cam2",
            frame_b64=body.get("frame2_b64"),
            turn_raw=body.get("turn2"),
            T_raw=body.get("T2_base_cam"),
            q_now=q_now,
        )
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc

    if c1 is None or c2 is None:
        missing = "cam1" if c1 is None else "cam2"
        return web.json_response(
            {"ok": False, "error": "both cameras need a frame (%s missing)" % missing},
            status=422)
    if c1["K"] is None or c1["T_base_cam"] is None or c2["K"] is None or c2["T_base_cam"] is None:
        missing = "cam1" if (c1["K"] is None or c1["T_base_cam"] is None) else "cam2"
        return web.json_response(
            {"ok": False, "error": "both cameras need calibrated pose (%s uncalibrated)" % missing},
            status=422)

    nx = max(16, min(160, int(body.get("nx") or 64)))
    ny = max(16, min(200, int(body.get("ny") or 80)))
    nz = max(8, min(80, int(body.get("nz") or 30)))
    z_max_m = max(0.05, min(0.40, float(body.get("z_max_m") or 0.24)))
    raw_ref = body.get("refine_voxel_m")
    if raw_ref is None:
        refine_voxel_m = 0.0025
    else:
        rv = float(raw_ref)
        refine_voxel_m = 0.0 if rv <= 0.0 else max(0.0015, min(0.015, rv))
    bounds = body.get("bounds") if isinstance(body.get("bounds"), dict) else None
    plane_z = float(app.get("plane_z", 0.0))

    res = await asyncio.to_thread(
        oracle_vision.reconstruct_heightfield_dual,
        c1["work_frame"],
        K1=c1["K"],
        dist1=c1["dist"],
        T1=c1["T_base_cam"],
        frame2=c2["work_frame"],
        K2=c2["K"],
        dist2=c2["dist"],
        T2=c2["T_base_cam"],
        background1=c1["bg"],
        background2=c2["bg"],
        arm_mask1=c1["arm_mask"],
        arm_mask2=c2["arm_mask"],
        plane_z=plane_z,
        bounds=bounds,
        nx=nx,
        ny=ny,
        nz=nz,
        z_max_m=z_max_m,
        refine_voxel_m=refine_voxel_m,
    )
    return web.json_response(res)
