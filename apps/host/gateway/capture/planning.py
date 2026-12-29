"""Single-arm and multi-arm planning, sequencing, execution, homing, and stop routes (T1)."""
from __future__ import annotations

from pathlib import Path
import asyncio
import json
import logging
import math
import os
import time

from aiohttp import web
import numpy as np

import calib as calib_mod
import extrinsics
import identify as identify_mod
import locate_target as locator
import mediamtx
import oracle_vision
import pg_bridge
import witness

from .common import (
    CAPTURE_ID,
    _accuracy_map,
    _cam_slot,
    _hook,
    _normalize_cam,
    _remember_execution,
    _remember_plan,
    _remember_plan_group,
    _resolve_cam_calibration,
    bump_stop_epoch,
    get_stop_epoch,
    locate_options,
    materialize_capture_frame,
    parse_strict_bool,
    planner_call,
    resolve_calibration,
    stream_turn,
    trace_event,
)
from .oracle_flow import (
    _oracle_grab_frame,
    oracle_finish,
    oracle_prepare,
)


_MARKER_ACTIONS = ("grasp", "release", "press", "slide_to", "hover", "keep", "twist")


def _resolved_marker_action(target, index_1based):
    raw = target.get("action") if isinstance(target, dict) else None
    if raw is None or raw == "":
        return "grasp" if index_1based % 2 == 1 else "release"
    return str(raw).strip().lower()


def compact_target(tip, source=None):
    """Build the small wire object the planner accepts: tip plus optional audit."""
    result = {"tip": [float(tip[0]), float(tip[1]), float(tip[2])]}
    if source:
        for key in ("pixel", "tap", "capture"):
            if source.get(key) is not None:
                result[key] = source[key]
        if source.get("action") is not None:
            action = str(source["action"]).strip().lower()
            if action not in _MARKER_ACTIONS:
                raise web.HTTPBadRequest(
                    text="marker action must be one of %s, got %r"
                         % (", ".join(_MARKER_ACTIONS), source["action"]))
            result["action"] = action
        if source.get("yaw_deg") is not None:
            raw_yaw = source["yaw_deg"]
            if isinstance(raw_yaw, bool) or not isinstance(raw_yaw, (int, float)) or not math.isfinite(float(raw_yaw)):
                raise web.HTTPBadRequest(text="marker 'yaw_deg' must be a finite number")
            result["yaw_deg"] = float(raw_yaw)
        if source.get("yaw_symmetric") is not None:
            if not isinstance(source["yaw_symmetric"], bool):
                raise web.HTTPBadRequest(text="marker 'yaw_symmetric' must be a boolean")
            result["yaw_symmetric"] = source["yaw_symmetric"]
        if source.get("close_width_mm") is not None:
            raw_cw = source["close_width_mm"]
            if isinstance(raw_cw, bool) or not isinstance(raw_cw, (int, float)) or not math.isfinite(float(raw_cw)):
                raise web.HTTPBadRequest(text="marker 'close_width_mm' must be a finite number in mm")
            result["close_width_mm"] = float(raw_cw)
        if source.get("twist_deg") is not None:
            raw_td = source["twist_deg"]
            if isinstance(raw_td, bool) or not isinstance(raw_td, (int, float)) or not math.isfinite(float(raw_td)):
                raise web.HTTPBadRequest(text="marker 'twist_deg' must be a finite number")
            if not (5.0 <= abs(float(raw_td)) <= 1440.0):
                raise web.HTTPBadRequest(text="marker |'twist_deg'| must be in [5, 1440] deg")
            result["twist_deg"] = float(raw_td)
        if source.get("twist_step_deg") is not None:
            raw_ts = source["twist_step_deg"]
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(float(raw_ts)):
                raise web.HTTPBadRequest(text="marker 'twist_step_deg' must be a finite number")
            if not (15.0 <= float(raw_ts) <= 180.0):
                raise web.HTTPBadRequest(text="marker 'twist_step_deg' must be in [15, 180] deg")
            result["twist_step_deg"] = float(raw_ts)
        if source.get("twist_lift_mm") is not None:
            raw_tl = source["twist_lift_mm"]
            if isinstance(raw_tl, bool) or not isinstance(raw_tl, (int, float)) or not math.isfinite(float(raw_tl)):
                raise web.HTTPBadRequest(text="marker 'twist_lift_mm' must be a finite number in mm")
            if not (-20.0 <= float(raw_tl) <= 40.0):
                raise web.HTTPBadRequest(text="marker 'twist_lift_mm' must be in [-20, 40] mm")
            result["twist_lift_mm"] = float(raw_tl)
        if source.get("twist_open_width_mm") is not None:
            raw_ow = source["twist_open_width_mm"]
            if isinstance(raw_ow, bool) or not isinstance(raw_ow, (int, float)) or not math.isfinite(float(raw_ow)):
                raise web.HTTPBadRequest(text="marker 'twist_open_width_mm' must be a finite number in mm")
            if not (10.0 <= float(raw_ow) <= 120.0):
                raise web.HTTPBadRequest(text="marker 'twist_open_width_mm' must be in [10, 120] mm")
            result["twist_open_width_mm"] = float(raw_ow)
        if source.get("twist_rewind_lift_mm") is not None:
            raw_rl = source["twist_rewind_lift_mm"]
            if isinstance(raw_rl, bool) or not isinstance(raw_rl, (int, float)) or not math.isfinite(float(raw_rl)):
                raise web.HTTPBadRequest(text="marker 'twist_rewind_lift_mm' must be a finite number in mm")
            if not (0.0 <= float(raw_rl) <= 80.0):
                raise web.HTTPBadRequest(text="marker 'twist_rewind_lift_mm' must be in [0, 80] mm")
            result["twist_rewind_lift_mm"] = float(raw_rl)
        if source.get("twist_probe_lift_mm") is not None:
            raw_pl = source["twist_probe_lift_mm"]
            if isinstance(raw_pl, bool) or not isinstance(raw_pl, (int, float)) or not math.isfinite(float(raw_pl)):
                raise web.HTTPBadRequest(text="marker 'twist_probe_lift_mm' must be a finite number in mm")
            if not (0.0 <= float(raw_pl) <= 35.0):
                raise web.HTTPBadRequest(text="marker 'twist_probe_lift_mm' must be in [0, 35] mm")
            result["twist_probe_lift_mm"] = float(raw_pl)
        if source.get("twist_release") is not None:
            if not isinstance(source["twist_release"], bool):
                raise web.HTTPBadRequest(text="marker 'twist_release' must be a boolean")
            result["twist_release"] = source["twist_release"]
        if source.get("hold_s") is not None:
            raw_hs = source["hold_s"]
            if isinstance(raw_hs, bool) or not isinstance(raw_hs, (int, float)) or not math.isfinite(float(raw_hs)):
                raise web.HTTPBadRequest(text="marker 'hold_s' must be a finite number")
            if not (0.0 <= float(raw_hs) <= 300.0):
                raise web.HTTPBadRequest(text="marker 'hold_s' must be in [0, 300] s")
            result["hold_s"] = float(raw_hs)
        if source.get("approach_m") is not None:
            raw_am = source["approach_m"]
            if isinstance(raw_am, bool) or not isinstance(raw_am, (int, float)) or not math.isfinite(float(raw_am)):
                raise web.HTTPBadRequest(text="marker 'approach_m' must be a finite number")
            if not (0.0 <= float(raw_am) <= 0.30):
                raise web.HTTPBadRequest(text="marker 'approach_m' must be in [0, 0.30] m")
            result["approach_m"] = float(raw_am)
        if source.get("approach_dir") is not None:
            ad = str(source["approach_dir"]).strip().lower()
            if ad not in ("auto", "horizontal", "side", "top", "vertical"):
                raise web.HTTPBadRequest(text="marker 'approach_dir' must be auto, horizontal, side, top, or vertical")
            result["approach_dir"] = ad
        if source.get("wrist_roll_rad") is not None:
            raw_wr = source["wrist_roll_rad"]
            if isinstance(raw_wr, bool) or not isinstance(raw_wr, (int, float)) or not math.isfinite(float(raw_wr)):
                raise web.HTTPBadRequest(text="marker 'wrist_roll_rad' must be a finite number")
            if not (-3.15 <= float(raw_wr) <= 3.15):
                raise web.HTTPBadRequest(text="marker 'wrist_roll_rad' must be in [-3.15, 3.15] rad")
            result["wrist_roll_rad"] = float(raw_wr)
        if source.get("pitch_down_deg") is not None:
            raw_pd = source["pitch_down_deg"]
            if isinstance(raw_pd, bool) or not isinstance(raw_pd, (int, float)) or not math.isfinite(float(raw_pd)):
                raise web.HTTPBadRequest(text="marker 'pitch_down_deg' must be a finite number")
            if not (-45.0 <= float(raw_pd) <= 60.0):
                raise web.HTTPBadRequest(text="marker 'pitch_down_deg' must be in [-45, 60] deg")
            result["pitch_down_deg"] = float(raw_pd)
        # Via points are validated tip triples by handle_sequence before this
        # runs; they ride to the planner on the marker they belong to.
        if source.get("via") is not None:
            result["via"] = [[float(point[0]), float(point[1]), float(point[2])]
                             for point in source["via"]]
    return result


def target_tip(target, index):
    """Validate one compact target and return its tip as floats."""
    tip = target.get("tip") if isinstance(target, dict) else None
    if not isinstance(tip, list) or len(tip) != 3:
        raise web.HTTPBadRequest(text="target %d has no [x, y, z] tip" % index)
    try:
        point = [float(value) for value in tip]
    except (TypeError, ValueError) as error:
        raise web.HTTPBadRequest(
            text="target %d has a non-numeric tip" % index) from error
    if not all(math.isfinite(value) for value in point):
        raise web.HTTPBadRequest(text="target %d has a non-finite tip" % index)
    return point


DEFAULT_MAX_REACH = 0.75
DEFAULT_MAX_Z = 0.95
MAX_IK_POS_TOL = 0.015
_B601_ALLOWED_OPTIONS = frozenset({
    "hz", "approach", "approach_s", "slide_s", "grasp_q", "close_width_mm",
    "open_q", "grasp_s", "hold_s", "lift", "lift_s", "return_s",
    "tool_axis", "entry", "yaw", "payload", "min_z", "max_z", "max_reach",
    "no_return", "unpark_j2", "unpark_j3", "unpark_s",
    "ik_pos_tol", "ik_angle_tol", "quiet", "transit_lift_m",
})
_SO101_ALLOWED_OPTIONS = _B601_ALLOWED_OPTIONS | frozenset({
    "move_s", "gripper_s", "approach_dir", "wrist_roll_rad",
    "pitch_down_deg", "start_delay_s", "home_q", "return_home_q",
})
_DISALLOWED_CLIENT_OPTIONS = frozenset({"urdf", "calib_dir", "extra", "hover", "hover_m", "tip_m"})
_POSITIVE_DURATIONS = ("approach_s", "slide_s", "grasp_s", "lift_s", "return_s", "unpark_s", "move_s", "gripper_s")


def _is_vertical_request(app, body) -> bool:
    opts = body.get("options") if isinstance(body, dict) else None
    opts = opts if isinstance(opts, dict) else {}
    axis = str(opts.get("tool_axis") or app["tool_axis"]).strip()
    raw_entry = opts.get("entry")
    entry = str(raw_entry).strip().lower() if raw_entry is not None else ""
    return (axis == "x+") and (entry in ("", "auto", "vertical"))


def _sanitize_client_options(
    raw_opts,
    *,
    is_b601: bool,
    host_floor: float,
) -> dict:
    """Validate client-supplied `options` against an allowlist and monotonic safety clamps."""
    if raw_opts is None:
        return {}
    if not isinstance(raw_opts, dict):
        raise web.HTTPBadRequest(text="'options' must be a JSON object")
    allowed = _B601_ALLOWED_OPTIONS if is_b601 else _SO101_ALLOWED_OPTIONS
    cleaned: dict = {}
    for key, val in raw_opts.items():
        if key in _DISALLOWED_CLIENT_OPTIONS or key not in allowed:
            raise web.HTTPBadRequest(text="option %r is not allowed" % key)
        if key in ("no_return", "quiet"):
            if not isinstance(val, bool):
                raise web.HTTPBadRequest(text="option %r must be a boolean" % key)
            cleaned[key] = val
            continue
        if key in ("tool_axis", "entry", "approach_dir"):
            if not isinstance(val, str):
                raise web.HTTPBadRequest(text="option %r must be a string" % key)
            cleaned[key] = val
            continue
        if key in ("home_q", "return_home_q"):
            if not isinstance(val, list) or not all(
                not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
                for v in val
            ):
                raise web.HTTPBadRequest(text="option %r must be a list of finite numbers" % key)
            cleaned[key] = [float(v) for v in val]
            continue
        if key == "close_width_mm" and val is None:
            cleaned[key] = None
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise web.HTTPBadRequest(text="option %r must be a finite number" % key)
        fval = float(val)
        if not math.isfinite(fval):
            raise web.HTTPBadRequest(text="option %r must be finite" % key)
        if key == "min_z":
            cleaned[key] = max(fval, float(host_floor))
        elif key == "max_reach":
            if fval <= 0.0:
                raise web.HTTPBadRequest(text="option 'max_reach' must be > 0")
            cleaned[key] = min(fval, DEFAULT_MAX_REACH)
        elif key == "max_z":
            if fval <= 0.0:
                raise web.HTTPBadRequest(text="option 'max_z' must be > 0")
            cleaned[key] = min(fval, DEFAULT_MAX_Z)
        elif key == "ik_pos_tol":
            if fval <= 0.0:
                raise web.HTTPBadRequest(text="option 'ik_pos_tol' must be > 0")
            cleaned[key] = min(fval, MAX_IK_POS_TOL)
        elif key == "ik_angle_tol":
            if fval <= 0.0:
                raise web.HTTPBadRequest(text="option 'ik_angle_tol' must be > 0")
            cleaned[key] = min(fval, 5.0)
        elif key in _POSITIVE_DURATIONS:
            if fval <= 0.0 or fval > 60.0:
                raise web.HTTPBadRequest(text="option %r must be in (0, 60] seconds" % key)
            cleaned[key] = fval
        elif key == "hold_s":
            if fval < 0.0 or fval > 300.0:
                raise web.HTTPBadRequest(text="option 'hold_s' must be in [0, 300] seconds")
            cleaned[key] = fval
        elif key == "hz":
            if fval < 10.0 or fval > 250.0:
                raise web.HTTPBadRequest(text="option 'hz' must be in [10, 250]")
            cleaned[key] = fval
        elif key == "approach":
            if fval < 0.0 or fval > 0.30:
                raise web.HTTPBadRequest(text="option 'approach' must be in [0, 0.30] m")
            cleaned[key] = fval
        elif key == "lift":
            if fval < 0.0 or fval > 0.40:
                raise web.HTTPBadRequest(text="option 'lift' must be in [0, 0.40] m")
            cleaned[key] = fval
        elif key == "transit_lift_m":
            if fval < 0.0 or fval > 0.40:
                raise web.HTTPBadRequest(text="option 'transit_lift_m' must be in [0, 0.40] m")
            cleaned[key] = fval
        elif key == "start_delay_s":
            if fval < 0.0 or fval > 120.0:
                raise web.HTTPBadRequest(text="option 'start_delay_s' must be in [0, 120] s")
            cleaned[key] = fval
        else:
            cleaned[key] = fval
    if "max_z" in cleaned and cleaned["max_z"] < cleaned.get("min_z", float(host_floor)):
        raise web.HTTPBadRequest(text="option 'max_z' must be >= 'min_z'")
    return cleaned


async def _auto_orient_grasp_targets(app, planner_targets, raw_targets, sid=""):
    """Auto-align un-oriented grasp markers to the object's narrower side via CV.

    Best-effort: runs only when an active rig and camera are configured, skips
    any marker that already supplies an explicit `yaw_deg`, and never fails a
    plan if the camera or segmentation cannot isolate the object.
    """
    rig = app.get("rig")
    if rig is None or not app.get("camera"):
        return []
    candidates = []
    for idx, (pt, raw) in enumerate(zip(planner_targets, raw_targets), start=1):
        if _resolved_marker_action(raw, idx) == "grasp" and pt.get("yaw_deg") is None:
            candidates.append((idx, pt))
    if not candidates:
        return []

    try:
        import cv2
        calib_path = resolve_calibration(app)
        calibration = calib_mod.load(calib_path)
    except Exception as exc:  # noqa: BLE001
        logging.debug("auto-orient skipped (calibration): %s", exc)
        return []

    try:
        frame = await asyncio.to_thread(_hook("_oracle_grab_frame", _oracle_grab_frame), app)
    except Exception as exc:  # noqa: BLE001
        logging.debug("auto-orient skipped (camera grab): %s", exc)
        return []
    if frame is None:
        return []

    orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])
    st = _hook("stream_turn", stream_turn)(app, calibration, (orig_w, orig_h))
    if st is not None:
        turns = int(st) % 4
    elif calib_mod.swapped_shape(calibration.image_size, (orig_w, orig_h)):
        turns = 1
    else:
        turns = 0
    if turns == 1:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif turns == 2:
        work_frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif turns == 3:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        work_frame = frame

    work_h, work_w = int(work_frame.shape[0]), int(work_frame.shape[1])
    K_raw = np.asarray(calibration.K, dtype=float)
    dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
    calib_size = calibration.image_size
    K = K_raw
    if calib_size and len(calib_size) >= 2 and (
        work_w != int(calib_size[0]) or work_h != int(calib_size[1])
    ):
        K = calib_mod.scale_K(
            K_raw, (int(calib_size[0]), int(calib_size[1])), (work_w, work_h))
    T_base_cam = np.asarray(rig.T_base_cam, dtype=float)
    plane_z = float(app.get("plane_z", 0.0))

    arm_mask_img = None
    try:
        p_status, p_body = await _hook("planner_call", planner_call)(app, "/pose", {}, timeout=3, method="GET", sid=sid)
        if p_status == 200 and isinstance((p_body.get("pose") or {}).get("q"), list):
            arm_mask_img = witness.arm_mask((work_w, work_h), rig, p_body["pose"]["q"][:6], K, dist)
    except Exception:  # noqa: BLE001
        pass

    wit = app.get("witness")
    bg_img = wit.gray if (wit is not None and getattr(wit, "gray", None) is not None) else None

    applied = []
    for idx, pt in candidates:
        uv = oracle_vision._project_point(pt["tip"], K, dist, T_base_cam)
        if uv is None:
            continue
        u, v = float(uv[0]), float(uv[1])
        if not (0.0 <= u < work_w and 0.0 <= v < work_h):
            continue
        height_m = max(0.0, float(pt["tip"][2]) - plane_z)
        try:
            measured = await asyncio.to_thread(
                oracle_vision.measure_object,
                work_frame, (u, v),
                background=bg_img, arm_mask=arm_mask_img,
                K=K, dist=dist, T_base_cam=T_base_cam,
                plane_z=plane_z, height_m=height_m,
            )
        except Exception as exc:  # noqa: BLE001
            logging.debug("auto-orient marker %d failed: %s", idx, exc)
            continue
        if (measured.get("found") and measured.get("elongated")
                and not measured.get("ambiguous")
                and measured.get("grasp_yaw_deg") is not None):
            yaw = float(measured["grasp_yaw_deg"])
            pt["yaw_deg"] = yaw
            info = {
                "marker": idx,
                "yaw_deg": yaw,
                "minor_axis_yaw_deg": measured.get("minor_axis_yaw_deg"),
                "radial_yaw_deg": measured.get("radial_yaw_deg"),
                "major_length_mm": measured.get("major_length_mm"),
                "minor_width_mm": measured.get("minor_width_mm"),
                "suggested_close_width_mm": measured.get("suggested_close_width_mm"),
                "parallax_corrected": measured.get("parallax_corrected"),
                "method": measured.get("method"),
            }
            applied.append(info)
            logging.info(
                "auto-orient marker %d: major=%.1fmm minor=%.1fmm yaw=%.1f deg (radial=%.1f deg)",
                idx, float(measured.get("major_length_mm") or 0.0),
                float(measured.get("minor_width_mm") or 0.0),
                yaw, float(measured.get("radial_yaw_deg") or 0.0),
            )
    return applied


def _is_b601_arm(app, arm_id: str | None) -> bool:
    """Return True if `arm_id` is a B601-kind arm (including non-default IDs like 'b601_right')."""
    aid = str(arm_id or "").strip()
    if not aid or aid == "b601":
        return True
    arms_cache = (app.get("_arms_cache") or {}).get("arms")
    if isinstance(arms_cache, dict):
        entry = arms_cache.get(aid)
        if isinstance(entry, dict) and entry.get("kind"):
            return str(entry["kind"]).strip().lower() == "b601"
    return not aid.lower().startswith("so101")


def _prepare_arm_sequence_body(
    app,
    body: dict,
    *,
    arm_id: str = "b601",
    frame: str = "world",
) -> tuple[dict | None, dict | None]:
    """Validate targets/via/floor for one arm and assemble its planner request dict.

    Returns `(prepared, None)` on success or `(None, error_422_dict)` on floor refusal.
    Raises `web.HTTPBadRequest` on malformed inputs.
    """
    targets = body.get("targets")
    if not isinstance(targets, list) or not targets:
        raise web.HTTPBadRequest(text="'targets' must be a non-empty list")
    if len(targets) > 20:
        raise web.HTTPBadRequest(text="a marker sequence is limited to 20 targets")
    if body.get("hover_m") is not None:
        raise web.HTTPBadRequest(text="hover_m is deprecated; send tip points")

    is_b601 = _is_b601_arm(app, arm_id)
    raw_opts_in = body.get("options")
    if raw_opts_in is not None and not isinstance(raw_opts_in, dict):
        raise web.HTTPBadRequest(text="'options' must be a JSON object")
    if is_b601:
        host_floor = float(app["vertical_min_z"]) if _is_vertical_request(app, body) else float(app["min_z"])
    else:
        host_floor = float(app["plane_z"]) + 0.005

    sanitized_opts = _sanitize_client_options(raw_opts_in, is_b601=is_b601, host_floor=host_floor)
    min_z = float(sanitized_opts.get("min_z", host_floor))
    min_z = max(min_z, host_floor)

    tips = [target_tip(target, index) for index, target in enumerate(targets, start=1)]
    tap_heights = [tip[2] - float(app["plane_z"]) for tip in tips]
    for index, tip in enumerate(tips, start=1):
        if tip[2] < min_z - 1e-9:
            return None, {
                "ok": False, "stage": "target", "arm": arm_id or "b601",
                "error": "marker %d: tip z %.3f m is below the minimum %.3f m"
                         % (index, tip[2], min_z),
            }
    # Via points: the same tip-space contract and the same height floor as the
    # markers they belong to. The planner re-checks reach and IK before motion.
    for index, target in enumerate(targets, start=1):
        via = target.get("via") if isinstance(target, dict) else None
        if via is None:
            continue
        if not isinstance(via, list) or len(via) > 5:
            raise web.HTTPBadRequest(
                text="marker %d: 'via' must be a list of at most 5 [x, y, z] tip points"
                     % index)
        for via_index, via_point in enumerate(via, start=1):
            if not isinstance(via_point, list) or len(via_point) != 3:
                raise web.HTTPBadRequest(
                    text="marker %d via %d has no [x, y, z] tip" % (index, via_index))
            try:
                point = [float(value) for value in via_point]
            except (TypeError, ValueError) as error:
                raise web.HTTPBadRequest(
                    text="marker %d via %d has a non-numeric tip"
                         % (index, via_index)) from error
            if not all(math.isfinite(value) for value in point):
                raise web.HTTPBadRequest(
                    text="marker %d via %d has a non-finite tip" % (index, via_index))
            if point[2] < min_z - 1e-9:
                return None, {
                    "ok": False, "stage": "target", "arm": arm_id or "b601",
                    "error": "marker %d via %d: tip z %.3f m is below the minimum %.3f m"
                             % (index, via_index, point[2], min_z),
                }

    raw_yaw = body.get("yaw", app["yaw"])
    if isinstance(raw_yaw, bool) or not isinstance(raw_yaw, (int, float)) or not math.isfinite(float(raw_yaw)):
        raise web.HTTPBadRequest(text="'yaw' must be a finite number")
    plan_options = {
        "tool_axis": app["tool_axis"],
        "yaw": float(raw_yaw),
        "min_z": min_z,
    }
    plan_options.update(sanitized_opts)
    plan_options["min_z"] = max(float(plan_options.get("min_z", min_z)), min_z)
    planner_targets = [compact_target(tip, target)
                       for tip, target in zip(tips, targets)]

    # Automatic transit clearance arch for horizontal tabletop pick-and-place
    # (Issue #12 #3): when moving low over the table in horizontal entry and an
    # even (place) target did not supply explicit `via` points (including
    # `via: []` or `transit_lift_m: 0` to opt out), insert elevated via points.
    raw_lift = body.get("transit_lift_m")
    if raw_lift is None:
        raw_lift = sanitized_opts.get("transit_lift_m")
    else:
        if isinstance(raw_lift, bool) or not isinstance(raw_lift, (int, float)) or not math.isfinite(float(raw_lift)):
            raise web.HTTPBadRequest(text="'transit_lift_m' must be a finite number")
        if not (0.0 <= float(raw_lift) <= 0.40):
            raise web.HTTPBadRequest(text="'transit_lift_m' must be in [0, 0.40] m")
    default_lift = 0.16 if is_b601 else 0.11
    lift_z = default_lift if raw_lift is None else float(raw_lift)
    plan_options.pop("transit_lift_m", None)
    if (is_b601 and not _is_vertical_request(app, body) and lift_z > 0.0 and len(planner_targets) >= 2):
        for idx in range(1, len(planner_targets)):
            raw_tgt = targets[idx] if isinstance(targets[idx], dict) else {}
            if "via" in raw_tgt:
                continue
            prev_act = _resolved_marker_action(targets[idx - 1], idx)
            curr_act = _resolved_marker_action(targets[idx], idx + 1)
            if prev_act != "grasp" or curr_act != "release":
                continue
            prev_tip = planner_targets[idx - 1]["tip"]
            curr_tip = planner_targets[idx]["tip"]
            top_z = max(float(prev_tip[2]), float(curr_tip[2]))
            horiz = math.hypot(float(curr_tip[0]) - float(prev_tip[0]),
                               float(curr_tip[1]) - float(prev_tip[1]))
            if top_z < 0.14 and horiz > 0.03:
                arch_z = round(min(0.22, max(lift_z, top_z + 0.10)), 4)
                planner_targets[idx]["via"] = [
                    [float(prev_tip[0]), float(prev_tip[1]), arch_z],
                    [float(curr_tip[0]), float(curr_tip[1]), arch_z],
                ]

    gripper = str(body.get("gripper") or "alternate")
    plan_req = {
        "targets": planner_targets,
        "tip_offset_m": float(app["tip_m"]),
        "gripper": gripper,
        "options": plan_options,
    }
    if body.get("start_delay_s") is not None:
        raw_sd = body["start_delay_s"]
        if isinstance(raw_sd, bool) or not isinstance(raw_sd, (int, float)) or not math.isfinite(float(raw_sd)):
            raise web.HTTPBadRequest(text="'start_delay_s' must be a finite number")
        if not (0.0 <= float(raw_sd) <= 120.0):
            raise web.HTTPBadRequest(text="'start_delay_s' must be in [0, 120] s")
        plan_req["start_delay_s"] = float(raw_sd)
    if not is_b601:
        plan_req["arm"] = arm_id
        plan_req["frame"] = str(body.get("frame") or frame)
    elif body.get("arm") or (arm_id and arm_id != "b601"):
        plan_req["arm"] = arm_id
        plan_req["frame"] = str(body.get("frame") or frame)
    elif body.get("frame"):
        plan_req["frame"] = str(body["frame"])

    return {
        "plan_req": plan_req,
        "planner_targets": planner_targets,
        "raw_targets": targets,
        "tips": tips,
        "tap_heights": tap_heights,
        "plan_options": plan_options,
    }, None


async def handle_sequence(request: web.Request) -> web.Response:
    """Plan one pass through the compact tip targets the phone/live UI collected.

    Targets are `{"tip": [x, y, z], "pixel": [u, v]}` in the shared world frame
    (B601 base frame). Supply optional `arm` ("b601" | "so101") to target a
    specific arm.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    arm_id = str(body.get("arm") or "").strip() or "b601"
    prepared, err_422 = _prepare_arm_sequence_body(
        app, body, arm_id=arm_id, frame=str(body.get("frame") or "world")
    )
    if err_422 is not None:
        return web.json_response(err_422, status=422)

    planner_targets = prepared["planner_targets"]
    targets = prepared["raw_targets"]
    tips = prepared["tips"]
    tap_heights = prepared["tap_heights"]
    plan_options = prepared["plan_options"]
    plan_req = prepared["plan_req"]

    sid = request.headers.get("X-Rebot-Session", "")
    auto_oriented = []
    if arm_id == "b601" and body.get("auto_orient", True) is not False and _is_vertical_request(app, body):
        auto_oriented = await _auto_orient_grasp_targets(app, planner_targets, targets, sid=sid)
    status, payload = await _hook("planner_call", planner_call)(app, "/plan", plan_req, timeout=300, sid=sid)
    # plan_id <-> session: the page's sequence_result and the server's tape
    # meet on this id, so a failed plan is replayable from either side.
    await trace_event(app, sid, "plan", plan_id=payload.get("id"), arm=arm_id,
                      targets=planner_targets, summary=payload.get("summary"),
                      execute=bool(app["execute"] and payload.get("execute", True)),
                      status=status, ok=status == 200,
                      error=payload.get("error") if status != 200 else None)
    if status != 200:
        err_body = {"ok": False, "stage": "plan", "arm": arm_id,
                    "error": payload.get("error", "sequence plan failed")}
        if isinstance(payload.get("advice"), dict):
            err_body["advice"] = payload["advice"]
        return web.json_response(err_body, status=status)

    logging.info("sequence plan %s (arm=%s): %s markers at [%s] mm tap height",
                 payload.get("id"), arm_id, (payload.get("summary") or {}).get("markers"),
                 ", ".join("%.0f" % (height * 1000) for height in tap_heights))
    # §7.4: targets in unvalidated accuracy cells get a WARNING in the plan
    # summary -- visible to the agent and the panel. The hard refusals (reach
    # band, min_z, IK) stay where they are; a missing or broken map degrades to
    # no warning, never to a failed plan (§8.4).
    if arm_id == "b601":
        try:
            map_doc = await asyncio.to_thread(_accuracy_map, app)
            warnings = identify_mod.accuracy_warnings(map_doc, tips)
        except Exception as exc:  # noqa: BLE001
            logging.warning("accuracy map read failed: %s", exc)
            warnings = []
        if warnings and isinstance(payload.get("summary"), dict):
            existing = payload["summary"].get("warnings")
            payload["summary"]["warnings"] = (list(existing) if isinstance(existing, list)
                                              else []) + warnings
    resp = {
        "ok": True,
        "arm": arm_id,
        "plan": payload,
        # Both gates must agree: the host's --execute and the gateway's.
        "execute": bool(app["execute"] and payload.get("execute", True)),
    }
    if auto_oriented:
        resp["auto_orient"] = auto_oriented
    if payload.get("id"):
        _remember_plan(app, str(payload["id"]), planner_targets, plan_options, arm_id=arm_id)
    return web.json_response(resp)


async def handle_sequence_group(request: web.Request) -> web.Response:
    """Plan a coordinated multi-arm motion group with inter-arm collision sweep."""
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    arms_in = body.get("arms")
    if not isinstance(arms_in, dict) or len(arms_in) < 2:
        raise web.HTTPBadRequest(text="'arms' must be an object with at least two arms (e.g. b601 and so101)")
    sync_mode = str(body.get("sync") or "simultaneous").strip().lower()
    if sync_mode not in ("simultaneous", "rendezvous"):
        raise web.HTTPBadRequest(text="'sync' must be 'simultaneous' or 'rendezvous'")
    frame = str(body.get("frame") or "world").strip().lower()
    if frame not in ("world", "arm"):
        raise web.HTTPBadRequest(text="'frame' must be 'world' or 'arm'")

    raw_clearance = body.get("min_clearance_m", 0.015)
    if isinstance(raw_clearance, bool) or not isinstance(raw_clearance, (int, float)):
        raise web.HTTPBadRequest(text="'min_clearance_m' must be a non-negative finite number")
    min_clearance_m = float(raw_clearance)
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise web.HTTPBadRequest(text="'min_clearance_m' must be non-negative and finite")

    sid = request.headers.get("X-Rebot-Session", "")
    planner_arms = {}
    prepared_by_arm = {}
    for arm_id, arm_body in arms_in.items():
        if not isinstance(arm_body, dict):
            raise web.HTTPBadRequest(text="arms.%s must be a JSON object" % arm_id)
        prepared, err_422 = _prepare_arm_sequence_body(
            app, arm_body, arm_id=str(arm_id), frame=frame
        )
        if err_422 is not None:
            return web.json_response(err_422, status=422)
        if str(arm_id) == "b601" and arm_body.get("auto_orient", True) is not False and _is_vertical_request(app, arm_body):
            await _auto_orient_grasp_targets(app, prepared["planner_targets"], prepared["raw_targets"], sid=sid)
        planner_arms[str(arm_id)] = prepared["plan_req"]
        prepared_by_arm[str(arm_id)] = prepared

    group_req = {
        "arms": planner_arms,
        "sync": sync_mode,
        "frame": frame,
        "min_clearance_m": min_clearance_m,
    }
    if body.get("align") is not None:
        align_mode = str(body["align"]).strip().lower()
        if align_mode not in ("retime", "pad", "none"):
            raise web.HTTPBadRequest(text="'align' must be 'retime', 'pad', or 'none'")
        group_req["align"] = align_mode
    if isinstance(body.get("base_poses"), dict):
        group_req["base_poses"] = body["base_poses"]

    status, payload = await _hook("planner_call", planner_call)(app, "/plan_group", group_req, timeout=300, sid=sid)
    await trace_event(app, sid, "plan_group",
                      group_id=payload.get("group_id"),
                      sync=sync_mode,
                      arms=list(planner_arms.keys()),
                      summaries=payload.get("summaries"),
                      inter_arm=payload.get("inter_arm"),
                      execute=bool(app["execute"] and payload.get("execute", True)),
                      status=status, ok=status == 200,
                      error=payload.get("error") if status != 200 else None)
    if status != 200:
        err_body = {
            "ok": False,
            "stage": "plan_group",
            "error": payload.get("error", "group plan failed"),
        }
        if isinstance(payload.get("inter_arm"), dict):
            err_body["inter_arm"] = payload["inter_arm"]
        if isinstance(payload.get("advice"), dict):
            err_body["advice"] = payload["advice"]
        return web.json_response(err_body, status=status)

    group_id = str(payload.get("group_id") or "")
    if group_id:
        _remember_plan_group(app, group_id, sync_mode, frame, prepared_by_arm, payload)
    return web.json_response({
        "ok": True,
        "group_id": group_id,
        "sync": payload.get("sync", sync_mode),
        "plans": payload.get("plans") or {},
        "summaries": payload.get("summaries") or {},
        "inter_arm": payload.get("inter_arm"),
        "rendezvous_id": payload.get("rendezvous_id"),
        "execute": bool(app["execute"] and payload.get("execute", True)),
    })


def _video_duration_s(path: Path) -> float:
    import cv2  # noqa: PLC0415
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0.0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps > 0 and frames > 0:
            return float(frames) / float(fps)
    finally:
        cap.release()
    return 0.0


def _start_group_recorders(app) -> tuple[list[tuple[str, object]], float | None]:
    """Enable MediaMTX fMP4 recording for all configured RTSP cameras (Cam 1 + Cam 2)."""
    api = app.get("mediamtx_api")
    rec_dir = app.get("recordings")
    if not api or rec_dir is None:
        return [], None
    recorders: list[tuple[str, object]] = []
    seen: set[str] = set()
    for cam_key in ("camera", "camera2"):
        cam_url = app.get(cam_key) or ""
        path_name = mediamtx.path_from_camera(cam_url) if cam_url else None
        if not path_name or path_name in seen:
            continue
        seen.add(path_name)
        rec = mediamtx.Recorder(api, path=path_name, recordings=rec_dir)
        try:
            rec.enable()
            recorders.append((path_name, rec))
        except Exception as exc:  # noqa: BLE001
            logging.warning("group recording enable failed for %s: %s", path_name, exc)
    return recorders, (time.time() if recorders else None)


def _stop_and_ingest_group_recorders(app, group_id: str, recorders: list[tuple[str, object]],
                                     record_wall: float | None) -> dict:
    """Disable MediaMTX recorders and ingest both cameras' fMP4 segments into Postgres."""
    if not recorders:
        return {}
    for path_name, rec in recorders:
        try:
            rec.disable()
        except Exception as exc:  # noqa: BLE001
            logging.warning("group recording disable failed for %s: %s", path_name, exc)
    time.sleep(0.6)
    pg_store = app.get("pg_store")
    workspace = app.get("pg_workspace", "default")
    summary: dict = {}
    for path_name, rec in recorders:
        try:
            segs = rec.segments(since=record_wall) if record_wall else []
        except Exception as exc:  # noqa: BLE001
            summary[path_name] = {"error": str(exc)}
            continue
        if not segs:
            summary[path_name] = {"segments": 0}
            continue
        if pg_store is not None:
            blobs: list[bytes] = []
            durations: list[float] = []
            paths: list[Path] = []
            for seg in segs:
                p = Path(seg.path)
                blobs.append(p.read_bytes())
                dur = _video_duration_s(p)
                durations.append(dur if dur > 0 else 10.0)
                paths.append(p)
            ep_id = f"group-{group_id}-{path_name}"
            try:
                res = pg_store.ingest_episode_segments(
                    ep_id, workspace, "dual", blobs, durations, codec="mp4"
                )
                for p in paths:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                summary[path_name] = {
                    "episode_id": ep_id,
                    "segments": len(blobs),
                    "duration_s": round(sum(durations), 2),
                    "pg": res,
                }
            except Exception as exc:  # noqa: BLE001
                logging.warning("group recording PG ingest failed for %s: %s", path_name, exc)
                summary[path_name] = {"error": str(exc), "segments": len(blobs)}
        else:
            summary[path_name] = {"segments": len(segs), "files": [str(s.path) for s in segs]}
    return summary


async def handle_execute_group(request: web.Request) -> web.Response:
    """Execute a planned multi-arm group via `planner_server` `/execute_group`."""
    app = request.app
    if not app["execute"]:
        raise web.HTTPForbidden(text="execution is disabled on this host (REBOT_EXECUTE=1 to allow it)")
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    req_shadow = parse_strict_bool(body, "shadow", default=False)
    allow_rig_mismatch = parse_strict_bool(body, "allow_rig_mismatch", default=False)
    is_shadow = req_shadow or (os.environ.get("REBOT_SHADOW", "0") == "1")
    start_epoch = get_stop_epoch(app)

    group_id = str(body.get("group_id") or "").strip()
    if not group_id:
        raise web.HTTPBadRequest(text="'group_id' is required")

    rec_group = (app.get("recent_plan_groups") or {}).get(group_id) or {}
    if not is_shadow and rec_group.get("rig_mismatch") and not allow_rig_mismatch:
        return web.json_response(
            {
                "ok": False,
                "group_id": group_id,
                "executed": False,
                "rig_match": False,
                "error": (
                    "refusing live execution: group %s was planned from a rig-mismatched skill/task "
                    "(pass allow_rig_mismatch=true to override)" % group_id
                ),
            },
            status=409,
        )

    sid = request.headers.get("X-Rebot-Session", "")
    recorders: list[tuple[str, object]] = []
    record_wall: float | None = None
    if not is_shadow:
        recorders, record_wall = await asyncio.to_thread(_start_group_recorders, app)
    recordings: dict = {}
    try:
        if not is_shadow and get_stop_epoch(app) != start_epoch:
            return web.json_response(
                {
                    "ok": False,
                    "group_id": group_id,
                    "executed": False,
                    "stopped": True,
                    "error": "aborted group execution: emergency /stop was triggered before launch",
                },
                status=409,
            )
        forward_body = dict(body)
        if is_shadow:
            forward_body["shadow"] = True
        status, payload = await _hook("planner_call", planner_call)(
            app, "/execute_group", forward_body, timeout=360, sid=sid
        )
    finally:
        if recorders:
            recordings = await asyncio.to_thread(
                _stop_and_ingest_group_recorders, app, group_id, recorders, record_wall
            )
    executed_ok = bool(status == 200 and payload.get("ok") and payload.get("executed"))
    effect = oracle_vision.summarize_effect(None)
    if isinstance(payload, dict):
        payload = dict(payload)
        payload.setdefault("effect", effect)
        if recordings:
            payload["recordings"] = recordings
    await trace_event(app, sid, "execute_group",
                      group_id=group_id,
                      sync=payload.get("sync") if isinstance(payload, dict) else None,
                      status=status,
                      ok=bool(payload.get("ok")) if isinstance(payload, dict) else False,
                      executed=executed_ok,
                      rendezvous_states=payload.get("rendezvous_states") if isinstance(payload, dict) else None,
                      recordings=recordings or None,
                      error=payload.get("error") if isinstance(payload, dict) else None)
    _remember_execution(
        app, group_id,
        ok=bool(status == 200 and isinstance(payload, dict) and payload.get("ok")),
        executed=executed_ok,
        effect=effect,
    )
    return web.json_response(payload, status=status)


async def handle_check_inter_arm(request: web.Request) -> web.Response:
    """Proxy exact B601 <-> SO-101 clearance check to planner_server."""
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await _hook("planner_call", planner_call)(app, "/check_inter_arm", body, timeout=30, sid=sid)
    return web.json_response(payload, status=status)


async def handle_plan(request: web.Request) -> web.Response:
    """A tap became a capture; turn it into a target and a trajectory.

    The pixel work runs in `locate_target.py` (same image, same code the CLI
    uses); the kinematics run in the arm gateway. Neither is reimplemented here.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    capture_id = str(body.get("capture") or "")
    if not CAPTURE_ID.match(capture_id):
        raise web.HTTPBadRequest(text="'capture' must be a capture id")
    directory = app["captures"] / capture_id
    if not (directory / "frame.jpg").is_file():
        if app.get("pg_store") is not None:
            def _materialize_for_plan():
                frame_path = materialize_capture_frame(app, capture_id)
                if frame_path is None:
                    return False
                meta_path = directory / "meta.json"
                if not meta_path.is_file():
                    meta_doc = app["pg_store"].read_capture_meta(capture_id) or {}
                    meta_path.write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")
                return True
            if not await asyncio.to_thread(_materialize_for_plan):
                raise web.HTTPNotFound(text="no frame for %s" % capture_id)
        else:
            raise web.HTTPNotFound(text="no frame for %s" % capture_id)

    calibration_path = resolve_calibration(app, body.get("calib"))
    try:
        options = locate_options(app, body)
    except locator.LocateError as error:
        return web.json_response({"ok": False, "stage": "locate", "capture": capture_id,
                                  "error": str(error)}, status=422)
    options.annotate = str(directory / "annotated.jpg")

    # locate_target.py is CPU work (aruco + PnP): keep it off the event loop.
    try:
        target = await asyncio.to_thread(locator.locate_capture, directory, calibration_path,
                                         options)
    except locator.LocateError as error:
        logging.info("locate %s: %s", capture_id, error)
        return web.json_response({"ok": False, "stage": "locate", "capture": capture_id,
                                  "error": str(error),
                                  "preview": "/captures/%s/annotated.jpg" % capture_id},
                                 status=422)
    except Exception as error:  # noqa: BLE001 - a bad calibration must not kill the server
        logging.exception("locate %s crashed", capture_id)
        return web.json_response({"ok": False, "stage": "locate", "capture": capture_id,
                                  "error": "%s: %s" % (type(error).__name__, error)}, status=500)
    target.pop("_out", None)
    calibration = calib_mod.load(calibration_path,
                                 image_size=tuple(target.get("image_size") or (0, 0)))

    is_vertical = _is_vertical_request(app, body)
    default_hover = app["vertical_hover_m"] if is_vertical else app["hover_m"]
    min_z = app["vertical_min_z"] if is_vertical else app["min_z"]
    raw_hover = body.get("hover_m", default_hover)
    if isinstance(raw_hover, bool) or not isinstance(raw_hover, (int, float)):
        raise web.HTTPBadRequest(text="'hover_m' must be a non-negative finite number")
    tap_height = float(raw_hover)
    if not math.isfinite(tap_height) or tap_height < 0.0:
        raise web.HTTPBadRequest(text="'hover_m' must be a non-negative finite number")
    tap = target.get("tap") or {}
    try:
        tip, _distance, _grazing = extrinsics.ray_plane(
            calibration.K, calibration.dist, np.asarray(target["T_base_cam"], dtype=float),
            tap["u"], tap["v"], float(app["plane_z"]) + tap_height)
    except (KeyError, TypeError, ValueError, extrinsics.ExtrinsicsError) as error:
        return web.json_response({
            "ok": False, "stage": "target", "capture": capture_id,
            "error": "cannot intersect the raised plane: %s" % error,
            "target": target,
        }, status=422)
    tip = [float(value) for value in tip]
    if tip[2] < min_z - 1e-9:
        return web.json_response({
            "ok": False, "stage": "target", "capture": capture_id,
            "error": "tip z %.3f m is below the minimum %.3f m"
                     % (tip[2], min_z),
            "target": target,
        }, status=422)

    sanitized_opts = _sanitize_client_options(body.get("options"), is_b601=True, host_floor=float(min_z))
    raw_yaw = body.get("yaw", app["yaw"])
    if isinstance(raw_yaw, bool) or not isinstance(raw_yaw, (int, float)) or not math.isfinite(float(raw_yaw)):
        raise web.HTTPBadRequest(text="'yaw' must be a finite number")
    plan_options = {
        "tool_axis": app["tool_axis"],
        "yaw": float(raw_yaw),
        "min_z": max(float(sanitized_opts.get("min_z", min_z)), float(min_z)),
    }
    plan_options.update(sanitized_opts)
    plan_options["min_z"] = max(float(plan_options.get("min_z", min_z)), float(min_z))
    plan_options.pop("transit_lift_m", None)

    status, payload = await _hook("planner_call", planner_call)(app, "/plan", {
        "targets": [compact_target(tip, {"pixel": target.get("pixel"),
                                         "tap": tap, "capture": capture_id})],
        "tip_offset_m": float(app["tip_m"]),
        "gripper": "none",
        "options": plan_options,
    })
    if status != 200:
        # Return the target as well: the camera pose in it is still valid, and
        # the phone's reach overlay anchors on it even when the arm cannot go
        # there. A tap that fails is still a solved frame.
        return web.json_response({"ok": False, "stage": "plan", "capture": capture_id,
                                  "error": payload.get("error", "plan failed"),
                                  "target": target}, status=status)

    logging.info("plan %s from tap at (%s, %s) at %.0f mm: tip [%.3f %.3f %.3f]",
                 payload.get("id"), tap.get("u"), tap.get("v"), tap_height * 1000,
                 tip[0], tip[1], tip[2])
    return web.json_response({
        "ok": True,
        "capture": capture_id,
        "target": target,
        "preview": "/captures/%s/annotated.jpg" % capture_id,
        "plan": payload,
        # Both gates must agree, exactly as /sequence: the host's --execute AND
        # the gateway's. Offering execute on the host flag alone advertises a
        # move the gateway will refuse.
        "execute": bool(app["execute"] and payload.get("execute", True)),
    })


def _resolve_plan_arm_for_execute(app, plan_id: str, req_arm: str) -> str:
    """Resolve the target arm for `/execute` without hardcoding b601 for SO-101 plans (P0-4)."""
    rec_plan = (app.get("recent_plans") or {}).get(plan_id) or {}
    rec_arm = str(rec_plan.get("arm_id") or "").strip().lower()
    if req_arm and rec_arm and req_arm != rec_arm:
        raise web.HTTPConflict(
            text="requested arm '%s' disagrees with plan %s arm '%s'" % (req_arm, plan_id, rec_arm)
        )
    if req_arm:
        return req_arm
    if rec_arm:
        return rec_arm
    out_dir = app.get("out_dir")
    if out_dir is not None and CAPTURE_ID.match(plan_id):
        out_file = Path(out_dir) / (plan_id + ".json")
        if out_file.is_file():
            try:
                doc = json.loads(out_file.read_text(encoding="utf-8"))
                doc_arm = str(doc.get("arm_id") or doc.get("arm_kind") or "").strip().lower()
                if doc_arm:
                    return doc_arm
            except (OSError, json.JSONDecodeError):
                pass
    store = app.get("pg_store")
    if store is not None and CAPTURE_ID.match(plan_id) and hasattr(store, "read_execution_summary"):
        try:
            summary = store.read_execution_summary(plan_id)
            if isinstance(summary, dict):
                prow = summary.get("plan") or {}
                pdoc = summary.get("plan_doc") or {}
                pg_arm = str(prow.get("arm_id") or pdoc.get("arm_id") or pdoc.get("arm_kind") or "").strip().lower()
                if pg_arm:
                    return pg_arm
        except Exception:  # noqa: BLE001
            pass
    return str(app.get("arm_id") or "b601").strip().lower() or "b601"


async def handle_execute(request: web.Request) -> web.Response:
    app = request.app
    if not app["execute"]:
        raise web.HTTPForbidden(text="execution is disabled on this host (REBOT_EXECUTE=1 to allow it)")
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    req_shadow = parse_strict_bool(body, "shadow", default=False)
    allow_rig_mismatch = parse_strict_bool(body, "allow_rig_mismatch", default=False)
    host_shadow = os.environ.get("REBOT_SHADOW", "0") == "1"
    is_shadow = req_shadow or host_shadow
    start_epoch = get_stop_epoch(app)

    sid = request.headers.get("X-Rebot-Session", "")
    plan_id = str(body.get("id") or "")
    req_arm = str(body.get("arm") or "").strip().lower()
    resolved_arm = _resolve_plan_arm_for_execute(app, plan_id, req_arm)

    rec_plan = (app.get("recent_plans") or {}).get(plan_id) or {}
    if not is_shadow and rec_plan.get("rig_mismatch") and not allow_rig_mismatch:
        return web.json_response(
            {
                "ok": False,
                "id": plan_id,
                "executed": False,
                "rig_match": False,
                "error": (
                    "refusing live execution: plan %s was created from a rig-mismatched skill/task "
                    "(pass allow_rig_mismatch=true to override)" % plan_id
                ),
            },
            status=409,
        )

    # Durable execute -> oracle (PG mode with an activity service configured).
    # The graph owns the whole chain: claim the play (at-most-once), run the
    # isolated execute/extract/detect activity, then fold the verdict. Capture
    # no longer schedules live hold grabs, so nothing here races playback.
    # P0-2 / P0-4: Never take the B601 workflow path in shadow mode or for non-B601 arms!
    workflow_url = app.get("workflow_url")
    store = app.get("pg_store")
    has_custom_grip = (
        body.get("gripper_force_profile") is not None
        or body.get("gripper_max_torque") is not None
        or bool(body.get("probe"))
    )
    if (
        store is not None
        and workflow_url
        and CAPTURE_ID.match(plan_id)
        and not has_custom_grip
        and not is_shadow
        and resolved_arm == "b601"
    ):
        pg_bridge.ensure_substrate_path()
        import execute_workflow
        # The recording episode is per execution, not per chat session: the
        # fragments must be attachable to this execution regardless of which
        # sidebar conversation triggered it.
        episode = "exec-" + plan_id
        play_timeout_s = int(float(os.environ.get("REBOT_PLAY_TIMEOUT", "900")))
        if get_stop_epoch(app) != start_epoch:
            return web.json_response(
                {"ok": False, "id": plan_id, "executed": False, "stopped": True,
                 "error": "aborted execution: emergency /stop was triggered before launch"},
                status=409,
            )
        try:
            receipt = await asyncio.to_thread(
                execute_workflow.start_execute_workflow,
                store, plan_id, plan_id, resolved_arm, episode,
                workflow_url, app.get("pg_workspace", "default"),
                timeout_s=60,
                play_timeout_s=play_timeout_s,
                poll_s=2, await_s=max(600, play_timeout_s + 120),
                label="execute_oracle")
        except Exception as exc:  # noqa: BLE001 - the workflow is the execution path
            logging.exception("durable execute for %s failed to start", plan_id)
            await trace_event(app, sid, "execute", plan_id=plan_id, status=502,
                              ok=False, error=str(exc))
            return web.json_response({"ok": False, "id": plan_id, "executed": False,
                                      "error": "durable workflow failed to start: %s" % exc},
                                     status=502)
        out = receipt.get("receipt") or {}
        if out.get("pending"):
            return web.json_response({"id": plan_id, **out,
                                      "workflow_status": out.get("workflow_status")
                                      or receipt.get("status")}, status=202)
        executed = bool(out.get("ok"))
        verdict = out.get("verdict")
        error_text = out.get("error")
        gv = (out.get("doc") or {}).get("grasp_verification")
        effect = oracle_vision.summarize_effect(gv)
        await trace_event(app, sid, "execute", plan_id=plan_id, status=200 if executed else 502,
                          ok=executed, executed=bool(out.get("executed")),
                          workflow=out.get("workflow") or receipt.get("instance"),
                          effect=effect,
                          error=None if executed else error_text)
        if verdict:
            await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=verdict,
                              holds=int(out.get("holds") or 0),
                              telemetry=bool((out.get("ledger") or {}).get("telemetry_sha")),
                              source="durable_offline_extract", error=None)
        resp_body = {
            "id": plan_id,
            **out,
            "effect": effect,
            "workflow_status": out.get("workflow_status") or receipt.get("status"),
        }
        if gv is not None:
            resp_body["grasp_verification"] = gv
        _remember_execution(app, plan_id, ok=executed, executed=bool(out.get("executed")),
                            effect=effect, verdict=verdict)
        return web.json_response(resp_body, status=200 if executed else 502)

    # File mode / no activity service: the direct gateway path survives for
    # offline development. There is no live grab any more; the pre/post stills
    # are the only camera evidence, and the oracle doc reports the missing
    # holds rather than guessing them.
    prep = None
    if CAPTURE_ID.match(plan_id) and not is_shadow:
        prep = await _hook("oracle_prepare", oracle_prepare)(app, plan_id)
    if not is_shadow and get_stop_epoch(app) != start_epoch:
        return web.json_response(
            {"ok": False, "id": plan_id, "executed": False, "stopped": True,
             "error": "aborted execution: emergency /stop was triggered before launch"},
            status=409,
        )
    forward_body = dict(body)
    if is_shadow:
        forward_body["shadow"] = True
    status, payload = await _hook("planner_call", planner_call)(app, "/execute", forward_body, timeout=360, sid=sid)
    if prep is not None and status == 200 and payload.get("ok") and payload.get("executed"):
        gv = await asyncio.to_thread(_verify_execute_effect, app, prep)
        effect = oracle_vision.summarize_effect(gv)
        payload = dict(payload)
        payload["effect"] = effect
        if gv is not None:
            payload["grasp_verification"] = gv
    elif status == 200 and payload.get("ok") and payload.get("executed"):
        payload = dict(payload)
        payload.setdefault("effect", oracle_vision.summarize_effect(None))
    await trace_event(app, sid, "execute", plan_id=body.get("id"), status=status,
                      ok=payload.get("ok"), executed=payload.get("executed"),
                      effect=payload.get("effect"),
                      error=payload.get("error"))
    thumb_bytes = None
    if prep is not None and prep.get("pre_frame_path"):
        try:
            p_pre = Path(prep["pre_frame_path"])
            if p_pre.is_file():
                thumb_bytes = p_pre.read_bytes()
        except OSError:
            pass
    _remember_execution(
        app, plan_id,
        ok=bool(status == 200 and payload.get("ok")),
        executed=bool(status == 200 and payload.get("ok") and payload.get("executed")),
        effect=payload.get("effect"),
        verdict=None,
        thumbnail_bytes=thumb_bytes,
    )
    if prep is not None:
        if status == 200 and payload.get("ok") and payload.get("executed"):
            task = asyncio.create_task(_hook("oracle_finish", oracle_finish)(app, prep, sid))
            app["oracle_tasks"].add(task)
            task.add_done_callback(app["oracle_tasks"].discard)
    return web.json_response(payload, status=status)


def _first_grasp_release_targets(targets):
    pick = None
    place = None
    for idx, tgt in enumerate(targets or [], start=1):
        act = _resolved_marker_action(tgt, idx)
        if pick is None:
            if act == "grasp":
                pick = tgt
        elif act == "release":
            place = tgt
            break
    return pick, place


def _verify_execute_effect(app, prep):
    """Best-effort post-park visual grasp/place check for file-mode /execute."""
    try:
        import cv2
        oracle_cam = _normalize_cam((prep or {}).get("camera"))
        slot = _cam_slot(app, oracle_cam)
        rig = slot["rig"]
        if rig is None or not slot["camera"]:
            return None
        targets = prep.get("targets") or []
        pick, place = _first_grasp_release_targets(targets)
        if pick is None or not isinstance(pick.get("point"), list) or len(pick["point"]) < 3:
            return None
        pre_path = prep.get("pre_frame_path")
        if not pre_path:
            return None
        pre_raw = cv2.imread(str(pre_path), cv2.IMREAD_COLOR)
        post_raw = _hook("_oracle_grab_frame", _oracle_grab_frame)(app, camera_key=oracle_cam)
        if pre_raw is None or post_raw is None:
            return None
        calib_path = _resolve_cam_calibration(app, oracle_cam)
        K, dist, calib_size = calib_mod.load(calib_path)
        T = np.asarray(rig.T_base_cam, dtype=float)
        wps = prep.get("waypoints") or []
        q_park = (np.asarray(wps[0]["q"][:6], dtype=float)
                  if wps and isinstance(wps[0].get("q"), list) and len(wps[0]["q"]) >= 6
                  else np.zeros(6, dtype=float))
        pre_img, turn, pre_scale = oracle_vision.orient_frame(
            pre_raw, q_park, K, dist, T, calib_size)
        post_img, _, _ = oracle_vision.orient_frame(
            post_raw, q_park, K, dist, T, calib_size, hint_turn=turn)
        K_use = K
        if calib_size and len(calib_size) >= 2 and (
            int(pre_img.shape[1]) != int(calib_size[0])
            or int(pre_img.shape[0]) != int(calib_size[1])
        ):
            K_use = calib_mod.scale_K(
                K, (int(calib_size[0]), int(calib_size[1])),
                (int(pre_img.shape[1]), int(pre_img.shape[0])))
        pick_uv = oracle_vision._project_point(pick["point"], K_use, dist, T)
        if pick_uv is None:
            return None
        place_uv = (
            oracle_vision._project_point(place["point"], K_use, dist, T)
            if place is not None and isinstance(place.get("point"), list) and len(place["point"]) >= 3
            else None
        )
        gv = oracle_vision.verify_grasp(
            pre_img, post_img, pick_uv, scale=pre_scale,
            post_q6=q_park, K=K_use, dist=dist, T_base_cam=T,
            place_uv=place_uv)
        gv["source"] = "post_park_live"
        return gv
    except Exception as exc:  # noqa: BLE001 - verification never fails /execute
        logging.warning("live post-park grasp verification failed: %s", exc)
        return None


async def handle_home(request: web.Request) -> web.Response:
    """`POST /home` -- safely lift and fold SO-101 back to its resting home pose."""
    app = request.app
    body = {}
    try:
        raw = await request.text()
        if raw.strip():
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise web.HTTPBadRequest(text="body must be a JSON object")
            body = parsed
    except (json.JSONDecodeError, ValueError) as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    dry_run = parse_strict_bool(body, "dry_run", default=False)
    plan_only = parse_strict_bool(body, "plan_only", default=False)
    req_shadow = parse_strict_bool(body, "shadow", default=False)
    is_shadow = req_shadow or (os.environ.get("REBOT_SHADOW", "0") == "1")
    if not (dry_run or plan_only) and not app["execute"]:
        raise web.HTTPForbidden(text="execution is disabled on this host (REBOT_EXECUTE=1 to allow it)")
    sid = request.headers.get("X-Rebot-Session", "")
    forward_body = dict(body)
    if is_shadow:
        forward_body["shadow"] = True
    status, payload = await _hook("planner_call", planner_call)(app, "/home", forward_body, timeout=120, sid=sid)
    return web.json_response(payload, status=status)


async def handle_stop(request: web.Request) -> web.Response:
    """Abort any active library task runner AND forward `/stop` to planner/edge (fail-closed)."""
    app = request.app
    epoch = bump_stop_epoch(app)
    body = {}
    try:
        raw = await request.text()
        if raw.strip():
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                body = parsed
    except (json.JSONDecodeError, ValueError):
        body = {}
    # P1-5: Default omitted arm directly to "all" — NEVER block on GET /health before stopping.
    arm = str(body.get("arm") or "").strip() or "all"
    stop_req = {"arm": arm}
    sid = request.headers.get("X-Rebot-Session", "")
    try:
        status, payload = await _hook("planner_call", planner_call)(app, "/stop", stop_req, timeout=10, sid=sid)
    except Exception as exc:  # noqa: BLE001
        return web.json_response(
            {
                "ok": False,
                "arm": arm,
                "stop_epoch": epoch,
                "planner_status": 502,
                "error": "emergency /stop failed to reach planner: %s" % exc,
            },
            status=502,
        )
    pay_dict = payload if isinstance(payload, dict) else {}
    planner_ok = (status == 200) and (pay_dict.get("ok") is not False)
    if not planner_ok:
        return web.json_response(
            {
                "ok": False,
                "arm": arm,
                "stop_epoch": epoch,
                "planner_status": status,
                "planner": payload,
                "error": str(pay_dict.get("error") or ("planner /stop failed (%s)" % status)),
            },
            status=502,
        )
    return web.json_response({
        "ok": True,
        "arm": arm,
        "stop_epoch": epoch,
        "planner_status": status,
        "planner": payload,
    })
