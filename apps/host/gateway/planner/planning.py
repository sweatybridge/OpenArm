"""Request parsing, FK, single-arm planning, joint-space moves, and SO-101 homing."""
from __future__ import annotations

import json
import logging
import math
import time
import urllib.parse
import uuid

import numpy as np

import b601_ik
import multi_arm
import so101_ik
import sweep
import traj

from .edge import _call_edge_request, _check_edge_can_up, dump_pose, edge_request, get_arm_spec
from .execution import _audit_plan_for_shadow, execute_one, summarize_grasp_telemetry
from .groups import _check_partner_static_clearance
from .state import (
    GatewayError,
    PLAN_ID,
    _GatewayOptions,
    _clean_plan_error,
    _file_planner,
    _is_db_outage,
    _load_plan_payload,
    _options_json,
    _remember_plan_partner,
    _save_plan_payload,
    acquire_arm_locks,
    cfg,
    check_stop_epoch,
    current_pg_mirror,
    facade,
    get_stop_epoch,
    mark_plan_arm,
    mark_plan_dry_run_only,
    mark_plan_epoch,
    mark_plan_rejected,
    new_id,
    parse_ik_advice,
    parse_optional_bool,
    parse_optional_speed,
    parse_shadow_flag,
    remember_plan_partner_spec,
    save_telemetry,
    try_consume_plan,
)

# P1-10: Strict HTTP option allowlist and monotonic safety ceilings for B601 planning.
DEFAULT_MAX_REACH = 0.75
DEFAULT_MAX_Z = 0.95
MAX_IK_POS_TOL = 0.015
_ALLOWED_PLAN_OPTIONS = frozenset({
    "hz",
    "approach",
    "approach_s",
    "slide_s",
    "grasp_q",
    "close_width_mm",
    "open_q",
    "grasp_s",
    "hold_s",
    "lift",
    "lift_s",
    "return_s",
    "tool_axis",
    "entry",
    "yaw",
    "payload",
    "min_z",
    "max_z",
    "max_reach",
    "no_return",
    "unpark_j2",
    "unpark_j3",
    "unpark_s",
    "ik_pos_tol",
    "ik_angle_tol",
    "quiet",
    "kp_spec",
})
_DISALLOWED_HOST_OPTIONS = frozenset({"urdf", "calib_dir", "extra"})
_POSITIVE_DURATION_OPTIONS = ("approach_s", "slide_s", "grasp_s", "lift_s", "return_s", "unpark_s")


def fk_one(body):
    """Forward kinematics of a measured pose: the tool tip and the joint origins.

    Supports both B601 (default: 7 angles, motor 7 gripper) and SO-101
    (`arm="so101"`: 5 or 6 angles, motor 6 gripper).
    """
    arm_name = str(body.get("arm") or "").strip().lower()
    q = body.get("q")
    if arm_name == "so101":
        if not isinstance(q, (list, tuple)) or len(q) not in (5, 6):
            raise GatewayError("SO-101 'q' must have 5 or 6 joint angles (motor 6 is the gripper)")
        try:
            values = [float(value) for value in q]
        except (TypeError, ValueError) as error:
            raise GatewayError("'q' must be numeric") from error
        if not all(math.isfinite(value) for value in values):
            raise GatewayError("'q' must be finite")
        tool, links = so101_ik.forward(np.asarray(values[:5], dtype=float), with_links=True)
        return {
            "ok": True,
            "arm": "so101",
            "tip_m": [float(v) for v in tool[:3, 3]],
            "points_m": [[float(v) for v in p] for p in links],
        }
    if not isinstance(q, (list, tuple)) or len(q) != 7:
        raise GatewayError("'q' must be seven joint angles (motor 7 is the gripper)")
    try:
        values = [float(value) for value in q]
    except (TypeError, ValueError) as error:
        raise GatewayError("'q' must be numeric") from error
    if not all(math.isfinite(value) for value in values):
        raise GatewayError("'q' must be finite")
    mirror = current_pg_mirror()
    if mirror is not None:
        # PG mode: single-call SQL fk_one (Item 5; fixes dict_row[0] KeyError).
        try:
            res = mirror.store.fk_one(values[:6], cfg("PG_ARM"))
            if isinstance(res, dict) and res.get("ok"):
                return res
        except Exception:  # noqa: BLE001
            pass  # substrate unavailable -> the numpy FK below
    tool, links = b601_ik.forward(np.asarray(values[:6], dtype=float), with_links=True)
    return {
        "ok": True,
        "tip_m": [float(v) for v in tool[:3, 3]],
        # link1..link6 origins plus gripper_end: seven points, the last is the tip.
        "joint_points": [[float(v) for v in frame[:3, 3]] for frame in links],
    }


def request_tip_offset(body):
    value = body.get("tip_offset_m")
    if value is None:
        raise GatewayError("'tip_offset_m' is required (the flange-to-tip offset)")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GatewayError("'tip_offset_m' must be a number in metres")
    offset = float(value)
    if not math.isfinite(offset) or offset < 0:
        raise GatewayError("'tip_offset_m' must be finite and >= 0")
    return offset


def request_options(body):
    """Parse the small, tip-only option set with strict allowlist and monotonic safety clamps."""
    raw = body.get("options")
    if raw is None:
        raw = {}
    elif not isinstance(raw, dict):
        raise GatewayError("'options' must be a JSON object")
    for name in ("hover", "hover_m", "tip_m"):
        if name in raw:
            raise GatewayError(
                "%s is deprecated in the planner API; send tip points and "
                "'tip_offset_m' at the top level" % name)
    options = _GatewayOptions() if current_pg_mirror() is not None else _file_planner().Options()
    for name, value in raw.items():
        if name in _DISALLOWED_HOST_OPTIONS:
            raise GatewayError("option %r is not allowed from HTTP clients" % name)
        if name not in _ALLOWED_PLAN_OPTIONS or not hasattr(options, name):
            raise GatewayError("unknown option %r" % name)
        # Validate against the field's own type so a wrong JSON type is a 4xx
        # here, not a TypeError deep in planning that surfaces as a 500.
        default = getattr(options, name)
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise GatewayError("option %r must be a boolean" % name)
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise GatewayError("option %r must be a number" % name)
            value = float(value)
            if not math.isfinite(value):
                raise GatewayError("option %r must be finite" % name)
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise GatewayError("option %r must be a string" % name)
        elif isinstance(default, dict):
            if not isinstance(value, dict):
                raise GatewayError("option %r must be an object" % name)
        elif default is None:
            # Optional numeric option (close_width_mm): a number or null.
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))):
                raise GatewayError("option %r must be a number or null" % name)
            value = None if value is None else float(value)
            if value is not None and not math.isfinite(value):
                raise GatewayError("option %r must be finite" % name)
        setattr(options, name, value)

    # Monotonic safety clamps & duration validation (P1-10).
    axis = str(getattr(options, "tool_axis", "current") or "current").strip()
    entry = str(getattr(options, "entry", "") or "").strip().lower()
    is_vertical = (axis == "x+") and (entry in ("", "auto", "vertical"))
    host_floor = 0.0 if is_vertical else float(sweep.DEFAULT_MIN_Z)
    if hasattr(options, "min_z"):
        if not math.isfinite(float(options.min_z)):
            raise GatewayError("option 'min_z' must be finite")
        options.min_z = max(float(options.min_z), host_floor)

    if hasattr(options, "max_reach"):
        if not math.isfinite(float(options.max_reach)) or float(options.max_reach) <= 0.0:
            raise GatewayError("option 'max_reach' must be finite and > 0")
        options.max_reach = min(float(options.max_reach), DEFAULT_MAX_REACH)

    if hasattr(options, "max_z"):
        if not math.isfinite(float(options.max_z)) or float(options.max_z) <= 0.0:
            raise GatewayError("option 'max_z' must be finite and > 0")
        options.max_z = min(float(options.max_z), DEFAULT_MAX_Z)
        if hasattr(options, "min_z") and options.max_z < options.min_z:
            raise GatewayError("option 'max_z' must be >= 'min_z'")

    if hasattr(options, "ik_pos_tol"):
        if not math.isfinite(float(options.ik_pos_tol)) or float(options.ik_pos_tol) <= 0.0:
            raise GatewayError("option 'ik_pos_tol' must be finite and > 0")
        options.ik_pos_tol = min(float(options.ik_pos_tol), MAX_IK_POS_TOL)

    if hasattr(options, "ik_angle_tol"):
        if not math.isfinite(float(options.ik_angle_tol)) or float(options.ik_angle_tol) <= 0.0:
            raise GatewayError("option 'ik_angle_tol' must be finite and > 0")
        options.ik_angle_tol = min(float(options.ik_angle_tol), 5.0)

    for dur_key in _POSITIVE_DURATION_OPTIONS:
        if not hasattr(options, dur_key):
            continue
        dur_val = float(getattr(options, dur_key))
        if not math.isfinite(dur_val) or dur_val <= 0.0 or dur_val > 60.0:
            raise GatewayError("option %r must be finite and in (0, 60] seconds" % dur_key)

    if hasattr(options, "hold_s"):
        if not math.isfinite(float(options.hold_s)) or float(options.hold_s) < 0.0 or float(options.hold_s) > 300.0:
            raise GatewayError("option 'hold_s' must be finite and in [0, 300] seconds")
    if hasattr(options, "hz"):
        if not math.isfinite(float(options.hz)) or float(options.hz) < 10.0 or float(options.hz) > 250.0:
            raise GatewayError("option 'hz' must be finite and in [10, 250]")
    if hasattr(options, "approach"):
        if not math.isfinite(float(options.approach)) or float(options.approach) < 0.0 or float(options.approach) > 0.30:
            raise GatewayError("option 'approach' must be finite and in [0, 0.30] m")
    if hasattr(options, "lift"):
        if not math.isfinite(float(options.lift)) or float(options.lift) < 0.0 or float(options.lift) > 0.40:
            raise GatewayError("option 'lift' must be finite and in [0, 0.40] m")

    options.hover = True
    options.hover_m = 0.0
    options.quiet = True
    return options


def compact_targets(body):
    """`targets: [{tip:[x,y,z], via?, pixel?, tap?, capture?}]` -> internal targets."""
    items = body.get("targets")
    if not isinstance(items, list) or not items:
        raise GatewayError("'targets' must be a non-empty list of tip targets")
    if len(items) > 20:
        raise GatewayError("a sequence is limited to 20 targets")
    targets = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise GatewayError("target %d is not an object" % index)
        tip = item.get("tip")
        if not isinstance(tip, list) or len(tip) != 3:
            raise GatewayError("target %d has no [x, y, z] tip" % index)
        try:
            point = [float(value) for value in tip]
        except (TypeError, ValueError) as error:
            raise GatewayError("target %d has a non-numeric tip" % index) from error
        if not all(math.isfinite(value) for value in point):
            raise GatewayError("target %d has a non-finite tip" % index)
        target = {"format": "rebot-target", "version": 1,
                  "point_frame": "tip", "point": point}
        via = item.get("via")
        if via is not None:
            # Same cap as plan_to_target.MAX_VIAS; the planner re-checks the
            # height/reach gates on every via point before any motion.
            if not isinstance(via, list) or len(via) > 5:
                raise GatewayError("target %d 'via' must be a list of at most "
                                   "5 [x, y, z] points" % index)
            cleaned = []
            for via_index, via_point in enumerate(via, start=1):
                if not isinstance(via_point, list) or len(via_point) != 3:
                    raise GatewayError("target %d via %d has no [x, y, z] point"
                                       % (index, via_index))
                try:
                    values = [float(value) for value in via_point]
                except (TypeError, ValueError) as error:
                    raise GatewayError("target %d via %d has a non-numeric point"
                                       % (index, via_index)) from error
                if not all(math.isfinite(value) for value in values):
                    raise GatewayError("target %d via %d has a non-finite point"
                                       % (index, via_index))
                cleaned.append(values)
            target["via"] = cleaned
        for key in ("pixel", "tap", "capture"):
            if item.get(key) is not None:
                target[key] = item[key]
        if item.get("action") is not None:
            action = str(item["action"]).strip().lower()
            if action not in ("grasp", "release", "press", "slide_to", "hover", "keep", "twist"):
                raise GatewayError(
                    "target %d 'action' must be one of grasp, release, press, slide_to, hover, keep, twist"
                    % index)
            target["action"] = action
        if item.get("yaw_deg") is not None:
            raw_yaw = item["yaw_deg"]
            if isinstance(raw_yaw, bool) or not isinstance(raw_yaw, (int, float)) or not math.isfinite(float(raw_yaw)):
                raise GatewayError("target %d 'yaw_deg' must be a finite number" % index)
            target["yaw_deg"] = float(raw_yaw)
        if item.get("yaw_symmetric") is not None:
            if not isinstance(item["yaw_symmetric"], bool):
                raise GatewayError("target %d 'yaw_symmetric' must be a boolean" % index)
            target["yaw_symmetric"] = item["yaw_symmetric"]
        if item.get("close_width_mm") is not None:
            raw_cw = item["close_width_mm"]
            if isinstance(raw_cw, bool) or not isinstance(raw_cw, (int, float)) or not math.isfinite(float(raw_cw)):
                raise GatewayError("target %d 'close_width_mm' must be a finite number in mm" % index)
            target["close_width_mm"] = float(raw_cw)
        if item.get("twist_deg") is not None:
            raw_td = item["twist_deg"]
            if isinstance(raw_td, bool) or not isinstance(raw_td, (int, float)) or not math.isfinite(float(raw_td)):
                raise GatewayError("target %d 'twist_deg' must be a finite number" % index)
            if not (5.0 <= abs(float(raw_td)) <= 1440.0):
                raise GatewayError("target %d |'twist_deg'| must be in [5, 1440] deg" % index)
            target["twist_deg"] = float(raw_td)
        if item.get("twist_step_deg") is not None:
            raw_ts = item["twist_step_deg"]
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(float(raw_ts)):
                raise GatewayError("target %d 'twist_step_deg' must be a finite number" % index)
            if not (15.0 <= float(raw_ts) <= 180.0):
                raise GatewayError("target %d 'twist_step_deg' must be in [15, 180] deg" % index)
            target["twist_step_deg"] = float(raw_ts)
        if item.get("twist_lift_mm") is not None:
            raw_tl = item["twist_lift_mm"]
            if isinstance(raw_tl, bool) or not isinstance(raw_tl, (int, float)) or not math.isfinite(float(raw_tl)):
                raise GatewayError("target %d 'twist_lift_mm' must be a finite number in mm" % index)
            if not (-20.0 <= float(raw_tl) <= 40.0):
                raise GatewayError("target %d 'twist_lift_mm' must be in [-20, 40] mm" % index)
            target["twist_lift_mm"] = float(raw_tl)
        if item.get("twist_rewind_lift_mm") is not None:
            raw_rl = item["twist_rewind_lift_mm"]
            if isinstance(raw_rl, bool) or not isinstance(raw_rl, (int, float)) or not math.isfinite(float(raw_rl)):
                raise GatewayError("target %d 'twist_rewind_lift_mm' must be a finite number in mm" % index)
            if not (0.0 <= float(raw_rl) <= 80.0):
                raise GatewayError("target %d 'twist_rewind_lift_mm' must be in [0, 80] mm" % index)
            target["twist_rewind_lift_mm"] = float(raw_rl)
        if item.get("twist_open_width_mm") is not None:
            raw_ow = item["twist_open_width_mm"]
            if isinstance(raw_ow, bool) or not isinstance(raw_ow, (int, float)) or not math.isfinite(float(raw_ow)):
                raise GatewayError("target %d 'twist_open_width_mm' must be a finite number in mm" % index)
            if not (10.0 <= float(raw_ow) <= 120.0):
                raise GatewayError("target %d 'twist_open_width_mm' must be in [10, 120] mm" % index)
            target["twist_open_width_mm"] = float(raw_ow)
        if item.get("twist_probe_lift_mm") is not None:
            raw_pl = item["twist_probe_lift_mm"]
            if isinstance(raw_pl, bool) or not isinstance(raw_pl, (int, float)) or not math.isfinite(float(raw_pl)):
                raise GatewayError("target %d 'twist_probe_lift_mm' must be a finite number in mm" % index)
            if not (0.0 <= float(raw_pl) <= 35.0):
                raise GatewayError("target %d 'twist_probe_lift_mm' must be in [0, 35] mm" % index)
            target["twist_probe_lift_mm"] = float(raw_pl)
        if item.get("twist_release") is not None:
            if not isinstance(item["twist_release"], bool):
                raise GatewayError("target %d 'twist_release' must be a boolean" % index)
            target["twist_release"] = item["twist_release"]
        targets.append(target)
    gripper = body.get("gripper")
    if gripper not in ("none", "alternate"):
        raise GatewayError("'gripper' must be \"none\" or \"alternate\"")
    if gripper == "none" and any(target.get("via") for target in targets):
        raise GatewayError("via points need gripper \"alternate\" (a marker sequence)")
    return targets, gripper


def plan_targets(body):
    """One planning route for one or many tip points (B601 or SO-101)."""
    if not isinstance(body, dict):
        raise GatewayError("body must be a JSON object", 400)
    plan_epoch = get_stop_epoch()
    execute_flag = cfg("EXECUTE")
    has_pose_override = (
        body.get("pose") is not None
        or body.get("base_pose") is not None
        or (
            isinstance(body.get("partner_static_q"), dict)
            and bool(body["partner_static_q"].get("base_poses"))
        )
    )
    arm_id = str(body.get("arm") or "").strip()
    if arm_id:
        spec = get_arm_spec(arm_id)
        if spec.kind == "so101":
            raw_so101_frame = body.get("frame")
            if raw_so101_frame is not None and not isinstance(raw_so101_frame, str):
                raise GatewayError("'frame' must be 'world' or 'arm'", 400)
            so101_frame = (
                raw_so101_frame.strip().lower()
                if isinstance(raw_so101_frame, str) and raw_so101_frame.strip()
                else "arm"
            )
            if so101_frame not in ("arm", "world"):
                raise GatewayError("'frame' must be 'world' or 'arm'", 400)
            started = time.time()
            mirror = current_pg_mirror()
            pg_plan_res = None
            if mirror is not None and hasattr(mirror.store, "plan_so101_one"):
                try:
                    pose = body.get("pose")
                    if pose is None:
                        pose = multi_arm.dump_arm_pose(spec)
                    opts = dict(body.get("options")) if isinstance(body.get("options"), dict) else {}
                    opts["frame"] = so101_frame
                    opts["base_pose"] = list(multi_arm.parse_base_pose(body.get("base_pose"), spec.base_pose))
                    if body.get("start_delay_s") is not None and "start_delay_s" not in opts:
                        opts["start_delay_s"] = body["start_delay_s"]
                    pg_plan_res = mirror.store.plan_so101_one(
                        cfg("PG_WORKSPACE"),
                        pose,
                        body.get("targets"),
                        opts,
                        str(body.get("gripper") or "none").lower(),
                        spec.arm_id,
                    )
                except Exception as error:
                    if _is_db_outage(error):
                        raise GatewayError(str(error), 503) from error
                    raise GatewayError(str(error), 422) from error
            if isinstance(pg_plan_res, dict) and pg_plan_res.get("plan_id"):
                payload = pg_plan_res["payload"]
                summary = dict(pg_plan_res["summary"])
                plan_id = pg_plan_res["plan_id"]
                try:
                    inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
                except GatewayError:
                    mark_plan_rejected(plan_id)
                    raise
                payload["stop_epoch"] = plan_epoch
                mark_plan_epoch(plan_id, plan_epoch)
                if has_pose_override:
                    payload["dry_run_only"] = True
                    mark_plan_dry_run_only(plan_id)
                if inter_arm is not None and isinstance(body.get("partner_static_q"), dict):
                    remember_plan_partner_spec(plan_id, body["partner_static_q"])
                summary["compute_s"] = round(time.time() - started, 3)
                location, size = "pg:evidence.plan/%s" % plan_id, 0
            else:
                try:
                    payload, summary = multi_arm.plan_so101_request({**body, "frame": so101_frame}, spec)
                except (ValueError, RuntimeError) as error:
                    raise GatewayError(str(error), 422) from error
                inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
                plan_id = new_id()
                payload["stop_epoch"] = plan_epoch
                mark_plan_epoch(plan_id, plan_epoch)
                if has_pose_override:
                    payload["dry_run_only"] = True
                    mark_plan_dry_run_only(plan_id)
                if inter_arm is not None and isinstance(body.get("partner_static_q"), dict):
                    remember_plan_partner_spec(plan_id, body["partner_static_q"])
                summary["compute_s"] = round(time.time() - started, 3)
                location, size = _save_plan_payload(plan_id, spec.arm_id, payload, summary)
            resp = {
                "ok": True,
                "id": plan_id,
                "arm": spec.arm_id,
                "path": location,
                "bytes": size,
                "summary": summary,
                "execute": execute_flag,
            }
            if has_pose_override:
                resp["dry_run_only"] = True
            if inter_arm is not None:
                resp["inter_arm"] = inter_arm
            return resp
    b601_arm_id = arm_id or str(cfg("PG_ARM") or "b601")
    targets, gripper = compact_targets(body)
    raw_frame = body.get("frame")
    if raw_frame is not None and not isinstance(raw_frame, str):
        raise GatewayError("'frame' must be 'world' or 'arm'", 400)
    frame = (
        raw_frame.strip().lower()
        if isinstance(raw_frame, str) and raw_frame.strip()
        else "arm"
    )
    if frame not in ("arm", "world"):
        raise GatewayError("'frame' must be 'world' or 'arm'", 400)
    if frame == "world" or body.get("base_pose") is not None:
        b601_spec = spec if arm_id else get_arm_spec(b601_arm_id)
        try:
            b601_base_pose = multi_arm.parse_base_pose(body.get("base_pose"), b601_spec.base_pose)
        except ValueError as error:
            raise GatewayError(str(error), 400) from error
        if frame == "world":
            for tgt in targets:
                tgt["point"] = [
                    round(float(v), 6)
                    for v in so101_ik.transform_world_to_arm(tgt["point"], b601_base_pose)
                ]
                if isinstance(tgt.get("via"), list):
                    tgt["via"] = [
                        [round(float(v), 6) for v in so101_ik.transform_world_to_arm(vp, b601_base_pose)]
                        for vp in tgt["via"]
                    ]
    pose = body.get("pose")
    if pose is None:
        dump_fn = getattr(facade(), "dump_pose", dump_pose)
        pose = dump_fn(arm=b601_arm_id) if b601_arm_id != "b601" else dump_fn()
    elif not isinstance(pose, dict) or "ids" not in pose:
        raise GatewayError("'pose' must be a rebot-edge dump when supplied")

    options = request_options(body)
    options.tip_m = request_tip_offset(body)
    # The same sag policy as /move (§7.3b): model compensation at the gains the
    # trajectory will be played at, plus the learned residual where a keyed map
    # exists for the active rig.
    options.kp_spec = str(body.get("kp") or cfg("KP"))
    options.ik_pos_tol = max(float(options.ik_pos_tol), 0.010)
    has_action = any(bool(t.get("action")) for t in targets)
    started = time.time()
    mirror = current_pg_mirror()
    if mirror is not None:
        # PG mode: 1 SQL round trip (plan_one computes + persists; no disk cache writes).
        # Route single targets with an explicit action (e.g. "twist", "grasp", "release")
        # through sequence planning so per-marker actions are never silently dropped.
        if gripper == "none" and not has_action and len(targets) != 1:
            raise GatewayError('gripper "none" takes exactly one target')
        target_arg = targets[0] if (gripper == "none" and not has_action) else targets
        try:
            res = mirror.store.plan_one(
                cfg("PG_WORKSPACE"), pose, target_arg, _options_json(options), b601_arm_id)
        except Exception as error:
            status_code = 503 if _is_db_outage(error) else 422
            msg = str(error) if status_code == 503 else _clean_plan_error(error, options)
            advice = None if status_code == 503 else parse_ik_advice(msg)
            extra = {"advice": advice} if advice else None
            raise GatewayError(msg, status_code, extra=extra) from error
        plan_id = res["plan_id"]
        inter_arm = None
        if body.get("partner_static_q") is not None:
            try:
                inter_arm = _check_partner_static_clearance(
                    body, b601_arm_id, _load_plan_payload(plan_id)
                )
            except GatewayError:
                mark_plan_rejected(plan_id)
                raise
            remember_plan_partner_spec(plan_id, body["partner_static_q"])
        mark_plan_arm(plan_id, b601_arm_id)
        mark_plan_epoch(plan_id, plan_epoch)
        if has_pose_override:
            mark_plan_dry_run_only(plan_id)
        summary = res["summary"]
        summary["compute_s"] = round(time.time() - started, 2)
        if any(
            t.get("action") == "twist"
            and abs(float(t.get("twist_deg", 360.0))) >= 180.0
            and float(t.get("twist_probe_lift_mm") or 0.0) <= 0.0
            for t in targets
        ):
            summary["advice_note"] = (
                "Uncalibrated multi-turn twist: if required turns are unknown, prefer single-stroke "
                "90 deg twists with twist_probe_lift_mm=12 and inspect probe_result."
            )
        logging.info("plan %s (substrate): %d waypoints, %.2f s, %.2f s to compute",
                     plan_id, summary["waypoints"], summary["duration_s"],
                     time.time() - started)
        resp = {"ok": True, "id": plan_id, "arm": b601_arm_id,
                "path": "pg:evidence.plan/%s" % plan_id,
                "bytes": 0, "summary": summary, "execute": execute_flag}
        if has_pose_override:
            resp["dry_run_only"] = True
        if inter_arm is not None:
            resp["inter_arm"] = inter_arm
        return resp
    options.calib_dir = str(cfg("CALIB_DIR"))
    fp = _file_planner()
    try:
        if gripper == "none" and not has_action:
            if len(targets) != 1:
                raise GatewayError('gripper "none" takes exactly one target')
            payload, summary = fp.plan(pose, targets[0], options)
            label = "plan"
        else:
            payload, summary = fp.plan_sequence(pose, targets, options)
            label = "sequence"
    except fp.PlanError as error:
        msg = _clean_plan_error(error, options)
        advice = parse_ik_advice(msg)
        extra = {"advice": advice} if advice else None
        raise GatewayError(msg, 422, extra=extra) from error

    inter_arm = _check_partner_static_clearance(body, b601_arm_id, payload)
    plan_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    payload["arm_id"] = b601_arm_id
    payload["arm_kind"] = "b601"
    payload["stop_epoch"] = plan_epoch
    mark_plan_arm(plan_id, b601_arm_id)
    mark_plan_epoch(plan_id, plan_epoch)
    if inter_arm is not None and isinstance(body.get("partner_static_q"), dict):
        remember_plan_partner_spec(plan_id, body["partner_static_q"])
    if has_pose_override:
        payload["dry_run_only"] = True
        mark_plan_dry_run_only(plan_id)
    raw = json.dumps(payload, separators=(",", ":"))
    out_dir = cfg("OUT_DIR")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("%s.json" % plan_id)
    path.write_text(raw, encoding="utf-8")
    location, size = str(path), path.stat().st_size

    if label == "sequence":
        tap_heights = summary.get("tap_heights_m") or []
        if tap_heights and all(value is not None for value in tap_heights):
            logging.info("sequence %s: %d markers, tap heights [%s] mm, %d waypoints, "
                         "%.2f s, %.2f s to compute",
                         plan_id, summary["markers"],
                         ", ".join("%.0f" % (float(height) * 1000) for height in tap_heights),
                         summary["waypoints"], summary["duration_s"],
                         time.time() - started)
        else:
            logging.info("sequence %s: %d markers, %d waypoints, %.2f s, %.2f s to compute",
                         plan_id, summary["markers"], summary["waypoints"],
                         summary["duration_s"], time.time() - started)
    else:
        logging.info("plan %s: tip offset %.0f mm, %d waypoints, %.2f s, "
                     "%.2f s to compute",
                     plan_id, options.tip_m * 1000, summary["waypoints"],
                     summary["duration_s"], time.time() - started)

    summary["compute_s"] = round(time.time() - started, 2)
    if any(
        t.get("action") == "twist"
        and abs(float(t.get("twist_deg", 360.0))) >= 180.0
        and float(t.get("twist_probe_lift_mm") or 0.0) <= 0.0
        for t in targets
    ):
        summary["advice_note"] = (
            "Uncalibrated multi-turn twist: if required turns are unknown, prefer single-stroke "
            "90 deg twists with twist_probe_lift_mm=12 and inspect probe_result."
        )
    resp = {"ok": True, "id": plan_id, "arm": b601_arm_id, "path": location, "bytes": size,
            "summary": summary, "execute": execute_flag}
    if has_pose_override:
        resp["dry_run_only"] = True
    if inter_arm is not None:
        resp["inter_arm"] = inter_arm
    return resp


def _check_move_play_result(move_id: str, status: int, payload) -> dict:
    """Validate edge `/play` result for `/move`, failing closed on HTTP error, ok=False, or stopped=True."""
    pay_dict = payload if isinstance(payload, dict) else {}
    stopped = bool(pay_dict.get("stopped"))
    edge_failed = (pay_dict.get("ok") is False)
    if status != 200 or stopped or edge_failed:
        save_telemetry(move_id, pay_dict.get("telemetry"))
        reason = str(
            pay_dict.get("error")
            or pay_dict.get("note")
            or ("move aborted early via /stop" if stopped else "the edge refused the move")
        )
        logging.warning("edge aborted move %s (status=%s stopped=%s): %s", move_id, status, stopped, reason)
        raise GatewayError(
            reason,
            409 if stopped else 502,
            extra={"id": move_id, "stopped": stopped, "executed": False},
        )
    return pay_dict


def move_one(body):
    """Move the arm to a joint pose, in joint space, through the same gate.

    This exists for the automatic calibration sweep: it has to put the arm in
    eight specific poses without a human pressing a button eight times. It is
    not a general motion API -- there is no Cartesian target here, so there is
    no IK to fail, no singularity to cross, and no path that a collision check
    has not already approved against the capsule model.
    """
    if not isinstance(body, dict):
        raise GatewayError("body must be a JSON object", 400)
    shadow = parse_shadow_flag(body)
    dry_run = parse_optional_bool(body, "dry_run", default=False)
    if not shadow and not cfg("EXECUTE"):
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    start_epoch = get_stop_epoch()
    req_epoch = body.get("stop_epoch")
    if req_epoch is not None:
        if isinstance(req_epoch, bool) or not isinstance(req_epoch, int):
            raise GatewayError("'stop_epoch' must be an integer", 400)
        check_stop_epoch(req_epoch, context="move")

    requested_id = str(body.get("id") or "")
    if requested_id and not PLAN_ID.match(requested_id):
        raise GatewayError("'id' must look like %s, got %r" % (PLAN_ID.pattern, requested_id))
    move_id = requested_id or new_id()
    requested = body.get("targets")
    if requested is None:
        q = body.get("q")
        if not isinstance(q, (list, tuple)) or len(q) != 6:
            raise GatewayError("'q' must be six joint angles, or 'targets' a list of them")
        requested = [q]
    if not isinstance(requested, (list, tuple)) or not requested:
        raise GatewayError("'targets' must be a non-empty list")

    targets = []
    for item in requested:
        if not isinstance(item, (list, tuple)) or len(item) != 6:
            raise GatewayError("every target must be six joint angles")
        pose = np.asarray([float(v) for v in item], dtype=float)
        if not np.all(np.isfinite(pose)):
            raise GatewayError("every target must be finite")
        if not sweep.command_ok(pose):
            raise GatewayError("a target is outside the joint limits: [%s]"
                               % ", ".join("%+.3f" % v for v in pose), 422)
        if not sweep.within_limits(pose, margin=0.02):
            logging.info("a target is within 0.02 rad of a limit: [%s]",
                         ", ".join("%+.3f" % v for v in pose))
        targets.append(pose)

    # P1-13: Validate `hold` and `gripper` strictly before PG or file planning.
    raw_hold = body.get("hold")
    if raw_hold is None:
        hold_val = 0.0
    else:
        if isinstance(raw_hold, bool) or not isinstance(raw_hold, (int, float)):
            raise GatewayError("'hold' must be a finite number in [0, 30]", 400)
        hold_val = float(raw_hold)
        if not math.isfinite(hold_val) or hold_val < 0.0:
            raise GatewayError("'hold' must be finite and >= 0", 400)
    hold = max(0.0, min(30.0, hold_val))

    req_arm = str(body.get("arm") or "").strip()
    if req_arm:
        req_spec = get_arm_spec(req_arm)
        if req_spec.kind != "b601":
            raise GatewayError(
                "POST /move only supports b601 arms (got '%s', kind=%s)" % (req_arm, req_spec.kind),
                400,
            )
        arm_lock_id = req_spec.arm_id
    else:
        arm_lock_id = str(cfg("PG_ARM") or "b601")

    call_dump = getattr(facade(), "dump_pose", dump_pose)
    current = call_dump(arm=arm_lock_id) if arm_lock_id != "b601" else call_dump()
    if not isinstance(current.get("q"), list) or len(current["q"]) < 6:
        raise GatewayError("the edge's pose has no q", 502)
    q_from = np.asarray([float(v) for v in current["q"]], dtype=float)
    if q_from.size < 7:
        q_from = np.append(q_from, 0.0)
    lower, upper = b601_ik.LIMITS[:, 0], b601_ik.LIMITS[:, 1]
    excursion = float(np.max(np.maximum(lower - q_from[:6], q_from[:6] - upper)))
    if 0.0 < excursion <= 0.02:
        logging.info("start pose sagged %.1f mrad past a limit: clamped to the envelope",
                     1000.0 * excursion)
        q_from[:6] = np.clip(q_from[:6], lower, upper)

    if "gripper" in body and body["gripper"] is not None:
        raw_gripper = body["gripper"]
        if isinstance(raw_gripper, bool) or not isinstance(raw_gripper, (int, float)):
            raise GatewayError("'gripper' must be a finite number in [-0.1, 5.0]", 400)
        gripper = float(raw_gripper)
    else:
        gripper = float(q_from[6])
    if not math.isfinite(gripper) or not (-0.1 <= gripper <= 5.0):
        raise GatewayError("'gripper' must be finite and in [-0.1, 5.0] (got %r)" % (gripper,), 400)

    kp_default = cfg("KP")
    kd_default = cfg("KD")
    play_timeout = cfg("PLAY_TIMEOUT")

    mirror = current_pg_mirror()
    if mirror is not None:
        opts = {"kp_spec": str(body.get("kp") or kp_default), "gripper": gripper, "hold": hold}
        if body.get("seconds") is not None:
            opts["seconds"] = body["seconds"]
        pose_arg = {"ids": current["ids"], "q": [float(v) for v in q_from]}
        tgt_arg = [[float(v) for v in t] for t in targets]
        try:
            res = mirror.store.move_one(
                cfg("PG_WORKSPACE"), pose_arg, tgt_arg, opts, arm_lock_id, plan_id=requested_id or None)
        except Exception as error:
            status_code = 503 if _is_db_outage(error) else 422
            msg = str(error) if status_code == 503 else _clean_plan_error(error)
            raise GatewayError(msg, status_code) from error
        move_id = res["plan_id"]
        summary = res["summary"]
        trajectory = res["payload"]
        if isinstance(trajectory, dict):
            trajectory["arm_id"] = arm_lock_id
            trajectory["arm_kind"] = "b601"
            trajectory["stop_epoch"] = start_epoch
        mark_plan_arm(move_id, arm_lock_id)
        mark_plan_epoch(move_id, start_epoch)
        seconds = summary.get("leg_seconds") or [summary["seconds"]]
        hold = summary["hold"]
        applied = summary["sag_mrad"]
        location = "pg:evidence.plan/%s" % move_id
        if dry_run:
            return {"ok": True, "id": move_id, "arm": arm_lock_id, "dry_run": True, "path": location,
                    "bytes": 0, "poses": summary["poses"],
                    "seconds": [round(float(v), 3) for v in seconds], "hold": hold,
                    "waypoints": len(trajectory["waypoints"]),
                    "duration_s": trajectory.get("duration_s")}
        if shadow:
            audit = _audit_plan_for_shadow(trajectory)
            return {
                "ok": True,
                "id": move_id,
                "arm": arm_lock_id,
                "executed": False,
                "shadow": True,
                "stopped": False,
                "path": location,
                "poses": summary["poses"],
                "waypoints": len(trajectory["waypoints"]),
                "duration_s": trajectory.get("duration_s"),
                "audit": audit,
                "log": "shadow mode: move trajectory audited without commanding the arm",
            }
        query = urllib.parse.urlencode({"kp": str(body.get("kp") or kp_default),
                                        "kd": str(body.get("kd") or kd_default)})
        total = sum(seconds) + hold * len(targets)
        with acquire_arm_locks([arm_lock_id]):
            _check_edge_can_up(arm=arm_lock_id)
            check_stop_epoch(start_epoch, context="move %s" % move_id)
            if not try_consume_plan(move_id):
                raise GatewayError("move %s has already been executed; plan again" % move_id, 409)
            status, payload = _call_edge_request(
                "POST", "/play?" + query, body=trajectory,
                timeout=max(play_timeout, 4.0 * total), arm=arm_lock_id
            )
        payload = _check_move_play_result(move_id, status, payload)
        logging.info("moved (substrate) through %d pose(s), %.1f s, sag %s mrad",
                     len(targets), sum(seconds), applied)
        save_telemetry(move_id, payload.get("telemetry"))
        post_pose = call_dump(arm=arm_lock_id) if arm_lock_id != "b601" else call_dump()
        answer = {"ok": True, "id": move_id, "arm": arm_lock_id, "seconds": round(sum(seconds), 2),
                  "hold": hold, "poses": summary["poses"], "sag_mrad": applied,
                  "pose": post_pose}
        if payload.get("telemetry") is not None:
            answer["telemetry"] = payload["telemetry"]
        return answer

    lift = sweep.unpark_pose(q_from[:6])
    unparked = not np.allclose(lift, q_from[:6], atol=1e-9)
    if unparked:
        targets.insert(0, lift)

    chain = [q_from[:6]] + targets
    for index, (start, end) in enumerate(zip(chain, chain[1:]), start=1):
        if not sweep.path_safe(start, end):
            raise GatewayError(
                "leg %d of the move dips within a link radius of the worktop; move the arm "
                "clear first" % index, 422)

    kp_spec = str(body.get("kp") or kp_default)
    kp = sweep.kp_vector(kp_spec)
    calib_dir = str(cfg("CALIB_DIR"))
    commands = []
    applied = []
    for index, target in enumerate(targets):
        extra = sweep.active_sag_extra(target, kp_spec, calib_dir)
        command = sweep.aim(target, kp, extra_sag=extra)
        clipped = np.clip(command, b601_ik.LIMITS[:, 0], b601_ik.LIMITS[:, 1])
        if not np.allclose(clipped, command, atol=1e-9):
            logging.warning("pose %d is at a joint limit: %.0f mrad of sag cannot be "
                            "compensated", index + 1,
                            1000.0 * float(np.max(np.abs(command - clipped))))
        commands.append(clipped)
        applied.append(round(1000.0 * float(np.max(np.abs(clipped - target))), 1))

    chain = [q_from[:6]] + commands
    # P1-13: Re-verify path clearance on the final sag-compensated command chain too!
    for index, (start, end) in enumerate(zip(chain, chain[1:]), start=1):
        if not sweep.path_safe(start, end):
            raise GatewayError(
                "leg %d of the sag-compensated move dips within a link radius of the worktop; "
                "move the arm clear first" % index, 422)

    wanted = [sweep.seconds_for(start, end) for start, end in zip(chain, chain[1:])]
    given = body.get("seconds")
    if unparked and isinstance(given, (list, tuple)):
        given = [wanted[0]] + list(given)
    if given is None:
        seconds = list(wanted)
    elif isinstance(given, (list, tuple)):
        if len(given) != len(wanted):
            raise GatewayError("'seconds' must be one per leg (%d, got %d)"
                               % (len(wanted), len(given)))
        parsed_given = []
        for idx, gv in enumerate(given):
            if isinstance(gv, bool) or not isinstance(gv, (int, float)) or not math.isfinite(float(gv)):
                raise GatewayError("'seconds[%d]' must be a finite number" % idx, 400)
            parsed_given.append(float(gv))
        seconds = [max(value, parsed_given[index]) for index, value in enumerate(wanted)]
    else:
        if isinstance(given, bool) or not isinstance(given, (int, float)) or not math.isfinite(float(gv := given)):
            raise GatewayError("'seconds' must be a finite number", 400)
        seconds = [max(value, float(gv)) for value in wanted]
    seconds = [max(sweep.MIN_SECONDS, min(sweep.MAX_SECONDS, value)) for value in seconds]
    limits = [[float(lo), float(hi)] for lo, hi in b601_ik.LIMITS] + [[-0.1, 5.0]]
    points = [np.append(pose, gripper) for pose in chain]
    try:
        if len(targets) == 1:
            trajectory = traj.joint_move(q_from, points[-1], seconds[0], limits=limits,
                                         hold_s=hold,
                                         label="calibration move to [%s]"
                                               % ", ".join("%+.2f" % v for v in targets[0]))
        else:
            trajectory = traj.joint_sequence(points, seconds, hold_s=hold, limits=limits,
                                             label="%d poses, one pass" % len(targets))
    except ValueError as error:
        raise GatewayError(str(error), 422) from error

    trajectory["arm_id"] = arm_lock_id
    trajectory["arm_kind"] = "b601"
    trajectory["stop_epoch"] = start_epoch
    mark_plan_arm(move_id, arm_lock_id)
    mark_plan_epoch(move_id, start_epoch)
    raw = json.dumps(trajectory, separators=(",", ":"))
    out_dir = cfg("OUT_DIR")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("%s.json" % move_id)
    path.write_text(raw, encoding="utf-8")
    location, size = str(path), path.stat().st_size
    if dry_run:
        return {"ok": True, "id": move_id, "arm": arm_lock_id, "dry_run": True, "path": location,
                "bytes": size, "poses": len(targets),
                "seconds": [round(float(value), 3) for value in seconds], "hold": hold,
                "waypoints": len(trajectory["waypoints"]),
                "duration_s": trajectory.get("duration_s")}
    if shadow:
        audit = _audit_plan_for_shadow(trajectory)
        return {
            "ok": True,
            "id": move_id,
            "arm": arm_lock_id,
            "executed": False,
            "shadow": True,
            "stopped": False,
            "path": location,
            "bytes": size,
            "poses": len(targets),
            "waypoints": len(trajectory["waypoints"]),
            "duration_s": trajectory.get("duration_s"),
            "audit": audit,
            "log": "shadow mode: move trajectory audited without commanding the arm",
        }

    query = urllib.parse.urlencode({
        "kp": str(body.get("kp") or kp_default),
        "kd": str(body.get("kd") or kd_default),
    })
    total = sum(seconds) + hold * len(targets)
    with acquire_arm_locks([arm_lock_id]):
        _check_edge_can_up(arm=arm_lock_id)
        check_stop_epoch(start_epoch, context="move %s" % move_id)
        if not try_consume_plan(move_id):
            raise GatewayError("move %s has already been executed; plan again" % move_id, 409)
        status, payload = _call_edge_request(
            "POST", "/play?" + query, body=trajectory,
            timeout=max(play_timeout, 4.0 * total), arm=arm_lock_id
        )
    payload = _check_move_play_result(move_id, status, payload)

    logging.info("moved through %d pose(s), %.1f s of motion, held %.1f s each, "
                 "sag compensation %s mrad", len(targets), sum(seconds), hold, applied)
    telemetry = payload.get("telemetry")
    save_telemetry(move_id, telemetry)
    post_pose = call_dump(arm=arm_lock_id) if arm_lock_id != "b601" else call_dump()
    answer = {"ok": True, "id": move_id, "arm": arm_lock_id, "seconds": round(sum(seconds), 2), "hold": hold,
              "poses": len(targets), "sag_mrad": applied, "pose": post_pose}
    if telemetry is not None:
        answer["telemetry"] = telemetry
        gs = summarize_grasp_telemetry(telemetry)
        if gs is not None:
            answer["grasp_summary"] = gs
    return answer


def home_arm_request(body):
    """Plan (and optionally execute) a safe lift-then-fold return-home move for SO-101."""
    if not isinstance(body, dict):
        raise GatewayError("body must be a JSON object", 400)
    dry_run = parse_optional_bool(body, "dry_run", default=False)
    plan_only = parse_optional_bool(body, "plan_only", default=False)
    shadow = parse_shadow_flag(body)
    has_pose_override = (
        body.get("pose") is not None
        or body.get("base_pose") is not None
        or (
            isinstance(body.get("partner_static_q"), dict)
            and bool(body["partner_static_q"].get("base_poses"))
        )
    )
    if has_pose_override and not (dry_run or plan_only or shadow):
        raise GatewayError(
            "'pose' / 'base_pose' / 'base_poses' override is only allowed for dry-run homing (dry_run=true)",
            409,
        )

    execute_flag = cfg("EXECUTE")
    if not (dry_run or plan_only or shadow) and not execute_flag:
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)

    start_epoch = get_stop_epoch()
    req_epoch = body.get("stop_epoch")
    if req_epoch is not None:
        if isinstance(req_epoch, bool) or not isinstance(req_epoch, int):
            raise GatewayError("'stop_epoch' must be an integer", 400)
        check_stop_epoch(req_epoch, context="home")

    arm_id = str(body.get("arm") or "so101").strip().lower()
    spec = get_arm_spec(arm_id)
    if spec.kind != "so101":
        raise GatewayError(
            "POST /home is currently implemented for SO-101 arms (B601 returns home automatically at end of /play)",
            400,
        )
    started = time.time()
    mirror = current_pg_mirror()
    pg_home_res = None
    if mirror is not None and hasattr(mirror.store, "plan_so101_home_one"):
        try:
            pose = body.get("pose")
            if pose is None:
                pose = multi_arm.dump_arm_pose(spec)
            opts = dict(body.get("options")) if isinstance(body.get("options"), dict) else {}
            if body.get("home_q") is not None and "home_q" not in opts:
                opts["home_q"] = body["home_q"]
            if body.get("start_delay_s") is not None and "start_delay_s" not in opts:
                opts["start_delay_s"] = body["start_delay_s"]
            pg_home_res = mirror.store.plan_so101_home_one(cfg("PG_WORKSPACE"), pose, opts, spec.arm_id)
        except Exception as error:
            if _is_db_outage(error):
                raise GatewayError(str(error), 503) from error
            raise GatewayError(str(error), 422) from error
    if isinstance(pg_home_res, dict) and pg_home_res.get("plan_id"):
        payload = pg_home_res["payload"]
        summary = dict(pg_home_res["summary"])
        plan_id = pg_home_res["plan_id"]
        try:
            inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
        except GatewayError:
            mark_plan_rejected(plan_id)
            raise
        payload["stop_epoch"] = start_epoch
        mark_plan_epoch(plan_id, start_epoch)
        if has_pose_override:
            payload["dry_run_only"] = True
            mark_plan_dry_run_only(plan_id)
        if inter_arm is not None and isinstance(body.get("partner_static_q"), dict):
            remember_plan_partner_spec(plan_id, body["partner_static_q"])
        summary["compute_s"] = round(time.time() - started, 3)
        location, size = "pg:evidence.plan/%s" % plan_id, 0
    else:
        try:
            payload, summary = multi_arm.plan_so101_home_request(body, spec)
        except (ValueError, RuntimeError) as error:
            raise GatewayError(str(error), 422) from error
        inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
        plan_id = new_id()
        payload["stop_epoch"] = start_epoch
        mark_plan_epoch(plan_id, start_epoch)
        if has_pose_override:
            payload["dry_run_only"] = True
            mark_plan_dry_run_only(plan_id)
        if inter_arm is not None and isinstance(body.get("partner_static_q"), dict):
            remember_plan_partner_spec(plan_id, body["partner_static_q"])
        summary["compute_s"] = round(time.time() - started, 3)
        location, size = _save_plan_payload(plan_id, spec.arm_id, payload, summary)

    if dry_run or plan_only:
        resp = {
            "ok": True,
            "id": plan_id,
            "arm": spec.arm_id,
            "dry_run": True,
            "path": location,
            "bytes": size,
            "summary": summary,
            "execute": execute_flag,
        }
        if has_pose_override:
            resp["dry_run_only"] = True
        if inter_arm is not None:
            resp["inter_arm"] = inter_arm
        return resp

    if shadow:
        audit = _audit_plan_for_shadow(payload)
        resp = {
            "ok": True,
            "id": plan_id,
            "arm": spec.arm_id,
            "executed": False,
            "shadow": True,
            "stopped": False,
            "path": location,
            "summary": summary,
            "audit": audit,
            "log": "shadow mode: home trajectory audited without commanding the arm",
        }
        if inter_arm is not None:
            resp["inter_arm"] = inter_arm
        return resp

    arms_to_lock = [spec.arm_id]
    if isinstance(body.get("partner_static_q"), dict) and body["partner_static_q"].get("arm"):
        p_arm = str(body["partner_static_q"]["arm"]).strip()
        if p_arm and p_arm != spec.arm_id:
            arms_to_lock.append(p_arm)

    home_fast = parse_optional_bool(body, "fast", default=False)
    home_speed = parse_optional_speed(body, "speed")
    exec_body = {"id": plan_id, "arm": spec.arm_id, "stop_epoch": start_epoch}
    if home_fast:
        exec_body["fast"] = True
    if home_speed is not None:
        exec_body["speed"] = home_speed
    call_exec = getattr(facade(), "execute_one", execute_one)
    with acquire_arm_locks(arms_to_lock):
        check_stop_epoch(start_epoch, context="home %s" % spec.arm_id)
        answer = call_exec(exec_body)
    answer["arm"] = spec.arm_id
    answer["summary"] = summary
    if inter_arm is not None:
        answer["inter_arm"] = inter_arm
    return answer
