#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-loop incremental uncapping probe for B601-RS (+ optional SO-101 clamp).

Determines the number of turns required to uncap an arbitrary screw-cap container
experimentally—and detects cap detachment online—without hardcoding a turn count:

Each cycle (bounded by `max_turns`):
  1. Plans a single-stroke top-down `action="twist"` (+step_deg) with:
     - compact `twist_open_width_mm` (default 55 mm) so fin-ray tips stay clear
       of a partner arm's wrist camera,
     - axial climb lead (`twist_lift_mm = pitch_mm_per_rev * |step_deg| / 360`),
     - bounded closed-jaw probe lift (`twist_probe_lift_mm`, default 12 mm) +
       0.40 s stationary hold, followed by safe release before vertical retract.
  2. Runs full inter-arm collision verification (`partner_static_q`) when a
     partner arm pose is known.
  3. Executes B601 with an explicit force profile / torque ceiling (default
     `standard` = 2.2 Nm, with T0 adaptive deformation cap & slip escalation)
     while optionally polling SO-101's holding `load_pct`.
  4. Classifies detachment from four corroborated signals:
     - B601 lifting-joint torque residual delta (`j2..j5`) vs pre-twist baseline,
     - B601 arm following-error delta (`j1..j6`) during the probe lift/hold,
     - SO-101 holding load delta (`load_pct`) during the probe lift/hold,
     - Motor-7 jaw retention during the lifted hold (prevents false-positive
       "detached" when jaws slip off a still-threaded cap).
  5. Stops immediately on detachment, fault/stop, or `max_turns` ceiling.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

import b601_ik


DEFAULT_STEP_DEG = 90.0
DEFAULT_MAX_TURNS = 3.0
DEFAULT_PITCH_MM_PER_REV = 2.5
DEFAULT_PROBE_LIFT_MM = 12.0
DEFAULT_TWIST_OPEN_WIDTH_MM = 55.0
DEFAULT_APPROACH_M = 0.06
DEFAULT_TIP_OFFSET_M = 0.165
DEFAULT_FORCE_PROFILE = "standard"


@dataclass(frozen=True)
class ProbeThresholds:
    lift_arm_tau_err_nm: float = 1.20
    lift_follow_err_rad: float = 0.06
    so101_load_delta_pct: float = 8.0
    cap_hold_min_torque_nm: float = 0.45
    cap_hold_min_jaw_rad: float = 0.15
    free_spin_tq6_nm: float = 0.12

    def as_dict(self) -> dict:
        return {
            "lift_arm_tau_err_nm": self.lift_arm_tau_err_nm,
            "lift_follow_err_rad": self.lift_follow_err_rad,
            "so101_load_delta_pct": self.so101_load_delta_pct,
            "cap_hold_min_torque_nm": self.cap_hold_min_torque_nm,
            "cap_hold_min_jaw_rad": self.cap_hold_min_jaw_rad,
            "free_spin_tq6_nm": self.free_spin_tq6_nm,
        }


def _finite_float(raw, name: str, lo: float, hi: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"'{name}' must be a finite number")
    val = float(raw)
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise ValueError(f"'{name}' must be in [{lo}, {hi}] (got {raw!r})")
    return val


def parse_thresholds(raw) -> ProbeThresholds:
    if raw is None:
        return ProbeThresholds()
    if not isinstance(raw, dict):
        raise ValueError("'thresholds' must be an object")
    defaults = ProbeThresholds()
    return ProbeThresholds(
        lift_arm_tau_err_nm=(
            _finite_float(raw["lift_arm_tau_err_nm"], "thresholds.lift_arm_tau_err_nm", 0.05, 10.0)
            if "lift_arm_tau_err_nm" in raw else defaults.lift_arm_tau_err_nm
        ),
        lift_follow_err_rad=(
            _finite_float(raw["lift_follow_err_rad"], "thresholds.lift_follow_err_rad", 0.005, 0.50)
            if "lift_follow_err_rad" in raw else defaults.lift_follow_err_rad
        ),
        so101_load_delta_pct=(
            _finite_float(raw["so101_load_delta_pct"], "thresholds.so101_load_delta_pct", 0.5, 80.0)
            if "so101_load_delta_pct" in raw else defaults.so101_load_delta_pct
        ),
        cap_hold_min_torque_nm=(
            _finite_float(raw["cap_hold_min_torque_nm"], "thresholds.cap_hold_min_torque_nm", 0.05, 5.0)
            if "cap_hold_min_torque_nm" in raw else defaults.cap_hold_min_torque_nm
        ),
        cap_hold_min_jaw_rad=(
            _finite_float(raw["cap_hold_min_jaw_rad"], "thresholds.cap_hold_min_jaw_rad", 0.02, 3.0)
            if "cap_hold_min_jaw_rad" in raw else defaults.cap_hold_min_jaw_rad
        ),
        free_spin_tq6_nm=(
            _finite_float(raw["free_spin_tq6_nm"], "thresholds.free_spin_tq6_nm", 0.01, 2.0)
            if "free_spin_tq6_nm" in raw else defaults.free_spin_tq6_nm
        ),
    )


def parse_probe_config(body: dict) -> dict:
    """Validate `/uncap_probe` request parameters fail-closed."""
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    raw_tip = body.get("tip")
    if not isinstance(raw_tip, list) or len(raw_tip) != 3:
        raise ValueError("'tip' must be a 3-element [x, y, z] list in metres")
    tip = []
    for idx, val in enumerate(raw_tip):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"'tip[{idx}]' must be a finite number")
        tip.append(float(val))

    tip_offset_m = _finite_float(
        body.get("tip_offset_m", DEFAULT_TIP_OFFSET_M), "tip_offset_m", 0.0, 0.35
    )
    raw_step = body.get("step_deg", DEFAULT_STEP_DEG)
    if isinstance(raw_step, bool) or not isinstance(raw_step, (int, float)) or not math.isfinite(float(raw_step)):
        raise ValueError("'step_deg' must be a finite number")
    step_deg = float(raw_step)
    if not (30.0 <= abs(step_deg) <= 180.0):
        raise ValueError(f"|'step_deg'| must be in [30, 180] deg (got {raw_step!r})")

    max_turns = _finite_float(body.get("max_turns", DEFAULT_MAX_TURNS), "max_turns", 0.25, 5.0)
    pitch_mm_per_rev = _finite_float(
        body.get("pitch_mm_per_rev", DEFAULT_PITCH_MM_PER_REV), "pitch_mm_per_rev", 0.0, 6.0
    )
    probe_lift_mm = _finite_float(
        body.get("probe_lift_mm", DEFAULT_PROBE_LIFT_MM), "probe_lift_mm", 5.0, 35.0
    )
    approach_m = _finite_float(body.get("approach", DEFAULT_APPROACH_M), "approach", 0.03, 0.15)

    close_width_mm = None
    if body.get("close_width_mm") is not None:
        close_width_mm = _finite_float(body["close_width_mm"], "close_width_mm", 0.0, 100.0)

    twist_open_width_mm = None
    if "twist_open_width_mm" in body:
        if body["twist_open_width_mm"] is not None:
            twist_open_width_mm = _finite_float(
                body["twist_open_width_mm"], "twist_open_width_mm", 10.0, 120.0
            )
    else:
        twist_open_width_mm = DEFAULT_TWIST_OPEN_WIDTH_MM

    yaw_deg = None
    if body.get("yaw_deg") is not None:
        yaw_deg = _finite_float(body["yaw_deg"], "yaw_deg", -360.0, 360.0)

    tool_axis = str(body.get("tool_axis") or "x+").strip()
    if tool_axis not in ("x+", "x-", "y+", "y-", "z+", "z-", "current"):
        raise ValueError(f"'tool_axis' is invalid: {tool_axis!r}")

    gripper_max_torque = None
    if body.get("gripper_max_torque") is not None:
        gripper_max_torque = _finite_float(body["gripper_max_torque"], "gripper_max_torque", 0.5, 6.0)
    gripper_force_profile = body.get("gripper_force_profile")
    if gripper_max_torque is None and gripper_force_profile is None:
        gripper_force_profile = DEFAULT_FORCE_PROFILE

    dry_run = bool(body.get("dry_run", False))
    monitor_partner = bool(body.get("monitor_partner", True))
    max_steps = max(1, min(30, int(math.ceil(max_turns * 360.0 / abs(step_deg)))))
    thresholds = parse_thresholds(body.get("thresholds"))

    return {
        "tip": tip,
        "tip_offset_m": tip_offset_m,
        "step_deg": step_deg,
        "max_turns": max_turns,
        "max_steps": max_steps,
        "pitch_mm_per_rev": pitch_mm_per_rev,
        "probe_lift_mm": probe_lift_mm,
        "approach_m": approach_m,
        "close_width_mm": close_width_mm,
        "twist_open_width_mm": twist_open_width_mm,
        "yaw_deg": yaw_deg,
        "tool_axis": tool_axis,
        "gripper_force_profile": gripper_force_profile,
        "gripper_max_torque": gripper_max_torque,
        "kp": body.get("kp"),
        "kd": body.get("kd"),
        "options": dict(body.get("options") or {}),
        "partner_static_q": body.get("partner_static_q"),
        "pose": body.get("pose"),
        "dry_run": dry_run,
        "monitor_partner": monitor_partner,
        "thresholds": thresholds,
    }


def extract_twist_probe_windows(trajectory: dict) -> dict:
    """Derive closed-jaw pre-twist, twist-stroke, and probe-lift/hold windows from waypoints.

    Works identically for trajectories produced by Postgres `rebot_kinematics` (`plan.rs`)
    and offline Python `plan_to_target.py`.
    """
    wps = trajectory.get("waypoints") or []
    if len(wps) < 5:
        raise ValueError("trajectory has too few waypoints to extract twist/probe windows")

    ts = np.array([float(wp["t"]) for wp in wps], dtype=float)
    qs = np.array([wp["q"][:7] for wp in wps], dtype=float)
    q7 = qs[:, 6]
    q7_min = float(np.min(q7))
    closed_mask = q7 <= (q7_min + 0.08)
    closed_idx = np.flatnonzero(closed_mask)
    if closed_idx.size < 4:
        raise ValueError("trajectory has no closed-gripper twist/probe interval")

    # Take the longest contiguous closed-gripper interval.
    splits = np.where(np.diff(closed_idx) > 1)[0] + 1
    runs = np.split(closed_idx, splits)
    best_run = max(runs, key=lambda r: float(ts[r[-1]] - ts[r[0]]))
    c0, c1 = int(best_run[0]), int(best_run[-1])

    # Inside [c0..c1], locate the j6 twist stroke (where |dq6/dt| is active).
    q6_seg = qs[c0:c1 + 1, 5]
    dq6 = np.abs(np.diff(q6_seg))
    moving_j6 = np.flatnonzero(dq6 > 1e-3)
    if moving_j6.size == 0:
        raise ValueError("trajectory has no j6 twist motion inside the closed-gripper interval")
    tw0 = c0 + int(moving_j6[0])
    tw1 = c0 + int(moving_j6[-1]) + 1

    # Pre-twist stationary window: closed-jaw settle before twist starts.
    pre0 = c0
    pre1 = max(c0, tw0)

    # Probe-lift window: after twist ends (`tw1`) up to end of closed interval (`c1`),
    # where tip z rises via arm joints q[0..5].
    z_tw_end = float(b601_ik.forward(qs[tw1, :6])[2, 3])
    z_after = np.array(
        [float(b601_ik.forward(qs[i, :6])[2, 3]) for i in range(tw1, c1 + 1)],
        dtype=float,
    )
    dz_after = z_after - z_tw_end
    peak_dz_m = float(np.max(dz_after)) if dz_after.size else 0.0
    lifted = np.flatnonzero(dz_after >= max(0.002, 0.25 * peak_dz_m))
    if peak_dz_m < 0.003 or lifted.size == 0:
        raise ValueError(
            f"trajectory has no closed-jaw probe lift after twist (peak dz={peak_dz_m * 1000.0:.1f} mm)"
        )
    pr0 = tw1 + int(lifted[0])
    pr1 = c1

    # Stationary probe hold at the top of the lift (>= 90% of peak lift).
    at_top = np.flatnonzero(dz_after >= (0.90 * peak_dz_m))
    hl0 = tw1 + int(at_top[0]) if at_top.size else pr0
    hl1 = c1

    return {
        "closed": [round(float(ts[c0]), 3), round(float(ts[c1]), 3)],
        "pre_twist": [round(float(ts[pre0]), 3), round(float(ts[pre1]), 3)],
        "twist": [round(float(ts[tw0]), 3), round(float(ts[tw1]), 3)],
        "probe_lift": [round(float(ts[pr0]), 3), round(float(ts[pr1]), 3)],
        "probe_hold": [round(float(ts[hl0]), 3), round(float(ts[hl1]), 3)],
        "probe_lift_mm": round(peak_dz_m * 1000.0, 2),
    }


def _interp_cmd_tau(wps: list[dict], t_s: float) -> np.ndarray | None:
    """Linearly interpolate planned feedforward `tau` at time `t_s`, if present."""
    if not wps or wps[0].get("tau") is None:
        return None
    if t_s <= float(wps[0]["t"]):
        return np.asarray(wps[0]["tau"][:7], dtype=float)
    if t_s >= float(wps[-1]["t"]):
        return np.asarray(wps[-1]["tau"][:7], dtype=float)
    lo, hi = 0, len(wps) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if float(wps[mid]["t"]) <= t_s:
            lo = mid
        else:
            hi = mid
    t0, t1 = float(wps[lo]["t"]), float(wps[hi]["t"])
    alpha = 0.0 if t1 <= t0 else (t_s - t0) / (t1 - t0)
    tau0 = np.asarray(wps[lo]["tau"][:7], dtype=float)
    tau1 = np.asarray(wps[hi]["tau"][:7], dtype=float)
    return tau0 + alpha * (tau1 - tau0)


def evaluate_uncap_cycle(
    trajectory: dict,
    telemetry: dict | None,
    *,
    windows: dict | None = None,
    so101_baseline_loads: list[float] | None = None,
    so101_probe_samples: list[dict] | None = None,
    thresholds: ProbeThresholds | None = None,
) -> dict:
    """Classify one twist+probe cycle as `detached` or `still_threaded_*` from telemetry."""
    thresh = thresholds or ProbeThresholds()
    win = windows or extract_twist_probe_windows(trajectory)
    wps = trajectory.get("waypoints") or []
    samples = (telemetry or {}).get("samples") or []
    if not samples:
        return {
            "detached": False,
            "verdict": "inconclusive_no_telemetry",
            "reason": "edge returned no telemetry samples",
            "windows": win,
        }

    def in_win(w_key: str) -> list[dict]:
        t0, t1 = win[w_key]
        return [s for s in samples if t0 <= float(s.get("t", -1.0)) <= t1]

    pre_s = in_win("pre_twist")
    tw_s = in_win("twist")
    lift_s = in_win("probe_lift")
    hold_s = in_win("probe_hold") or lift_s

    # 1. Twist torque (`j6` index 5) during twist stroke.
    tw_tq6 = [abs(float(s["tau"][5])) for s in tw_s if isinstance(s.get("tau"), list) and len(s["tau"]) >= 6]
    twist_tq6_peak = round(max(tw_tq6), 3) if tw_tq6 else None
    twist_tq6_mean = round(float(np.mean(tw_tq6)), 3) if tw_tq6 else None

    # 2. Baseline stationary gravity-model torque residual and following error on j1..j6
    #    during the pre-twist settle window (cancels static URDF/friction bias!).
    lift_joints = (1, 2, 3, 4)  # j2, j3, j4, j5 carry vertical lift load
    base_tau_res = np.zeros(6, dtype=float)
    base_follow = np.zeros(6, dtype=float)
    if pre_s:
        tau_rows = []
        ferr_rows = []
        for s in pre_s:
            cmd = s.get("cmd")
            meas = s.get("meas")
            tau = s.get("tau")
            if isinstance(cmd, list) and isinstance(meas, list) and len(cmd) >= 6 and len(meas) >= 6:
                ferr_rows.append(np.abs(np.asarray(meas[:6], dtype=float) - np.asarray(cmd[:6], dtype=float)))
            if isinstance(tau, list) and len(tau) >= 6:
                tau_cmd = _interp_cmd_tau(wps, float(s["t"]))
                ref = tau_cmd[:6] if tau_cmd is not None else np.zeros(6, dtype=float)
                tau_rows.append(np.abs(np.asarray(tau[:6], dtype=float) - ref))
        if tau_rows:
            base_tau_res = np.median(np.vstack(tau_rows), axis=0)
        if ferr_rows:
            base_follow = np.median(np.vstack(ferr_rows), axis=0)

    # 3. Excess arm torque residual and following error during probe lift + hold.
    lift_tau_deltas = []
    lift_ferr_deltas = []
    for s in lift_s:
        cmd = s.get("cmd")
        meas = s.get("meas")
        tau = s.get("tau")
        if isinstance(cmd, list) and isinstance(meas, list) and len(cmd) >= 6 and len(meas) >= 6:
            ferr = np.abs(np.asarray(meas[:6], dtype=float) - np.asarray(cmd[:6], dtype=float))
            lift_ferr_deltas.append(float(np.max(np.maximum(0.0, ferr - base_follow))))
        if isinstance(tau, list) and len(tau) >= 6:
            tau_cmd = _interp_cmd_tau(wps, float(s["t"]))
            ref = tau_cmd[:6] if tau_cmd is not None else np.zeros(6, dtype=float)
            res = np.abs(np.asarray(tau[:6], dtype=float) - ref)
            lift_tau_deltas.append(float(np.max(np.maximum(0.0, res[list(lift_joints)] - base_tau_res[list(lift_joints)]))))

    lift_arm_tau_err = round(max(lift_tau_deltas), 3) if lift_tau_deltas else 0.0
    lift_follow_err = round(max(lift_ferr_deltas), 4) if lift_ferr_deltas else 0.0

    # 4. Motor-7 jaw retention during the lifted probe hold: confirms the cap
    #    actually rode upward with the gripper instead of slipping out.
    hold_j7_meas = [
        float(s["meas"][6]) for s in hold_s
        if isinstance(s.get("meas"), list) and len(s["meas"]) >= 7
    ]
    # Closing motor 7 moves toward 0, so holding an object yields negative tau[6].
    hold_j7_close_tq = [
        max(0.0, -float(s["tau"][6])) for s in hold_s
        if isinstance(s.get("tau"), list) and len(s["tau"]) >= 7
    ]
    j7_hold_meas = round(float(np.median(hold_j7_meas)), 3) if hold_j7_meas else None
    j7_hold_tq = round(float(np.median(hold_j7_close_tq)), 3) if hold_j7_close_tq else None

    grasp_slips = (telemetry or {}).get("grasp_slips") or []
    probe_t0, probe_t1 = win["probe_lift"]
    had_probe_slip = any(
        probe_t0 <= float(ev.get("t", -1.0)) <= probe_t1
        for ev in grasp_slips if isinstance(ev, dict)
    )
    cap_held = (
        j7_hold_meas is not None
        and j7_hold_meas >= thresh.cap_hold_min_jaw_rad
        and (j7_hold_tq is None or j7_hold_tq >= thresh.cap_hold_min_torque_nm)
        and not had_probe_slip
    )

    # 5. Optional SO-101 partner holding-load delta during probe lift/hold.
    so101_delta = None
    started_at_ms = (telemetry or {}).get("started_at_ms")
    if so101_baseline_loads and so101_probe_samples:
        base_abs = np.abs(np.asarray(so101_baseline_loads, dtype=float))
        deltas = []
        for snap in so101_probe_samples:
            loads = snap.get("load_pct")
            if not isinstance(loads, list) or len(loads) != base_abs.size:
                continue
            t_snap = snap.get("t")
            if started_at_ms is not None and snap.get("wall_ms") is not None:
                t_snap = (float(snap["wall_ms"]) - float(started_at_ms)) * 0.001
            if t_snap is not None and not (probe_t0 - 0.35 <= float(t_snap) <= probe_t1 + 0.35):
                continue
            cur_abs = np.abs(np.asarray(loads, dtype=float))
            deltas.append(float(np.max(np.maximum(0.0, cur_abs - base_abs))))
        if deltas:
            so101_delta = round(max(deltas), 2)

    resisted_b601 = (
        lift_arm_tau_err > thresh.lift_arm_tau_err_nm
        or lift_follow_err > thresh.lift_follow_err_rad
    )
    resisted_so101 = (
        so101_delta is not None and so101_delta > thresh.so101_load_delta_pct
    )
    free_spin = (twist_tq6_mean is not None and twist_tq6_mean <= thresh.free_spin_tq6_nm)

    reasons = []
    if lift_arm_tau_err > thresh.lift_arm_tau_err_nm:
        reasons.append(f"b601 lift tau delta {lift_arm_tau_err:.2f} > {thresh.lift_arm_tau_err_nm:.2f} Nm")
    if lift_follow_err > thresh.lift_follow_err_rad:
        reasons.append(f"b601 lift follow error {lift_follow_err:.3f} > {thresh.lift_follow_err_rad:.3f} rad")
    if resisted_so101:
        reasons.append(f"so101 load delta {so101_delta:.1f}% > {thresh.so101_load_delta_pct:.1f}%")

    if resisted_b601 or resisted_so101:
        detached = False
        verdict = "still_threaded_resistance"
        reason = "; ".join(reasons)
    elif not cap_held:
        detached = False
        verdict = "still_threaded_jaw_slip"
        reason = (
            f"cap did not stay held during probe lift (j7_meas={j7_hold_meas} rad, "
            f"j7_tq={j7_hold_tq} Nm, slip={had_probe_slip})"
        )
    else:
        detached = True
        verdict = "detached"
        reason = (
            f"clean {win['probe_lift_mm']:.1f} mm lift with cap held "
            f"(tau_delta={lift_arm_tau_err:.2f} Nm, follow_delta={lift_follow_err:.3f} rad"
            + (f", so101_delta={so101_delta:.1f}%" if so101_delta is not None else "")
            + ")"
        )

    return {
        "detached": detached,
        "verdict": verdict,
        "reason": reason,
        "twist_tq6_peak_nm": twist_tq6_peak,
        "twist_tq6_mean_nm": twist_tq6_mean,
        "free_spin_tq6": free_spin,
        "lift_arm_tau_err_nm": lift_arm_tau_err,
        "lift_follow_err_rad": lift_follow_err,
        "so101_load_delta_pct": so101_delta,
        "j7_hold_meas_rad": j7_hold_meas,
        "j7_hold_torque_nm": j7_hold_tq,
        "cap_held_in_lift": cap_held,
        "windows": win,
    }


def _poll_partner_loads(
    read_partner_pose: Callable[[], dict],
    stop_event: threading.Event,
    t0: float,
    out_samples: list[dict],
    interval_s: float = 0.20,
) -> None:
    while not stop_event.is_set():
        try:
            pose = read_partner_pose()
            loads = pose.get("load_pct")
            if isinstance(loads, list):
                out_samples.append({
                    "t": round(time.monotonic() - t0, 3),
                    "wall_ms": int(time.time() * 1000),
                    "load_pct": [float(v) for v in loads],
                })
        except Exception as exc:  # noqa: BLE001
            logging.debug("SO-101 probe load poll failed: %s", exc)
        stop_event.wait(interval_s)


def run_uncap_probe(
    body: dict,
    *,
    plan_fn: Callable[[dict], dict],
    load_traj_fn: Callable[[str], dict],
    execute_fn: Callable[[dict], dict],
    read_partner_pose_fn: Callable[[], dict] | None = None,
    execute_enabled: bool = True,
) -> dict:
    """Run the bounded incremental twist + gentle lift-probe loop."""
    cfg = parse_probe_config(body)
    if not cfg["dry_run"] and not execute_enabled:
        raise PermissionError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)")

    partner_static_q = cfg["partner_static_q"]
    so101_baseline_loads = None
    if cfg["monitor_partner"] and read_partner_pose_fn is not None:
        try:
            partner_pose = read_partner_pose_fn()
            if isinstance(partner_pose.get("load_pct"), list):
                so101_baseline_loads = [float(v) for v in partner_pose["load_pct"]]
            if partner_static_q is None and isinstance(partner_pose.get("q"), list) and len(partner_pose["q"]) == 6:
                partner_static_q = {"arm": "so101", "q": [float(v) for v in partner_pose["q"]]}
        except Exception as exc:  # noqa: BLE001
            logging.warning("uncap_probe: could not read partner baseline pose: %s", exc)

    step_deg = cfg["step_deg"]
    step_climb_mm = cfg["pitch_mm_per_rev"] * (abs(step_deg) / 360.0)
    cycles: list[dict] = []
    cumulative_deg = 0.0
    detached = False
    aborted = False
    abort_reason = None

    for cycle_idx in range(1, cfg["max_steps"] + 1):
        z_start_m = cfg["tip"][2] + (step_climb_mm * (cycle_idx - 1)) * 0.001
        target = {
            "tip": [cfg["tip"][0], cfg["tip"][1], round(z_start_m, 5)],
            "action": "twist",
            "twist_deg": step_deg,
            "twist_step_deg": abs(step_deg),
            "twist_lift_mm": round(step_climb_mm, 2),
            "twist_probe_lift_mm": cfg["probe_lift_mm"],
            "twist_release": True,
        }
        if cfg["twist_open_width_mm"] is not None:
            target["twist_open_width_mm"] = cfg["twist_open_width_mm"]
        if cfg["close_width_mm"] is not None:
            target["close_width_mm"] = cfg["close_width_mm"]
        if cfg["yaw_deg"] is not None:
            target["yaw_deg"] = cfg["yaw_deg"]

        opts = dict(cfg["options"])
        opts.setdefault("tool_axis", cfg["tool_axis"])
        opts.setdefault("approach", cfg["approach_m"])
        plan_req = {
            "targets": [target],
            "tip_offset_m": cfg["tip_offset_m"],
            "gripper": "alternate",
            "options": opts,
        }
        if cfg["kp"] is not None:
            plan_req["kp"] = cfg["kp"]
        if cfg["pose"] is not None:
            plan_req["pose"] = cfg["pose"]
        if partner_static_q is not None:
            plan_req["partner_static_q"] = partner_static_q

        planned = plan_fn(plan_req)
        plan_id = planned["id"]
        traj_doc = load_traj_fn(plan_id)
        windows = extract_twist_probe_windows(traj_doc)

        if cfg["dry_run"]:
            return {
                "ok": True,
                "dry_run": True,
                "step_deg": step_deg,
                "max_turns": cfg["max_turns"],
                "max_steps": cfg["max_steps"],
                "step_climb_mm": round(step_climb_mm, 2),
                "probe_lift_mm": cfg["probe_lift_mm"],
                "plan_id": plan_id,
                "windows": windows,
                "thresholds": cfg["thresholds"].as_dict(),
                "inter_arm": planned.get("inter_arm"),
                "partner_monitored": so101_baseline_loads is not None,
            }

        exec_req = {"id": plan_id}
        if cfg["kp"] is not None:
            exec_req["kp"] = cfg["kp"]
        if cfg["kd"] is not None:
            exec_req["kd"] = cfg["kd"]
        if cfg["gripper_max_torque"] is not None:
            exec_req["gripper_max_torque"] = cfg["gripper_max_torque"]
        elif cfg["gripper_force_profile"] is not None:
            exec_req["gripper_force_profile"] = cfg["gripper_force_profile"]

        partner_samples: list[dict] = []
        poll_stop = threading.Event()
        poll_thread = None
        if cfg["monitor_partner"] and read_partner_pose_fn is not None and so101_baseline_loads is not None:
            poll_thread = threading.Thread(
                target=_poll_partner_loads,
                args=(read_partner_pose_fn, poll_stop, time.monotonic(), partner_samples),
                daemon=True,
            )
            poll_thread.start()
        try:
            exec_res = execute_fn(exec_req)
        finally:
            if poll_thread is not None:
                poll_stop.set()
                poll_thread.join(timeout=2.0)

        cumulative_deg += step_deg
        if not exec_res.get("ok") or exec_res.get("stopped") or exec_res.get("grasp_missed"):
            aborted = True
            abort_reason = str(
                exec_res.get("error")
                or ("grasp missed" if exec_res.get("grasp_missed") else "execution stopped/failed")
            )
            cycles.append({
                "cycle": cycle_idx,
                "plan_id": plan_id,
                "z_start_m": round(z_start_m, 5),
                "cumulative_deg": round(cumulative_deg, 1),
                "detached": False,
                "verdict": "aborted",
                "reason": abort_reason,
                "stopped": bool(exec_res.get("stopped")),
                "grasp_missed": bool(exec_res.get("grasp_missed")),
            })
            break

        eval_res = evaluate_uncap_cycle(
            traj_doc,
            exec_res.get("telemetry"),
            windows=windows,
            so101_baseline_loads=so101_baseline_loads,
            so101_probe_samples=partner_samples,
            thresholds=cfg["thresholds"],
        )
        cycle_entry = {
            "cycle": cycle_idx,
            "plan_id": plan_id,
            "z_start_m": round(z_start_m, 5),
            "cumulative_deg": round(cumulative_deg, 1),
            **eval_res,
        }
        cycles.append(cycle_entry)
        if eval_res["detached"]:
            detached = True
            break

    return {
        "ok": not aborted,
        "detached": detached,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "cycles_completed": len(cycles),
        "cumulative_deg": round(cumulative_deg, 1),
        "uncap_turns": round(abs(cumulative_deg) / 360.0, 3) if detached else None,
        "max_turns": cfg["max_turns"],
        "step_deg": step_deg,
        "probe_lift_mm": cfg["probe_lift_mm"],
        "thresholds": cfg["thresholds"].as_dict(),
        "cycles": cycles,
    }
