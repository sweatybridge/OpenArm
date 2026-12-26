#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure closed-jaw lift-probe window extraction and telemetry classifier.

Used automatically by `planner_server.execute_one()` whenever a trajectory
contains a closed-jaw lift probe (e.g., `action="twist"` with
`twist_probe_lift_mm > 0`). Keeping this module pure and single-stroke lets
the `/live` chat agent or any external MCP harness orchestrate incremental
probing one stroke at a time—preserving `state.busy`/E-Stop, visual
`capture_view()` checks between strokes, and `world.object_priors` caching.

Classifies detachment fail-closed from four corroborated signals:
  1. B601 lifting-joint torque residual delta (`j2..j5`) vs pre-twist baseline,
  2. B601 arm following-error delta (`j1..j6`) during the probe lift/hold,
  3. Optional SO-101 holding load delta (`load_pct`) during the probe lift/hold,
  4. Motor-7 jaw retention during the lifted hold (prevents false-positive
     `detached=True` when jaws slip off a still-threaded cap or telemetry is missing).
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


def extract_twist_probe_windows(trajectory: dict) -> dict:
    """Derive closed-jaw pre-twist, twist-stroke, and probe-lift/hold windows from waypoints.

    Raises ValueError if the trajectory does not contain a closed-jaw probe lift
    (e.g., regular non-probe pick/place or twist with twist_probe_lift_mm=0).
    """
    wps = trajectory.get("waypoints") or []
    if len(wps) < 5:
        raise ValueError("trajectory has too few waypoints to extract twist/probe windows")
    if len(wps[0].get("q") or []) < 7:
        raise ValueError("trajectory has fewer than 7 joints")

    ts = np.array([float(wp["t"]) for wp in wps], dtype=float)
    qs = np.array([wp["q"][:7] for wp in wps], dtype=float)
    q7 = qs[:, 6]
    q7_min = float(np.min(q7))
    q7_max = float(np.max(q7))
    if (q7_max - q7_min) < 0.15:
        raise ValueError("trajectory has no gripper open/close transition")

    closed_mask = q7 <= (q7_min + 0.08)
    closed_idx = np.flatnonzero(closed_mask)
    if closed_idx.size < 4:
        raise ValueError("trajectory has no closed-gripper twist/probe interval")

    # Take the longest contiguous closed-gripper interval.
    splits = np.where(np.diff(closed_idx) > 1)[0] + 1
    runs = np.split(closed_idx, splits)
    best_run = max(runs, key=lambda r: float(ts[r[-1]] - ts[r[0]]))
    c0, c1 = int(best_run[0]), int(best_run[-1])

    # Inside [c0..c1], locate the j6 twist stroke (where |dq6| is active).
    q6_seg = qs[c0:c1 + 1, 5]
    dq6 = np.abs(np.diff(q6_seg))
    moving_j6 = np.flatnonzero(dq6 > 1e-3)
    if moving_j6.size == 0:
        raise ValueError("trajectory has no j6 twist motion inside the closed-gripper interval")
    tw0 = c0 + int(moving_j6[0])
    tw1 = c0 + int(moving_j6[-1]) + 1

    # Must reopen after the closed-jaw probe (distinguishes a bounded probe lift
    # from a full twist_release=False carry/retract).
    if c1 >= len(wps) - 1 or float(np.max(q7[c1 + 1:])) <= q7_min + 0.15:
        raise ValueError("trajectory does not release after closed-jaw lift (not a bounded probe)")

    pre0 = c0
    pre1 = max(c0, tw0)

    # Probe-lift window: after twist ends (`tw1`) up to end of closed interval (`c1`),
    # where tip z rises via arm joints q[0..5] by [3 mm, 40 mm].
    z_tw_end = float(b601_ik.forward(qs[tw1, :6])[2, 3])
    z_after = np.array(
        [float(b601_ik.forward(qs[i, :6])[2, 3]) for i in range(tw1, c1 + 1)],
        dtype=float,
    )
    dz_after = z_after - z_tw_end
    peak_dz_m = float(np.max(dz_after)) if dz_after.size else 0.0
    lifted = np.flatnonzero(dz_after >= max(0.002, 0.25 * peak_dz_m))
    if peak_dz_m < 0.003 or peak_dz_m > 0.045 or lifted.size == 0:
        raise ValueError(
            f"trajectory has no bounded closed-jaw probe lift after twist (peak dz={peak_dz_m * 1000.0:.1f} mm)"
        )
    pr0 = tw1 + int(lifted[0])
    pr1 = c1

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


def detect_probe_windows(trajectory: dict) -> dict | None:
    """Return twist+probe windows if `trajectory` has a bounded lift probe, else None."""
    try:
        return extract_twist_probe_windows(trajectory)
    except (ValueError, KeyError, TypeError, IndexError):
        return None


def _finite_vec(seq, n: int) -> np.ndarray | None:
    if not isinstance(seq, list) or len(seq) < n:
        return None
    vals = []
    for x in seq[:n]:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        fx = float(x)
        if not math.isfinite(fx):
            return None
        vals.append(fx)
    return np.asarray(vals, dtype=float)


def _interp_cmd_tau(wps: list[dict], t_s: float) -> np.ndarray | None:
    """Linearly interpolate planned feedforward `tau` at time `t_s`, if present."""
    if not wps or wps[0].get("tau") is None or not math.isfinite(t_s):
        return None
    if t_s <= float(wps[0]["t"]):
        return _finite_vec(wps[0].get("tau"), 7)
    if t_s >= float(wps[-1]["t"]):
        return _finite_vec(wps[-1].get("tau"), 7)
    lo, hi = 0, len(wps) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if float(wps[mid]["t"]) <= t_s:
            lo = mid
        else:
            hi = mid
    t0, t1 = float(wps[lo]["t"]), float(wps[hi]["t"])
    alpha = 0.0 if t1 <= t0 else (t_s - t0) / (t1 - t0)
    tau0 = _finite_vec(wps[lo].get("tau"), 7)
    tau1 = _finite_vec(wps[hi].get("tau"), 7)
    if tau0 is None or tau1 is None:
        return None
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
    """Classify one twist+probe stroke as `detached` or `still_threaded_*` fail-closed."""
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
        out_s = []
        for s in samples:
            raw_t = s.get("t", -1.0)
            if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
                continue
            ft = float(raw_t)
            if math.isfinite(ft) and t0 <= ft <= t1:
                out_s.append(s)
        return out_s

    pre_s = in_win("pre_twist")
    tw_s = in_win("twist")
    lift_s = in_win("probe_lift")
    hold_s = in_win("probe_hold") or lift_s

    tw_tq6 = []
    for s in tw_s:
        tv = _finite_vec(s.get("tau"), 6)
        if tv is not None:
            tw_tq6.append(abs(float(tv[5])))
    twist_tq6_peak = round(max(tw_tq6), 3) if tw_tq6 else None
    twist_tq6_mean = round(float(np.mean(tw_tq6)), 3) if tw_tq6 else None

    lift_joints = (1, 2, 3, 4)  # j2, j3, j4, j5 carry vertical lift load
    base_tau_res = np.zeros(6, dtype=float)
    base_follow = np.zeros(6, dtype=float)
    if pre_s:
        tau_rows = []
        ferr_rows = []
        for s in pre_s:
            cmd = _finite_vec(s.get("cmd"), 6)
            meas = _finite_vec(s.get("meas"), 6)
            tau = _finite_vec(s.get("tau"), 6)
            if cmd is not None and meas is not None:
                ferr_rows.append(np.abs(meas - cmd))
            if tau is not None:
                tau_cmd = _interp_cmd_tau(wps, float(s["t"]))
                ref = tau_cmd[:6] if tau_cmd is not None else np.zeros(6, dtype=float)
                tau_rows.append(np.abs(tau - ref))
        if tau_rows:
            base_tau_res = np.median(np.vstack(tau_rows), axis=0)
        if ferr_rows:
            base_follow = np.median(np.vstack(ferr_rows), axis=0)

    lift_tau_deltas = []
    lift_ferr_deltas = []
    had_nonfinite_lift = False
    for s in lift_s:
        raw_cmd, raw_meas, raw_tau = s.get("cmd"), s.get("meas"), s.get("tau")
        cmd = _finite_vec(raw_cmd, 6)
        meas = _finite_vec(raw_meas, 6)
        tau = _finite_vec(raw_tau, 6)
        if (isinstance(raw_cmd, list) and cmd is None) or (isinstance(raw_meas, list) and meas is None):
            had_nonfinite_lift = True
        if isinstance(raw_tau, list) and tau is None:
            had_nonfinite_lift = True
        if cmd is not None and meas is not None:
            ferr = np.abs(meas - cmd)
            lift_ferr_deltas.append(float(np.max(np.maximum(0.0, ferr - base_follow))))
        if tau is not None:
            tau_cmd = _interp_cmd_tau(wps, float(s["t"]))
            ref = tau_cmd[:6] if tau_cmd is not None else np.zeros(6, dtype=float)
            res = np.abs(tau - ref)
            lift_tau_deltas.append(float(np.max(np.maximum(0.0, res[list(lift_joints)] - base_tau_res[list(lift_joints)]))))

    lift_arm_tau_err = round(max(lift_tau_deltas), 3) if lift_tau_deltas else None
    lift_follow_err = round(max(lift_ferr_deltas), 4) if lift_ferr_deltas else None

    hold_j7_meas = []
    hold_j7_close_tq = []
    for s in hold_s:
        mv7 = _finite_vec(s.get("meas"), 7)
        tv7 = _finite_vec(s.get("tau"), 7)
        if (isinstance(s.get("meas"), list) and len(s["meas"]) >= 7 and mv7 is None) or (
            isinstance(s.get("tau"), list) and len(s["tau"]) >= 7 and tv7 is None
        ):
            had_nonfinite_lift = True
        if mv7 is not None:
            hold_j7_meas.append(float(mv7[6]))
        if tv7 is not None:
            hold_j7_close_tq.append(max(0.0, -float(tv7[6])))
    j7_hold_meas = round(float(np.median(hold_j7_meas)), 3) if hold_j7_meas else None
    j7_hold_tq = round(float(np.median(hold_j7_close_tq)), 3) if hold_j7_close_tq else None

    # Fail closed if probe-lift telemetry is incomplete or contains NaN/Inf: never
    # treat corrupted or missing samples as zero resistance / detached.
    if (
        had_nonfinite_lift
        or not lift_s
        or lift_arm_tau_err is None
        or lift_follow_err is None
        or j7_hold_meas is None
        or j7_hold_tq is None
    ):
        return {
            "detached": False,
            "verdict": "inconclusive_nonfinite_telemetry" if had_nonfinite_lift else "inconclusive_missing_probe_samples",
            "reason": (
                "non-finite values in probe-lift telemetry"
                if had_nonfinite_lift
                else (
                    f"missing probe-lift telemetry (lift_samples={len(lift_s)}, "
                    f"tau_samples={len(lift_tau_deltas)}, j7_meas={j7_hold_meas}, j7_tq={j7_hold_tq})"
                )
            ),
            "twist_tq6_peak_nm": twist_tq6_peak,
            "twist_tq6_mean_nm": twist_tq6_mean,
            "free_spin_tq6": (twist_tq6_mean is not None and twist_tq6_mean <= thresh.free_spin_tq6_nm),
            "lift_arm_tau_err_nm": lift_arm_tau_err,
            "lift_follow_err_rad": lift_follow_err,
            "so101_load_delta_pct": None,
            "j7_hold_meas_rad": j7_hold_meas,
            "j7_hold_torque_nm": j7_hold_tq,
            "cap_held_in_lift": False,
            "windows": win,
        }

    grasp_slips = (telemetry or {}).get("grasp_slips") or []
    probe_t0, probe_t1 = win["probe_lift"]
    had_probe_slip = False
    for ev in grasp_slips:
        if not isinstance(ev, dict):
            continue
        raw_et = ev.get("t")
        if not isinstance(raw_et, bool) and isinstance(raw_et, (int, float)):
            ft = float(raw_et)
            if math.isfinite(ft) and probe_t0 <= ft <= probe_t1:
                had_probe_slip = True
                break
    cap_held = (
        j7_hold_meas >= thresh.cap_hold_min_jaw_rad
        and j7_hold_tq >= thresh.cap_hold_min_torque_nm
        and not had_probe_slip
    )

    so101_delta = None
    started_at_ms = (telemetry or {}).get("started_at_ms")
    base_vec = _finite_vec(list(so101_baseline_loads), len(so101_baseline_loads)) if so101_baseline_loads else None
    if base_vec is not None and so101_probe_samples:
        base_abs = np.abs(base_vec)
        deltas = []
        for snap in so101_probe_samples:
            cur_vec = _finite_vec(snap.get("load_pct"), int(base_abs.size))
            if cur_vec is None or len(snap.get("load_pct") or []) != base_abs.size:
                continue
            # Prefer local workstation monotonic elapsed time `snap["t"]` (immune
            # to Pi <-> host NTP wall-clock skew); only fall back to wall_ms delta
            # when `t` is absent.
            raw_tsnap = snap.get("t")
            t_snap = None
            if not isinstance(raw_tsnap, bool) and isinstance(raw_tsnap, (int, float)) and math.isfinite(float(raw_tsnap)):
                t_snap = float(raw_tsnap)
            elif started_at_ms is not None and snap.get("wall_ms") is not None:
                t_snap = (float(snap["wall_ms"]) - float(started_at_ms)) * 0.001
            if t_snap is not None and not (probe_t0 - 0.35 <= t_snap <= probe_t1 + 0.35):
                continue
            cur_abs = np.abs(cur_vec)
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


def poll_partner_loads(
    read_partner_pose: Callable[[], dict],
    stop_event: threading.Event,
    t0: float,
    out_samples: list[dict],
    interval_s: float = 0.20,
    lock: threading.Lock | None = None,
) -> None:
    """Poll partner arm `load_pct` in a daemon thread while a single probe stroke plays."""
    while not stop_event.is_set():
        try:
            pose = read_partner_pose()
            loads = pose.get("load_pct")
            if isinstance(loads, list):
                finite_loads = [float(v) for v in loads]
                if all(math.isfinite(v) for v in finite_loads):
                    item = {
                        "t": round(time.monotonic() - t0, 3),
                        "wall_ms": int(time.time() * 1000),
                        "load_pct": finite_loads,
                    }
                    if lock is not None:
                        with lock:
                            out_samples.append(item)
                    else:
                        out_samples.append(item)
        except Exception as exc:  # noqa: BLE001
            logging.debug("SO-101 probe load poll failed: %s", exc)
        stop_event.wait(interval_s)
