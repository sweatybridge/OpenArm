#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generalized proprioceptive probe window extraction and telemetry classification.

Extends the single-stroke `uncap_probe` engine so `planner_server.execute_one()`
automatically attaches structured, fail-closed `probe_result` diagnostics across
all B601 manipulation primitives without extra hardware sensors:

  1. `twist_detachment`: closed-jaw twist + bounded vertical lift probe
     (`action="twist"` with `twist_probe_lift_mm > 0`), including small-angle
     closure disambiguation (`snap_or_loose` vs `screw` vs `keyed_or_jammed`).
  2. `twist_resistance`: rotary knob/dial/valve or non-probe twist torque &
     endstop detection (`action="twist"` without lift probe).
  3. `press_contact`: vertical closed-jaw press actuation, snap/detent click
     drop, firm surface contact, air-press miss, or hard-stop detection
     (`action="press"`).
  4. `slide_friction`: lateral sliding stiction, kinetic drag, and snag/jam
     detection (`action="slide_to"`).
  5. `grasp_lift`: post-grasp vertical lift payload class, stuck/magnetic
     resistance, jaw retention, and optional SO-101 partner load coupling
     (`action="grasp"`).

Every classifier is strictly fail-closed: missing telemetry samples, missing
joint torque feedback, or missing command/measured joint arrays never report a
false-positive detachment, click, or clean lift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import b601_ik
import uncap_probe

PROBE_KINDS = (
    "twist_detachment",
    "press_contact",
    "slide_friction",
    "twist_resistance",
    "grasp_lift",
)


@dataclass(frozen=True)
class GeneralProbeThresholds:
    # twist_resistance
    twist_free_spin_nm: float = 0.12
    twist_jam_torque_nm: float = 1.80
    twist_jam_follow_rad: float = 0.08
    # grasp_lift
    grasp_light_tau_nm: float = 0.50
    grasp_heavy_tau_nm: float = 1.20
    grasp_stuck_follow_rad: float = 0.06
    grasp_so101_delta_pct: float = 8.0
    grasp_hold_min_torque_nm: float = 0.45
    grasp_hold_min_jaw_rad: float = 0.15
    # press_contact
    press_contact_tau_nm: float = 0.35
    press_click_drop_nm: float = 0.25
    press_excessive_tau_nm: float = 2.20
    press_excessive_follow_rad: float = 0.06
    # slide_friction
    slide_high_friction_tau_nm: float = 0.90
    slide_snag_tau_nm: float = 1.80
    slide_snag_follow_rad: float = 0.06


def _extract_targets(trajectory: dict) -> list[dict]:
    cap = trajectory.get("capture")
    if isinstance(cap, dict) and isinstance(cap.get("targets"), list):
        return [t for t in cap["targets"] if isinstance(t, dict)]
    return []


def _extract_waypoints(trajectory: dict) -> tuple[np.ndarray, np.ndarray] | None:
    wps = trajectory.get("waypoints") or []
    if len(wps) < 4:
        return None
    if len(wps[0].get("q") or []) < 7:
        return None
    ts = np.array([float(wp["t"]) for wp in wps], dtype=float)
    qs = np.array([wp["q"][:7] for wp in wps], dtype=float)
    return ts, qs


def _flange_xyz(qs: np.ndarray) -> np.ndarray:
    pts = np.zeros((qs.shape[0], 3), dtype=float)
    for i in range(qs.shape[0]):
        pts[i] = b601_ik.forward(qs[i, :6])[:3, 3]
    return pts


def _window_samples(samples: list[dict], window: list[float], *, exclude_end: bool = False) -> list[dict]:
    t0, t1 = float(window[0]), float(window[1])
    out = []
    for s in samples:
        raw_t = s.get("t", -1.0)
        if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
            continue
        ft = float(raw_t)
        if not math.isfinite(ft):
            continue
        if exclude_end and t1 > t0:
            if t0 <= ft < t1:
                out.append(s)
        elif t0 <= ft <= t1:
            out.append(s)
    return out


def _compute_baseline(
    wps: list[dict],
    base_samples: list[dict],
    joints: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    tau_rows = []
    ferr_rows = []
    for s in base_samples:
        cmd = uncap_probe._finite_vec(s.get("cmd"), 6)
        meas = uncap_probe._finite_vec(s.get("meas"), 6)
        tau = uncap_probe._finite_vec(s.get("tau"), 6)
        if cmd is not None and meas is not None:
            ferr_rows.append(np.abs(meas - cmd))
        if tau is not None:
            tau_cmd = uncap_probe._interp_cmd_tau(wps, float(s["t"]))
            ref = tau_cmd[:6] if tau_cmd is not None else np.zeros(6, dtype=float)
            tau_rows.append(np.abs(tau - ref))
    base_tau = np.median(np.vstack(tau_rows), axis=0) if tau_rows else np.zeros(6, dtype=float)
    base_ferr = np.median(np.vstack(ferr_rows), axis=0) if ferr_rows else np.zeros(6, dtype=float)
    _ = joints
    return base_tau, base_ferr


def _delta_series(
    wps: list[dict],
    samples: list[dict],
    joints: tuple[int, ...],
    base_tau: np.ndarray,
    base_ferr: np.ndarray,
) -> tuple[list[float], list[float], bool]:
    tau_deltas: list[float] = []
    ferr_deltas: list[float] = []
    had_nonfinite = False
    j_idx = list(joints)
    for s in samples:
        raw_cmd, raw_meas, raw_tau = s.get("cmd"), s.get("meas"), s.get("tau")
        cmd = uncap_probe._finite_vec(raw_cmd, 6)
        meas = uncap_probe._finite_vec(raw_meas, 6)
        tau = uncap_probe._finite_vec(raw_tau, 6)
        if (isinstance(raw_cmd, list) and cmd is None) or (isinstance(raw_meas, list) and meas is None):
            had_nonfinite = True
        if isinstance(raw_tau, list) and tau is None:
            had_nonfinite = True
        if cmd is not None and meas is not None:
            ferr = np.abs(meas - cmd)
            ferr_deltas.append(float(np.max(np.maximum(0.0, ferr[j_idx] - base_ferr[j_idx]))))
        if tau is not None:
            tau_cmd = uncap_probe._interp_cmd_tau(wps, float(s["t"]))
            ref = tau_cmd[:6] if tau_cmd is not None else np.zeros(6, dtype=float)
            res = np.abs(tau - ref)
            tau_deltas.append(float(np.max(np.maximum(0.0, res[j_idx] - base_tau[j_idx]))))
    return tau_deltas, ferr_deltas, had_nonfinite


def _had_slip_in_window(telemetry: dict | None, t0: float, t1: float) -> bool:
    for ev in ((telemetry or {}).get("grasp_slips") or []):
        if not isinstance(ev, dict):
            continue
        raw_et = ev.get("t")
        if not isinstance(raw_et, bool) and isinstance(raw_et, (int, float)):
            ft = float(raw_et)
            if math.isfinite(ft) and t0 <= ft <= t1:
                return True
    return False


def _so101_delta_in_window(
    telemetry: dict | None,
    so101_baseline_loads: list[float] | None,
    so101_probe_samples: list[dict] | None,
    window: list[float],
) -> float | None:
    if not so101_baseline_loads or not so101_probe_samples:
        return None
    base_vec = uncap_probe._finite_vec(list(so101_baseline_loads), len(so101_baseline_loads))
    if base_vec is None:
        return None
    t0, t1 = float(window[0]), float(window[1])
    started_at_ms = (telemetry or {}).get("started_at_ms")
    base_abs = np.abs(base_vec)
    deltas: list[float] = []
    for snap in so101_probe_samples:
        cur_vec = uncap_probe._finite_vec(snap.get("load_pct"), int(base_abs.size))
        if cur_vec is None or len(snap.get("load_pct") or []) != base_abs.size:
            continue
        raw_tsnap = snap.get("t")
        t_snap = None
        if not isinstance(raw_tsnap, bool) and isinstance(raw_tsnap, (int, float)) and math.isfinite(float(raw_tsnap)):
            t_snap = float(raw_tsnap)
        elif started_at_ms is not None and snap.get("wall_ms") is not None:
            t_snap = (float(snap["wall_ms"]) - float(started_at_ms)) * 0.001
        if t_snap is not None and not (t0 - 0.35 <= t_snap <= t1 + 0.35):
            continue
        cur_abs = np.abs(cur_vec)
        deltas.append(float(np.max(np.maximum(0.0, cur_abs - base_abs))))
    return round(max(deltas), 2) if deltas else None


# --------------------------------------------------------------------------- #
# Window detectors
# --------------------------------------------------------------------------- #

def detect_twist_resistance_windows(trajectory: dict) -> dict | None:
    """Detect closed-jaw j6 twist window for non-lift-probe twists (knobs/dials)."""
    extracted = _extract_waypoints(trajectory)
    if extracted is None:
        return None
    ts, qs = extracted
    targets = _extract_targets(trajectory)
    if targets and not any(t.get("action") == "twist" for t in targets):
        return None
    q7 = qs[:, 6]
    q7_min, q7_max = float(np.min(q7)), float(np.max(q7))
    if (q7_max - q7_min) < 0.15:
        return None
    closed_idx = np.flatnonzero(q7 <= (q7_min + 0.08))
    if closed_idx.size < 4:
        return None
    splits = np.where(np.diff(closed_idx) > 1)[0] + 1
    runs = np.split(closed_idx, splits)
    best_run = max(runs, key=lambda r: float(ts[r[-1]] - ts[r[0]]))
    c0, c1 = int(best_run[0]), int(best_run[-1])
    dq6 = np.abs(np.diff(qs[c0:c1 + 1, 5]))
    moving_j6 = np.flatnonzero(dq6 > 1e-3)
    if moving_j6.size == 0:
        return None
    tw0 = c0 + int(moving_j6[0])
    tw1 = c0 + int(moving_j6[-1]) + 1
    twist_deg = round(math.degrees(abs(float(qs[tw1, 5] - qs[tw0, 5]))), 1)
    if twist_deg < 4.0:
        return None
    return {
        "closed": [round(float(ts[c0]), 3), round(float(ts[c1]), 3)],
        "pre_twist": [round(float(ts[c0]), 3), round(float(ts[max(c0, tw0)]), 3)],
        "twist": [round(float(ts[tw0]), 3), round(float(ts[tw1]), 3)],
        "twist_deg": twist_deg,
    }


def detect_press_windows(trajectory: dict) -> dict | None:
    """Detect pre-press, vertical press descent, and bottom hold windows."""
    extracted = _extract_waypoints(trajectory)
    if extracted is None:
        return None
    ts, qs = extracted
    targets = _extract_targets(trajectory)
    press_target = next((t for t in targets if t.get("action") == "press"), None)
    if press_target is None:
        return None
    hold_t0 = press_target.get("hold_t_start")
    hold_t1 = press_target.get("hold_t_end")
    if hold_t0 is None or hold_t1 is None:
        return None
    hold_t0 = float(hold_t0)
    hold_t1 = float(hold_t1)
    if hold_t1 <= hold_t0:
        return None

    pts = _flange_xyz(qs)
    z = pts[:, 2]
    idx_h0 = int(np.argmin(np.abs(ts - hold_t0)))
    idx_h1 = int(np.argmin(np.abs(ts - hold_t1)))
    if idx_h0 < 2:
        return None

    # Walk backward from hold start while z is descending (z increases going back).
    z_bottom = float(z[idx_h0])
    desc_start = idx_h0
    for i in range(idx_h0 - 1, -1, -1):
        if z[i] >= z[desc_start] - 1e-4:
            desc_start = i
        elif (z[desc_start] - z_bottom) >= 0.005:
            break
    drop_mm = (float(z[desc_start]) - z_bottom) * 1000.0
    if drop_mm < 3.0:
        return None
    pre_start = max(0, desc_start - 3)
    return {
        "pre_press": [round(float(ts[pre_start]), 3), round(float(ts[desc_start]), 3)],
        "press_descent": [round(float(ts[desc_start]), 3), round(float(ts[idx_h0]), 3)],
        "press_hold": [round(float(ts[idx_h0]), 3), round(float(ts[idx_h1]), 3)],
        "press_drop_mm": round(drop_mm, 1),
    }


def detect_slide_windows(trajectory: dict) -> dict | None:
    """Detect lateral slide window for `action="slide_to"` markers."""
    extracted = _extract_waypoints(trajectory)
    if extracted is None:
        return None
    ts, qs = extracted
    targets = _extract_targets(trajectory)
    slide_idx_t = next((i for i, t in enumerate(targets) if t.get("action") == "slide_to"), None)
    if slide_idx_t is None:
        return None
    target = targets[slide_idx_t]
    hold_t0 = target.get("hold_t_start")
    if hold_t0 is None:
        return None
    t_end = float(hold_t0)
    prev_t = targets[slide_idx_t - 1] if slide_idx_t > 0 else None
    prev_end = float(prev_t.get("hold_t_end", 0.0)) if prev_t is not None else float(ts[0])
    prev_start = float(prev_t.get("hold_t_start", prev_end)) if prev_t is not None else float(ts[0])

    idx0 = int(np.argmin(np.abs(ts - prev_end)))
    idx1 = int(np.argmin(np.abs(ts - t_end)))
    if idx1 <= idx0 + 1:
        return None
    pts = _flange_xyz(qs[idx0:idx1 + 1])
    dxy = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    moving = np.flatnonzero(dxy > 1e-4)
    if moving.size == 0:
        return None
    s0 = idx0 + int(moving[0])
    s1 = idx0 + int(moving[-1]) + 1
    dist_mm = float(np.sum(dxy[moving])) * 1000.0
    if dist_mm < 5.0:
        return None
    if prev_t is not None and prev_end > prev_start:
        pre_win = [round(prev_start, 3), round(prev_end, 3)]
    else:
        pre0 = max(0, idx0 - 3)
        pre_win = [round(float(ts[pre0]), 3), round(float(ts[idx0]), 3)]
    return {
        "pre_slide": pre_win,
        "slide": [round(float(ts[s0]), 3), round(float(ts[s1]), 3)],
        "slide_distance_mm": round(dist_mm, 1),
    }


def detect_grasp_lift_windows(trajectory: dict) -> dict | None:
    """Detect post-grasp closed-jaw vertical lift window for `action="grasp"`."""
    extracted = _extract_waypoints(trajectory)
    if extracted is None:
        return None
    ts, qs = extracted
    targets = _extract_targets(trajectory)
    if targets:
        grasp_t = next((t for t in targets if t.get("action") == "grasp"), None)
        if grasp_t is None:
            return None
    q7 = qs[:, 6]
    q7_min, q7_max = float(np.min(q7)), float(np.max(q7))
    if (q7_max - q7_min) < 0.15:
        return None
    closed_idx = np.flatnonzero(q7 <= (q7_min + 0.08))
    if closed_idx.size < 4:
        return None
    splits = np.where(np.diff(closed_idx) > 1)[0] + 1
    runs = np.split(closed_idx, splits)
    pts = _flange_xyz(qs)

    for run in runs:
        c0, c1 = int(run[0]), int(run[-1])
        if c1 - c0 < 3:
            continue
        z_seg = pts[c0:c1 + 1, 2]
        z0 = float(z_seg[0])
        dz = z_seg - z0
        peak_dz = float(np.max(dz))
        if peak_dz < 0.008:
            continue
        lifted = np.flatnonzero(dz >= max(0.003, 0.20 * peak_dz))
        if lifted.size == 0:
            continue
        li0 = c0 + int(lifted[0])
        at_peak = np.flatnonzero(dz >= 0.85 * peak_dz)
        peak_i = c0 + int(at_peak[0]) if at_peak.size else c1
        # Keep lift hold bounded to the first 0.6s after reaching top of lift
        hold_end = peak_i
        while hold_end < c1 and (ts[hold_end] - ts[peak_i]) <= 0.60 and (pts[hold_end, 2] - z0) >= 0.75 * peak_dz:
            hold_end += 1
        return {
            "pre_lift": [round(float(ts[c0]), 3), round(float(ts[max(c0, li0)]), 3)],
            "lift": [round(float(ts[li0]), 3), round(float(ts[max(li0, peak_i)]), 3)],
            "lift_hold": [round(float(ts[peak_i]), 3), round(float(ts[max(peak_i, hold_end)]), 3)],
            "lift_mm": round(peak_dz * 1000.0, 1),
        }
    return None


def detect_probe_plan(trajectory: dict) -> dict | None:
    """Detect the highest-priority probe window plan in `trajectory`, if any."""
    if not isinstance(trajectory, dict):
        return None

    tw_probe = uncap_probe.detect_probe_windows(trajectory)
    if tw_probe is not None:
        return {"probe_kind": "twist_detachment", "windows": tw_probe, "monitor_partner": True}

    press_win = detect_press_windows(trajectory)
    if press_win is not None:
        return {"probe_kind": "press_contact", "windows": press_win, "monitor_partner": False}

    slide_win = detect_slide_windows(trajectory)
    if slide_win is not None:
        return {"probe_kind": "slide_friction", "windows": slide_win, "monitor_partner": False}

    tw_res = detect_twist_resistance_windows(trajectory)
    if tw_res is not None:
        return {"probe_kind": "twist_resistance", "windows": tw_res, "monitor_partner": False}

    grasp_win = detect_grasp_lift_windows(trajectory)
    if grasp_win is not None:
        return {"probe_kind": "grasp_lift", "windows": grasp_win, "monitor_partner": True}

    return None


# --------------------------------------------------------------------------- #
# Classifiers
# --------------------------------------------------------------------------- #

def evaluate_twist_resistance(
    trajectory: dict,
    telemetry: dict | None,
    *,
    windows: dict,
    thresholds: GeneralProbeThresholds | None = None,
) -> dict:
    thresh = thresholds or GeneralProbeThresholds()
    wps = trajectory.get("waypoints") or []
    samples = (telemetry or {}).get("samples") or []
    if not samples:
        return {
            "probe_kind": "twist_resistance",
            "verdict": "inconclusive_no_telemetry",
            "reason": "edge returned no telemetry samples",
            "windows": windows,
        }
    tw_s = _window_samples(samples, windows["twist"])
    tw_tq6 = []
    j6_ferr = []
    j7_meas = []
    j7_tq = []
    had_nonfinite = False
    for s in tw_s:
        tv6 = uncap_probe._finite_vec(s.get("tau"), 6)
        cv6 = uncap_probe._finite_vec(s.get("cmd"), 6)
        mv6 = uncap_probe._finite_vec(s.get("meas"), 6)
        mv7 = uncap_probe._finite_vec(s.get("meas"), 7)
        tv7 = uncap_probe._finite_vec(s.get("tau"), 7)
        if (
            (isinstance(s.get("tau"), list) and tv6 is None)
            or (isinstance(s.get("cmd"), list) and cv6 is None)
            or (isinstance(s.get("meas"), list) and mv6 is None)
            or (isinstance(s.get("meas"), list) and len(s["meas"]) >= 7 and mv7 is None)
            or (isinstance(s.get("tau"), list) and len(s["tau"]) >= 7 and tv7 is None)
        ):
            had_nonfinite = True
        if tv6 is not None:
            tw_tq6.append(abs(float(tv6[5])))
        if cv6 is not None and mv6 is not None:
            j6_ferr.append(abs(float(mv6[5]) - float(cv6[5])))
        if mv7 is not None:
            j7_meas.append(float(mv7[6]))
        if tv7 is not None:
            j7_tq.append(max(0.0, -float(tv7[6])))

    if had_nonfinite or not tw_s or not tw_tq6 or not j6_ferr or not j7_meas or not j7_tq:
        return {
            "probe_kind": "twist_resistance",
            "verdict": "inconclusive_nonfinite_telemetry" if had_nonfinite else "inconclusive_missing_samples",
            "reason": (
                "non-finite values in twist telemetry"
                if had_nonfinite
                else f"missing twist telemetry (samples={len(tw_s)}, tq6={len(tw_tq6)}, j6_ferr={len(j6_ferr)})"
            ),
            "windows": windows,
        }

    tq6_peak = round(max(tw_tq6), 3)
    tq6_mean = round(float(np.mean(tw_tq6)), 3)
    ferr_peak = round(max(j6_ferr), 4)
    med_j7_meas = round(float(np.median(j7_meas)), 3)
    med_j7_tq = round(float(np.median(j7_tq)), 3)
    free_spin = tq6_mean <= thresh.twist_free_spin_nm

    t0, t1 = windows["twist"]
    had_slip = _had_slip_in_window(telemetry, t0, t1)
    jaw_held = (
        med_j7_meas >= thresh.grasp_hold_min_jaw_rad
        and med_j7_tq >= thresh.grasp_hold_min_torque_nm
        and not had_slip
    )

    if tq6_peak > thresh.twist_jam_torque_nm or ferr_peak > thresh.twist_jam_follow_rad:
        verdict = "high_torque_or_endstop"
        reason = f"twist resistance high (tq6_peak={tq6_peak:.2f} Nm, j6_follow={ferr_peak:.3f} rad)"
    elif not jaw_held:
        verdict = "jaw_slip"
        reason = f"jaws lost retention during twist (j7_meas={med_j7_meas}, j7_tq={med_j7_tq}, slip={had_slip})"
    elif free_spin:
        verdict = "free_spinning"
        reason = f"low rotary resistance (tq6_mean={tq6_mean:.2f} Nm over {windows['twist_deg']:.0f} deg)"
    else:
        verdict = "turning_normal"
        reason = f"controlled rotary turn (tq6_peak={tq6_peak:.2f} Nm, tq6_mean={tq6_mean:.2f} Nm)"

    _ = wps
    return {
        "probe_kind": "twist_resistance",
        "verdict": verdict,
        "reason": reason,
        "twist_deg": windows.get("twist_deg"),
        "twist_tq6_peak_nm": tq6_peak,
        "twist_tq6_mean_nm": tq6_mean,
        "j6_follow_err_rad": ferr_peak,
        "free_spin_tq6": free_spin,
        "j7_hold_meas_rad": med_j7_meas,
        "j7_hold_torque_nm": med_j7_tq,
        "jaw_held": jaw_held,
        "windows": windows,
    }


def evaluate_press_contact(
    trajectory: dict,
    telemetry: dict | None,
    *,
    windows: dict,
    thresholds: GeneralProbeThresholds | None = None,
) -> dict:
    thresh = thresholds or GeneralProbeThresholds()
    wps = trajectory.get("waypoints") or []
    samples = (telemetry or {}).get("samples") or []
    if not samples:
        return {
            "probe_kind": "press_contact",
            "contact_detected": False,
            "verdict": "inconclusive_no_telemetry",
            "reason": "edge returned no telemetry samples",
            "windows": windows,
        }
    pre_s = _window_samples(samples, windows["pre_press"], exclude_end=True)
    desc_s = _window_samples(samples, windows["press_descent"])
    hold_s = _window_samples(samples, windows["press_hold"])
    active_s = desc_s + hold_s
    lift_joints = (1, 2, 3, 4)
    base_tau, base_ferr = _compute_baseline(wps, pre_s, lift_joints)
    desc_tau, desc_ferr, nf_desc = _delta_series(wps, desc_s, lift_joints, base_tau, base_ferr)
    hold_tau, hold_ferr, nf_hold = _delta_series(wps, hold_s, lift_joints, base_tau, base_ferr)
    had_nonfinite = nf_desc or nf_hold
    all_tau = desc_tau + hold_tau
    all_ferr = desc_ferr + hold_ferr

    if had_nonfinite or not active_s or not all_tau or not all_ferr:
        return {
            "probe_kind": "press_contact",
            "contact_detected": False,
            "verdict": "inconclusive_nonfinite_telemetry" if had_nonfinite else "inconclusive_missing_samples",
            "reason": (
                "non-finite values in press telemetry"
                if had_nonfinite
                else f"missing press telemetry (active_samples={len(active_s)}, tau={len(all_tau)})"
            ),
            "windows": windows,
        }

    peak_tau = round(max(all_tau), 3)
    hold_med_tau = round(float(np.median(hold_tau)), 3) if hold_tau else round(float(np.median(all_tau)), 3)
    peak_desc_tau = max(desc_tau) if desc_tau else peak_tau
    click_drop = round(max(0.0, peak_desc_tau - hold_med_tau), 3)
    peak_ferr = round(max(all_ferr), 4)

    if peak_tau > thresh.press_excessive_tau_nm or peak_ferr > thresh.press_excessive_follow_rad:
        contact = True
        verdict = "excessive_resistance"
        reason = f"hard stop / excessive press resistance (tau={peak_tau:.2f} Nm, follow={peak_ferr:.3f} rad)"
    elif peak_tau < thresh.press_contact_tau_nm:
        contact = False
        verdict = "no_contact"
        reason = f"negligible vertical contact force (peak_tau={peak_tau:.2f} Nm < {thresh.press_contact_tau_nm:.2f} Nm)"
    elif click_drop >= thresh.press_click_drop_nm and hold_med_tau < peak_desc_tau:
        contact = True
        verdict = "actuated_click"
        reason = f"contact peak {peak_desc_tau:.2f} Nm dropped by {click_drop:.2f} Nm into detent hold ({hold_med_tau:.2f} Nm)"
    else:
        contact = True
        verdict = "contact_firm"
        reason = f"firm vertical contact (peak_tau={peak_tau:.2f} Nm, hold_tau={hold_med_tau:.2f} Nm)"

    return {
        "probe_kind": "press_contact",
        "contact_detected": contact,
        "verdict": verdict,
        "reason": reason,
        "press_peak_tau_err_nm": peak_tau,
        "press_hold_tau_err_nm": hold_med_tau,
        "click_drop_nm": click_drop,
        "press_follow_err_rad": peak_ferr,
        "windows": windows,
    }


def evaluate_slide_friction(
    trajectory: dict,
    telemetry: dict | None,
    *,
    windows: dict,
    thresholds: GeneralProbeThresholds | None = None,
) -> dict:
    thresh = thresholds or GeneralProbeThresholds()
    wps = trajectory.get("waypoints") or []
    samples = (telemetry or {}).get("samples") or []
    if not samples:
        return {
            "probe_kind": "slide_friction",
            "verdict": "inconclusive_no_telemetry",
            "reason": "edge returned no telemetry samples",
            "windows": windows,
        }
    pre_s = _window_samples(samples, windows["pre_slide"], exclude_end=True)
    slide_s = _window_samples(samples, windows["slide"])
    arm_joints = (0, 1, 2, 3, 4)
    base_tau, base_ferr = _compute_baseline(wps, pre_s, arm_joints)
    tau_d, ferr_d, had_nonfinite = _delta_series(wps, slide_s, arm_joints, base_tau, base_ferr)

    if had_nonfinite or not slide_s or not tau_d or not ferr_d:
        return {
            "probe_kind": "slide_friction",
            "verdict": "inconclusive_nonfinite_telemetry" if had_nonfinite else "inconclusive_missing_samples",
            "reason": (
                "non-finite values in slide telemetry"
                if had_nonfinite
                else f"missing slide telemetry (samples={len(slide_s)}, tau={len(tau_d)})"
            ),
            "windows": windows,
        }

    peak_tau = round(max(tau_d), 3)
    mean_tau = round(float(np.mean(tau_d)), 3)
    peak_ferr = round(max(ferr_d), 4)
    stiction_ratio = round(peak_tau / max(0.05, mean_tau), 2)

    if peak_tau > thresh.slide_snag_tau_nm or peak_ferr > thresh.slide_snag_follow_rad:
        verdict = "snagged_or_blocked"
        reason = f"lateral snag or obstacle (peak_tau={peak_tau:.2f} Nm, follow={peak_ferr:.3f} rad)"
    elif peak_tau > thresh.slide_high_friction_tau_nm or mean_tau > (thresh.slide_high_friction_tau_nm * 0.75):
        verdict = "high_friction"
        reason = f"elevated lateral drag (peak_tau={peak_tau:.2f} Nm, mean_tau={mean_tau:.2f} Nm)"
    else:
        verdict = "smooth_slide"
        reason = f"smooth lateral slide over {windows['slide_distance_mm']:.0f} mm (mean_tau={mean_tau:.2f} Nm)"

    return {
        "probe_kind": "slide_friction",
        "verdict": verdict,
        "reason": reason,
        "slide_distance_mm": windows.get("slide_distance_mm"),
        "slide_peak_tau_err_nm": peak_tau,
        "slide_mean_tau_err_nm": mean_tau,
        "stiction_ratio": stiction_ratio,
        "slide_follow_err_rad": peak_ferr,
        "windows": windows,
    }


def evaluate_grasp_lift(
    trajectory: dict,
    telemetry: dict | None,
    *,
    windows: dict,
    so101_baseline_loads: list[float] | None = None,
    so101_probe_samples: list[dict] | None = None,
    thresholds: GeneralProbeThresholds | None = None,
) -> dict:
    thresh = thresholds or GeneralProbeThresholds()
    wps = trajectory.get("waypoints") or []
    samples = (telemetry or {}).get("samples") or []
    if not samples:
        return {
            "probe_kind": "grasp_lift",
            "object_held_in_lift": False,
            "verdict": "inconclusive_no_telemetry",
            "reason": "edge returned no telemetry samples",
            "windows": windows,
        }
    pre_s = _window_samples(samples, windows["pre_lift"], exclude_end=True)
    lift_s = _window_samples(samples, windows["lift"])
    hold_s = _window_samples(samples, windows["lift_hold"]) or lift_s
    lift_joints = (1, 2, 3, 4)
    base_tau, base_ferr = _compute_baseline(wps, pre_s, lift_joints)
    tau_d, ferr_d, had_nonfinite = _delta_series(wps, lift_s, lift_joints, base_tau, base_ferr)

    j7_meas = []
    j7_tq = []
    for s in hold_s:
        mv7 = uncap_probe._finite_vec(s.get("meas"), 7)
        tv7 = uncap_probe._finite_vec(s.get("tau"), 7)
        if (isinstance(s.get("meas"), list) and len(s["meas"]) >= 7 and mv7 is None) or (
            isinstance(s.get("tau"), list) and len(s["tau"]) >= 7 and tv7 is None
        ):
            had_nonfinite = True
        if mv7 is not None:
            j7_meas.append(float(mv7[6]))
        if tv7 is not None:
            j7_tq.append(max(0.0, -float(tv7[6])))
    if had_nonfinite or not lift_s or not tau_d or not ferr_d or not j7_meas or not j7_tq:
        return {
            "probe_kind": "grasp_lift",
            "object_held_in_lift": False,
            "verdict": "inconclusive_nonfinite_telemetry" if had_nonfinite else "inconclusive_missing_samples",
            "reason": (
                "non-finite values in grasp-lift telemetry"
                if had_nonfinite
                else f"missing grasp-lift telemetry (lift_samples={len(lift_s)}, tau={len(tau_d)})"
            ),
            "windows": windows,
        }

    lift_tau = round(max(tau_d), 3)
    lift_ferr = round(max(ferr_d), 4)
    med_j7_meas = round(float(np.median(j7_meas)), 3)
    med_j7_tq = round(float(np.median(j7_tq)), 3)
    t0, t1 = windows["lift"]
    had_slip = _had_slip_in_window(telemetry, t0, t1)
    held = (
        med_j7_meas >= thresh.grasp_hold_min_jaw_rad
        and med_j7_tq >= thresh.grasp_hold_min_torque_nm
        and not had_slip
    )
    so101_delta = _so101_delta_in_window(telemetry, so101_baseline_loads, so101_probe_samples, windows["lift"])

    if lift_tau <= thresh.grasp_light_tau_nm:
        payload_class = "light"
    elif lift_tau <= thresh.grasp_heavy_tau_nm:
        payload_class = "moderate"
    else:
        payload_class = "heavy_or_stuck"

    resisted_partner = so101_delta is not None and so101_delta > thresh.grasp_so101_delta_pct
    if lift_ferr > thresh.grasp_stuck_follow_rad or resisted_partner or (lift_tau > thresh.grasp_heavy_tau_nm and not held):
        verdict = "resisted_or_stuck"
        reason = (
            f"vertical lift resisted (tau_delta={lift_tau:.2f} Nm, follow={lift_ferr:.3f} rad"
            + (f", so101_delta={so101_delta:.1f}%" if so101_delta is not None else "")
            + ")"
        )
    elif not held:
        verdict = "slip_or_empty"
        reason = f"object not retained during lift (j7_meas={med_j7_meas}, j7_tq={med_j7_tq}, slip={had_slip})"
    elif lift_tau > thresh.grasp_heavy_tau_nm:
        verdict = "heavy_payload"
        reason = f"object held but heavy vertical load (tau_delta={lift_tau:.2f} Nm)"
    else:
        verdict = "lifted_clean"
        reason = f"clean {windows['lift_mm']:.0f} mm lift ({payload_class} payload, tau_delta={lift_tau:.2f} Nm)"

    return {
        "probe_kind": "grasp_lift",
        "object_held_in_lift": held,
        "verdict": verdict,
        "reason": reason,
        "estimated_payload_class": payload_class,
        "lift_arm_tau_err_nm": lift_tau,
        "lift_follow_err_rad": lift_ferr,
        "so101_load_delta_pct": so101_delta,
        "j7_hold_meas_rad": med_j7_meas,
        "j7_hold_torque_nm": med_j7_tq,
        "windows": windows,
    }


def evaluate_trajectory_probe(
    trajectory: dict,
    telemetry: dict | None,
    *,
    probe_plan: dict | None = None,
    so101_baseline_loads: list[float] | None = None,
    so101_probe_samples: list[dict] | None = None,
    uncap_thresholds: uncap_probe.ProbeThresholds | None = None,
    general_thresholds: GeneralProbeThresholds | None = None,
) -> dict | None:
    """Evaluate the appropriate fail-closed probe classifier for `trajectory`."""
    plan = probe_plan if probe_plan is not None else detect_probe_plan(trajectory)
    if plan is None:
        return None
    kind = plan["probe_kind"]
    windows = plan["windows"]

    if kind == "twist_detachment":
        res = uncap_probe.evaluate_uncap_cycle(
            trajectory,
            telemetry,
            windows=windows,
            so101_baseline_loads=so101_baseline_loads,
            so101_probe_samples=so101_probe_samples,
            thresholds=uncap_thresholds,
        )
        out = dict(res)
        out["probe_kind"] = "twist_detachment"
        tq6_peak = out.get("twist_tq6_peak_nm")
        if out.get("detached") and out.get("free_spin_tq6"):
            out["closure_hint"] = "snap_or_loose"
        elif out.get("verdict") == "still_threaded_resistance":
            if tq6_peak is not None and float(tq6_peak) >= (general_thresholds or GeneralProbeThresholds()).twist_jam_torque_nm:
                out["closure_hint"] = "keyed_or_jammed"
            else:
                out["closure_hint"] = "screw"
        elif out.get("detached"):
            out["closure_hint"] = "screw_detached"
        return out

    if kind == "press_contact":
        return evaluate_press_contact(trajectory, telemetry, windows=windows, thresholds=general_thresholds)
    if kind == "slide_friction":
        return evaluate_slide_friction(trajectory, telemetry, windows=windows, thresholds=general_thresholds)
    if kind == "twist_resistance":
        return evaluate_twist_resistance(trajectory, telemetry, windows=windows, thresholds=general_thresholds)
    if kind == "grasp_lift":
        return evaluate_grasp_lift(
            trajectory,
            telemetry,
            windows=windows,
            so101_baseline_loads=so101_baseline_loads,
            so101_probe_samples=so101_probe_samples,
            thresholds=general_thresholds,
        )
    return None
