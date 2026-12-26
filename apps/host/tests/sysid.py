#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step-response system identification for the B601-RS arm.

Adapted from Yakamoz-27/rebot-b601-pingpong (`source/rebot_lab/sysid.py` and
`tools/compare_sysid.py`). Generates a safe `rebot-joint-trajectory` v1 step
sequence (`base -> +amp -> -amp -> base`) and compares real vs. simulated
`rebot-trajectory-log` v2 recordings to quantify extra real-world latency and
steady-state gravity sag per joint.

Usage:
    python apps/host/tests/sysid.py generate --out step_test.json
    python apps/host/tests/sysid.py compare real_log.json sim_log.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HOST_APP = Path(__file__).resolve().parents[1] / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(Path(__file__).resolve().parents[1] / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(HOST_APP) not in sys.path:
    sys.path.insert(0, str(HOST_APP))

import b601_ik  # noqa: E402
import traj  # noqa: E402


def build_step_trajectory(
    base_q: np.ndarray | list[float] | None = None,
    joints: list[int] | None = None,
    amplitude: float = 0.15,
    hold_s: float = 1.0,
    ramp_s: float = 0.4,
    control_hz: float = 50.0,
    include_gravity_tau: bool = True,
) -> dict:
    """Build a safe B601-RS step-response trajectory JSON for sysid."""
    if base_q is None:
        # Safe mid-workspace pose well clear of stops (j2/j3 off lower stop).
        q0 = np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0, 2.0], dtype=float)
    else:
        q0 = np.asarray(base_q, dtype=float).reshape(-1)
        if q0.size == 6:
            q0 = np.append(q0, 2.0)

    arm_limits = np.asarray(b601_ik.LIMITS, dtype=float)
    limits = np.vstack([arm_limits, np.array([[0.0, 5.2]])])
    q0 = np.clip(q0, limits[:, 0] + 0.01, limits[:, 1] - 0.01)

    target_joints = [0, 1, 2, 3, 4, 5] if joints is None else [int(j) for j in joints]
    period = 1.0 / float(control_hz)
    n_hold = max(2, int(round(float(hold_s) * control_hz)))
    n_ramp = max(2, int(round(float(ramp_s) * control_hz)))

    def _tau(q_vec):
        if not include_gravity_tau:
            return None
        g = b601_ik.gravity_torques(q_vec[:6])
        return np.append(g, 0.0)

    waypoints = []
    t_now = 0.0
    cur = q0.copy()

    def _append_hold(q_vec, steps):
        nonlocal t_now
        for _ in range(steps):
            waypoints.append(traj.waypoint(t_now, q_vec, _tau(q_vec)))
            t_now += period

    def _append_ramp(q_a, q_b, steps):
        nonlocal t_now
        for i in range(1, steps + 1):
            frac = traj.ease_fraction(i / steps, steps / control_hz)
            q_i = q_a + (q_b - q_a) * frac
            waypoints.append(traj.waypoint(t_now, q_i, _tau(q_i)))
            t_now += period

    _append_hold(cur, n_hold)
    for j in target_joints:
        for offset in (+amplitude, -amplitude, 0.0):
            nxt = q0.copy()
            nxt[j] = float(np.clip(q0[j] + offset, limits[j, 0] + 0.01, limits[j, 1] - 0.01))
            _append_ramp(cur, nxt, n_ramp)
            cur = nxt
            _append_hold(cur, n_hold)

    return traj.build(
        waypoints,
        control_hz=control_hz,
        limits=limits,
        steps=f"sysid step test joints={target_joints} amp={amplitude:.3f} rad",
    )


def estimate_delay_ms(t: np.ndarray, ref: np.ndarray, sig: np.ndarray, max_lag_ms: float = 120.0) -> float:
    """Estimate lag (ms) of `sig` behind `ref` via normalized cross-correlation."""
    if t.size < 4:
        return 0.0
    dt = float(np.median(np.diff(t)))
    if dt <= 1e-6:
        return 0.0
    r = ref - np.mean(ref)
    s = sig - np.mean(sig)
    if np.std(r) < 1e-5 or np.std(s) < 1e-5:
        return 0.0
    max_steps = min(t.size // 3, max(1, int(round((max_lag_ms / 1000.0) / dt))))
    best_lag = 0
    best_corr = -1e18
    for lag in range(-max_steps, max_steps + 1):
        if lag >= 0:
            a, b = r[: len(r) - lag], s[lag:]
        else:
            a, b = r[-lag:], s[: len(s) + lag]
        if a.size < 3:
            continue
        corr = float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    return round(best_lag * dt * 1000.0, 2)


def compare_logs(real_log: dict, sim_log: dict) -> dict:
    """Compare real vs. simulated `rebot-trajectory-log` v2 runs per joint."""
    r_samples = real_log.get("samples") or []
    s_samples = sim_log.get("samples") or []
    if len(r_samples) < 2 or len(s_samples) < 2:
        return {"ok": False, "error": "both logs need at least 2 samples", "per_joint": []}

    t_r = np.array([float(s["t"]) for s in r_samples], dtype=float)
    q_r = np.array([s["meas"] for s in r_samples], dtype=float)
    t_s = np.array([float(s["t"]) for s in s_samples], dtype=float)
    q_s = np.array([s["meas"] for s in s_samples], dtype=float)

    n = min(q_r.shape[1], q_s.shape[1])
    ids = list(real_log.get("ids") or range(1, n + 1))[:n]

    per_joint = []
    for j in range(n):
        q_s_interp = np.interp(t_r, t_s, q_s[:, j])
        diff = q_r[:, j] - q_s_interp
        delay_ms = estimate_delay_ms(t_r, q_s_interp, q_r[:, j])
        per_joint.append({
            "motor_id": int(ids[j]),
            "rms_diff_rad": round(float(np.sqrt(np.mean(diff ** 2))), 5),
            "max_diff_rad": round(float(np.max(np.abs(diff))), 5),
            "mean_bias_rad": round(float(np.mean(diff)), 5),
            "extra_delay_ms": delay_ms,
        })

    return {
        "ok": True,
        "samples_real": len(r_samples),
        "samples_sim": len(s_samples),
        "per_joint": per_joint,
    }


def fit_two_mass_compliance(
    real_log: dict,
    kp: list[float] | np.ndarray,
    *,
    joint_indices: tuple[int, ...] = (1, 2),
    hold_vel_thresh: float = 0.005,
    min_hold_samples: int = 8,
    tau_ff: list[float] | np.ndarray | None = None,
) -> dict:
    """Estimate effective motor-link compliance stiffness (Nm/rad) on gravity-loaded joints.

    Adapted from Yakamoz-27/rebot-b601-pingpong (`source/rebot_lab/dm_two_mass.py`):
    during steady holds, total sag is `(tau_g - tau_ff) / kp + tau_g / k_link`, so
    measuring residual sag beyond `(tau_g - tau_ff) / kp` estimates finite motor-link
    stiffness `k_link`. Pass `tau_ff` (per-joint or per-sample) when gravity feedforward
    was active during the hold.
    """
    samples = real_log.get("samples") or []
    if len(samples) < min_hold_samples:
        return {"ok": False, "error": "insufficient samples for compliance fit", "joints": []}

    t = np.array([float(s["t"]) for s in samples], dtype=float)
    cmd = np.array([s["cmd"] for s in samples], dtype=float)
    meas = np.array([s["meas"] for s in samples], dtype=float)
    kp_arr = np.asarray(kp, dtype=float).reshape(-1)
    ids = list(real_log.get("ids") or list(range(1, cmd.shape[1] + 1)))

    dt = np.maximum(np.diff(t), 1e-6)[:, None]
    cmd_vel = np.abs(np.diff(cmd, axis=0) / dt)
    steady = np.all(cmd_vel < float(hold_vel_thresh), axis=1)
    steady_idx = np.flatnonzero(steady) + 1
    if steady_idx.size < min_hold_samples:
        return {"ok": False, "error": "no steady hold window found", "joints": []}

    has_tau = all("tau" in s and s["tau"] is not None for s in samples)
    tau_arr = np.array([s["tau"] for s in samples], dtype=float) if has_tau else None
    ff_arr = None if tau_ff is None else np.asarray(tau_ff, dtype=float)

    results = []
    max_j = min(cmd.shape[1], kp_arr.size)
    for j in joint_indices:
        if j < 0 or j >= max_j:
            continue
        sag = cmd[steady_idx, j] - meas[steady_idx, j]
        if tau_arr is not None:
            load_tau = tau_arr[steady_idx, j]
        else:
            load_tau = np.array([
                float(b601_ik.gravity_torques(meas[idx, :6])[j]) if cmd.shape[1] >= 6 else 0.0
                for idx in steady_idx
            ], dtype=float)
        if ff_arr is None:
            ff_j = 0.0
        elif ff_arr.ndim == 1:
            ff_j = float(ff_arr[j]) if j < ff_arr.size else 0.0
        else:
            ff_j = ff_arr[steady_idx, j]
        kp_j = float(kp_arr[j])
        pd_sag = (load_tau - ff_j) / max(kp_j, 1e-6)
        extra_sag = sag - pd_sag
        mask = np.abs(load_tau) > 0.25
        if np.any(mask):
            denom = float(np.median(extra_sag[mask] / load_tau[mask]))
            k_est = (1.0 / denom) if denom > 1e-5 else float("inf")
        else:
            k_est = float("inf")
        results.append({
            "motor_id": int(ids[j]),
            "joint_index": int(j),
            "steady_samples": int(steady_idx.size),
            "median_sag_rad": round(float(np.median(sag)), 5),
            "median_extra_sag_rad": round(float(np.median(extra_sag)), 5),
            "estimated_stiffness_nm_rad": round(k_est, 2) if np.isfinite(k_est) else None,
        })

    return {"ok": True, "joints": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Write a step-response trajectory JSON")
    p_gen.add_argument("--out", type=Path, required=True)
    p_gen.add_argument("--amp", type=float, default=0.15)
    p_gen.add_argument("--hold-s", type=float, default=1.0)
    p_gen.add_argument("--hz", type=float, default=50.0)

    p_cmp = sub.add_parser("compare", help="Compare real and sim telemetry logs")
    p_cmp.add_argument("real_log", type=Path)
    p_cmp.add_argument("sim_log", type=Path)
    p_cmp.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        payload = build_step_trajectory(amplitude=args.amp, hold_s=args.hold_s, control_hz=args.hz)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {len(payload['waypoints'])} waypoints -> {args.out}")
        return 0

    real_log = json.loads(args.real_log.read_text(encoding="utf-8"))
    sim_log = json.loads(args.sim_log.read_text(encoding="utf-8"))
    res = compare_logs(real_log, sim_log)
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        for row in res["per_joint"]:
            print(
                f"motor {row['motor_id']}: rms={row['rms_diff_rad']:.4f} rad  "
                f"max={row['max_diff_rad']:.4f} rad  bias={row['mean_bias_rad']:+.4f} rad  "
                f"extra_delay={row['extra_delay_ms']:+.1f} ms"
            )
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
