#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Servo smoothness, tracking lag, and stick-slip report for `rebot-edge` logs.

Adapted from Yakamoz-27/rebot-b601-pingpong (`tools/servo_report.py`) to consume
`rebot-trajectory-log` v2 JSON files written by `rebot-edge --log` or stored in
`planner_server` telemetry.

Usage:
    python examples/host/tests/servo_report.py path/to/telemetry.json
    python examples/host/tests/servo_report.py path/to/telemetry.json --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _pct(arr: np.ndarray, q: float) -> float:
    return float(np.percentile(arr, q)) if arr.size else 0.0


def analyze_log(payload: dict, move_vel_thresh: float = 0.05, stick_vel_thresh: float = 0.01) -> dict:
    """Compute per-joint smoothness, tracking error, jerk, and stick-slip metrics.

    Args:
        payload: Parsed `rebot-trajectory-log` v2 dict containing `ids` and `samples`.
        move_vel_thresh: |cmd_vel| threshold (rad/s) considered "commanded motion".
        stick_vel_thresh: |meas_vel| threshold (rad/s) below which a moving joint is
            counted as sticking.
    """
    samples = payload.get("samples") or []
    ids = list(payload.get("ids") or [])
    if len(samples) < 2:
        return {
            "ok": False,
            "error": "need at least 2 samples to analyze servo smoothness",
            "sample_count": len(samples),
            "ids": ids,
            "per_joint": [],
        }

    t = np.array([float(s["t"]) for s in samples], dtype=float)
    cmd = np.array([s["cmd"] for s in samples], dtype=float)
    meas = np.array([s["meas"] for s in samples], dtype=float)
    n_joints = cmd.shape[1]
    if not ids or len(ids) != n_joints:
        ids = list(range(1, n_joints + 1))

    dt = np.diff(t)
    valid_dt = dt[dt > 1e-9]
    dt_ms = valid_dt * 1000.0
    control_hz = float(payload.get("control_hz") or (1.0 / np.median(valid_dt) if valid_dt.size else 50.0))
    expected_ms = 1000.0 / max(control_hz, 1e-6)
    late_ticks = int(np.sum(dt_ms > expected_ms * 1.25))

    dt_safe = np.maximum(dt, 1e-6)[:, None]
    cmd_vel = np.diff(cmd, axis=0) / dt_safe

    # Prefer hardware-decoded velocity when present on every sample; fall back to finite diff.
    if all("vel" in s and s["vel"] is not None for s in samples):
        meas_vel_all = np.array([s["vel"] for s in samples], dtype=float)
        meas_vel = meas_vel_all[1:]
    else:
        meas_vel = np.diff(meas, axis=0) / dt_safe

    has_tau = all("tau" in s and s["tau"] is not None for s in samples)
    tau_arr = np.array([s["tau"] for s in samples], dtype=float) if has_tau else None

    per_joint = []
    for j in range(n_joints):
        err = cmd[:, j] - meas[:, j]
        rms_err = float(np.sqrt(np.mean(err ** 2)))
        max_err = float(np.max(np.abs(err)))

        moving = np.abs(cmd_vel[:, j]) > move_vel_thresh
        n_moving = int(np.sum(moving))
        stick_ratio = float(np.mean(np.abs(meas_vel[moving, j]) < stick_vel_thresh)) if n_moving > 0 else 0.0

        # Finite-difference jerk (rad/s^3) on commanded vs measured motion.
        if len(valid_dt) >= 3:
            dt_mid = np.maximum(dt[1:], 1e-6)
            cmd_acc = np.diff(cmd_vel[:, j]) / dt_mid
            meas_acc = np.diff(meas_vel[:, j]) / dt_mid
            dt_j = np.maximum(dt[2:], 1e-6)
            cmd_jerk_p95 = _pct(np.abs(np.diff(cmd_acc) / dt_j), 95.0)
            meas_jerk_p95 = _pct(np.abs(np.diff(meas_acc) / dt_j), 95.0)
        else:
            cmd_jerk_p95 = 0.0
            meas_jerk_p95 = 0.0

        row = {
            "motor_id": int(ids[j]),
            "rms_error_rad": round(rms_err, 5),
            "max_error_rad": round(max_err, 5),
            "stick_ratio": round(stick_ratio, 4),
            "moving_samples": n_moving,
            "cmd_jerk_p95": round(cmd_jerk_p95, 2),
            "meas_jerk_p95": round(meas_jerk_p95, 2),
        }
        if tau_arr is not None:
            row["tau_rms_nm"] = round(float(np.sqrt(np.mean(tau_arr[:, j] ** 2))), 3)
            row["tau_peak_nm"] = round(float(np.max(np.abs(tau_arr[:, j]))), 3)
        per_joint.append(row)

    return {
        "ok": True,
        "sample_count": len(samples),
        "duration_s": round(float(t[-1] - t[0]), 4),
        "control_hz": round(control_hz, 2),
        "timing": {
            "mean_ms": round(float(np.mean(dt_ms)), 3) if dt_ms.size else 0.0,
            "p95_ms": round(_pct(dt_ms, 95.0), 3),
            "max_ms": round(float(np.max(dt_ms)), 3) if dt_ms.size else 0.0,
            "late_ticks": late_ticks,
        },
        "encoder_glitches": int(payload.get("encoder_glitches") or 0),
        "per_joint": per_joint,
    }


def format_report(report: dict) -> str:
    if not report.get("ok"):
        return f"servo_report: {report.get('error', 'invalid log')}"
    tm = report["timing"]
    lines = [
        f"Samples: {report['sample_count']} ({report['duration_s']:.2f}s @ {report['control_hz']:.1f} Hz)",
        f"Loop dt: mean={tm['mean_ms']:.2f} ms  p95={tm['p95_ms']:.2f} ms  max={tm['max_ms']:.2f} ms  late={tm['late_ticks']}",
    ]
    if report.get("encoder_glitches"):
        lines.append(f"Encoder glitches filtered: {report['encoder_glitches']}")
    lines.append("")
    lines.append(
        f"{'id':>3}  {'rms_err':>8}  {'max_err':>8}  {'stick%':>7}  {'cmd_j95':>9}  {'meas_j95':>9}  {'tau_pk':>7}"
    )
    for row in report["per_joint"]:
        tau_pk = f"{row['tau_peak_nm']:.2f}" if "tau_peak_nm" in row else "-"
        lines.append(
            f"{row['motor_id']:>3}  {row['rms_error_rad']:>8.4f}  {row['max_error_rad']:>8.4f}  "
            f"{100.0 * row['stick_ratio']:>6.1f}%  {row['cmd_jerk_p95']:>9.1f}  "
            f"{row['meas_jerk_p95']:>9.1f}  {tau_pk:>7}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_path", type=Path, help="Path to rebot-trajectory-log JSON file")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report")
    parser.add_argument("--max-error-rad", type=float, default=None, help="Fail if any joint max error exceeds this")
    parser.add_argument("--max-stick-ratio", type=float, default=None, help="Fail if any joint stick ratio exceeds this")
    args = parser.parse_args(argv)

    payload = json.loads(args.log_path.read_text(encoding="utf-8"))
    report = analyze_log(payload)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))

    if not report.get("ok"):
        return 1
    if args.max_error_rad is not None:
        if any(r["max_error_rad"] > args.max_error_rad for r in report["per_joint"]):
            return 2
    if args.max_stick_ratio is not None:
        if any(r["stick_ratio"] > args.max_stick_ratio for r in report["per_joint"]):
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
