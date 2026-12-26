#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-plan / post-run limit-saturation & safety audit for B601 trajectories and logs.

Adapted from Yakamoz-27/rebot-b601-pingpong (`tools/check_return_log.py`).
Flags joints pinned near their window limits, torque ceilings near saturation,
excessive step jumps, or high follow errors before promoting a shadow/sim run
to live hardware.

Usage:
    python apps/host/tests/check_trajectory_log.py path/to/plan_or_log.json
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


def _default_limits(n_joints: int) -> np.ndarray:
    base = np.asarray(b601_ik.LIMITS, dtype=float)
    if n_joints <= len(base):
        return base[:n_joints]
    # Append motor 7 (gripper) nominal range [0.0, 5.2] rad.
    extra = np.array([[0.0, 5.2]] * (n_joints - len(base)), dtype=float)
    return np.vstack([base, extra])


def audit_trajectory(
    payload: dict,
    limit_margin_rad: float = 0.02,
    pin_fraction_warn: float = 0.15,
    torque_ratio_warn: float = 0.90,
    follow_error_warn_rad: float = 0.12,
) -> dict:
    """Audit either a `rebot-joint-trajectory` or a `rebot-trajectory-log` payload."""
    fmt = payload.get("format", "")
    is_log = fmt == "rebot-trajectory-log" or "samples" in payload
    if is_log:
        rows = payload.get("samples") or []
        q_arr = np.array([r["cmd"] for r in rows], dtype=float) if rows else np.zeros((0, 0))
        meas_arr = np.array([r["meas"] for r in rows], dtype=float) if rows else None
        tau_arr = (
            np.array([r["tau"] for r in rows], dtype=float)
            if rows and all("tau" in r and r["tau"] is not None for r in rows)
            else None
        )
    else:
        rows = payload.get("waypoints") or []
        q_arr = np.array([r["q"] for r in rows], dtype=float) if rows else np.zeros((0, 0))
        meas_arr = None
        tau_arr = (
            np.array([r["tau"] for r in rows], dtype=float)
            if rows and all("tau" in r and r["tau"] is not None for r in rows)
            else None
        )

    if q_arr.size == 0:
        return {"ok": False, "warnings": ["empty trajectory or log"], "per_joint": []}

    n_steps, n_joints = q_arr.shape
    ids = list(payload.get("ids") or range(1, n_joints + 1))
    raw_limits = payload.get("limits")
    limits = (
        np.asarray(raw_limits, dtype=float)
        if raw_limits and len(raw_limits) == n_joints
        else _default_limits(n_joints)
    )

    warnings: list[str] = []
    per_joint: list[dict] = []

    for j in range(n_joints):
        motor_id = int(ids[j])
        lo, hi = float(limits[j, 0]), float(limits[j, 1])
        q_j = q_arr[:, j]
        near_lo = np.sum(q_j <= lo + limit_margin_rad)
        near_hi = np.sum(q_j >= hi - limit_margin_rad)
        pin_frac = float(near_lo + near_hi) / float(n_steps)
        max_step = float(np.max(np.abs(np.diff(q_j)))) if n_steps >= 2 else 0.0

        entry = {
            "motor_id": motor_id,
            "q_min": round(float(np.min(q_j)), 4),
            "q_max": round(float(np.max(q_j)), 4),
            "limit": [round(lo, 4), round(hi, 4)],
            "pinned_fraction": round(pin_frac, 4),
            "max_step_rad": round(max_step, 4),
        }

        # Motor 7 (gripper) intentionally rests at open/closed stops; only warn on arm joints 1..6.
        if motor_id <= 6 and pin_frac >= pin_fraction_warn:
            warnings.append(
                f"motor {motor_id} pinned within {limit_margin_rad:.3f} rad of limit "
                f"for {100.0 * pin_frac:.1f}% of samples"
            )
        if max_step > traj.MAX_JOINT_STEP:
            warnings.append(
                f"motor {motor_id} step {max_step:.3f} rad exceeds MAX_JOINT_STEP ({traj.MAX_JOINT_STEP:.2f})"
            )

        if tau_arr is not None:
            ceil = float(traj.EFFORT_LIMITS.get(motor_id, 14.0))
            tau_pk = float(np.max(np.abs(tau_arr[:, j])))
            tau_ratio = tau_pk / max(ceil, 1e-6)
            entry["tau_peak_nm"] = round(tau_pk, 3)
            entry["tau_ratio"] = round(tau_ratio, 3)
            if tau_ratio >= torque_ratio_warn:
                warnings.append(
                    f"motor {motor_id} peak torque {tau_pk:.2f} Nm is {100.0 * tau_ratio:.0f}% of {ceil:.1f} Nm ceiling"
                )

        if meas_arr is not None:
            max_err = float(np.max(np.abs(q_j - meas_arr[:, j])))
            entry["max_follow_error_rad"] = round(max_err, 4)
            if motor_id <= 6 and max_err >= follow_error_warn_rad:
                warnings.append(
                    f"motor {motor_id} max follow error {max_err:.3f} rad >= {follow_error_warn_rad:.3f} rad"
                )

        per_joint.append(entry)

    return {
        "ok": len(warnings) == 0,
        "kind": "log" if is_log else "trajectory",
        "samples": n_steps,
        "warnings": warnings,
        "per_joint": per_joint,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Trajectory or telemetry log JSON")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    payload = json.loads(args.path.read_text(encoding="utf-8"))
    result = audit_trajectory(payload)
    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        status = "OK" if result["ok"] else "WARNING"
        print(f"[{status}] audited {result['samples']} samples ({result['kind']})")
        for w in result["warnings"]:
            print(f"  - {w}")
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
