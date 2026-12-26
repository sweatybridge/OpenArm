#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Arm-only sim2real replay: replay real commanded targets in MuJoCo/MIT sim.

Adapted from Yakamoz-27/rebot-b601-pingpong (`tools/replay_sim2real.py`).
Extracts `(t, cmd)` from a recorded real `rebot-trajectory-log` v2 file,
replays those exact commands through `MujocoEdgeSimulator`, and compares
simulated vs. real measured joint angles—isolating arm dynamics / gravity sag
mismatch from camera or perception error.

Usage:
    python apps/host/tests/replay_sim2real.py real_telemetry.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
HOST_APP = TESTS_DIR.parent / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(TESTS_DIR.parent / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
for p in (str(TESTS_DIR), str(HOST_APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco_edge  # noqa: E402
import b601_ik  # noqa: E402
import sysid  # noqa: E402
import traj  # noqa: E402


def trajectory_from_log(real_log: dict, include_gravity_tau: bool = True) -> dict:
    """Reconstruct a valid `rebot-joint-trajectory` JSON from a telemetry log's `cmd` series."""
    samples = real_log.get("samples") or []
    if len(samples) < 2:
        raise ValueError("log needs at least 2 samples to replay")
    hz = float(real_log.get("control_hz") or traj.DEFAULT_HZ)
    t0 = float(samples[0]["t"])
    arm_limits = np.asarray(b601_ik.LIMITS, dtype=float)
    limits = np.vstack([arm_limits, np.array([[0.0, 5.2]])])

    waypoints = []
    for s in samples:
        q = np.asarray(s["cmd"], dtype=float)
        tau = None
        if include_gravity_tau and q.size >= 6:
            g = b601_ik.gravity_torques(q[:6])
            tau = np.append(g, np.zeros(q.size - 6))
        waypoints.append(traj.waypoint(float(s["t"]) - t0, q, tau))

    n_joints = len(samples[0]["cmd"])
    extra = None
    if n_joints != len(traj.IDS):
        extra = {"ids": list(real_log.get("ids") or range(1, n_joints + 1))[:n_joints]}

    return traj.build(
        waypoints,
        control_hz=hz,
        limits=limits[:n_joints],
        steps="replayed from real telemetry log",
        extra=extra,
    )


def replay_log(
    real_log: dict,
    xml_path: Path | str | None = None,
    include_gravity_tau: bool = True,
) -> dict:
    """Replay `real_log` commands in `MujocoEdgeSimulator` and compare against real `meas`."""
    reconstructed = trajectory_from_log(real_log, include_gravity_tau=include_gravity_tau)
    sim = mujoco_edge.MujocoEdgeSimulator(xml_path=xml_path)
    kp_map = real_log.get("kp") or {}
    kd_map = real_log.get("kd") or {}
    kp_spec = ",".join(f"{k}:{v}" for k, v in kp_map.items()) if kp_map else None
    kd_spec = ",".join(f"{k}:{v}" for k, v in kd_map.items()) if kd_map else None

    sim_res = sim.play_trajectory(reconstructed, kp_spec=kp_spec, kd_spec=kd_spec)
    comparison = sysid.compare_logs(real_log, sim_res["telemetry"])
    return {
        "ok": comparison.get("ok", False),
        "backend": sim_res["backend"],
        "comparison": comparison,
        "sim_telemetry": sim_res["telemetry"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real_log", type=Path, help="Recorded real rebot-trajectory-log JSON")
    parser.add_argument("--xml", type=Path, default=None, help="Optional rs_arm.xml for MuJoCo backend")
    parser.add_argument("--no-gravity-tau", action="store_true", help="Replay without Pinocchio/URDF gravity tau")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    real_log = json.loads(args.real_log.read_text(encoding="utf-8"))
    out = replay_log(real_log, xml_path=args.xml, include_gravity_tau=not args.no_gravity_tau)
    if args.as_json:
        print(json.dumps({k: v for k, v in out.items() if k != "sim_telemetry"}, indent=2))
    else:
        print(f"Replay backend: {out['backend']}")
        for row in out["comparison"]["per_joint"]:
            print(
                f"  motor {row['motor_id']}: rms={row['rms_diff_rad']:.4f} rad  "
                f"max={row['max_diff_rad']:.4f} rad  bias={row['mean_bias_rad']:+.4f} rad  "
                f"extra_delay={row['extra_delay_ms']:+.1f} ms"
            )
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
