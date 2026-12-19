#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B601 3D motion primitive planner & policy transport bridge.

Bridges X-Harness's ManiSkill3 / SimplerEnv / RoboCasa365 / Kitchen primitive
actions (`move`, `pick`, `place`, `push`, `wipe`, `gripper`) onto the pure-numpy
reBot B601-RS kinematic model (`examples/host/app/rebot_ik.py`) and produces
`rebot-joint-trajectory` JSON waypoints with Pinocchio/URDF gravity feedforward
torques (`tau`), validated against `rebot-edge` safety limits.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contract import (
    GRIPPER_MAX_RAD,
    GRIPPER_MIN_RAD,
    InfrastructureError,
    MAX_STEP_RAD,
    ProgramError,
)
from .safety import validate_joint_chunk

# Ensure examples/host/app is importable for rebot_ik
_APP_DIR = Path(__file__).resolve().parent.parent / "app"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import rebot_ik  # noqa: E402

# Comfortable mid-workspace seed pose within URDF limits (motors 1..6)
DEFAULT_HOME_Q = np.array([0.0, 0.9, 1.35, 0.0, -0.6, 0.0], dtype=float)
GRIPPER_OPEN_RAD = 4.90
GRIPPER_CLOSED_RAD = 1.20


def gripper_norm_to_rad(value: float) -> float:
    """Map X-Harness normalized gripper [-1 closed, +1 open] -> B601 [0, 5] rad."""
    clamped = max(-1.0, min(1.0, float(value)))
    t = 0.5 * (clamped + 1.0)
    return round(GRIPPER_CLOSED_RAD + t * (GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD), 4)


def gripper_rad_to_norm(rad: float) -> float:
    """Map B601 gripper [0, 5] rad -> X-Harness [-1, +1]."""
    span = GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD
    t = (float(rad) - GRIPPER_CLOSED_RAD) / span
    return max(-1.0, min(1.0, 2.0 * t - 1.0))


def _interpolate_waypoints(
    q_start: np.ndarray,
    q_end: np.ndarray,
    *,
    max_step_rad: float = MAX_STEP_RAD * 0.5,
    min_steps: int = 2,
) -> np.ndarray:
    """Linearly interpolate joint space so every step stays strictly under max_step_rad."""
    diff = np.abs(q_end - q_start)
    max_delta = float(np.max(diff))
    steps = max(min_steps, int(math.ceil(max_delta / max(1e-6, max_step_rad))))
    alphas = np.linspace(0.0, 1.0, steps + 1)[1:]
    return np.array([(1.0 - a) * q_start + a * q_end for a in alphas], dtype=float)


class B601PrimitivePlanner:
    """Pure-numpy 3D primitive planner for reBot B601-RS using `rebot_ik`."""

    def __init__(self, *, rate_hz: float = 30.0, inverted: bool = False) -> None:
        self.rate_hz = float(rate_hz)
        self.inverted = bool(inverted)
        self.limits = np.asarray(rebot_ik.LIMITS, dtype=float)

    def forward_xyz(self, q_arm: Sequence[float]) -> Tuple[float, float, float]:
        T = rebot_ik.forward(np.asarray(q_arm, dtype=float))
        pos = T[:3, 3]
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    def solve_xyz(
        self,
        xyz: Sequence[float],
        seed_q: Sequence[float],
        *,
        rot: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Solve 6-DOF IK for target xyz; returns (q_arm[6], position_error_m)."""
        target = rebot_ik.pose(np.asarray(xyz, dtype=float), rot)
        q_seed = np.asarray(seed_q, dtype=float)
        # Try from current seed first, then fallback to home seed for better convergence
        best_q = None
        best_err = float("inf")
        for candidate_seed in (q_seed, DEFAULT_HOME_Q):
            res = rebot_ik.ik(target, candidate_seed, rot_weight=0.0 if rot is None else 0.5)
            q_sol = np.asarray(res[0] if isinstance(res, tuple) else res, dtype=float)
            pos = np.asarray(rebot_ik.forward(q_sol)[:3, 3], dtype=float)
            err = float(np.linalg.norm(pos - np.asarray(xyz, dtype=float)))
            if err < best_err:
                best_err = err
                best_q = q_sol
            if best_err < 0.005:
                break
        if best_q is None or not np.all(np.isfinite(best_q)):
            raise InfrastructureError(f"B601 IK failed to converge for target {xyz}")
        return best_q, best_err

    def plan_segment(
        self,
        q7_start: Sequence[float],
        target_xyz: Sequence[float],
        *,
        gripper_rad: Optional[float] = None,
        approach_dz: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        """Plan a validated 7-DOF joint chunk from q7_start to target_xyz."""
        q_cur = np.asarray(q7_start, dtype=float)
        if q_cur.shape != (7,):
            raise InfrastructureError(f"Expected 7-DOF state, got shape {q_cur.shape}")
        g_target = float(q_cur[6]) if gripper_rad is None else float(gripper_rad)
        g_target = max(GRIPPER_MIN_RAD, min(GRIPPER_MAX_RAD, g_target))

        waypoints: List[np.ndarray] = []
        cur_arm = q_cur[:6].copy()
        cur_g = float(q_cur[6])

        targets: List[Tuple[float, float, float]] = []
        if approach_dz > 0.0:
            targets.append((float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]) + approach_dz))
        targets.append((float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])))

        last_err = 0.0
        for idx, pt in enumerate(targets):
            q_sol, err = self.solve_xyz(pt, cur_arm)
            last_err = err
            seg_g = cur_g if idx < len(targets) - 1 else g_target
            start7 = np.concatenate([cur_arm, [cur_g]])
            end7 = np.concatenate([q_sol, [seg_g]])
            interp = _interpolate_waypoints(start7, end7)
            waypoints.extend(interp)
            cur_arm = q_sol
            cur_g = seg_g

        chunk = validate_joint_chunk(waypoints, self.limits, prev_q=q_cur)
        return chunk, last_err

    def to_edge_trajectory(self, chunk: np.ndarray, *, task_name: str = "xharness") -> Dict[str, Any]:
        """Serialize a validated (N, 7) chunk into `rebot-edge` trajectory JSON with gravity tau."""
        arr = validate_joint_chunk(chunk, self.limits)
        g_scalar = -9.80665 if self.inverted else 9.80665
        frames = []
        dt = 1.0 / self.rate_hz
        for i in range(arr.shape[0]):
            q_arm = arr[i, :6]
            tau_arm = rebot_ik.gravity_torques(q_arm, gravity=g_scalar, include_fingers=True)
            tau7 = [round(float(x), 4) for x in tau_arm] + [0.0]
            frames.append({
                "t": round(i * dt, 4),
                "q": [round(float(x), 5) for x in arr[i]],
                "tau": tau7,
            })
        return {
            "format": "rebot-joint-trajectory",
            "version": 1,
            "source": f"xharness:{task_name}",
            "rate_hz": self.rate_hz,
            "ids": [1, 2, 3, 4, 5, 6, 7],
            "limits": {
                "lower": [float(x) for x in self.limits[:, 0]] + [GRIPPER_MIN_RAD],
                "upper": [float(x) for x in self.limits[:, 1]] + [GRIPPER_MAX_RAD],
            },
            "waypoints": frames,
        }


class PolicyTransport:
    """Minimal base-policy transport for Stage 2 (HTTP POST /act) or local callable."""

    def __init__(self, endpoint: Optional[Any] = None, *, timeout_s: float = 10.0) -> None:
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)

    def predict(self, obs: Dict[str, Any], instruction: str) -> Dict[str, Any]:
        if self.endpoint is None:
            raise ProgramError("No base policy configured (set XHARNESS_POLICY_URL or pass a callable)")
        if callable(self.endpoint):
            return self.endpoint(obs, instruction)
        if isinstance(self.endpoint, str) and self.endpoint.startswith(("http://", "https://")):
            payload = json.dumps({"obs": obs, "instruction": instruction}).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint.rstrip("/") + "/act",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                raise InfrastructureError(f"Policy HTTP server {self.endpoint!r} failed: {exc}") from exc
        raise InfrastructureError(f"Unsupported policy endpoint {self.endpoint!r}")
