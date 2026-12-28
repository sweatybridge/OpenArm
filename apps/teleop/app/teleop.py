#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Internet teleoperation retargeting, filtering, and session management for SO-101 leader arms.

Supports two target follower kinds from one SO-101 5+1 DOF leader stream:
- `so101` (homogeneous, 5+1 DOF -> 5+1 DOF): direct joint-space retargeting with a
  pose-match safety gate (or relative joint clutch), One-Euro smoothing, joint-limit
  clamping, and per-tick slew-rate limiting.
- `b601` (heterogeneous, 5+1 DOF -> 6+1 DOF): clutch-gated relative Cartesian
  retargeting (`so101_ik.forward` -> workspace-scaled delta -> `b601_ik.ik` seeded
  from the previous command), linear gripper mapping (`[0.0, 1.5]` rad -> `[0.0, 4.90]`
  rad), gravity feedforward, table `min_z` guard, and `multi_arm` inter-arm clearance
  check.
"""
from __future__ import annotations

import logging
import math
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
_HOST_LIB = _HERE.parents[1] / "host" / "lib"
if _HOST_LIB.is_dir() and str(_HOST_LIB) not in sys.path:
    sys.path.append(str(_HOST_LIB))

import multi_arm
import b601_ik
import so101_ik

SO101_LEADER_DOF = 6  # 5 arm joints + motor 6 gripper
B601_FOLLOWER_DOF = 7  # 6 arm joints + motor 7 gripper

DEFAULT_HZ = 50
DEFAULT_WATCHDOG_MS = 250
MAX_WATCHDOG_MS = 500
DEFAULT_MAX_STEP_RAD = 0.08  # 4.0 rad/s at 50 Hz
MAX_STEP_RAD = 0.12
MAX_VEL_RAD_S = 6.0  # angular velocity ceiling independent of hz
DEFAULT_POSE_MATCH_TOL_RAD = 0.15
DEFAULT_B601_GRIP_MATCH_TOL_RAD = 0.50
DEFAULT_ALIGN_VEL_RAD_S = 0.6  # gentle catch-up rate during smooth alignment (~34 deg/s)
MIN_ALIGN_VEL_RAD_S = 0.1
MAX_ALIGN_VEL_RAD_S = 1.2
SO101_JOINT_LABELS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
DEFAULT_POS_SCALE = 1.2  # B601 reach (~600 mm) / SO-101 reach (~500 mm)
MAX_POS_SCALE = 1.5
DEFAULT_ROT_WEIGHT = 0.25  # soft orientation weight for 5-DOF leader -> 6-DOF follower
DEFAULT_MIN_Z_M = 0.015
MIN_Z_FLOOR_M = 0.015
DEFAULT_INTER_ARM_CLEARANCE_M = 0.02
DEFAULT_SELF_CLEARANCE_M = 0.0
# Tighter physical half-widths (m) for SO-101 self-collision (STS3215 servos & brackets),
# distinct from the more conservatively padded `so101_ik.SO101_LINK_RADII` used for inter-arm guards.
SO101_SELF_LINK_RADII = (0.036, 0.022, 0.020, 0.018, 0.018, 0.020)
MAX_IK_POS_ERR_M = 0.05  # hold instead of chasing unreachable targets > 5 cm away
MAX_IK_JUMP_RAD = 0.60  # hold instead of executing sudden elbow-flip IK jumps
KEEPALIVE_INTERVAL_S = 0.2  # upper bound; actual keepalive is min(this, 0.4 * watchdog_s)
IDLE_REAP_GRACE_S = 11.0  # slightly longer than edge TELEOP_IDLE_ABORT_S (10s)
MAX_CONSECUTIVE_EDGE_ERRORS = 5
MAX_TELEOP_SEQ = (1 << 63) - 1
MAX_LEADER_Q_RAD = 2.0 * math.pi


class OneEuroFilter:
    """Per-channel One-Euro adaptive low-pass filter (Casiez et al., 2012)."""

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        if not (
            math.isfinite(self.min_cutoff)
            and math.isfinite(self.beta)
            and math.isfinite(self.d_cutoff)
        ):
            raise ValueError("OneEuroFilter parameters must be finite")
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def snapshot(self) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
        return (
            None if self._x_prev is None else self._x_prev.copy(),
            None if self._dx_prev is None else self._dx_prev.copy(),
            self._t_prev,
        )

    def restore(self, snap: tuple[np.ndarray | None, np.ndarray | None, float | None]) -> None:
        x_prev, dx_prev, t_prev = snap
        self._x_prev = None if x_prev is None else x_prev.copy()
        self._dx_prev = None if dx_prev is None else dx_prev.copy()
        self._t_prev = t_prev

    def filter(self, x: np.ndarray, t_s: float) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        t_val = float(t_s)
        if not math.isfinite(t_val) or not np.all(np.isfinite(arr)):
            raise ValueError("OneEuroFilter received non-finite input")
        if self._x_prev is None or self._t_prev is None or self._dx_prev is None:
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(arr)
            self._t_prev = t_val
            return arr.copy()

        dt = t_val - self._t_prev
        if not math.isfinite(dt) or dt <= 1e-5:
            dt = 1.0 / DEFAULT_HZ

        with np.errstate(over="ignore", invalid="ignore"):
            dx = (arr - self._x_prev) / dt
            a_d = self._alpha(self.d_cutoff, dt)
            dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

            cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
            a_x = self._alpha(cutoff, dt)
            x_hat = a_x * arr + (1.0 - a_x) * self._x_prev

        if not (np.all(np.isfinite(x_hat)) and np.all(np.isfinite(dx_hat))):
            raise ValueError("OneEuroFilter produced non-finite output")

        self._t_prev = t_val
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


def map_so101_gripper_to_b601(q_leader_grip: float) -> float:
    """Map SO-101 motor 6 angle (`[0.0, 1.5]` rad) to B601 motor 7 (`[0.0, 4.90]` rad)."""
    lo_s = float(so101_ik.GRIPPER["motor6_closed"])
    hi_s = float(so101_ik.GRIPPER["motor6_open"])
    frac = (float(q_leader_grip) - lo_s) / max(hi_s - lo_s, 1e-6)
    frac = max(0.0, min(1.0, frac))
    lo_b = max(0.0, float(b601_ik.GRIPPER["motor7_closed"]))
    hi_b = float(b601_ik.GRIPPER["motor7_open"])
    return lo_b + frac * (hi_b - lo_b)


def clamp_slew(q_prev: np.ndarray, q_target: np.ndarray, max_step: float) -> np.ndarray:
    """Clamp per-tick joint step to `[-max_step, +max_step]`."""
    delta = np.asarray(q_target, dtype=float) - np.asarray(q_prev, dtype=float)
    step = np.clip(delta, -abs(max_step), abs(max_step))
    return np.asarray(q_prev, dtype=float) + step


def _validate_leader_q(raw_q: Any) -> np.ndarray:
    if not isinstance(raw_q, (list, tuple)) or len(raw_q) != SO101_LEADER_DOF:
        raise ValueError(f"leader 'q' must be a {SO101_LEADER_DOF}-element list of finite radians")
    vals: list[float] = []
    for v in raw_q:
        if isinstance(v, bool):
            raise ValueError("leader 'q' must not contain boolean values")
        fv = float(v)
        if not math.isfinite(fv) or abs(fv) > MAX_LEADER_Q_RAD:
            raise ValueError(f"leader 'q' value {fv!r} out of finite range [-2*pi, 2*pi]")
        vals.append(fv)
    return np.asarray(vals, dtype=float)


@dataclass
class TeleopConfig:
    arm_id: str
    arm_kind: str  # "so101" | "b601"
    hz: int = DEFAULT_HZ
    watchdog_ms: int = DEFAULT_WATCHDOG_MS
    max_step_rad: float = DEFAULT_MAX_STEP_RAD
    pose_match_tol_rad: float = DEFAULT_POSE_MATCH_TOL_RAD
    align_vel_rad_s: float = DEFAULT_ALIGN_VEL_RAD_S
    pos_scale: float = DEFAULT_POS_SCALE
    rot_weight: float = DEFAULT_ROT_WEIGHT
    min_z: float = DEFAULT_MIN_Z_M
    inter_arm_min_clearance_m: float = DEFAULT_INTER_ARM_CLEARANCE_M
    filter_min_cutoff: float = 1.5
    filter_beta: float = 0.04

    @property
    def mode(self) -> str:
        return "joint" if self.arm_kind == "so101" else "cartesian"

    def __post_init__(self) -> None:
        self.arm_kind = self.arm_kind.lower().strip()
        if self.arm_kind not in ("so101", "b601"):
            raise ValueError(f"unsupported arm_kind {self.arm_kind!r}")
        for name in ("max_step_rad", "pose_match_tol_rad", "align_vel_rad_s", "pos_scale", "rot_weight", "min_z"):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite")
        self.hz = max(10, min(100, int(self.hz)))
        self.watchdog_ms = max(100, min(MAX_WATCHDOG_MS, int(self.watchdog_ms)))
        vel_step = MAX_VEL_RAD_S / float(self.hz)
        self.max_step_rad = min(max(0.005, min(MAX_STEP_RAD, float(self.max_step_rad))), vel_step)
        self.align_vel_rad_s = max(MIN_ALIGN_VEL_RAD_S, min(MAX_ALIGN_VEL_RAD_S, float(self.align_vel_rad_s)))
        self.pos_scale = max(0.1, min(MAX_POS_SCALE, float(self.pos_scale)))
        self.rot_weight = max(0.0, min(1.0, float(self.rot_weight)))
        self.min_z = max(MIN_Z_FLOOR_M, float(self.min_z))


@dataclass
class TeleopSession:
    """Stateful retargeter and safety gate for one active SO-101 leader teleop session."""

    session_id: str
    config: TeleopConfig
    initial_follower_q: np.ndarray
    owner_peer_id: str | None = None
    b601_base_pose: tuple[float, ...] = tuple(multi_arm.DEFAULT_B601_BASE_POSE)
    so101_base_pose: tuple[float, ...] = tuple(multi_arm.DEFAULT_SO101_BASE_POSE)
    partner_collision_guard: str = "not_applicable"
    created_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        expected_dof = SO101_LEADER_DOF if self.config.arm_kind == "so101" else B601_FOLLOWER_DOF
        q0 = np.asarray(self.initial_follower_q, dtype=float)
        if q0.ndim != 1 or not np.all(np.isfinite(q0)):
            raise ValueError("initial_follower_q must be a 1D sequence of finite joint angles")
        if q0.shape[0] < expected_dof:
            pad = np.zeros(expected_dof - q0.shape[0], dtype=float)
            q0 = np.concatenate([q0, pad])
        raw_q0 = q0[:expected_dof].copy()
        if not np.all(np.isfinite(raw_q0)):
            raise ValueError("initial_follower_q contains non-finite values")
        for pose_name, pose_vals in (
            ("b601_base_pose", self.b601_base_pose),
            ("so101_base_pose", self.so101_base_pose),
        ):
            if not np.all(np.isfinite(np.asarray(pose_vals, dtype=float))):
                raise ValueError(f"{pose_name} contains non-finite values")
        self.q_cmd: np.ndarray = (
            self._clamp_so101(raw_q0)
            if self.config.arm_kind == "so101"
            else self._clamp_b601(raw_q0)
        )
        self.filter = OneEuroFilter(
            min_cutoff=self.config.filter_min_cutoff,
            beta=self.config.filter_beta,
        )
        self.last_seq: int = -1
        self.last_leader_q: np.ndarray | None = None
        self.frames_ok: int = 0
        self.frames_dropped: int = 0
        self.last_rx_monotonic: float = self.created_at
        self._last_edge_send_monotonic: float | None = None
        self._last_motion_monotonic: float | None = None
        self._consecutive_edge_errors: int = 0
        if self.config.arm_kind == "b601":
            tau0 = b601_ik.motor_gravity_torques(self.q_cmd[:6])
            if not np.all(np.isfinite(tau0)):
                raise ValueError("initial B601 gravity feedforward torques are non-finite")
            self._last_tau_ff: list[float] | None = [round(float(v), 4) for v in tau0] + [0.0]
        else:
            self._last_tau_ff = None
        self.matched: bool = False
        self.clutch_active: bool = False
        self._gripper_matched: bool = False
        self._leader_ref_T: np.ndarray | None = None
        self._follower_ref_T: np.ndarray | None = None
        self._hold_resend_pending: bool = False
        self._last_edge_q_cmd: np.ndarray | None = None
        self.state: str = "disengaged"

    def snapshot(self) -> dict[str, Any]:
        """Capture all mutable control/filter state so edge errors/drops can roll back atomically."""
        return {
            "q_cmd": self.q_cmd.copy(),
            "_last_tau_ff": list(self._last_tau_ff) if self._last_tau_ff is not None else None,
            "_last_edge_send_monotonic": self._last_edge_send_monotonic,
            "_last_motion_monotonic": self._last_motion_monotonic,
            "clutch_active": self.clutch_active,
            "matched": self.matched,
            "_gripper_matched": self._gripper_matched,
            "_leader_ref_T": None if self._leader_ref_T is None else self._leader_ref_T.copy(),
            "_follower_ref_T": None if self._follower_ref_T is None else self._follower_ref_T.copy(),
            "_hold_resend_pending": self._hold_resend_pending,
            "state": self.state,
            "filter": self.filter.snapshot(),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.q_cmd = snap["q_cmd"].copy()
        self._last_tau_ff = list(snap["_last_tau_ff"]) if snap["_last_tau_ff"] is not None else None
        self._last_edge_send_monotonic = snap["_last_edge_send_monotonic"]
        self._last_motion_monotonic = snap["_last_motion_monotonic"]
        self.clutch_active = snap["clutch_active"]
        self.matched = snap["matched"]
        self._gripper_matched = snap["_gripper_matched"]
        self._leader_ref_T = None if snap["_leader_ref_T"] is None else snap["_leader_ref_T"].copy()
        self._follower_ref_T = None if snap["_follower_ref_T"] is None else snap["_follower_ref_T"].copy()
        self._hold_resend_pending = snap["_hold_resend_pending"]
        self.state = snap["state"]
        self.filter.restore(snap["filter"])

    def _parse_edge_q_cmd(self, raw_q: Any) -> np.ndarray | None:
        expected = len(self.q_cmd)
        if not isinstance(raw_q, (list, tuple)) or len(raw_q) < expected:
            return None
        vals: list[float] = []
        for v in raw_q[:expected]:
            if isinstance(v, bool):
                return None
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(fv):
                return None
            vals.append(fv)
        arr = np.asarray(vals, dtype=float)
        return self._clamp_so101(arr) if self.config.arm_kind == "so101" else self._clamp_b601(arr)

    def _anchor_to_q(self, q_anchor: np.ndarray) -> None:
        if not np.all(np.isfinite(q_anchor)):
            return
        self.q_cmd = (
            self._clamp_so101(q_anchor)
            if self.config.arm_kind == "so101"
            else self._clamp_b601(q_anchor)
        )
        if self.config.arm_kind == "b601":
            tau = b601_ik.motor_gravity_torques(self.q_cmd[:6])
            if np.all(np.isfinite(tau)):
                self._last_tau_ff = [round(float(v), 4) for v in tau] + [0.0]

    def _effective_dt_and_step(self, t_now: float) -> tuple[float, float]:
        nominal_dt = 1.0 / float(self.config.hz)
        if self._last_motion_monotonic is None:
            dt_s = nominal_dt
        else:
            dt_s = max(0.0, min(t_now - self._last_motion_monotonic, 2.0 * nominal_dt))
        dt_scale = min(1.0, dt_s / nominal_dt)
        step_limit = self.config.max_step_rad * dt_scale
        return dt_s, step_limit

    def _clamp_so101(self, q6: np.ndarray) -> np.ndarray:
        out = np.asarray(q6, dtype=float).copy()
        out[:5] = np.clip(out[:5], so101_ik.LIMITS[:, 0], so101_ik.LIMITS[:, 1])
        out[5] = float(np.clip(out[5], so101_ik.GRIPPER["lower"], so101_ik.GRIPPER["upper"]))
        return out

    def _clamp_b601(self, q7: np.ndarray) -> np.ndarray:
        out = np.asarray(q7, dtype=float).copy()
        out[:6] = np.clip(out[:6], b601_ik.LIMITS[:, 0], b601_ik.LIMITS[:, 1])
        out[6] = float(np.clip(out[6], 0.0, b601_ik.GRIPPER["motor7_open"]))
        return out

    @staticmethod
    def _b601_z_margins(q6: np.ndarray) -> tuple[float, float]:
        tool, links = b601_ik.forward(q6[:6], with_links=True)
        tip_z = float(tool[2, 3])
        # Intermediate elbow/wrist link bottom clearance above table (skip base collars & tip).
        min_link_z = min(
            float(links[i][2, 3]) - float(b601_ik.LINK_RADII[i])
            for i in range(2, len(links) - 1)
        )
        return tip_z, min_link_z

    @staticmethod
    def _so101_z_margins(q5: np.ndarray) -> tuple[float, float]:
        tool, links = so101_ik.forward(q5[:5], with_links=True)
        tip_z = float(tool[2, 3])
        # Intermediate elbow/wrist link bottom clearance above table (skip base/shoulder collars & tip).
        min_link_z = min(
            float(links[i][2]) - float(SO101_SELF_LINK_RADII[min(i, len(SO101_SELF_LINK_RADII) - 1)])
            for i in range(3, len(links) - 1)
        )
        return tip_z, min_link_z

    @staticmethod
    def _capsule_self_clearance(pts: list[np.ndarray], radii: tuple[float, ...]) -> float:
        """Minimum capsule clearance between non-adjacent link pairs separated by >= 2 joints."""
        for pt in pts:
            if not np.all(np.isfinite(pt)):
                return float("-inf")
        min_clr = float("inf")
        n_segs = len(pts) - 1
        for i in range(n_segs):
            ri = float(radii[min(i, len(radii) - 1)])
            if not math.isfinite(ri):
                return float("-inf")
            # Skip i+1 (shared joint) and i+2 (short shoulder/wrist collars where
            # adjacent link lengths are smaller than r_i + r_j in normal poses).
            for j in range(i + 3, n_segs):
                rj = float(radii[min(j, len(radii) - 1)])
                if not math.isfinite(rj):
                    return float("-inf")
                dist = float(so101_ik._seg_seg_dist(pts[i], pts[i + 1], pts[j], pts[j + 1]))
                clr = dist - ri - rj
                if not math.isfinite(dist) or not math.isfinite(clr):
                    return float("-inf")
                if clr < min_clr:
                    min_clr = clr
        return min_clr

    def _self_collision_clearance(self, q: np.ndarray) -> float:
        if not np.all(np.isfinite(q)):
            return float("-inf")
        if self.config.arm_kind == "b601":
            _tool, links = b601_ik.forward(q[:6], with_links=True)
            pts = [np.zeros(3, dtype=float)] + [np.asarray(m[:3, 3], dtype=float) for m in links]
            return self._capsule_self_clearance(pts, b601_ik.LINK_RADII)
        _tool, links = so101_ik.forward(q[:5], with_links=True)
        pts = [np.asarray(p, dtype=float) for p in links]
        return self._capsule_self_clearance(pts, SO101_SELF_LINK_RADII)

    def _check_inter_arm(self, q_candidate: np.ndarray, partner_q: list[float] | None) -> tuple[bool, float | None]:
        if partner_q is None:
            return True, None
        if not np.all(np.isfinite(q_candidate)):
            return False, float("-inf")
        expected_partner = 5 if self.config.arm_kind == "b601" else 6
        if not isinstance(partner_q, (list, tuple, np.ndarray)) or len(partner_q) < expected_partner:
            return False, float("-inf")
        if any(isinstance(v, bool) for v in partner_q[:expected_partner]):
            return False, float("-inf")
        try:
            partner_arr = np.asarray(partner_q[:expected_partner], dtype=float)
        except (TypeError, ValueError):
            return False, float("-inf")
        if not np.all(np.isfinite(partner_arr)):
            return False, float("-inf")
        if self.config.arm_kind == "b601":
            res = so101_ik.inter_arm_capsule_clearance(
                q_candidate[:6], self.b601_base_pose, partner_arr[:5], self.so101_base_pose
            )
        else:
            res = so101_ik.inter_arm_capsule_clearance(
                partner_arr[:6], self.b601_base_pose, q_candidate[:5], self.so101_base_pose
            )
        clearance = float(res.get("min_clearance_m", float("nan")))
        if not math.isfinite(clearance):
            return False, float("-inf")
        if res.get("collision") is True and self.config.inter_arm_min_clearance_m <= 0.0:
            return False, clearance
        return clearance >= self.config.inter_arm_min_clearance_m, clearance

    def _keepalive_interval_s(self) -> float:
        return min(KEEPALIVE_INTERVAL_S, max(0.05, (self.config.watchdog_ms / 1000.0) * 0.4))

    def _hold_reply(
        self,
        seq: int,
        t_now: float,
        *,
        force_send: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        """Hold current `q_cmd`, refreshing edge watchdog well inside `watchdog_ms`."""
        if self._last_edge_send_monotonic is None:
            self._last_edge_send_monotonic = t_now
        send_keepalive = (t_now - self._last_edge_send_monotonic) >= self._keepalive_interval_s()
        send_now = force_send or send_keepalive
        if send_now:
            self._last_edge_send_monotonic = t_now
        reply: dict[str, Any] = {
            "ok": True,
            "dropped": False,
            "seq": seq,
            "state": self.state,
            "send_to_edge": send_now,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            **extra,
        }
        if self.last_leader_q is not None:
            reply["q_leader"] = [round(float(v), 5) for v in self.last_leader_q]
        if send_now:
            if send_keepalive and not force_send:
                reply["keepalive"] = True
            if self._last_tau_ff is not None:
                reply["tau_ff"] = list(self._last_tau_ff)
        return reply

    def process_frame(
        self,
        frame: dict[str, Any],
        *,
        now_s: float | None = None,
        partner_q: list[float] | None = None,
    ) -> dict[str, Any]:
        """Process one incoming SO-101 leader frame and produce the next follower setpoint."""
        t_now = time.monotonic() if now_s is None else float(now_s)
        if not math.isfinite(t_now):
            raise ValueError("teleop frame timestamp must be finite")
        raw_seq = frame.get("seq", self.last_seq + 1)
        if isinstance(raw_seq, bool):
            raise ValueError(f"invalid teleop seq {raw_seq!r}")
        try:
            seq = int(raw_seq)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid teleop seq {raw_seq!r}") from exc
        if seq < 0 or seq > MAX_TELEOP_SEQ:
            raise ValueError(f"teleop seq {seq} out of range [0, {MAX_TELEOP_SEQ}]")
        if seq <= self.last_seq:
            self.frames_dropped += 1
            return {
                "ok": True,
                "dropped": True,
                "reason": "stale_seq",
                "seq": seq,
                "last_seq": self.last_seq,
                "state": self.state,
                "send_to_edge": False,
                "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            }

        q_raw = _validate_leader_q(frame.get("q"))
        self.last_leader_q = q_raw.copy()
        # Fail closed: require strict boolean True for "clutch" so strings like "false"/"0" hold still.
        clutch = frame.get("clutch") is True

        # Detect elapsed gap >= watchdog_ms before advancing last_rx_monotonic: real edges clear
        # s.watchdog_tripped before serializing /teleop/setpoint, so the proxy must itself detect
        # watchdog dropout and force a re-anchored hold instead of surging toward a displaced leader.
        watchdog_s = float(self.config.watchdog_ms) / 1000.0
        rx_gap_exceeded = self.frames_ok > 0 and (t_now - self.last_rx_monotonic) >= watchdog_s
        send_gap_exceeded = (
            self._last_edge_send_monotonic is not None
            and (t_now - self._last_edge_send_monotonic) >= watchdog_s
        )
        if clutch and (self.clutch_active or self.matched) and (rx_gap_exceeded or send_gap_exceeded):
            self.last_seq = seq
            self.last_rx_monotonic = t_now
            self.frames_ok += 1
            self._hold_resend_pending = False
            if self._last_edge_q_cmd is not None:
                self._anchor_to_q(self._last_edge_q_cmd)
            self.filter.reset()
            self.clutch_active = False
            self.matched = False
            self._gripper_matched = False
            self._leader_ref_T = None
            self._follower_ref_T = None
            self.state = "watchdog_hold"
            return self._hold_reply(seq, t_now, force_send=True, watchdog_tripped=True)

        self.last_seq = seq
        self.last_rx_monotonic = t_now
        self.frames_ok += 1

        if not clutch:
            # Reset filter, clutch refs, and pose-match/gripper-takeover gates while disengaged.
            # Send an immediate hold setpoint on the clutch True -> False transition (or retry
            # after a failed hold) so edge never keeps slewing toward a stale q_target.
            was_clutch = self.clutch_active
            need_hold_send = was_clutch or self._hold_resend_pending
            self._hold_resend_pending = False
            self.filter.reset()
            self.clutch_active = False
            self.matched = False
            self._gripper_matched = False
            self._leader_ref_T = None
            self._follower_ref_T = None
            self.state = "disengaged"
            if need_hold_send and self._last_edge_q_cmd is not None:
                self._anchor_to_q(self._last_edge_q_cmd)
            return self._hold_reply(
                seq,
                t_now,
                force_send=need_hold_send,
                **({"clutch_release_hold": True} if need_hold_send else {}),
            )

        self._hold_resend_pending = False
        try:
            q_filt = self.filter.filter(q_raw, t_now)
        except ValueError:
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        if self.config.arm_kind == "so101":
            return self._step_so101_joint(seq, q_filt, t_now, partner_q)
        return self._step_b601_cartesian(seq, q_filt, t_now, partner_q)

    def _step_so101_joint(
        self,
        seq: int,
        q_filt: np.ndarray,
        t_now: float,
        partner_q: list[float] | None,
    ) -> dict[str, Any]:
        if not np.all(np.isfinite(q_filt)) or not np.all(np.isfinite(self.q_cmd)):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        aligning = False
        align_extra: dict[str, Any] = {}
        dt_s, step_limit = self._effective_dt_and_step(t_now)
        nominal_dt = 1.0 / float(self.config.hz)
        target_clamped = self._clamp_so101(q_filt)
        will_match = self.matched
        if not self.matched:
            # Compare against clamped target so a leader past a soft stop still finishes aligning.
            diffs = target_clamped[:6] - self.q_cmd[:6]
            abs_diffs = np.abs(diffs)
            worst_idx = int(np.argmax(abs_diffs))
            err = float(abs_diffs[worst_idx])
            if not math.isfinite(err):
                self.state = "ik_hold"
                return self._hold_reply(seq, t_now)
            if err > self.config.pose_match_tol_rad:
                aligning = True
                align_step = min(
                    step_limit,
                    self.config.align_vel_rad_s * min(dt_s, nominal_dt),
                )
                alpha = min(1.0, align_step / err)
                target = self.q_cmd + diffs * alpha
                step_limit = align_step
                align_extra = {
                    "match_err_rad": round(err, 4),
                    "match_tol_rad": self.config.pose_match_tol_rad,
                    "match_joint": SO101_JOINT_LABELS[worst_idx],
                    "match_joint_idx": worst_idx + 1,
                    "match_delta_rad": round(float(diffs[worst_idx]), 4),
                }
            else:
                will_match = True
                target = q_filt
        else:
            target = q_filt

        candidate = self._clamp_so101(clamp_slew(self.q_cmd, target, step_limit))
        if not np.all(np.isfinite(candidate)):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        # For 1:1 matched SO-101 leader->follower tracking, both arms share identical linkage
        # geometry and mechanical stops, so skip the coarse capsule self-collision hold once
        # aligned. Keep self-collision active during smooth alignment catch-up (where the
        # follower moves through intermediate poses the leader is not physically in).
        if aligning:
            self_clr = self._self_collision_clearance(candidate)
            prev_self_clr = self._self_collision_clearance(self.q_cmd)
            if not math.isfinite(self_clr) or (
                self_clr < DEFAULT_SELF_CLEARANCE_M
                and (not math.isfinite(prev_self_clr) or self_clr < prev_self_clr - 1e-6)
            ):
                self.state = "collision_hold"
                return self._hold_reply(
                    seq,
                    t_now,
                    self_clearance_m=round(self_clr, 4) if math.isfinite(self_clr) else None,
                )

        # Directional worktop floor guard matching B601: block downward dips below min_z
        # (tip) or 0.0 (intermediate elbow/wrist links), while always allowing upward lift
        # out of HOME_Q6.
        cand_tip_z, cand_min_z = self._so101_z_margins(candidate[:5])
        prev_tip_z, prev_min_z = self._so101_z_margins(self.q_cmd[:5])
        if (
            not (
                math.isfinite(cand_tip_z)
                and math.isfinite(cand_min_z)
                and math.isfinite(prev_tip_z)
                and math.isfinite(prev_min_z)
            )
            or (cand_tip_z < self.config.min_z and cand_tip_z < prev_tip_z - 1e-6)
            or (cand_min_z < 0.0 and cand_min_z < prev_min_z - 1e-6)
        ):
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                tip_z_m=round(cand_tip_z, 4) if math.isfinite(cand_tip_z) else None,
                clearance_m=round(cand_min_z, 4) if math.isfinite(cand_min_z) else None,
            )
        safe, clearance = self._check_inter_arm(candidate, partner_q)
        if not safe:
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                clearance_m=round(clearance, 4) if (clearance is not None and math.isfinite(clearance)) else None,
            )

        self.matched = will_match
        self.clutch_active = True
        self.q_cmd = candidate
        self.state = "aligning" if aligning else "tracking"
        self._last_edge_send_monotonic = t_now
        self._last_motion_monotonic = t_now
        out = {
            "ok": True,
            "dropped": False,
            "seq": seq,
            "state": self.state,
            "send_to_edge": True,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "clearance_m": round(clearance, 4) if (clearance is not None and math.isfinite(clearance)) else None,
            **align_extra,
        }
        if self.last_leader_q is not None:
            out["q_leader"] = [round(float(v), 5) for v in self.last_leader_q]
        return out

    def _step_b601_cartesian(
        self,
        seq: int,
        q_filt: np.ndarray,
        t_now: float,
        partner_q: list[float] | None,
    ) -> dict[str, Any]:
        if not np.all(np.isfinite(q_filt)) or not np.all(np.isfinite(self.q_cmd)):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        T_leader = so101_ik.forward(q_filt[:5])
        if not np.all(np.isfinite(T_leader)):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        if not self.clutch_active or self._leader_ref_T is None or self._follower_ref_T is None:
            leader_ref_T = T_leader.copy()
            follower_ref_T = b601_ik.forward(self.q_cmd[:6]).copy()
        else:
            leader_ref_T = self._leader_ref_T
            follower_ref_T = self._follower_ref_T

        if not (np.all(np.isfinite(leader_ref_T)) and np.all(np.isfinite(follower_ref_T))):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        dp = self.config.pos_scale * (T_leader[:3, 3] - leader_ref_T[:3, 3])
        dR = T_leader[:3, :3] @ leader_ref_T[:3, :3].T
        p_target = follower_ref_T[:3, 3] + dp
        if p_target[2] < self.config.min_z:
            p_target[2] = self.config.min_z
        R_target = dR @ follower_ref_T[:3, :3]

        T_target = b601_ik.pose(p_target, R_target)
        if not np.all(np.isfinite(T_target)):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        q_sol, info = b601_ik.ik(
            T_target,
            seed=self.q_cmd[:6],
            tol_pos=1e-3,
            tol_rot=5e-3,
            max_iters=60,
            damping=0.03,
            rot_weight=self.config.rot_weight,
        )
        ik_err_m = float(info.get("pos_err", 0.0))
        q_sol_finite = np.all(np.isfinite(q_sol))
        max_jump = float(np.max(np.abs(q_sol - self.q_cmd[:6]))) if q_sol_finite else float("inf")
        if (
            info.get("reason") == "singular"
            or not q_sol_finite
            or not math.isfinite(ik_err_m)
            or not math.isfinite(max_jump)
            or ik_err_m > MAX_IK_POS_ERR_M
            or max_jump > MAX_IK_JUMP_RAD
        ):
            self.state = "ik_hold"
            return self._hold_reply(
                seq,
                t_now,
                ik_err_m=round(ik_err_m, 5) if math.isfinite(ik_err_m) else None,
            )

        mapped_grip = map_so101_gripper_to_b601(float(q_filt[5]))
        if not math.isfinite(mapped_grip):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        will_grip_match = self._gripper_matched
        if not will_grip_match:
            if abs(mapped_grip - float(self.q_cmd[6])) <= DEFAULT_B601_GRIP_MATCH_TOL_RAD:
                will_grip_match = True
        grip_b601 = mapped_grip if will_grip_match else float(self.q_cmd[6])
        gripper_waiting = not will_grip_match
        target_q = np.concatenate([q_sol, [grip_b601]])
        _dt_s, step_limit = self._effective_dt_and_step(t_now)
        candidate = self._clamp_b601(clamp_slew(self.q_cmd, target_q, step_limit))
        if not np.all(np.isfinite(candidate)):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now)

        # Guard BOTH the actual post-IK/post-slew gripper tip (`min_z`) and intermediate
        # elbow/wrist links (`>= 0.0`) against dipping below the worktop (always allow lifting up).
        cand_tip_z, cand_min_z = self._b601_z_margins(candidate[:6])
        prev_tip_z, prev_min_z = self._b601_z_margins(self.q_cmd[:6])
        if (
            not (
                math.isfinite(cand_tip_z)
                and math.isfinite(cand_min_z)
                and math.isfinite(prev_tip_z)
                and math.isfinite(prev_min_z)
            )
            or (cand_tip_z < self.config.min_z and cand_tip_z < prev_tip_z - 1e-6)
            or (cand_min_z < 0.0 and cand_min_z < prev_min_z - 1e-6)
        ):
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                ik_err_m=round(ik_err_m, 5),
                tip_z_m=round(cand_tip_z, 4) if math.isfinite(cand_tip_z) else None,
                clearance_m=round(cand_min_z, 4) if math.isfinite(cand_min_z) else None,
            )

        self_clr = self._self_collision_clearance(candidate)
        prev_self_clr = self._self_collision_clearance(self.q_cmd)
        if not math.isfinite(self_clr) or (
            self_clr < DEFAULT_SELF_CLEARANCE_M
            and (not math.isfinite(prev_self_clr) or self_clr < prev_self_clr - 1e-6)
        ):
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                ik_err_m=round(ik_err_m, 5),
                self_clearance_m=round(self_clr, 4) if math.isfinite(self_clr) else None,
            )

        tau = b601_ik.motor_gravity_torques(candidate[:6])
        if not np.all(np.isfinite(tau)):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now, ik_err_m=round(ik_err_m, 5))
        tau_ff = [round(float(v), 4) for v in tau] + [0.0]

        safe, clearance = self._check_inter_arm(candidate, partner_q)
        if not safe:
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                ik_err_m=round(ik_err_m, 5),
                clearance_m=round(clearance, 4) if (clearance is not None and math.isfinite(clearance)) else None,
            )

        self.clutch_active = True
        self._leader_ref_T = leader_ref_T
        self._follower_ref_T = follower_ref_T
        self._gripper_matched = will_grip_match
        self.q_cmd = candidate
        self._last_tau_ff = tau_ff
        self.state = "tracking"
        self._last_edge_send_monotonic = t_now
        self._last_motion_monotonic = t_now
        out = {
            "ok": True,
            "dropped": False,
            "seq": seq,
            "state": self.state,
            "ik_err_m": round(ik_err_m, 5),
            "send_to_edge": True,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "clearance_m": round(clearance, 4) if (clearance is not None and math.isfinite(clearance)) else None,
            "tau_ff": tau_ff,
        }
        if gripper_waiting:
            out["gripper_waiting_match"] = True
        return out

    def status_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "owner_peer_id": self.owner_peer_id,
            "arm": self.config.arm_id,
            "arm_kind": self.config.arm_kind,
            "mode": self.config.mode,
            "state": self.state,
            "matched": self.matched,
            "clutch_active": self.clutch_active,
            "last_seq": self.last_seq,
            "frames_ok": self.frames_ok,
            "frames_dropped": self.frames_dropped,
            "age_s": round(time.monotonic() - self.created_at, 2),
            "idle_ms": int((time.monotonic() - self.last_rx_monotonic) * 1000),
            "partner_collision_guard": self.partner_collision_guard,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            **(
                {"q_leader": [round(float(v), 5) for v in self.last_leader_q]}
                if self.last_leader_q is not None
                else {}
            ),
        }


class EdgeStopError(ConnectionError):
    """Raised when an abort or rollback /teleop/stop call fails to confirm edge stop."""


class TeleopManager:
    """Single-operator exclusive control lease coordinator between teleop_server and edge servers."""

    def __init__(
        self,
        get_arms: Callable[[], dict[str, multi_arm.ArmSpec]],
        is_execute_enabled: Callable[[], bool],
        edge_request_fn: Callable[..., tuple[int, dict]] = multi_arm.arm_edge_request,
        dump_pose_fn: Callable[[multi_arm.ArmSpec], dict] = multi_arm.dump_arm_pose,
    ) -> None:
        self._get_arms = get_arms
        self._is_execute_enabled = is_execute_enabled
        self._edge_request = edge_request_fn
        self._dump_pose = dump_pose_fn
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._starting = False
        self._starting_owner = 0
        self._starting_peer_id: str | None = None
        self._start_gen = 0
        self._stopping_count = 0
        self._session: TeleopSession | None = None
        self._spec: multi_arm.ArmSpec | None = None
        self._partner_q: list[float] | None = None

    def active_arm_id(self) -> str | None:
        with self._lock:
            return self._session.config.arm_id if self._session is not None else None

    def owner_peer_id(self) -> str | None:
        with self._lock:
            return self._session.owner_peer_id if self._session is not None else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._session is None:
                return {
                    "ok": True,
                    "active": False,
                    "starting": self._starting,
                    "stopping": self._stopping_count > 0,
                }
            return {"ok": True, "active": True, "session": self._session.status_dict()}

    def _call_edge(
        self,
        spec: multi_arm.ArmSpec,
        method: str,
        path: str,
        body: Any = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict]:
        import http.client
        import json as _json

        try:
            st, payload = self._edge_request(spec, method, path, body=body, timeout=timeout)
        except ConnectionError:
            raise
        except (http.client.HTTPException, _json.JSONDecodeError, OSError, TimeoutError, RuntimeError) as exc:
            raise ConnectionError(str(exc)) from exc
        if not isinstance(payload, dict):
            raise ConnectionError(
                f"invalid non-object response from {spec.arm_id} edge ({type(payload).__name__})"
            )
        return int(st), payload

    def _abort_edge_stop(self, spec: multi_arm.ArmSpec, context: str) -> None:
        """Issue /teleop/stop on abort/rollback and raise EdgeStopError if edge fails to confirm."""
        try:
            st, resp = self._call_edge(spec, "POST", "/teleop/stop", body={}, timeout=15.0)
        except Exception as exc:  # noqa: BLE001
            msg = f"{context}; edge /teleop/stop failed on {spec.arm_id}: {exc}"
            logging.error("%s", msg)
            raise EdgeStopError(msg) from exc
        if st != 200 or resp.get("ok") is not True:
            detail = resp.get("error") or f"HTTP {st}"
            msg = f"{context}; edge /teleop/stop failed on {spec.arm_id}: {detail}"
            logging.error("%s", msg)
            raise EdgeStopError(msg)

    @staticmethod
    def _rollback_session(session: TeleopSession, snap: dict[str, Any], res: dict[str, Any]) -> None:
        if (
            res.get("clutch_release_hold")
            or res.get("watchdog_tripped")
            or res.get("state") in ("disengaged", "watchdog_hold")
        ):
            # Keep session safely disengaged instead of rolling back matched/_gripper_matched to True.
            session.q_cmd = snap["q_cmd"].copy()
            session._last_tau_ff = list(snap["_last_tau_ff"]) if snap["_last_tau_ff"] is not None else None
            session._last_edge_send_monotonic = snap["_last_edge_send_monotonic"]
            session.filter.reset()
            session.clutch_active = False
            session.matched = False
            session._gripper_matched = False
            session._leader_ref_T = None
            session._follower_ref_T = None
            session.state = "watchdog_hold" if res.get("watchdog_tripped") else "disengaged"
            if res.get("clutch_release_hold"):
                session._hold_resend_pending = True
        else:
            session.restore(snap)

    def start(self, body: dict[str, Any], *, owner_peer_id: str | None = None) -> dict[str, Any]:
        if not self._is_execute_enabled():
            raise PermissionError("execution is disabled (set REBOT_EXECUTE=1 to enable teleop)")

        arms = self._get_arms()
        arm_id = str(body.get("arm") or "b601").strip()
        if arm_id not in arms:
            raise KeyError(f"unknown arm {arm_id!r}; configured: {sorted(arms.keys())}")
        spec = arms[arm_id]

        try:
            cfg = TeleopConfig(
                arm_id=spec.arm_id,
                arm_kind=spec.kind,
                hz=int(body["hz"]) if body.get("hz") is not None else DEFAULT_HZ,
                watchdog_ms=int(body["watchdog_ms"]) if body.get("watchdog_ms") is not None else DEFAULT_WATCHDOG_MS,
                max_step_rad=float(body["max_step_rad"]) if body.get("max_step_rad") is not None else DEFAULT_MAX_STEP_RAD,
                pose_match_tol_rad=float(body["pose_match_tol_rad"]) if body.get("pose_match_tol_rad") is not None else DEFAULT_POSE_MATCH_TOL_RAD,
                align_vel_rad_s=float(body["align_vel_rad_s"]) if body.get("align_vel_rad_s") is not None else DEFAULT_ALIGN_VEL_RAD_S,
                pos_scale=float(body["pos_scale"]) if body.get("pos_scale") is not None else DEFAULT_POS_SCALE,
                rot_weight=float(body["rot_weight"]) if body.get("rot_weight") is not None else DEFAULT_ROT_WEIGHT,
                min_z=float(body["min_z"]) if body.get("min_z") is not None else DEFAULT_MIN_Z_M,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid teleop configuration: {exc}") from exc

        # Reserve the single-operator slot without holding self._lock across network I/O
        # so /health, /teleop/status, and /teleop/stop (E-Stop) never block on slow edges.
        with self._lock:
            if self._session is not None:
                raise RuntimeError(
                    f"teleop session {self._session.session_id} is already active on {self._session.config.arm_id}; stop it first"
                )
            if self._starting:
                raise RuntimeError("a teleop session is already starting; try again shortly")
            if self._stopping_count > 0:
                raise RuntimeError("a teleop session is currently stopping; try again shortly")
            self._starting = True
            self._starting_owner += 1
            my_owner = self._starting_owner
            self._starting_peer_id = owner_peer_id
            self._start_gen += 1
            my_gen = self._start_gen

        edge_started = False
        try:
            partner_q: list[float] | None = None
            partner_spec: multi_arm.ArmSpec | None = None
            partner_guard = "not_applicable"
            allow_unverified_partner = body.get("allow_unverified_partner") is True
            for other_id, other_spec in arms.items():
                if other_id != arm_id and other_spec.kind != spec.kind:
                    partner_spec = other_spec
                    try:
                        if self._dump_pose is multi_arm.dump_arm_pose:
                            partner_pose = multi_arm.dump_arm_pose(other_spec, timeout=2.0)
                        else:
                            partner_pose = self._dump_pose(other_spec)
                        raw_pq = partner_pose.get("q") if isinstance(partner_pose, dict) else None
                        min_partner_dof = 6 if other_spec.kind == "b601" else 5
                        if not isinstance(raw_pq, (list, tuple)) or len(raw_pq) < min_partner_dof:
                            raise ValueError(f"partner arm {other_id} pose missing joint vector")
                        parsed_pq: list[float] = []
                        for v in raw_pq:
                            if isinstance(v, bool):
                                raise ValueError(f"partner arm {other_id} pose contains bool")
                            fv = float(v)
                            if not math.isfinite(fv):
                                raise ValueError(f"partner arm {other_id} pose contains non-finite value")
                            parsed_pq.append(fv)
                        partner_q = parsed_pq
                        partner_guard = "active"
                    except Exception as exc:  # noqa: BLE001
                        if not allow_unverified_partner:
                            raise ConnectionError(
                                f"partner arm {other_id} pose unavailable for inter-arm collision guard: {exc}"
                            ) from exc
                        partner_guard = "unavailable"
                        logging.warning(
                            "partner %s pose unavailable (allow_unverified_partner=True): %s",
                            other_id,
                            exc,
                        )
                    break

            # Serialize edge /teleop/start behind _frame_lock (preserving _frame_lock -> _lock
            # ordering) so any delayed in-flight /teleop/setpoint from a stopped session drains
            # before energizing a new session, while keeping /teleop/stop (E-Stop) non-blocking.
            with self._frame_lock:
                with self._lock:
                    if self._start_gen != my_gen:
                        raise RuntimeError("teleop start aborted by stop")

                start_payload: dict[str, Any] = {
                    "hz": cfg.hz,
                    "watchdog_ms": cfg.watchdog_ms,
                    "max_step_rad": cfg.max_step_rad,
                }

                st, resp = self._call_edge(spec, "POST", "/teleop/start", body=start_payload, timeout=10.0)
                if st != 200 or not resp.get("ok", False):
                    raise RuntimeError(resp.get("error") or f"{spec.arm_id} edge refused /teleop/start ({st})")
                edge_started = True

            raw_initial_q = resp.get("initial_q")
            if isinstance(raw_initial_q, list) and raw_initial_q:
                if any(isinstance(v, bool) for v in raw_initial_q):
                    raise ValueError("edge initial_q contains boolean value")
                q0 = np.asarray(raw_initial_q, dtype=float)
            else:
                with self._lock:
                    if self._start_gen != my_gen:
                        raise RuntimeError("teleop start aborted by stop")
                pose = self._dump_pose(spec)
                raw_pose_q = pose.get("q") if isinstance(pose, dict) else None
                if not isinstance(raw_pose_q, (list, tuple)) or any(isinstance(v, bool) for v in raw_pose_q):
                    raise ValueError("edge fallback /pose returned invalid joint vector")
                q0 = np.asarray(raw_pose_q, dtype=float)

            if spec.kind == "b601":
                b601_base = spec.base_pose
                so101_base = (
                    partner_spec.base_pose
                    if partner_spec is not None
                    else tuple(multi_arm.DEFAULT_SO101_BASE_POSE)
                )
            else:
                so101_base = spec.base_pose
                b601_base = (
                    partner_spec.base_pose
                    if partner_spec is not None
                    else tuple(multi_arm.DEFAULT_B601_BASE_POSE)
                )

            sid = secrets.token_hex(8)
            session = TeleopSession(
                session_id=sid,
                config=cfg,
                initial_follower_q=q0,
                owner_peer_id=owner_peer_id,
                b601_base_pose=b601_base,
                so101_base_pose=so101_base,
                partner_collision_guard=partner_guard,
            )

            with self._lock:
                if self._start_gen != my_gen:
                    # Keep self._starting held until abort /teleop/stop completes so no
                    # concurrent successor can race with the abort stop on the same hardware.
                    aborted = True
                else:
                    aborted = False
                    self._session = session
                    self._spec = spec
                    self._partner_q = partner_q
                    if self._starting_owner == my_owner:
                        self._starting = False
                        self._starting_peer_id = None

            if aborted:
                edge_started = False
                self._abort_edge_stop(spec, "teleop start aborted by stop")
                raise RuntimeError("teleop start aborted by stop")

            return {
                "ok": True,
                "session_id": sid,
                "owner_peer_id": owner_peer_id,
                "arm": spec.arm_id,
                "arm_kind": spec.kind,
                "mode": cfg.mode,
                "watchdog_ms": cfg.watchdog_ms,
                "partner_collision_guard": partner_guard,
                "initial_q": [round(float(v), 5) for v in session.q_cmd],
                "edge": resp,
            }
        except Exception as exc:
            if edge_started:
                self._abort_edge_stop(spec, f"teleop start failed ({exc})")
            raise
        finally:
            with self._lock:
                if self._starting and self._starting_owner == my_owner:
                    self._starting = False
                    self._starting_peer_id = None

    def frame(self, body: dict[str, Any], *, peer_id: str | None = None) -> dict[str, Any]:
        with self._frame_lock:
            with self._lock:
                if self._session is None or self._spec is None:
                    raise RuntimeError("no active teleop session; call POST /teleop/start first")
                req_sid = str(body.get("session_id") or "")
                if self._session.owner_peer_id is not None:
                    if peer_id != self._session.owner_peer_id:
                        raise PermissionError("another operator currently controls the arm")
                    if req_sid and req_sid != self._session.session_id:
                        raise PermissionError("wrong teleop session_id")
                else:
                    if req_sid != self._session.session_id:
                        raise PermissionError("session_id is required when teleop session has no owner_peer_id")

                session = self._session
                spec = self._spec
                partner_q = self._partner_q
                snap = session.snapshot()
                res = session.process_frame(body, partner_q=partner_q)

            if res.get("send_to_edge"):
                sp_body: dict[str, Any] = {
                    "seq": res["seq"],
                    "q": res["q_cmd"],
                }
                if "tau_ff" in res:
                    sp_body["tau_ff"] = res["tau_ff"]
                try:
                    st, edge_resp = self._call_edge(spec, "POST", "/teleop/setpoint", body=sp_body, timeout=2.0)
                except Exception as exc:  # noqa: BLE001
                    should_stop_edge = False
                    with self._lock:
                        if self._session is session:
                            self._rollback_session(session, snap, res)
                            self._session = None
                            self._spec = None
                            self._partner_q = None
                            should_stop_edge = True
                            self._stopping_count += 1
                    if should_stop_edge:
                        try:
                            self._call_edge(spec, "POST", "/teleop/stop", body={}, timeout=5.0)
                        except Exception:  # noqa: BLE001
                            pass
                        finally:
                            with self._lock:
                                self._stopping_count -= 1
                    if isinstance(exc, ConnectionError):
                        raise
                    raise ConnectionError(f"edge setpoint protocol error: {exc}") from exc
                if st != 200 or not edge_resp.get("ok", False):
                    res["edge_ok"] = False
                    res["edge_error"] = edge_resp.get("error") or f"edge returned {st}"
                    if edge_resp.get("fault"):
                        res["fault"] = edge_resp["fault"]
                    should_stop_edge = False
                    with self._lock:
                        if self._session is session:
                            # Roll back speculative state so proxy never diverges from edge hardware.
                            self._rollback_session(session, snap, res)
                            session._consecutive_edge_errors += 1
                            is_409 = st == 409
                            has_fault = bool(edge_resp.get("fault"))
                            hit_error_limit = session._consecutive_edge_errors >= MAX_CONSECUTIVE_EDGE_ERRORS
                            if is_409 or has_fault or hit_error_limit:
                                self._session = None
                                self._spec = None
                                self._partner_q = None
                                res["session_released"] = True
                                if hit_error_limit and not is_409 and not has_fault:
                                    should_stop_edge = True
                                    self._stopping_count += 1
                    if should_stop_edge:
                        try:
                            self._call_edge(spec, "POST", "/teleop/stop", body={}, timeout=5.0)
                        except Exception:  # noqa: BLE001
                            pass
                        finally:
                            with self._lock:
                                self._stopping_count -= 1
                else:
                    res["edge_ok"] = True
                    with self._lock:
                        if self._session is session:
                            ack_q = session._parse_edge_q_cmd(edge_resp.get("q_cmd"))
                            if ack_q is not None:
                                session._last_edge_q_cmd = ack_q
                            if isinstance(edge_resp.get("q_meas"), list):
                                res["q_meas"] = edge_resp["q_meas"]
                            if edge_resp.get("dropped") is True:
                                res["dropped"] = True
                                res["edge_dropped"] = True
                                self._rollback_session(session, snap, res)
                            else:
                                session._consecutive_edge_errors = 0
                                if res.get("clutch_release_hold") and ack_q is not None:
                                    session._anchor_to_q(ack_q)
                                    res["q_cmd"] = [round(float(v), 5) for v in session.q_cmd]
                                if edge_resp.get("watchdog_tripped"):
                                    res["watchdog_tripped"] = True
                                    anchor = ack_q if ack_q is not None else session._last_edge_q_cmd
                                    if anchor is not None:
                                        session._anchor_to_q(anchor)
                                        res["q_cmd"] = [round(float(v), 5) for v in session.q_cmd]
                                    session.filter.reset()
                                    session.clutch_active = False
                                    session.matched = False
                                    session._gripper_matched = False
                                    session._leader_ref_T = None
                                    session._follower_ref_T = None
                            if edge_resp.get("fault"):
                                res["fault"] = edge_resp["fault"]
                                self._session = None
                                self._spec = None
                                self._partner_q = None
                                res["session_released"] = True
            return res

    def reap_idle_session(self, *, now_s: float | None = None) -> dict[str, Any] | None:
        """Release an active session whose operator stopped sending frames past edge's idle timeout."""
        now = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            if self._session is None:
                return None
            limit_s = self._session.config.watchdog_ms / 1000.0 + IDLE_REAP_GRACE_S
            if (now - self._session.last_rx_monotonic) < limit_s:
                return None
            sid = self._session.session_id
        return self.stop(session_id=sid)

    def stop(
        self,
        session_id: str | None = None,
        *,
        owner_peer_id: str | None = None,
        emergency: bool = False,
    ) -> dict[str, Any]:
        arms_snapshot = list(self._get_arms().values()) if emergency else None
        with self._lock:
            if emergency:
                # Emergency stop atomically aborts any in-flight start, clears any active session,
                # and fans out /teleop/stop to every configured arm.
                self._start_gen += 1
                aborted_start = self._starting
                had_session = self._session is not None and self._spec is not None
                summary = self._session.status_dict() if self._session is not None else None
                active_spec = self._spec
                self._session = None
                self._spec = None
                self._partner_q = None
                self._stopping_count += 1
                fallback_specs = list(arms_snapshot or [])
                if active_spec is not None and all(s.arm_id != active_spec.arm_id for s in fallback_specs):
                    fallback_specs.append(active_spec)
                spec = None
            elif self._session is None or self._spec is None:
                can_abort_start = self._starting and (
                    (session_id is None and owner_peer_id is None)
                    or (owner_peer_id is not None and self._starting_peer_id == owner_peer_id)
                )
                if can_abort_start:
                    self._start_gen += 1
                    return {"ok": True, "stopped": True, "aborted_start": True}
                return {"ok": True, "stopped": False}
            else:
                if owner_peer_id is not None and self._session.owner_peer_id != owner_peer_id:
                    return {"ok": True, "stopped": False}
                if session_id and session_id != self._session.session_id:
                    raise PermissionError("wrong teleop session_id")
                spec = self._spec
                summary = self._session.status_dict()
                self._session = None
                self._spec = None
                self._partner_q = None
                self._stopping_count += 1
                fallback_specs = None
                aborted_start = False
                had_session = True

        if fallback_specs is not None:
            # Emergency stop must always reach edge hardware even if the proxy has no tracked session.
            # Fan out concurrently so an offline arm never delays E-Stop to a live arm.
            any_stopped = False
            errors: dict[str, str] = {}

            def _stop_one(arm_spec: multi_arm.ArmSpec) -> tuple[str, bool, str | None]:
                try:
                    st, resp = self._call_edge(arm_spec, "POST", "/teleop/stop", body={}, timeout=15.0)
                    if st == 200 and isinstance(resp, dict) and resp.get("ok") is True:
                        return arm_spec.arm_id, bool(resp.get("stopping") or resp.get("stopped")), None
                    err_msg = (resp.get("error") if isinstance(resp, dict) else None) or f"edge returned {st}"
                    return arm_spec.arm_id, False, str(err_msg)
                except Exception as exc:  # noqa: BLE001
                    return arm_spec.arm_id, False, str(exc)

            try:
                if fallback_specs:
                    with ThreadPoolExecutor(max_workers=len(fallback_specs)) as pool:
                        for arm_id, stopped, err in pool.map(_stop_one, fallback_specs):
                            if stopped:
                                any_stopped = True
                            if err is not None:
                                errors[arm_id] = err
            finally:
                with self._lock:
                    self._stopping_count -= 1

            out: dict[str, Any] = {
                "ok": not errors,
                "stopped": any_stopped or had_session or aborted_start,
                "emergency_fanout": True,
                "edge_ok": not errors,
            }
            if summary is not None:
                out["session"] = summary
            if aborted_start:
                out["aborted_start"] = True
            if errors:
                out["edge_errors"] = errors
                out["edge_error"] = "; ".join(f"{k}: {v}" for k, v in errors.items())
            return out

        assert spec is not None
        edge_ok = False
        edge_err = None
        try:
            st, resp = self._call_edge(spec, "POST", "/teleop/stop", body={}, timeout=15.0)
            edge_ok = st == 200 and isinstance(resp, dict) and resp.get("ok") is True
            if not edge_ok:
                edge_err = str((resp.get("error") if isinstance(resp, dict) else None) or f"edge returned {st}")
        except Exception as exc:  # noqa: BLE001
            edge_err = str(exc)
            logging.warning("edge /teleop/stop for %s failed: %s", spec.arm_id, exc)
        finally:
            with self._lock:
                self._stopping_count -= 1
        return {
            "ok": edge_ok,
            "stopped": True,
            "session": summary,
            "edge_ok": edge_ok,
            "edge_error": edge_err,
        }
