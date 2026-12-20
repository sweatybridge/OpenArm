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
_HOST_APP = _HERE.parents[1] / "host" / "app"
if _HOST_APP.is_dir() and str(_HOST_APP) not in sys.path:
    sys.path.append(str(_HOST_APP))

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
DEFAULT_SO101_GRIP_MATCH_TOL_RAD = 0.20
DEFAULT_B601_GRIP_MATCH_TOL_RAD = 0.50
DEFAULT_ALIGN_VEL_RAD_S = 0.6  # gentle catch-up rate during smooth_align (~34 deg/s)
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

    def filter(self, x: np.ndarray, t_s: float) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(arr)
            self._t_prev = float(t_s)
            return arr.copy()

        dt = float(t_s) - self._t_prev
        if dt <= 1e-5:
            dt = 1.0 / DEFAULT_HZ
        self._t_prev = float(t_s)

        dx = (arr - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * arr + (1.0 - a_x) * self._x_prev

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
    arr = np.asarray([float(v) for v in raw_q], dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("leader 'q' contains non-finite values")
    return arr


@dataclass
class TeleopConfig:
    arm_id: str
    arm_kind: str  # "so101" | "b601"
    hz: int = DEFAULT_HZ
    watchdog_ms: int = DEFAULT_WATCHDOG_MS
    max_step_rad: float = DEFAULT_MAX_STEP_RAD
    pose_match_tol_rad: float = DEFAULT_POSE_MATCH_TOL_RAD
    relative_clutch: bool = False  # if True in joint mode, clutch uses delta joints instead of pose match
    smooth_align: bool = False  # if True in SO-101 joint mode, ease toward leader while clutch is held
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
        if q0.shape[0] < expected_dof:
            pad = np.zeros(expected_dof - q0.shape[0], dtype=float)
            q0 = np.concatenate([q0, pad])
        raw_q0 = q0[:expected_dof].copy()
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
        self._consecutive_edge_errors: int = 0
        self._last_tau_ff: list[float] | None = (
            [round(float(v), 4) for v in b601_ik.motor_gravity_torques(self.q_cmd[:6])] + [0.0]
            if self.config.arm_kind == "b601"
            else None
        )
        self.matched: bool = False
        self.clutch_active: bool = False
        self._gripper_matched: bool = False
        self._leader_ref_q: np.ndarray | None = None
        self._follower_ref_q: np.ndarray | None = None
        self._leader_ref_T: np.ndarray | None = None
        self._follower_ref_T: np.ndarray | None = None
        self.state: str = "waiting_match" if (self.config.mode == "joint" and not self.config.relative_clutch) else "disengaged"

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
    def _capsule_self_clearance(pts: list[np.ndarray], radii: tuple[float, ...]) -> float:
        """Minimum capsule clearance between non-adjacent link pairs separated by >= 2 joints."""
        min_clr = float("inf")
        n_segs = len(pts) - 1
        for i in range(n_segs):
            ri = float(radii[min(i, len(radii) - 1)])
            # Skip i+1 (shared joint) and i+2 (short shoulder/wrist collars where
            # adjacent link lengths are smaller than r_i + r_j in normal poses).
            for j in range(i + 3, n_segs):
                rj = float(radii[min(j, len(radii) - 1)])
                dist = so101_ik._seg_seg_dist(pts[i], pts[i + 1], pts[j], pts[j + 1])
                clr = float(dist) - ri - rj
                if clr < min_clr:
                    min_clr = clr
        return min_clr

    def _self_collision_clearance(self, q: np.ndarray) -> float:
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
        if self.config.arm_kind == "b601":
            res = so101_ik.inter_arm_capsule_clearance(
                q_candidate[:6], self.b601_base_pose, partner_q[:5], self.so101_base_pose
            )
        else:
            res = so101_ik.inter_arm_capsule_clearance(
                partner_q[:6], self.b601_base_pose, q_candidate[:5], self.so101_base_pose
            )
        clearance = float(res["min_clearance_m"])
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
        # Fail closed: omitting "clutch" holds still instead of engaging motion.
        clutch = bool(frame.get("clutch", False))
        self.last_seq = seq
        self.last_rx_monotonic = t_now
        self.frames_ok += 1

        if not clutch:
            # Reset filter, clutch refs, and pose-match/gripper-takeover gates while disengaged.
            # Send an immediate hold setpoint on the clutch True -> False transition so edge
            # never keeps slewing toward a stale q_target until watchdog_ms expires.
            was_clutch = self.clutch_active
            self.filter.reset()
            self.clutch_active = False
            self.matched = False
            self._gripper_matched = False
            self._leader_ref_q = None
            self._follower_ref_q = None
            self._leader_ref_T = None
            self._follower_ref_T = None
            self.state = "disengaged"
            return self._hold_reply(
                seq,
                t_now,
                force_send=was_clutch,
                **({"clutch_release_hold": True} if was_clutch else {}),
            )

        q_filt = self.filter.filter(q_raw, t_now)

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
        gripper_waiting = False
        aligning = False
        align_extra: dict[str, Any] = {}
        step_limit = self.config.max_step_rad
        if self.config.relative_clutch:
            if not self.clutch_active:
                self.clutch_active = True
                self._leader_ref_q = q_filt.copy()
                self._follower_ref_q = self.q_cmd.copy()
                self._gripper_matched = (
                    abs(float(q_filt[5]) - float(self.q_cmd[5])) <= DEFAULT_SO101_GRIP_MATCH_TOL_RAD
                )
            target = self._follower_ref_q + (q_filt - self._leader_ref_q)
            if not self._gripper_matched:
                if abs(float(q_filt[5]) - float(self.q_cmd[5])) <= DEFAULT_SO101_GRIP_MATCH_TOL_RAD:
                    self._gripper_matched = True
            if self._gripper_matched:
                target[5] = q_filt[5]
            else:
                target[5] = self.q_cmd[5]
                gripper_waiting = True
        else:
            target_clamped = self._clamp_so101(q_filt)
            if not self.matched:
                if self.config.smooth_align:
                    # Compare against clamped target so a leader past a soft stop still finishes aligning.
                    diffs = target_clamped[:6] - self.q_cmd[:6]
                    abs_diffs = np.abs(diffs)
                    worst_idx = int(np.argmax(abs_diffs))
                    err = float(abs_diffs[worst_idx])
                    if err > self.config.pose_match_tol_rad:
                        aligning = True
                        align_step = min(
                            self.config.max_step_rad,
                            self.config.align_vel_rad_s / float(self.config.hz),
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
                        self.matched = True
                        target = q_filt
                else:
                    # Check all 6 joints including gripper so re-engaging clutch never drops/crushes payloads.
                    diffs = q_filt[:6] - self.q_cmd[:6]
                    abs_diffs = np.abs(diffs)
                    worst_idx = int(np.argmax(abs_diffs))
                    err = float(abs_diffs[worst_idx])
                    if err > self.config.pose_match_tol_rad:
                        self.state = "waiting_match"
                        return self._hold_reply(
                            seq,
                            t_now,
                            match_err_rad=round(err, 4),
                            match_tol_rad=self.config.pose_match_tol_rad,
                            match_joint=SO101_JOINT_LABELS[worst_idx],
                            match_joint_idx=worst_idx + 1,
                            match_delta_rad=round(float(diffs[worst_idx]), 4),
                        )
                    self.matched = True
                    target = q_filt
            else:
                target = q_filt
            self.clutch_active = True

        candidate = self._clamp_so101(clamp_slew(self.q_cmd, target, step_limit))
        # For 1:1 matched SO-101 leader->follower tracking, both arms share identical linkage
        # geometry and mechanical stops, so skip the coarse capsule self-collision hold once
        # aligned. Keep self-collision active during relative_clutch offsets and smooth_align
        # catch-up (where the follower moves through poses the leader is not physically in).
        if self.config.relative_clutch or aligning:
            self_clr = self._self_collision_clearance(candidate)
            if self_clr < DEFAULT_SELF_CLEARANCE_M and self_clr < self._self_collision_clearance(self.q_cmd) - 1e-6:
                self.state = "collision_hold"
                return self._hold_reply(
                    seq,
                    t_now,
                    self_clearance_m=round(self_clr, 4),
                )
        safe, clearance = self._check_inter_arm(candidate, partner_q)
        if not safe:
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                clearance_m=round(clearance, 4) if clearance is not None else None,
            )

        self.q_cmd = candidate
        self.state = "aligning" if aligning else "tracking"
        self._last_edge_send_monotonic = t_now
        out = {
            "ok": True,
            "dropped": False,
            "seq": seq,
            "state": self.state,
            "send_to_edge": True,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "clearance_m": round(clearance, 4) if clearance is not None else None,
            **align_extra,
        }
        if self.last_leader_q is not None:
            out["q_leader"] = [round(float(v), 5) for v in self.last_leader_q]
        if gripper_waiting:
            out["gripper_waiting_match"] = True
        return out

    def _step_b601_cartesian(
        self,
        seq: int,
        q_filt: np.ndarray,
        t_now: float,
        partner_q: list[float] | None,
    ) -> dict[str, Any]:
        T_leader = so101_ik.forward(q_filt[:5])
        if not self.clutch_active or self._leader_ref_T is None or self._follower_ref_T is None:
            self.clutch_active = True
            self._leader_ref_T = T_leader.copy()
            self._follower_ref_T = b601_ik.forward(self.q_cmd[:6]).copy()

        dp = self.config.pos_scale * (T_leader[:3, 3] - self._leader_ref_T[:3, 3])
        dR = T_leader[:3, :3] @ self._leader_ref_T[:3, :3].T
        p_target = self._follower_ref_T[:3, 3] + dp
        if p_target[2] < self.config.min_z:
            p_target[2] = self.config.min_z
        R_target = dR @ self._follower_ref_T[:3, :3]

        T_target = b601_ik.pose(p_target, R_target)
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
        max_jump = float(np.max(np.abs(q_sol - self.q_cmd[:6]))) if np.all(np.isfinite(q_sol)) else float("inf")
        if (
            info.get("reason") == "singular"
            or not np.all(np.isfinite(q_sol))
            or ik_err_m > MAX_IK_POS_ERR_M
            or max_jump > MAX_IK_JUMP_RAD
        ):
            self.state = "ik_hold"
            return self._hold_reply(seq, t_now, ik_err_m=round(ik_err_m, 5))

        mapped_grip = map_so101_gripper_to_b601(float(q_filt[5]))
        if not self._gripper_matched:
            if abs(mapped_grip - float(self.q_cmd[6])) <= DEFAULT_B601_GRIP_MATCH_TOL_RAD:
                self._gripper_matched = True
        grip_b601 = mapped_grip if self._gripper_matched else float(self.q_cmd[6])
        gripper_waiting = not self._gripper_matched
        target_q = np.concatenate([q_sol, [grip_b601]])
        candidate = self._clamp_b601(clamp_slew(self.q_cmd, target_q, self.config.max_step_rad))

        # Guard BOTH the actual post-IK/post-slew gripper tip (`min_z`) and intermediate
        # elbow/wrist links (`>= 0.0`) against dipping below the worktop (always allow lifting up).
        cand_tip_z, cand_min_z = self._b601_z_margins(candidate[:6])
        prev_tip_z, prev_min_z = self._b601_z_margins(self.q_cmd[:6])
        if (cand_tip_z < self.config.min_z and cand_tip_z < prev_tip_z - 1e-6) or (
            cand_min_z < 0.0 and cand_min_z < prev_min_z - 1e-6
        ):
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                ik_err_m=round(ik_err_m, 5),
                tip_z_m=round(cand_tip_z, 4),
                clearance_m=round(cand_min_z, 4),
            )

        self_clr = self._self_collision_clearance(candidate)
        if self_clr < DEFAULT_SELF_CLEARANCE_M and self_clr < self._self_collision_clearance(self.q_cmd) - 1e-6:
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                ik_err_m=round(ik_err_m, 5),
                self_clearance_m=round(self_clr, 4),
            )

        tau = b601_ik.motor_gravity_torques(candidate[:6])
        tau_ff = [round(float(v), 4) for v in tau] + [0.0]

        safe, clearance = self._check_inter_arm(candidate, partner_q)
        if not safe:
            self.state = "collision_hold"
            return self._hold_reply(
                seq,
                t_now,
                ik_err_m=round(ik_err_m, 5),
                clearance_m=round(clearance, 4) if clearance is not None else None,
            )

        self.q_cmd = candidate
        self._last_tau_ff = tau_ff
        self.state = "tracking"
        self._last_edge_send_monotonic = t_now
        out = {
            "ok": True,
            "dropped": False,
            "seq": seq,
            "state": self.state,
            "ik_err_m": round(ik_err_m, 5),
            "send_to_edge": True,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "clearance_m": round(clearance, 4) if clearance is not None else None,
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
        self._starting = False
        self._starting_peer_id: str | None = None
        self._start_gen = 0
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
                return {"ok": True, "active": False, "starting": self._starting}
            return {"ok": True, "active": True, "session": self._session.status_dict()}

    def _call_edge(
        self,
        spec: multi_arm.ArmSpec,
        method: str,
        path: str,
        body: Any = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict]:
        try:
            return self._edge_request(spec, method, path, body=body, timeout=timeout)
        except RuntimeError as exc:
            if isinstance(exc.__cause__, (OSError, TimeoutError)):
                raise ConnectionError(str(exc)) from exc
            raise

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
                relative_clutch=bool(body.get("relative_clutch", False)),
                smooth_align=bool(body.get("smooth_align", False)),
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
            self._starting = True
            self._starting_peer_id = owner_peer_id
            self._start_gen += 1
            my_gen = self._start_gen

        edge_started = False
        try:
            partner_q: list[float] | None = None
            partner_spec: multi_arm.ArmSpec | None = None
            partner_guard = "not_applicable"
            allow_unverified_partner = bool(body.get("allow_unverified_partner", False))
            for other_id, other_spec in arms.items():
                if other_id != arm_id and other_spec.kind != spec.kind:
                    partner_spec = other_spec
                    try:
                        if self._dump_pose is multi_arm.dump_arm_pose:
                            partner_pose = multi_arm.dump_arm_pose(other_spec, timeout=2.0)
                        else:
                            partner_pose = self._dump_pose(other_spec)
                        partner_q = [float(v) for v in partner_pose["q"]]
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
                q0 = np.asarray(raw_initial_q, dtype=float)
            else:
                pose = self._dump_pose(spec)
                q0 = np.asarray(pose["q"], dtype=float)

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
                self._starting = False
                self._starting_peer_id = None
                if self._start_gen != my_gen:
                    # Stop (or owner peer disconnect) was requested while edge /teleop/start was in flight.
                    aborted = True
                else:
                    aborted = False
                    self._session = session
                    self._spec = spec
                    self._partner_q = partner_q

            if aborted:
                edge_started = False
                try:
                    self._call_edge(spec, "POST", "/teleop/stop", body={}, timeout=15.0)
                except Exception:  # noqa: BLE001
                    pass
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
        except Exception:
            with self._lock:
                self._starting = False
                self._starting_peer_id = None
            if edge_started and self._session is None:
                try:
                    self._call_edge(spec, "POST", "/teleop/stop", body={}, timeout=15.0)
                except Exception:  # noqa: BLE001
                    pass
            raise

    def frame(self, body: dict[str, Any], *, peer_id: str | None = None) -> dict[str, Any]:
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
            prev_q_cmd = session.q_cmd.copy()
            prev_tau_ff = list(session._last_tau_ff) if session._last_tau_ff is not None else None
            prev_edge_send = session._last_edge_send_monotonic
            prev_clutch_active = session.clutch_active
            prev_matched = session.matched
            prev_gripper_matched = session._gripper_matched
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
            except ConnectionError:
                with self._lock:
                    if self._session is session:
                        session.q_cmd = prev_q_cmd
                        session._last_tau_ff = prev_tau_ff
                        session._last_edge_send_monotonic = prev_edge_send
                        self._session = None
                        self._spec = None
                        self._partner_q = None
                raise
            if st != 200 or not edge_resp.get("ok", False):
                res["edge_ok"] = False
                res["edge_error"] = edge_resp.get("error") or f"edge returned {st}"
                if edge_resp.get("fault"):
                    res["fault"] = edge_resp["fault"]
                with self._lock:
                    if self._session is session:
                        # Roll back speculative q_cmd and latch state so it never diverges from the real arm.
                        session.q_cmd = prev_q_cmd
                        session._last_tau_ff = prev_tau_ff
                        session._last_edge_send_monotonic = 0.0 if res.get("clutch_release_hold") else prev_edge_send
                        session.clutch_active = prev_clutch_active
                        session.matched = prev_matched
                        session._gripper_matched = prev_gripper_matched
                        session._consecutive_edge_errors += 1
                        if (
                            st == 409
                            or edge_resp.get("fault")
                            or session._consecutive_edge_errors >= MAX_CONSECUTIVE_EDGE_ERRORS
                        ):
                            self._session = None
                            self._spec = None
                            self._partner_q = None
                            res["session_released"] = True
            else:
                res["edge_ok"] = True
                with self._lock:
                    if self._session is session:
                        session._consecutive_edge_errors = 0
                        if isinstance(edge_resp.get("q_meas"), list):
                            res["q_meas"] = edge_resp["q_meas"]
                        if edge_resp.get("watchdog_tripped"):
                            res["watchdog_tripped"] = True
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
        with self._lock:
            if self._session is None or self._spec is None:
                can_abort_start = self._starting and (
                    (session_id is None and owner_peer_id is None)
                    or (owner_peer_id is not None and self._starting_peer_id == owner_peer_id)
                )
                if can_abort_start:
                    self._start_gen += 1
                    if not emergency:
                        return {"ok": True, "stopped": True, "aborted_start": True}
                elif not emergency:
                    return {"ok": True, "stopped": False}
                fallback_specs = list(self._get_arms().values())
            else:
                can_abort_start = False
                fallback_specs = None

        if fallback_specs is not None:
            # Emergency stop must always reach edge hardware even if the proxy has no tracked session.
            # Fan out concurrently so an offline arm never delays E-Stop to a live arm.
            any_stopped = False
            errors: dict[str, str] = {}

            def _stop_one(arm_spec: multi_arm.ArmSpec) -> tuple[str, bool, str | None]:
                try:
                    st, resp = self._call_edge(arm_spec, "POST", "/teleop/stop", body={}, timeout=15.0)
                    if st == 200 and resp.get("ok", True):
                        return arm_spec.arm_id, bool(resp.get("stopping") or resp.get("stopped")), None
                    return arm_spec.arm_id, False, resp.get("error") or f"edge returned {st}"
                except Exception as exc:  # noqa: BLE001
                    return arm_spec.arm_id, False, str(exc)

            if fallback_specs:
                with ThreadPoolExecutor(max_workers=len(fallback_specs)) as pool:
                    for arm_id, stopped, err in pool.map(_stop_one, fallback_specs):
                        if stopped:
                            any_stopped = True
                        if err is not None:
                            errors[arm_id] = err
            return {
                "ok": True,
                "stopped": any_stopped or bool(can_abort_start),
                "emergency_fanout": True,
                **({"edge_errors": errors} if errors else {}),
            }

        with self._lock:
            if self._session is None or self._spec is None:
                return {"ok": True, "stopped": False}
            if owner_peer_id is not None and self._session.owner_peer_id != owner_peer_id:
                return {"ok": True, "stopped": False}
            if session_id and session_id != self._session.session_id:
                raise PermissionError("wrong teleop session_id")
            spec = self._spec
            summary = self._session.status_dict()
            self._session = None
            self._spec = None
            self._partner_q = None

        edge_ok = False
        edge_err = None
        try:
            st, resp = self._call_edge(spec, "POST", "/teleop/stop", body={}, timeout=15.0)
            edge_ok = st == 200 and bool(resp.get("ok", True))
            if not edge_ok:
                edge_err = resp.get("error") or f"edge returned {st}"
        except Exception as exc:  # noqa: BLE001
            edge_err = str(exc)
            logging.warning("edge /teleop/stop for %s failed: %s", spec.arm_id, exc)
        return {
            "ok": True,
            "stopped": True,
            "session": summary,
            "edge_ok": edge_ok,
            "edge_error": edge_err,
        }
