"""Pure-Python planner options schema shared by `pinocchio_plan` and `gateway/planner`.

Kept free of Pinocchio imports so PG-backed gateway and offline unit tests can
use the canonical `Options` dataclass without loading Pinocchio.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import b601_ik
import sweep
import traj


@dataclass
class Options:
    # Resolved at instantiation so a world.arm_config edit propagates (the
    # motion group's default_hz; a def-time default would freeze the import value).
    hz: float = field(default_factory=lambda: traj.DEFAULT_HZ)
    approach: float = 0.06
    approach_s: float = 3.0
    slide_s: float = 1.5
    grasp_q: float = 2.0
    # Jaw opening to close to, in mm, converted through GRIPPER_RAD_PER_MM.
    # When set it overrides grasp_q, the close angle shared by the pick and the
    # sequence's odd markers; None keeps that default.
    close_width_mm: float | None = None
    open_q: float = field(default_factory=lambda: b601_ik.GRIPPER["motor7_open"])
    grasp_s: float = 1.2
    hold_s: float = 0.6
    lift: float = 0.10
    lift_s: float = 1.5
    return_s: float = 3.0
    # Hover instead of pick: go to `hover_m` above the target and stop there (and
    # come back, because the board ends every move where it began). A tap that
    # only marks a place on the table wants this, not a grasp sequence.
    hover: bool = False
    hover_m: float = field(default_factory=lambda: sweep.DEFAULT_MIN_Z)
    # Where the tool tip sits below `gripper_end`, in metres. The planner aims the
    # *frame*; the tip is this far along the tool axis, so the flange has to be
    # lifted by it for the tip to reach the requested height. Fixed mode can take
    # this from the rig; handheld has only a typed number.
    tip_m: float = 0.0
    tool_axis: str = "current"
    entry: str = "auto"
    yaw: float = 0.0
    payload: float = 0.0
    # The lowest z the planner accepts for a target point. The default is the
    # default hover height: the tip must not sit closer to the table than a tap.
    min_z: float = field(default_factory=lambda: sweep.DEFAULT_MIN_Z)
    max_z: float = 0.95
    max_reach: float = 0.75
    no_return: bool = False
    unpark_j2: float = 0.0
    unpark_j3: float = 8.0
    unpark_s: float = 2.0
    ik_pos_tol: float = 0.002
    ik_angle_tol: float = 0.5
    urdf: str = ""
    quiet: bool = False
    extra: dict = field(default_factory=dict)
    # Sag compensation context (§7.3b): the gains the trajectory will be played
    # at, and where the keyed learned map lives. Empty calib_dir = model only.
    kp_spec: str = field(default_factory=lambda: sweep.KP_DEFAULT)
    calib_dir: str = ""
