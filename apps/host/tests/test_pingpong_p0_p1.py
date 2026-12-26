#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic CPU unit tests for P0 & P1 adaptations from rebot-b601-pingpong.

Covers:
  - P0 #1: B601-RS friction feedforward in `traj.friction_ff` & `traj.build`
  - P0 #3: `servo_report.py` smoothness, timing, jerk & stick-slip analysis
  - P1 #5: `mujoco_edge.py` CPU MIT-mode digital twin & HTTP server contract
  - P1 #6: `check_trajectory_log.py` saturation audit & `planner_server` shadow mode
  - P1 #7: `witness.alignment_guide` & `render_alignment_overlay`
  - P1 #8: `sysid.py` step-test generator/comparator & `replay_sim2real.py`
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import cv2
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

import check_trajectory_log  # noqa: E402
import mujoco_edge  # noqa: E402
import planner_server  # noqa: E402
import b601_ik  # noqa: E402
import replay_sim2real  # noqa: E402
import servo_report  # noqa: E402
import sysid  # noqa: E402
import traj  # noqa: E402
import witness  # noqa: E402


def _make_sample_trajectory(friction_scale: float = 0.0) -> dict:
    q0 = np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0, 2.0])
    q1 = np.array([0.2, 1.0, 0.9, 0.1, 0.0, 0.0, 2.0])
    hz = 50.0
    n = 50
    wps = []
    for i in range(n + 1):
        t = i / hz
        f = traj.ease_fraction(i / n, n / hz)
        q = q0 + (q1 - q0) * f
        g = np.append(b601_ik.gravity_torques(q[:6]), 0.0)
        wps.append(traj.waypoint(t, q, g))
    limits = np.vstack([b601_ik.LIMITS, np.array([[0.0, 5.2]])])
    return traj.build(wps, hz, limits, "unit-test move", friction_scale=friction_scale)


class TestFrictionFeedforward(unittest.TestCase):
    def test_friction_ff_zero_and_capped(self):
        v = np.array([0.0, 5.0, -5.0, 0.5, -0.5, 0.1, 3.0])
        self.assertTrue(np.allclose(traj.friction_ff(v, scale=0.0), 0.0))
        ff = traj.friction_ff(v, scale=0.7)
        self.assertEqual(ff[0], 0.0)
        self.assertEqual(ff[6], 0.0)  # gripper untouched
        self.assertTrue(np.all(np.abs(ff) <= traj.FRICTION_MAX_NM + 1e-9))
        self.assertGreater(ff[1], 0.0)
        self.assertLess(ff[2], 0.0)

    def test_traj_build_adds_friction_only_when_enabled(self):
        base = _make_sample_trajectory(friction_scale=0.0)
        with_ff = _make_sample_trajectory(friction_scale=0.7)
        self.assertNotIn("friction_scale", base)
        self.assertEqual(with_ff["friction_scale"], 0.7)
        # Mid-move waypoint has non-zero velocity, so tau must differ on moving joints.
        mid = len(base["waypoints"]) // 2
        diff = np.array(with_ff["waypoints"][mid]["tau"]) - np.array(base["waypoints"][mid]["tau"])
        self.assertGreater(diff[0], 0.05)
        self.assertEqual(diff[6], 0.0)
        # Friction feedforward stays bounded by FRICTION_MAX_NM on every waypoint.
        for wb, wf in zip(base["waypoints"], with_ff["waypoints"]):
            delta = np.abs(np.array(wf["tau"]) - np.array(wb["tau"]))
            self.assertTrue(np.all(delta <= traj.FRICTION_MAX_NM + 1e-5))


class TestMujocoEdgeAndServoReport(unittest.TestCase):
    def test_simulator_produces_valid_telemetry_and_servo_report(self):
        plan = _make_sample_trajectory(friction_scale=0.5)
        sim = mujoco_edge.MujocoEdgeSimulator()
        res = sim.play_trajectory(plan)
        self.assertTrue(res["ok"])
        self.assertTrue(res["executed"])
        telem = res["telemetry"]
        self.assertEqual(telem["format"], "rebot-trajectory-log")
        self.assertEqual(len(telem["samples"]), len(plan["waypoints"]))

        rep = servo_report.analyze_log(telem)
        self.assertTrue(rep["ok"])
        self.assertEqual(len(rep["per_joint"]), 7)
        self.assertAlmostEqual(rep["timing"]["mean_ms"], 20.0, delta=0.5)
        self.assertIn("Samples:", servo_report.format_report(rep))

    def test_http_server_contract(self):
        sim = mujoco_edge.MujocoEdgeSimulator()
        server = mujoco_edge.make_server("127.0.0.1", 0, sim=sim, allow_execute=True)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(health["ok"])
            self.assertTrue(health["can_up"])

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/pose", timeout=3) as resp:
                pose = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(pose["q"]), 7)

            plan = _make_sample_trajectory()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/play?dry=1",
                data=json.dumps(plan).encode("utf-8"),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                dry = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(dry["ok"])
            self.assertFalse(dry["executed"])
        finally:
            server.shutdown()
            server.server_close()


class TestShadowModeAndAudit(unittest.TestCase):
    def test_audit_flags_limit_pinning(self):
        plan = _make_sample_trajectory()
        clean = check_trajectory_log.audit_trajectory(plan)
        self.assertTrue(clean["ok"], clean["warnings"])

        # Pin joint 2 at its lower stop (0.0 rad) for the whole trajectory.
        pinned = json.loads(json.dumps(plan))
        for wp in pinned["waypoints"]:
            wp["q"][1] = 0.005
        res = check_trajectory_log.audit_trajectory(pinned)
        self.assertFalse(res["ok"])
        self.assertTrue(any("motor 2 pinned" in w for w in res["warnings"]))

    def test_planner_server_shadow_mode(self):
        plan = _make_sample_trajectory()
        with tempfile.TemporaryDirectory() as tmp:
            old_out = planner_server.OUT_DIR
            old_exec = planner_server.EXECUTE
            try:
                planner_server.OUT_DIR = Path(tmp)
                planner_server.EXECUTE = False  # shadow must work even when EXECUTE=0
                plan_id = "20261211T000000Z-abcdef"
                (Path(tmp) / f"{plan_id}.json").write_text(json.dumps(plan), encoding="utf-8")
                out = planner_server.execute_one({"id": plan_id, "shadow": True})
                self.assertTrue(out["ok"])
                self.assertTrue(out["shadow"])
                self.assertFalse(out["executed"])
                self.assertTrue(out["audit"]["ok"])
            finally:
                planner_server.OUT_DIR = old_out
                planner_server.EXECUTE = old_exec


class TestWitnessAlignmentGuide(unittest.TestCase):
    def test_alignment_guide_detects_shift_and_renders(self):
        # Build a textured synthetic scene with crisp edges and corners.
        rng = np.random.default_rng(7)
        ref_img = np.full((240, 320), 40, dtype=np.uint8)
        for x in range(30, 300, 40):
            cv2.line(ref_img, (x, 20), (x, 220), 210, 2)
        for y in range(30, 220, 40):
            cv2.line(ref_img, (20, y), (300, y), 190, 2)
        for _ in range(30):
            cx, cy = int(rng.integers(35, 285)), int(rng.integers(35, 205))
            cv2.rectangle(ref_img, (cx - 6, cy - 6), (cx + 6, cy + 6), 240, -1)

        ref = witness.build(ref_img)
        # Same image -> aligned
        g_ok = witness.alignment_guide(ref, ref_img)
        self.assertTrue(g_ok["aligned"])
        self.assertGreater(len(g_ok["reference_edges"]), 0)

        # Shifted image (+6 px right, +3 px down) -> not aligned, clear instructions
        M = np.float32([[1, 0, 6.0], [0, 1, 3.0]])
        shifted = cv2.warpAffine(ref_img, M, (320, 240), borderValue=40)
        g_shift = witness.alignment_guide(ref, shifted)
        self.assertFalse(g_shift["aligned"])
        self.assertAlmostEqual(g_shift["dx_px"], 6.0, delta=0.8)
        self.assertAlmostEqual(g_shift["dy_px"], 3.0, delta=0.8)
        self.assertTrue(any("right" in s for s in g_shift["instructions"]))

        rendered = witness.render_alignment_overlay(shifted, g_shift)
        self.assertEqual(rendered.shape, (240, 320, 3))

        # Scene rotated +3 deg CW in image coords (+x right, +y down) -> camera rolled CCW -> nudge CW
        R_cw = cv2.getRotationMatrix2D((160.0, 120.0), -3.0, 1.0)
        rotated = cv2.warpAffine(ref_img, R_cw, (320, 240), borderValue=40)
        g_rot = witness.alignment_guide(ref, rotated)
        self.assertFalse(g_rot["aligned"])
        self.assertAlmostEqual(g_rot["roll_deg"], 3.0, delta=0.5)
        self.assertTrue(any("rotate clockwise" in s for s in g_rot["instructions"]), g_rot["instructions"])


class TestSysidAndReplay(unittest.TestCase):
    def test_step_trajectory_and_replay_sim2real(self):
        step_traj = sysid.build_step_trajectory(joints=[0, 1], amplitude=0.12, hold_s=0.3, ramp_s=0.2, control_hz=50.0)
        traj.validate(step_traj)
        sim = mujoco_edge.MujocoEdgeSimulator()
        run = sim.play_trajectory(step_traj)
        replayed = replay_sim2real.replay_log(run["telemetry"])
        self.assertTrue(replayed["ok"])
        # Replaying a sim log through the same simulator should match closely.
        for row in replayed["comparison"]["per_joint"][:6]:
            self.assertLess(row["rms_diff_rad"], 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
