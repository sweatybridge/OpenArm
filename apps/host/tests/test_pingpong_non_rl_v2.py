#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline regression tests for non-RL adaptations from rebot-b601-pingpong (Sections 1-4)."""

from __future__ import annotations

import json
import math
import os
import select
import sys
import tempfile
import tty
import unittest
from pathlib import Path

import numpy as np

HOST_ROOT = Path(__file__).resolve().parents[1]
HOST_APP = HOST_ROOT / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
HOST_TESTS = HOST_ROOT / "tests"
for p in (str(HOST_APP), str(HOST_TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import b601_ik  # noqa: E402
import calib_guard  # noqa: E402
import extrinsics as ex  # noqa: E402
import live_trace  # noqa: E402
import mujoco_edge  # noqa: E402
import preflight_check  # noqa: E402
import servo_report  # noqa: E402
import sysid  # noqa: E402
import tool_props  # noqa: E402
import traj  # noqa: E402


class TestSection1CalibrationGuards(unittest.TestCase):
    def test_pose_spread_and_similar_pose(self):
        # Single-axis rotations should have near-zero 2nd/3rd rotational singular values.
        single_axis = []
        for ang in np.linspace(-0.6, 0.6, 8):
            single_axis.append(ex.transform(ex.rodrigues([0.0, 0.0, ang]), [0.2, 0.0, 0.3]))
        rot_s, _ = ex.pose_spread(single_axis)
        self.assertGreater(rot_s[0], 10.0)
        self.assertLess(rot_s[1], 1e-3)

        # Two-pose input must still return length-3 arrays (padded with 0).
        rot_2, pos_2 = ex.pose_spread(single_axis[:2])
        self.assertEqual(rot_2.shape, (3,))
        self.assertEqual(pos_2.shape, (3,))

        # Similar pose gate catches near-duplicates and allows distinct poses.
        p0 = ex.transform(np.eye(3), [0.3, 0.0, 0.25])
        p_dup = ex.transform(ex.rodrigues([0.01, 0.0, 0.0]), [0.305, 0.002, 0.25])
        p_far = ex.transform(ex.rodrigues([0.3, 0.2, 0.0]), [0.38, 0.05, 0.28])
        self.assertTrue(ex.similar_pose(p_dup, [p0]))
        self.assertFalse(ex.similar_pose(p_far, [p0]))

    def test_validate_capture_burst_gates(self):
        base_uv = np.array([[100.0, 200.0], [140.0, 200.0], [140.0, 240.0], [100.0, 240.0]])
        frames = [
            {"frame": 10 + i, "host_s": 1.0 + i * 0.04, "uv": (base_uv + 0.1 * i).tolist()}
            for i in range(8)
        ]
        joints = [
            {"t": 0.98 + i * 0.02, "q": [0.1, 0.5, 0.4, 0.0, 0.0, 0.0], "locked": True}
            for i in range(20)
        ]
        res = ex.validate_capture_burst(frames, joints)
        self.assertEqual(res["frame_count"], 8)
        self.assertLess(res["jitter_px"], 1.5)
        self.assertLess(res["joint_drift_rad"], 0.003)

        # Jitter > 1.5 px must fail.
        bad_jitter = [dict(f) for f in frames]
        bad_jitter[3] = {"frame": 13, "host_s": 1.12, "uv": (base_uv + 4.0).tolist()}
        with self.assertRaises(ex.ExtrinsicsError):
            ex.validate_capture_burst(bad_jitter, joints)

        # Joint drift > 0.003 rad must fail.
        bad_joints = [dict(j) for j in joints]
        bad_joints[8] = {"t": bad_joints[8]["t"], "q": [0.11, 0.5, 0.4, 0.0, 0.0, 0.0], "locked": True}
        with self.assertRaises(ex.ExtrinsicsError):
            ex.validate_capture_burst(frames, bad_joints)

        # Unbracketed burst window (joints only before t_start, none during burst) must fail.
        edge_only_joints = [
            {"t": 0.96, "q": [0.1, 0.5, 0.4, 0.0, 0.0, 0.0], "locked": True},
            {"t": 0.98, "q": [0.1, 0.5, 0.4, 0.0, 0.0, 0.0], "locked": True},
        ]
        with self.assertRaises(ex.ExtrinsicsError):
            ex.validate_capture_burst(frames, edge_only_joints)

        # Missing/falsy `locked` must fail closed.
        unlocked = [dict(j) for j in joints]
        unlocked[5].pop("locked")
        with self.assertRaises(ex.ExtrinsicsError):
            ex.validate_capture_burst(frames, unlocked)

        # NaN pixels or joint values must fail closed (never slip past `>` checks).
        nan_frames = [dict(f) for f in frames]
        nan_uv = base_uv.copy()
        nan_uv[0, 0] = float("nan")
        nan_frames[2] = {"frame": 12, "host_s": 1.08, "uv": nan_uv.tolist()}
        with self.assertRaises(ex.ExtrinsicsError):
            ex.validate_capture_burst(nan_frames, joints)

        nan_joints = [dict(j) for j in joints]
        nan_joints[4] = {"t": nan_joints[4]["t"], "q": [float("nan"), 0.5, 0.4, 0.0, 0.0, 0.0], "locked": True}
        with self.assertRaises(ex.ExtrinsicsError):
            ex.validate_capture_burst(frames, nan_joints)

    def test_rig_sha256_and_hardware_pinning(self):
        with tempfile.TemporaryDirectory() as td:
            rig_path = Path(td) / "extrinsics-bench.json"
            rig = ex.Rig(
                T_base_cam=ex.transform(np.eye(3), [0.8, 0.0, 0.5]),
                tip_offset=np.array([0.0, 0.0, 0.12]),
                device="d435i-sn12345",
                image_size=(848, 480),
            )
            payload = rig.to_dict()
            payload["camera_serial"] = "SN-998877"
            payload["urdf_sha256"] = "a" * 64
            payload["stereo_baseline_m"] = 0.0500
            rig_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

            sha_path, digest = ex.pin_rig_digest(rig_path)
            self.assertTrue(sha_path.is_file())
            self.assertEqual(len(digest), 64)

            loaded = ex.verify_rig_pin(
                rig_path,
                expected_serial="SN-998877",
                expected_urdf_sha256="a" * 64,
                expected_baseline_m=0.0500,
            )
            self.assertEqual(loaded.device, "d435i-sn12345")

            # Swapped camera serial must fail.
            with self.assertRaises(ex.ExtrinsicsError):
                ex.verify_rig_pin(rig_path, expected_serial="SN-WRONG")

            # Empty pin file must raise ExtrinsicsError cleanly.
            empty_pin = Path(td) / "empty.sha256"
            empty_pin.write_text("   \n", encoding="utf-8")
            with self.assertRaises(ex.ExtrinsicsError):
                ex.verify_rig_pin(rig_path, sha_path=empty_pin)

            # Tampered JSON must fail SHA-256 check.
            rig_path.write_text(rig_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ex.ExtrinsicsError):
                ex.verify_rig_pin(rig_path, expected_serial="SN-998877")

    def test_eye_to_hand_12dof_huber_fit_and_holdout(self):
        rng = np.random.default_rng(42)
        K = np.array([[610.0, 0.0, 424.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
        dist = np.zeros(5, dtype=float)
        side_m = 0.04
        obj_pts = calib_guard.tag_square_corners(side_m)

        # True fixed camera looking at the workspace from (0.9, -0.35, 0.45)
        T_base_cam_true = ex.look_at([0.9, -0.35, 0.45], [0.25, 0.0, 0.25])
        T_cam_base_true = ex.invert(T_base_cam_true)
        # Tag mounted on end-effector facing roughly toward the camera
        T_end_tag_true = ex.transform(ex.rodrigues([0.1, -0.2, 0.15]), [0.02, -0.01, 0.05])

        # Generate diverse multi-axis arm poses (12 fit + 5 held-out val)
        poses = []
        for _ in range(17):
            rot_vec = rng.uniform(-0.45, 0.45, size=3)
            # Base orientation pointing tag +Z toward the camera
            R_nom = T_base_cam_true[:3, :3] @ np.diag([1.0, -1.0, -1.0])
            R = ex.rodrigues(rot_vec) @ R_nom
            pos = np.array([0.25, 0.0, 0.25]) + rng.uniform(-0.12, 0.12, size=3)
            poses.append(ex.transform(R, pos))
        G_all = np.array(poses, dtype=float)
        uv_all = calib_guard.project_corners(T_cam_base_true[None] @ G_all @ T_end_tag_true[None], obj_pts, K, dist)
        uv_noisy = uv_all + rng.normal(0.0, 0.15, size=uv_all.shape)

        # 1. Perturbed initial guess (pure NumPy path)
        x_true = calib_guard._pack_12(T_cam_base_true, T_end_tag_true)
        x0 = x_true + np.array([0.04, -0.03, 0.05, 0.02, -0.02, 0.03, -0.03, 0.02, -0.04, 0.01, -0.01, 0.01])

        res = calib_guard.fit_eye_to_hand_tag(
            G_all[:12], uv_noisy[:12], side_m, K, dist,
            G_val=G_all[12:], uv_val=uv_noisy[12:], x0=x0,
        )
        self.assertLess(res.fit_rms_px, 0.5)
        self.assertIsNotNone(res.val_rms_px)
        self.assertLess(res.val_rms_px, 0.5)
        self.assertLess(float(np.linalg.norm(res.T_base_cam[:3, 3] - T_base_cam_true[:3, 3])), 0.005)

        # 2. Full OpenCV initialization path (x0=None: IPPE_SQUARE + Park AX=XB + Huber-IRLS)
        res_auto = calib_guard.fit_eye_to_hand_tag(
            G_all[:12], uv_noisy[:12], side_m, K, dist,
            G_val=G_all[12:], uv_val=uv_noisy[12:],
        )
        self.assertLess(res_auto.fit_rms_px, 0.5)
        self.assertLess(res_auto.val_rms_px, 0.5)
        self.assertLess(float(np.linalg.norm(res_auto.T_base_cam[:3, 3] - T_base_cam_true[:3, 3])), 0.005)

        # 3. Invalid side_m and mismatched val arguments must fail cleanly
        with self.assertRaises(ex.ExtrinsicsError):
            calib_guard.tag_square_corners(0.0)
        with self.assertRaises(ex.ExtrinsicsError):
            calib_guard.fit_eye_to_hand_tag(G_all[:12], uv_noisy[:12], side_m, K, dist, G_val=G_all[12:])


class TestSection2MujocoAndSysid(unittest.TestCase):
    def test_implicit_damping_full_mit_torque_clipping(self):
        # High velocity + high position error where old clipping (before subtracting kd*dq) disagrees.
        q_des = np.array([1.0, 1.0])
        q = np.array([0.0, 0.0])
        v_des = np.array([0.0, 0.0])
        dq = np.array([6.0, -4.0])
        tau_ff = np.array([0.0, 0.0])
        kp = np.array([50.0, 50.0])
        kd = np.array([10.0, 10.0])
        lim = np.array([36.0, 36.0])

        ctrl, tau_net = mujoco_edge.compute_mujoco_mit_ctrl(q_des, q, v_des, dq, tau_ff, kp, kd, lim)
        # Joint 0: kp*e - kd*dq = 50 - 60 = -10 Nm (NOT saturated! Old code clipped +50 -> +36, then -60 = -24 Nm!)
        # Joint 1: kp*e - kd*dq = 50 + 40 = +90 Nm -> saturates to +36 Nm.
        np.testing.assert_allclose(tau_net, np.array([-10.0, 36.0]), atol=1e-9)
        # Net torque after MuJoCo subtracts implicit dof_damping (kd * dq) equals tau_net exactly:
        np.testing.assert_allclose(ctrl - kd * dq, tau_net, atol=1e-9)

    def test_two_mass_compliance_and_fractional_delay(self):
        # Build a short hold trajectory at a gravity-loaded pose and compare rigid vs compliant J2.
        q_hold = np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0, 2.0])
        wps = [traj.waypoint(i * 0.02, q_hold) for i in range(40)]
        limits = np.vstack([b601_ik.LIMITS, np.array([[0.0, 5.2]])])
        plan = traj.build(wps, control_hz=50.0, limits=limits, steps="two-mass hold")

        sim_rigid = mujoco_edge.MujocoEdgeSimulator(q_init=q_hold)
        log_rigid = sim_rigid.play_trajectory(plan)["telemetry"]

        sim_comp = mujoco_edge.MujocoEdgeSimulator(
            q_init=q_hold,
            command_delay_ms=1.0,
            two_mass_stiffness={1: 136.8, 2: 567.5},
            two_mass_damping={1: 1.58, 2: 5.42},
        )
        log_comp = sim_comp.play_trajectory(plan)["telemetry"]
        self.assertEqual(len(log_comp["samples"]), len(wps))

        # Compliant link sags strictly more than rigid model under gravity.
        sag_rigid = abs(q_hold[1] - log_rigid["samples"][-1]["meas"][1])
        sag_comp = abs(q_hold[1] - log_comp["samples"][-1]["meas"][1])
        self.assertGreater(sag_comp, sag_rigid)

        # Compliance fit should recover finite positive stiffness on gravity-loaded J2.
        comp_fit = sysid.fit_two_mass_compliance(log_comp, mujoco_edge.DEFAULT_KP, joint_indices=(1, 2))
        self.assertTrue(comp_fit["ok"])
        j2 = comp_fit["joints"][0]
        self.assertIsNotNone(j2["estimated_stiffness_nm_rad"])
        self.assertGreater(j2["estimated_stiffness_nm_rad"], 20.0)
        self.assertLess(j2["estimated_stiffness_nm_rad"], 500.0)

        # With gravity feedforward active, passing `tau_ff` recovers true k_link instead of biased value.
        g_hold = np.append(b601_ik.gravity_torques(q_hold[:6]), 0.0)
        wps_ff = [traj.waypoint(i * 0.02, q_hold, g_hold) for i in range(40)]
        plan_ff = traj.build(wps_ff, control_hz=50.0, limits=limits, steps="two-mass hold ff")
        sim_ff = mujoco_edge.MujocoEdgeSimulator(
            q_init=q_hold,
            two_mass_stiffness={1: 136.8, 2: 567.5},
            two_mass_damping={1: 1.58, 2: 5.42},
        )
        log_ff = sim_ff.play_trajectory(plan_ff)["telemetry"]
        ff_fit = sysid.fit_two_mass_compliance(log_ff, mujoco_edge.DEFAULT_KP, joint_indices=(1,), tau_ff=g_hold)
        self.assertTrue(ff_fit["ok"])
        self.assertAlmostEqual(ff_fit["joints"][0]["estimated_stiffness_nm_rad"], 136.8, delta=25.0)


class TestSection3TelemetryAndVibration(unittest.TestCase):
    def test_live_trace_nonblocking_write_and_tail_read(self):
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "run_live.bin"
            with self.assertRaises(ValueError):
                live_trace.LiveTrace(bin_path, n_joints=7, maxsize=0)
            tr = live_trace.LiveTrace(bin_path, {"arm": "b601-rs"}, n_joints=7)
            for i in range(25):
                ok = tr.push(
                    monotonic_s=i * 0.005,
                    cmd=[0.1] * 7,
                    meas=[0.09] * 7,
                    vel=[0.0] * 7,
                    tau=[1.0] * 7,
                    ages_s=[0.003] * 7,
                    phase="home" if i >= 20 else "run",
                )
                self.assertTrue(ok)
            meta = tr.close()
            self.assertTrue(meta["complete"])
            self.assertEqual(meta["samples"], 25)
            self.assertEqual(meta["dropped"], 0)
            # Push after close must fail cleanly without claiming success.
            self.assertFalse(tr.push(1.0, [0.0] * 7, [0.0] * 7, [0.0] * 7, [0.0] * 7, [0.0] * 7))

            rows, read_meta, trailing = live_trace.read_live_trace(bin_path, limit=10)
            self.assertEqual(rows.shape, (10, len(live_trace.trace_columns(7))))
            self.assertEqual(trailing, 0)
            self.assertEqual(read_meta["arm"], "b601-rs")
            with self.assertRaises(ValueError):
                live_trace.read_live_trace(bin_path, limit=-1)

    def test_feedback_freshness_ordinal_and_camera_join(self):
        tracker = live_trace.FeedbackFreshnessTracker([1, 2, 3], max_age_s=0.020)
        for mid in (1, 2, 3):
            tracker.record_rx(mid, now_s=10.000, ordinal=0)
        statuses, faults = tracker.snapshot(now_s=10.005)
        self.assertEqual(faults, [])
        self.assertTrue(all(s.fresh_frame and not s.stale for s in statuses))

        # Re-reading a cached frame (same ordinal=0) on motor 2 must NOT reset its age!
        tracker.record_rx(1, now_s=10.024, ordinal=1)
        tracker.record_rx(2, now_s=10.024, ordinal=0)  # stale cached ordinal
        tracker.record_rx(3, now_s=10.024, ordinal=1)
        statuses2, faults2 = tracker.snapshot(now_s=10.025)
        s2 = {s.motor_id: s for s in statuses2}[2]
        self.assertFalse(s2.fresh_frame)
        self.assertTrue(s2.stale)
        self.assertAlmostEqual(s2.age_s, 0.025, places=4)
        self.assertEqual(len(faults2), 1)

        # Non-finite snapshot clock must fail closed as stale.
        _, nan_faults = tracker.snapshot(now_s=float("nan"))
        self.assertEqual(len(nan_faults), 3)

        cam = [
            {"frame_id": 100, "exposure_s": 1.004},
            {"frame_id": 101, "exposure_s": 1.050},
            {"frame_id": 102, "exposure_s": None, "host_s": 1.001},
        ]
        servo = [{"t": 1.000, "q": [0.0]}, {"t": 1.005, "q": [0.1]}]
        joined = live_trace.join_camera_servo(cam, servo, max_skew_s=0.010)
        self.assertEqual(len(joined), 2)
        self.assertEqual(joined[0]["frame_id"], 100)
        self.assertAlmostEqual(joined[0]["skew_ms"], 1.0, places=2)
        self.assertEqual(joined[1]["frame_id"], 102)

    def test_servo_report_vibration_detection(self):
        # Synthetic 50 Hz hold log with a 5 Hz, 0.5 deg peak-to-peak oscillation on J2.
        t = np.arange(0.0, 1.0, 0.02)
        amp_rad = math.radians(0.25)  # 0.5 deg peak-to-peak
        samples = []
        for ti in t:
            q_meas = [0.0, 0.5 + amp_rad * math.sin(2.0 * math.pi * 5.0 * ti), 0.5, 0.0, 0.0, 0.0]
            samples.append({"t": float(ti), "cmd": [0.0, 0.5, 0.5, 0.0, 0.0, 0.0], "meas": q_meas})
        rep = servo_report.analyze_log({"ids": [1, 2, 3, 4, 5, 6], "control_hz": 50.0, "samples": samples})
        self.assertTrue(rep["ok"])
        vib = {v["motor_id"]: v for v in rep["vibration"]}
        self.assertTrue(vib[2]["periodic_detected"])
        self.assertAlmostEqual(vib[2]["dominant_hz"], 5.0, places=1)
        self.assertAlmostEqual(vib[2]["periodic_pp_deg"], 0.5, delta=0.05)
        self.assertFalse(vib[1]["periodic_detected"])

        # A non-periodic transient in Hold 1 must NOT mask a genuine oscillation in Hold 2.
        t2 = np.arange(0.0, 2.0, 0.02)
        samples2 = []
        for ti in t2:
            if ti < 1.0:
                # Non-periodic step jump in first hold window
                y = 0.5 + (math.radians(3.0) if ti > 0.5 else 0.0)
                cmd = [0.0, 0.5, 0.5, 0.0, 0.0, 0.0]
            else:
                y = 0.7 + amp_rad * math.sin(2.0 * math.pi * 5.0 * (ti - 1.0))
                cmd = [0.0, 0.7, 0.5, 0.0, 0.0, 0.0]
            samples2.append({"t": float(ti), "cmd": cmd, "meas": [0.0, y, 0.5, 0.0, 0.0, 0.0]})
        rep2 = servo_report.analyze_log({"ids": [1, 2, 3, 4, 5, 6], "control_hz": 50.0, "samples": samples2})
        vib2 = {v["motor_id"]: v for v in rep2["vibration"]}
        self.assertTrue(vib2[2]["periodic_detected"])


class TestSection4ToolPropsPreflightAndPty(unittest.TestCase):
    def test_gcode_mass_inertia_and_parallel_axis_combine(self):
        # Two symmetric 100 mm horizontal rods along X at y = +/- 10 mm, z = 0 mm (relative E).
        gcode = "\n".join([
            "M83",
            "G0 X-50 Y10 Z0",
            "G1 X50 Y10 Z0 E10.0",
            "G0 X-50 Y-10 Z0",
            "G1 X50 Y-10 Z0 E10.0",
        ])
        props = tool_props.gcode_mass_inertia(gcode)
        self.assertEqual(props["extrusion_segments"], 2)
        self.assertGreater(props["mass_kg"], 0.0)
        np.testing.assert_allclose(props["com_m"], [0.0, 0.0, 0.0], atol=1e-6)
        # For two uniform rods of length L=0.1m at y=+/-0.01m, I_xx = m * y^2.
        m = props["mass_kg"]
        self.assertAlmostEqual(props["inertia_kg_m2"][0][0], m * (0.01 ** 2), places=8)

        # G91 relative XYZ mode must integrate the same geometry identically.
        gcode_rel = "\n".join([
            "M83",
            "G90",
            "G0 X-50 Y10 Z0",
            "G91",
            "G1 X100 E10.0",
            "G0 X-100 Y-20",
            "G1 X100 E10.0",
        ])
        props_rel = tool_props.gcode_mass_inertia(gcode_rel)
        self.assertAlmostEqual(props_rel["mass_kg"], props["mass_kg"], places=6)
        np.testing.assert_allclose(props_rel["com_m"], props["com_m"], atol=1e-6)
        np.testing.assert_allclose(props_rel["inertia_kg_m2"], props["inertia_kg_m2"], atol=1e-9)

        # Combine two identical point-like bodies at x = +/- 0.1 m -> I_zz = 2 * m0 * 0.1^2.
        zero_I = np.zeros((3, 3))
        combined = tool_props.combine_inertias([(0.1, [0.1, 0.0, 0.0], zero_I), (0.1, [-0.1, 0.0, 0.0], zero_I)])
        self.assertAlmostEqual(combined["mass_kg"], 0.2, places=6)
        self.assertAlmostEqual(combined["inertia_kg_m2"][2][2], 0.2 * (0.1 ** 2), places=8)

        with self.assertRaises(ValueError):
            tool_props.combine_inertias([(-0.1, [0.0, 0.0, 0.0], zero_I), (0.2, [0.0, 0.0, 0.0], zero_I)])

    def test_preflight_fk_ruler_check(self):
        q = [0.0, 0.05, 0.05, 0.0, 0.0, 0.0]
        ee_mm = (b601_ik.forward(np.array(q))[:3, 3] * 1000.0).tolist()
        ok_rep = preflight_check.evaluate_preflight(q, expected_ee_mm=tuple(ee_mm))
        self.assertTrue(ok_rep["ok"])
        self.assertTrue(ok_rep["near_rest"])
        self.assertAlmostEqual(ok_rep["ruler_check"]["error_mm"], 0.0, places=2)

        bad_rep = preflight_check.evaluate_preflight(q, expected_ee_mm=(ee_mm[0] + 40.0, ee_mm[1], ee_mm[2]), max_ee_err_mm=10.0)
        self.assertFalse(bad_rep["ok"])
        self.assertFalse(bad_rep["ruler_check"]["within_tol"])

        # NaN joint angles and non-http URLs must fail closed.
        with self.assertRaises(ValueError):
            preflight_check.evaluate_preflight([float("nan")] * 6)
        with self.assertRaises(ValueError):
            preflight_check.fetch_pose_readonly("file:///etc/passwd")

    def test_offline_pty_serial_frame_roundtrip(self):
        # Zero-hardware Linux PTY roundtrip verifying framed serial feedback & timeout behavior.
        master_fd, slave_fd = os.openpty()
        try:
            tty.setraw(slave_fd)
            frame = b"\xaa\x55\x01\x02\x03\x04\x0d\x0a"
            os.write(master_fd, frame)
            r, _, _ = select.select([slave_fd], [], [], 0.2)
            self.assertIn(slave_fd, r)
            got = os.read(slave_fd, len(frame))
            self.assertEqual(got, frame)

            # Empty link must time out cleanly without blocking.
            r_empty, _, _ = select.select([slave_fd], [], [], 0.02)
            self.assertEqual(r_empty, [])
        finally:
            os.close(master_fd)
            os.close(slave_fd)


if __name__ == "__main__":
    unittest.main()
