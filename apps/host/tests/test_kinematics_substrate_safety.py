#!/usr/bin/env python3
"""Safety regression tests for host/lib kinematics, collision, trajectory, guards, and substrate."""
from __future__ import annotations

import copy
import dataclasses
import importlib
import math
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
HOST_LIB = REPO_ROOT / "apps" / "host" / "lib"
SUBSTRATE = REPO_ROOT / "apps" / "host" / "substrate"
for _p in (HOST_LIB, SUBSTRATE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import auto_calibrate  # noqa: E402
import b601_ik  # noqa: E402
import extrinsics as ex  # noqa: E402
import multi_arm  # noqa: E402
import so101_ik  # noqa: E402
import sweep  # noqa: E402
import traj  # noqa: E402
from activities import common as act_common  # noqa: E402
import workflow_service  # noqa: E402

act_execute = importlib.import_module("activities.execute")


def _load_blend_rotation():
    import importlib.util
    try:
        from pinocchio_plan import common as pp_common
        return pp_common.blend_rotation
    except ModuleNotFoundError:
        fake_pin = types.ModuleType("pinocchio")
        fake_pkg = types.ModuleType("reBotArm_control_py")
        fake_pkg.__path__ = []
        fake_dyn = types.ModuleType("reBotArm_control_py.dynamics")
        fake_dyn.compute_generalized_gravity = lambda *a, **kw: np.zeros(6)
        spec = importlib.util.spec_from_file_location(
            "_pinocchio_plan_common_test",
            HOST_LIB / "pinocchio_plan" / "common.py",
        )
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(
            sys.modules,
            {
                "pinocchio": fake_pin,
                "reBotArm_control_py": fake_pkg,
                "reBotArm_control_py.dynamics": fake_dyn,
                spec.name: mod,
            },
        ):
            spec.loader.exec_module(mod)
            return mod.blend_rotation


def _make_activity_cfg(**overrides) -> act_common.ActivityConfig:
    base = act_common.ActivityConfig.from_env(REPO_ROOT)
    return dataclasses.replace(base, **overrides)


class TestKinematicsAndSubstrateSafety(unittest.TestCase):
    # P0-1: sweep.gravity_sag respects joint_direction & tau_scale via motor_gravity_torques
    def test_p0_1_sweep_gravity_sag_uses_motor_gravity_torques(self):
        q = np.array([0.0, 1.2, 1.1, 0.3, 0.0, 0.0])
        orig_dir = b601_ik.JOINT_DIRECTION
        orig_scale = b601_ik.TAU_SCALE
        try:
            b601_ik.TAU_SCALE = (0.0,) * 6
            sag_zero = sweep.gravity_sag(q, [100.0] * 6)
            self.assertTrue(np.allclose(sag_zero, 0.0))

            b601_ik.TAU_SCALE = (1.0,) * 6
            b601_ik.JOINT_DIRECTION = (1, 1, 1, 1, 1, 1)
            sag_pos = sweep.gravity_sag(q, [100.0] * 6)
            b601_ik.JOINT_DIRECTION = (1, -1, 1, 1, 1, 1)
            q_flip = q.copy()
            q_flip[1] = -q[1]
            sag_flip = sweep.gravity_sag(q_flip, [100.0] * 6)
            self.assertAlmostEqual(float(sag_flip[1]), -float(sag_pos[1]), places=5)
        finally:
            b601_ik.JOINT_DIRECTION = orig_dir
            b601_ik.TAU_SCALE = orig_scale

    # P0-2: Worktop capsule clearance checks fraction=1.0 (gripper_end)
    def test_p0_2_pose_safe_rejects_underground_gripper_end(self):
        # Verified counterexample where joint6 is above clearance but gripper_end is at z = -0.0507 m.
        q_bad = np.array([2.3434, 1.5381, 0.5924, -0.5987, 0.0621, -1.9781])
        self.assertTrue(sweep.within_limits(q_bad))
        tool = b601_ik.forward(q_bad)
        self.assertLess(float(tool[2, 3]), 0.0)
        self.assertFalse(sweep.pose_safe(q_bad))
        self.assertLess(sweep._pose_min_clearance_z(q_bad), 0.0)

    # P0-5: Inter-arm capsule clearance & multi_arm fail closed on NaN
    def test_p0_5_inter_arm_fails_closed_on_nan(self):
        b601_base = np.eye(4)
        so101_base = np.eye(4)
        so101_base[0, 3] = 0.55
        with self.assertRaises(ValueError):
            so101_ik.inter_arm_capsule_clearance(
                [float("nan")] * 6, b601_base, [0.0] * 5, so101_base
            )

        traj_nan = {"waypoints": [{"t": 0.0, "q": [float("nan")] * 7}, {"t": 1.0, "q": [0.0] * 7}]}
        traj_ok = {"waypoints": [{"t": 0.0, "q": [0.0] * 6}, {"t": 1.0, "q": [0.0] * 6}]}
        with self.assertRaises(ValueError):
            so101_ik.inter_arm_path_safe_fallback(traj_nan, b601_base, traj_ok, so101_base)

        # multi_arm must NOT swallow NaN errors into safe=True even if pg_store raises.
        class _RaisingStore:
            def inter_arm_path_safe(self, *a, **kw):
                raise RuntimeError("NaN in trajectory")

        with self.assertRaises(ValueError):
            multi_arm.check_inter_arm_trajectories(
                traj_nan,
                traj_ok,
                b601_base_pose=b601_base,
                so101_base_pose=so101_base,
                pg_store=_RaisingStore(),
            )

    # P0-6: traj.validate requires limits & control_hz bounds; joint_move rejects NaN/<=0 seconds
    def test_p0_6_traj_validate_limits_and_seconds(self):
        # Missing limits must fail traj.validate().
        bad_payload = traj.joint_move([0.0] * 7, [0.1] * 7, 1.0)
        del bad_payload["limits"]
        with self.assertRaises(ValueError):
            traj.validate(bad_payload)

        # Out-of-URDF-limit joint_move must be rejected by default limits.
        with self.assertRaises(ValueError):
            traj.joint_move([0.0] * 7, [0.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0], 5.0)

        # NaN or <= 0 seconds must raise ValueError, not silently clamp to 0.2s.
        with self.assertRaises(ValueError):
            traj.joint_move([0.0] * 7, [0.2] * 7, float("nan"))
        with self.assertRaises(ValueError):
            traj.joint_move([0.0] * 7, [0.2] * 7, 0.0)
        with self.assertRaises(ValueError):
            traj.joint_sequence([[0.0] * 7, [0.2] * 7], [float("nan")])

        # Invalid control_hz must fail validate().
        bad_hz = traj.joint_move([0.0] * 7, [0.05] * 7, 1.0)
        bad_hz["control_hz"] = 0
        with self.assertRaises(ValueError):
            traj.validate(bad_hz)

    # P0-7: 180-degree rotation singularity in rotation_error & blend_rotation, and NaN seed in ik
    def test_p0_7_rotation_error_180_deg_and_blend_rotation_and_nan_ik(self):
        R_eye = np.eye(3)
        R_180 = np.diag([1.0, -1.0, -1.0])
        err = b601_ik.rotation_error(R_eye, R_180)
        self.assertAlmostEqual(float(np.linalg.norm(err)), math.pi, places=4)

        blend_rotation = _load_blend_rotation()
        R_mid = blend_rotation(R_eye, R_180, 0.5)
        self.assertTrue(np.allclose(R_mid.T @ R_mid, np.eye(3), atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.det(R_mid)), 1.0, places=6)
        self.assertAlmostEqual(
            float(np.linalg.norm(b601_ik.rotation_error(R_eye, R_mid))), math.pi / 2.0, places=4
        )

        T_tgt = np.eye(4)
        T_tgt[:3, 3] = [0.3, 0.0, 0.2]
        with self.assertRaises(ValueError):
            b601_ik.ik(T_tgt, seed=np.array([float("nan")] * 6))

    # P1-1: SO-101 planner rejects NaN min_z/move_s and fails closed on unreachable pre-approach
    def test_p1_1_so101_planner_nan_and_pre_approach_fail_closed(self):
        start_q6 = list(so101_ik.HOME_Q6)
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_trajectory(
                start_q6,
                [{"point": [0.20, 0.0, -0.05], "action": "touch"}],
                min_z=float("nan"),
            )
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_trajectory(
                start_q6,
                [{"point": [0.20, 0.0, 0.10], "action": "touch"}],
                move_s=float("nan"),
            )
        # Huge approach_m puts pre-approach outside reach -> must fail closed, not skip standoff.
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_trajectory(
                start_q6,
                [{"point": [0.22, 0.0, 0.12], "action": "touch"}],
                approach_m=2.0,
            )

    # P1-3: Python sweep.samples_safe rejects horizontal drag below clearance with tiny terminal lift
    def test_p1_3_samples_safe_rejects_horizontal_table_drag(self):
        q_low = np.array([2.0, 1.5381, 0.5924, -0.5987, 0.0621, -1.9781])
        self.assertFalse(sweep.pose_safe(q_low))
        seq = []
        for i in range(20):
            q = q_low.copy()
            q[0] = 2.0 + 0.05 * i
            seq.append(q)
        q_last = seq[-1].copy()
        q_last[1] -= 0.001
        seq.append(q_last)
        self.assertFalse(sweep.samples_safe(seq))

    # P1-5: execute_group_trajectories aborts partner and runs post-join /stop sweep on fast failure
    def test_p1_5_execute_group_fast_fail_stops_partner_after_race(self):
        calls: list[tuple[str, str]] = []
        lock = threading.Lock()

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            with lock:
                calls.append((spec.arm_id, path.split("?")[0]))
            if spec.arm_id == "b601" and path.startswith("/play"):
                return 409, {"ok": False, "error": "busy"}
            if spec.arm_id == "so101" and path.startswith("/play"):
                time.sleep(0.08)
                return 200, {"ok": True}
            return 200, {"ok": True}

        arms = {
            "b601": multi_arm.ArmSpec("b601", "b601", "http://127.0.0.1:8081"),
            "so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082"),
        }
        orig_req = multi_arm.arm_edge_request
        multi_arm.arm_edge_request = fake_edge
        try:
            res = multi_arm.execute_group_trajectories(
                "grp-race-1",
                "simultaneous",
                arms,
                {"b601": {"waypoints": []}, "so101": {"waypoints": []}},
                play_query_for=lambda spec: "",
            )
        finally:
            multi_arm.arm_edge_request = orig_req

        self.assertFalse(res["ok"])
        so101_stops = [p for a, p in calls if a == "so101" and p == "/stop"]
        self.assertGreaterEqual(len(so101_stops), 1)

    # P1-6: substrate execute() enforces cfg.execute, sends /stop on error, and workflow_service requires token on 0.0.0.0
    def test_p1_6_substrate_execute_gate_stop_on_failure_and_auth(self):
        class _FakeStore:
            def __init__(self):
                self.failed: list[tuple[str, str]] = []

            def execution_get(self, exec_id):
                return {"exec_id": exec_id, "plan_id": "p1", "arm_id": "b601", "status": "pending"}

            def execution_claim_play(self, exec_id):
                return True

            def execution_fail(self, exec_id, reason):
                self.failed.append((exec_id, reason))

            def plan_fetch(self, plan_id, max_age_s):
                return {"plan_id": plan_id, "expired": False, "age_s": 0.1}

            def plan_get(self, plan_id):
                return None

        store = _FakeStore()
        cfg_no_exec = _make_activity_cfg(
            dsn="", planner="http://127.0.0.1:8765", dry=False, execute=False
        )
        res_no_exec = act_execute.execute(store, cfg_no_exec, "e1", threading.Lock())
        self.assertFalse(res_no_exec["ok"])
        self.assertFalse(res_no_exec["claimed"])
        self.assertFalse(res_no_exec["executed"])

        # When execute=True and planner /execute raises timeout, execute() must call POST /stop!
        stopped: list[str] = []
        cfg_exec = _make_activity_cfg(
            dsn="", planner="http://127.0.0.1:8765", dry=False, execute=True, planner_token="tok"
        )

        def fake_http_json(url, payload, timeout=10, token=""):
            if url.endswith("/execute"):
                raise TimeoutError("planner timed out")
            if url.endswith("/stop"):
                stopped.append(url)
                return 200, {"ok": True}
            return 200, {"ok": True}

        with mock.patch.object(act_execute, "http_json", side_effect=fake_http_json):
            with self.assertRaises(TimeoutError):
                act_execute.execute(store, cfg_exec, "e2", threading.Lock())
        self.assertEqual(stopped, ["http://127.0.0.1:8765/stop"])

        # workflow_service must refuse non-loopback bind without REBOT_ACTIVITY_TOKEN.
        self.assertTrue(workflow_service._is_loopback_host("127.0.0.1"))
        self.assertFalse(workflow_service._is_loopback_host("0.0.0.0"))
        with mock.patch.object(workflow_service, "CFG", _make_activity_cfg(activity_token="")):
            with mock.patch.object(sys, "argv", ["workflow_service.py", "--host", "0.0.0.0"]):
                with self.assertRaises(SystemExit):
                    workflow_service.main()

    # P1-7: auto_calibrate NaN verification, Rig.from_dict orthogonality, and b601_ik.validate_config
    def test_p1_7_calibration_and_config_guards(self):
        v_nan = auto_calibrate.verify_marker(
            {"rms_px": float("nan"), "side_px": 100.0, "grazing_deg": 10.0},
            camera_at=[0.0, 0.0, 0.5],
        )
        self.assertFalse(v_nan["ok"])
        v_cam_nan = auto_calibrate.verify_marker(
            {"rms_px": 0.5, "side_px": 100.0, "grazing_deg": 10.0},
            camera_at=[0.0, 0.0, float("nan")],
        )
        self.assertFalse(v_cam_nan["ok"])

        bad_T = np.diag([2.0, 0.5, 1.0, 1.0]).tolist()
        with self.assertRaises(ex.ExtrinsicsError):
            ex.Rig.from_dict({"format": ex.FORMAT, "T_base_cam": bad_T})
        nan_T = np.eye(4)
        nan_T[0, 3] = float("nan")
        with self.assertRaises(ex.ExtrinsicsError):
            ex.Rig.from_dict({"format": ex.FORMAT, "T_base_cam": nan_T.tolist()})

        cfg = copy.deepcopy(b601_ik.default_config())
        cfg["gripper"]["rad_per_mm"] = 0.0
        with self.assertRaises(ValueError):
            b601_ik.validate_config(cfg)

        cfg2 = copy.deepcopy(b601_ik.default_config())
        cfg2["collision"]["clearance"] = float("nan")
        with self.assertRaises(ValueError):
            b601_ik.validate_config(cfg2)

        sql = (SUBSTRATE / "migrations" / "0004_workflows.sql").read_text(encoding="utf-8")
        self.assertIn("evidence_execution_one_playing_per_arm", sql)
        self.assertIn("other.arm_id = e.arm_id", sql)


if __name__ == "__main__":
    unittest.main()
