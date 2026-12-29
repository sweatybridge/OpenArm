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


def _load_pinocchio_common():
    import importlib.util
    try:
        from pinocchio_plan import common as pp_common
        return pp_common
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
            return mod


def _load_blend_rotation():
    return _load_pinocchio_common().blend_rotation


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

    # Round 2 P1-1: Worktop recovery horizontal drag bypass when exiting clearance on final sample
    def test_r2_p1_1_worktop_below_clearance_drag_rejected_even_if_final_sample_clears(self):
        q_low = np.array([2.0, 1.5381, 0.5924, -0.5987, 0.0621, -1.9781], dtype=float)
        q_high = np.array([0.5, 1.15, 0.5924, -0.5987, 0.0621, -1.9781], dtype=float)
        self.assertFalse(sweep.path_safe(q_low, q_high))

    # Round 2 P1-2: SO-101 custom home_q / return_home_q underground floor & bounds validation
    def test_r2_p1_2_so101_custom_underground_home_and_return_home_rejected(self):
        # q5 puts tip_z around -0.050 m (underground) while remaining inside URDF limits
        q_underground = [0.0, 0.3651, 0.5343, 0.649, -0.0008, 0.0]
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_home(so101_ik.HOME_Q6, home_q6=q_underground)
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_trajectory(
                so101_ik.HOME_Q6,
                [{"tip": [0.22, 0.0, 0.10]}],
                return_home_q=q_underground,
            )
        # Out-of-URDF-bounds return_home_q must raise rather than silently clipping
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_trajectory(
                so101_ik.HOME_Q6,
                [{"tip": [0.22, 0.0, 0.10]}],
                return_home_q=[99.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
        # Default HOME_Q6 must still succeed cleanly
        ok_home = so101_ik.plan_so101_home([0.0, -0.4, 0.5, 0.2, 0.0, 0.1])
        self.assertGreaterEqual(len(ok_home["waypoints"]), 2)

    # Round 2 P1-3: Non-monotonic / negative timestamps in inter-arm sweeps rejected
    def test_r2_p1_3_inter_arm_rejects_non_monotonic_and_negative_timestamps(self):
        bad_b = {"waypoints": [{"t": 0.0, "q": [0.0] * 7}, {"t": 5.0, "q": [0.1] * 7}, {"t": 0.0, "q": [0.0] * 7}]}
        ok_s = {"waypoints": [{"t": 0.0, "q": [0.0] * 6}, {"t": 1.0, "q": [0.0] * 6}]}
        with self.assertRaises(ValueError):
            multi_arm.check_inter_arm_trajectories(bad_b, ok_s)
        with self.assertRaises(ValueError):
            so101_ik.inter_arm_path_safe_fallback(
                bad_b, (0.0, 0.0, 0.0, 0.0), ok_s, (0.5, 0.0, 0.0, 0.0)
            )
        neg_b = {"waypoints": [{"t": -0.5, "q": [0.0] * 7}, {"t": 1.0, "q": [0.0] * 7}]}
        with self.assertRaises(ValueError):
            multi_arm.check_inter_arm_trajectories(neg_b, ok_s)

    # Round 2 P1-4: execute_group_trajectories stops partner promptly AND sweeps timed-out arm
    def test_r2_p1_4_execute_group_periodic_stop_all_arms_on_fast_failure(self):
        stop_calls = []
        arm_b_stopped = threading.Event()
        arm_b_started = threading.Event()

        def fake_req(spec, method, path, body=None, timeout=30.0):
            if path == "/stop":
                stop_calls.append(spec.arm_id)
                if spec.arm_id == "so101":
                    arm_b_stopped.set()
                return 200, {"ok": True}
            if spec.arm_id == "b601":
                raise RuntimeError("timed out waiting for b601")
            # Simulate arm B entering /play AFTER arm A's initial /stop already ran
            time.sleep(0.05)
            arm_b_started.set()
            stopped = arm_b_stopped.wait(timeout=2.0)
            return 200, {"ok": False, "stopped": stopped, "executed": False, "error": "stopped by periodic sweep"}

        specs = {
            "b601": multi_arm.ArmSpec(arm_id="b601", kind="b601", edge_url="http://127.0.0.1:18081", edge_token="", base_pose=(0.0, 0.0, 0.0, 0.0)),
            "so101": multi_arm.ArmSpec(arm_id="so101", kind="so101", edge_url="http://127.0.0.1:18082", edge_token="", base_pose=(0.5, 0.0, 0.0, 0.0)),
        }
        trajs = {
            "b601": {"waypoints": [{"t": 0.0, "q": [0.0] * 7}]},
            "so101": {"waypoints": [{"t": 0.0, "q": [0.0] * 6}]},
        }
        with mock.patch.object(multi_arm, "arm_edge_request", side_effect=fake_req):
            t0 = time.monotonic()
            res = multi_arm.execute_group_trajectories(
                "grp-r2", "simultaneous", specs, trajs, play_query_for=lambda _s: ""
            )
            elapsed = time.monotonic() - t0
        self.assertFalse(res["ok"])
        self.assertTrue(arm_b_started.is_set())
        self.assertTrue(arm_b_stopped.is_set())
        self.assertLess(elapsed, 1.5)
        # Both partner AND timed-out arm must receive /stop
        self.assertIn("b601", stop_calls)
        self.assertIn("so101", stop_calls)

    # Round 2 P1-5: Substrate arm_id verification, verified E-Stop status, BaseException cleanup, SQL checks
    def test_r2_p1_5_substrate_stop_status_arm_id_and_sql_guards(self):
        act_common = importlib.import_module("activities.common")
        act_execute = importlib.import_module("activities.execute")
        cfg = dataclasses.replace(
            act_common.ActivityConfig.from_env(REPO_ROOT),
            dry=False,
            execute=True,
            planner="http://127.0.0.1:8000",
        )
        # stop_active_execution must return False on HTTP 502 (not True!)
        with act_execute._ACTIVE_PLAY_LOCK:
            act_execute._ACTIVE_PLAY_CFG = cfg
        try:
            with mock.patch.object(act_execute, "http_json", return_value=(502, {"ok": False, "error": "down"})):
                self.assertFalse(act_execute.stop_active_execution())
            with mock.patch.object(act_execute, "http_json", return_value=(200, {"ok": True})):
                self.assertTrue(act_execute.stop_active_execution())
        finally:
            with act_execute._ACTIVE_PLAY_LOCK:
                act_execute._ACTIVE_PLAY_CFG = None

        # BaseException must still call store.execution_fail and send /stop with arm="all"
        sent = []
        failed = []

        class _Store:
            def execution_claim_play(self, _eid):
                return True

            def execution_get(self, _eid):
                return {"exec_id": "e1", "plan_id": "p1", "arm_id": "b601", "status": "playing"}

            def plan_fetch(self, _pid, _max_age):
                return {"expired": False, "bytes": b'{"waypoints":[]}'}

            def execution_fail(self, eid, reason):
                failed.append((eid, reason))

        def _boom(url, body, **_kw):
            sent.append((url, body))
            if url.endswith("/execute"):
                raise KeyboardInterrupt("sigint mid-play")
            return 200, {"ok": True}

        with (
            mock.patch.object(act_execute, "http_json", side_effect=_boom),
            mock.patch.object(act_execute, "_plan_grasp_check_spec", return_value=None),
            mock.patch.object(act_execute, "_start_recorder", return_value=(None, None, None)),
        ):
            with self.assertRaises(KeyboardInterrupt):
                act_execute.execute(_Store(), cfg, "e1", threading.Lock())
        self.assertEqual(sent[0][1].get("arm"), "b601")
        self.assertTrue(any(u.endswith("/stop") for u, _ in sent))
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0][0], "e1")

        sql = (SUBSTRATE / "migrations" / "0004_workflows.sql").read_text(encoding="utf-8")
        self.assertIn("plan_arm_id <> p_arm_id", sql)
        self.assertIn("reaped stale playing lock past play_deadline", sql)

    # Round 2 P1-6: pinocchio_plan strict start-pose excursion and workspace bounds
    def test_r2_p1_6_pinocchio_common_start_pose_and_workspace_bounds(self):
        pcommon = _load_pinocchio_common()
        lower = np.array([-1.0] * 6)
        upper = np.array([1.0] * 6)
        # Small park sag (10 mrad) is clamped cleanly
        clamped = pcommon.clamp_start_pose_strict(np.array([-1.01, 0.0, 0.0, 0.0, 0.0, 0.0]), lower, upper)
        self.assertAlmostEqual(float(clamped[0]), -1.0)
        # Severe excursion (200 mrad) is refused
        with self.assertRaises(pcommon.PlanError):
            pcommon.clamp_start_pose_strict(np.array([-1.20, 0.0, 0.0, 0.0, 0.0, 0.0]), lower, upper)
        # Non-finite posture / point rejected
        with self.assertRaises(pcommon.PlanError):
            pcommon.posture({"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0]})
        with self.assertRaises(pcommon.PlanError):
            pcommon.validate_target_meta({"format": "rebot-target", "point": [0.3, 0.0, float("nan")]})
        # Negative or NaN workspace bounds rejected
        for bad_kw in (
            {"min_z": -0.1, "max_z": 0.9, "max_reach": 0.7},
            {"min_z": float("nan"), "max_z": 0.9, "max_reach": 0.7},
            {"min_z": 0.5, "max_z": 0.4, "max_reach": 0.7},
            {"min_z": 0.05, "max_z": 0.9, "max_reach": float("nan")},
        ):
            with self.assertRaises(pcommon.PlanError):
                pcommon.validate_workspace_bounds(types.SimpleNamespace(**bad_kw))

    # Round 2 P1-7 & P1-8: verify_marker distance cap, traj.chain_series duration, traj.validate strict timestamps
    def test_r2_p1_7_and_8_calibration_distance_and_traj_duration_timestamp_guards(self):
        v_far = auto_calibrate.verify_marker(
            {"rms_px": 0.5, "side_px": 100.0, "grazing_deg": 10.0},
            camera_at=[0.0, 0.0, ex.MAX_CAMERA_M + 2.0],
        )
        self.assertFalse(v_far["ok"])

        p0 = np.zeros(7)
        p1 = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for bad_sec in (float("nan"), -1.0, 0.0, True):
            with self.assertRaises(ValueError):
                traj.chain_series([p0, p1], bad_sec)

        limits = [[-2.0, 2.0]] * 7
        base = {
            "format": traj.FORMAT,
            "ids": [1, 2, 3, 4, 5, 6, 7],
            "limits": limits,
            "waypoints": [
                {"t": -0.1, "q": [0.0] * 7},
                {"t": 0.1, "q": [0.01] * 7},
            ],
        }
        with self.assertRaises(ValueError):
            traj.validate(base)
        dup_t = dict(base, waypoints=[
            {"t": 0.0, "q": [0.0] * 7},
            {"t": 0.0, "q": [0.05] * 7},
        ])
        with self.assertRaises(ValueError):
            traj.validate(dup_t)

    # Round 3 P1-2: SO-101 per-link plunge and tip horizontal drag below tip_floor_z rejected
    def test_r3_p1_2_so101_per_link_plunge_and_tip_horizontal_drag_rejected(self):
        # 1. Sweeping shoulder_pan across [-0.8, +0.8] at HOME_Q6 (tip_z < 0) then lifting drags tip > 150mm
        base = list(so101_ik.HOME_Q6)
        drag_wps = []
        for idx, pan in enumerate(np.linspace(-0.8, 0.8, 12)):
            q = list(base)
            q[0] = float(pan)
            drag_wps.append({"t": idx * 0.05, "q": q})
        lifted = list(drag_wps[-1]["q"])
        lifted[2] -= 0.5
        drag_wps.append({"t": 12 * 0.05, "q": lifted})
        with self.assertRaises(ValueError) as ctx_drag:
            so101_ik.check_so101_waypoints_safe(drag_wps, tip_floor_z=0.0, require_exit_floor=True)
        self.assertIn("drags tip horizontally", str(ctx_drag.exception))

        # 2. Per-link plunge below worktop while scalar min(body_z) rises must be rejected
        q_a = [0.0, 0.971, 0.457, -0.914, 0.0, 0.0]
        q_b = [0.0, 1.171, 0.207, -1.314, 0.0, 0.0]
        plunge_wps = [{"t": 0.0, "q": q_a}, {"t": 0.2, "q": q_b}]
        with self.assertRaises(ValueError) as ctx_plunge:
            so101_ik.check_so101_waypoints_safe(plunge_wps, tip_floor_z=-0.1, require_exit_floor=False)
        self.assertIn("dips arm link", str(ctx_plunge.exception))

    # Round 3 P1-3: retime_trajectory scales grasp_checks, hold_windows, capture.targets and rejects NaN/bool
    def test_r3_p1_3_retime_trajectory_scales_metadata_and_validates_duration(self):
        sample = {
            "waypoints": [
                {"t": 0.0, "q": [0.0] * 7, "v": [0.0] * 7},
                {"t": 2.0, "q": [0.2] * 7, "v": [0.2] * 7},
            ],
            "duration_s": 2.0,
            "grasp_checks": [{"t_start": 0.5, "t_end": 1.0, "close_end_t": 0.8}],
            "hold_windows": [{"t_start": 1.0, "t_end": 1.5}],
            "capture": {"targets": [{"hold_t_start": 1.0, "hold_t_end": 1.5}]},
        }
        retimed = so101_ik.retime_trajectory(sample, 4.0)
        self.assertAlmostEqual(retimed["duration_s"], 4.0)
        self.assertAlmostEqual(retimed["waypoints"][1]["t"], 4.0)
        self.assertAlmostEqual(retimed["waypoints"][1]["v"][0], 0.1)
        self.assertAlmostEqual(retimed["grasp_checks"][0]["t_start"], 1.0)
        self.assertAlmostEqual(retimed["grasp_checks"][0]["t_end"], 2.0)
        self.assertAlmostEqual(retimed["grasp_checks"][0]["close_end_t"], 1.6)
        self.assertAlmostEqual(retimed["hold_windows"][0]["t_start"], 2.0)
        self.assertAlmostEqual(retimed["hold_windows"][0]["t_end"], 3.0)
        self.assertAlmostEqual(retimed["capture"]["targets"][0]["hold_t_start"], 2.0)
        self.assertAlmostEqual(retimed["capture"]["targets"][0]["hold_t_end"], 3.0)

        for bad in (float("nan"), float("inf"), -1.0, 0.0, True):
            with self.assertRaises(ValueError):
                so101_ik.retime_trajectory(sample, bad)

    # Round 3 P1-1, P1-4, P1-5: Fail-closed playing lock when /stop fails, play_deadline SQL, mesh drag Rust check
    def test_r3_p1_1_4_5_fail_closed_playing_lock_and_sql_rust_guards(self):
        cfg = _make_activity_cfg(dry=False, execute=True, planner="http://127.0.0.1:8000")
        failed = []

        class _Store:
            def execution_claim_play(self, _eid):
                return True

            def execution_get(self, _eid):
                return {"exec_id": "e2", "plan_id": "p2", "arm_id": "b601", "status": "playing"}

            def plan_fetch(self, _pid, _max_age):
                return {"expired": False, "bytes": b'{"waypoints":[]}'}

            def execution_fail(self, eid, reason):
                failed.append((eid, reason))

        def _boom_and_bad_stop(url, body, **_kw):
            if url.endswith("/execute"):
                raise RuntimeError("planner timeout mid-play")
            # Simulate E-Stop /stop failing (502)
            return 502, {"ok": False, "error": "edge unreachable"}

        with (
            mock.patch.object(act_execute, "http_json", side_effect=_boom_and_bad_stop),
            mock.patch.object(act_execute, "_plan_grasp_check_spec", return_value=None),
            mock.patch.object(act_execute, "_start_recorder", return_value=(None, None, None)),
        ):
            with self.assertRaises(RuntimeError):
                act_execute.execute(_Store(), cfg, "e2", threading.Lock())
        # Playing lock MUST stay held (execution_fail NOT called) when E-Stop failed!
        self.assertEqual(failed, [], "must not release 'playing' lock when E-Stop /stop failed")

        # workflow_service shutdown must NOT release 'playing' lock when E-Stop fails
        ws_failed = []

        class _WsStore:
            def execution_fail(self, eid, reason):
                ws_failed.append((eid, reason))

        with (
            mock.patch.object(workflow_service, "CFG", cfg),
            mock.patch.object(workflow_service, "STORE", _WsStore()),
            mock.patch.object(act_execute, "active_execution_id", return_value="e3"),
            mock.patch.object(act_execute, "stop_active_execution", return_value=False),
            mock.patch("activities.common.http_json", return_value=(502, {"ok": False})),
        ):
            self.assertFalse(workflow_service._stop_planner_on_shutdown())
        self.assertEqual(ws_failed, [], "shutdown must not call execution_fail when E-Stop failed")

        # Verify SQL play_deadline + play_timeout_s and Rust model.rs prev_mesh_low drag guard
        sql = (SUBSTRATE / "migrations" / "0004_workflows.sql").read_text(encoding="utf-8")
        self.assertIn("play_deadline", sql)
        self.assertIn("play_timeout_s", sql)
        model_rs = (SUBSTRATE / "rebot_kinematics" / "src" / "model.rs").read_text(encoding="utf-8")
        self.assertIn("if cur_mesh_low || prev_mesh_low", model_rs)

    # Round 4 P1-1 & P1-5: SQL execution_after_play play_deadline retention + workflow_service CSRF 403
    def test_r4_p1_1_and_5_sql_playing_lock_retention_and_workflow_service_csrf(self):
        sql = (SUBSTRATE / "migrations" / "0004_workflows.sql").read_text(encoding="utf-8")
        self.assertIn("unverified play lock held until play_deadline", sql)
        self.assertIn("no play response; play lock held until play_deadline", sql)

        # workflow_service Handler._check_csrf must reject browser Origin or cross-site Sec-Fetch-Site
        from email.message import Message

        handler_cls = workflow_service.make_handler()

        def _h(hdrs):
            h = handler_cls.__new__(handler_cls)
            m = Message()
            for k, v in hdrs.items():
                m[k] = v
            h.headers = m
            return h

        self.assertFalse(_h({"Origin": "https://evil.example"})._check_csrf())
        self.assertFalse(_h({"Origin": "http://127.0.0.1:8766"})._check_csrf())
        self.assertFalse(_h({"Sec-Fetch-Site": "cross-site"})._check_csrf())
        self.assertTrue(_h({})._check_csrf())
        self.assertTrue(_h({"Sec-Fetch-Site": "none"})._check_csrf())

    # Round 4 P1-2: multi_arm.execute_group_trajectories rendezvous mode stops timed-out arm itself
    def test_r4_p1_2_rendezvous_timeout_sends_stop_to_timed_out_arm(self):
        stop_calls = []

        def fake_req(spec, method, path, body=None, timeout=30.0):
            if path == "/stop":
                stop_calls.append(spec.arm_id)
                return 200, {"ok": True}
            if spec.arm_id == "b601":
                raise TimeoutError("b601 /play timed out mid-motion")
            return 200, {"ok": True, "executed": True}

        specs = {
            "b601": multi_arm.ArmSpec(arm_id="b601", kind="b601", edge_url="http://127.0.0.1:18081", edge_token="", base_pose=(0.0, 0.0, 0.0, 0.0)),
            "so101": multi_arm.ArmSpec(arm_id="so101", kind="so101", edge_url="http://127.0.0.1:18082", edge_token="", base_pose=(0.5, 0.0, 0.0, 0.0)),
        }
        trajs = {
            "b601": {"waypoints": [{"t": 0.0, "q": [0.0] * 7}]},
            "so101": {"waypoints": [{"t": 0.0, "q": [0.0] * 6}]},
        }
        with mock.patch.object(multi_arm, "arm_edge_request", side_effect=fake_req):
            res = multi_arm.execute_group_trajectories(
                "grp-r4-rv", "rendezvous", specs, trajs, play_query_for=lambda _s: ""
            )
        self.assertFalse(res["ok"])
        self.assertIn("b601", stop_calls, "timed-out rendezvous arm itself MUST receive POST /stop")
        self.assertIn("so101", stop_calls)

    # Round 4 P1-3, P1-4, P1-6: locate_target mirror branch, identify flat mode, auto_calibrate E-Stop
    def test_r4_p1_3_4_6_locate_mirror_identify_flat_and_calibrate_stop(self):
        import cv2
        import tempfile
        import base_marker
        import identify
        import locate_target

        # 1. locate_target.tag_pose must prefer above-plane branch over underground mirror branch
        K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
        dist = np.zeros(5, dtype=float)
        T_base_tag = locate_target.tag_in_base(0.05, 0.0, 0.08, 0.0)
        # Camera at (0.65, 0.10, 0.55) looking at the tag
        cam_pos = np.array([0.65, 0.10, 0.55])
        target_pt = np.array([0.05, 0.0, 0.08])
        z_cam = (target_pt - cam_pos) / np.linalg.norm(target_pt - cam_pos)
        x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        T_base_cam_true = np.eye(4)
        T_base_cam_true[:3, 0] = x_cam
        T_base_cam_true[:3, 1] = y_cam
        T_base_cam_true[:3, 2] = z_cam
        T_base_cam_true[:3, 3] = cam_pos
        T_cam_tag_true = np.linalg.inv(T_base_cam_true) @ T_base_tag
        rvec_true, _ = cv2.Rodrigues(T_cam_tag_true[:3, :3])
        obj = locate_target.tag_object_points(0.04)
        proj, _ = cv2.projectPoints(obj, rvec_true, T_cam_tag_true[:3, 3], K, dist)
        corners = proj.reshape(-1, 2)
        R_s, t_s, _reproj = locate_target.tag_pose(corners, 0.04, K, dist, T_base_tag=T_base_tag, min_cam_z=0.0)
        T_bc_solved = locate_target.base_from_camera(R_s, t_s, T_base_tag)
        self.assertGreater(float(T_bc_solved[2, 3]), 0.1, "solved camera must stay above worktop plane")

        # 2. identify.marker_reprojection must respect mode='flat' (not hardcode 'vertical')
        flat_marker = {"at": [0.1, 0.0, 0.0], "yaw": 0.0, "size_m": 0.04, "mode": "flat"}
        T_bm_flat = base_marker.base_from_marker(flat_marker["at"], 0.0, mode="flat")
        T_cm_flat = np.linalg.inv(T_base_cam_true) @ T_bm_flat
        rv_f, _ = cv2.Rodrigues(T_cm_flat[:3, :3])
        pts_f = base_marker.object_points(0.04)
        corners_f, _ = cv2.projectPoints(pts_f, rv_f, T_cm_flat[:3, 3], K, dist)
        reproj_flat = identify.marker_reprojection(T_base_cam_true, corners_f.reshape(-1, 2), K, dist, flat_marker)
        self.assertLess(reproj_flat["rms_px"], 0.5, f"flat marker reprojection should be ~0px, got {reproj_flat}")

        # 3. auto_calibrate.ArmGateway.stop exists and run() calls arm.stop() on move_sequence KeyboardInterrupt
        self.assertTrue(callable(getattr(auto_calibrate.ArmGateway, "stop", None)))
        stopped = []

        class _FakeArm:
            def pose(self):
                return {"q": list(sweep.HOME) + [1.0]}

            def move_sequence(self, targets, seconds, hold=0.0):
                raise KeyboardInterrupt("operator ctrl-c mid sweep")

            def stop(self):
                stopped.append(True)

        class _FakeRec:
            def enable(self): pass
            def disable(self): pass

        class _FakeEye:
            def read(self): return np.zeros((16, 16, 3), dtype=np.uint8)

        class _FakeLog:
            def start(self): pass
            def stop(self): pass

        with tempfile.TemporaryDirectory() as td:
            with (
                mock.patch.object(auto_calibrate.sweep_video, "PoseLog", return_value=_FakeLog()),
                mock.patch.object(auto_calibrate.sweep, "within_limits", return_value=True),
                mock.patch.object(auto_calibrate.sweep, "pose_safe", return_value=True),
                mock.patch.object(auto_calibrate.sweep, "path_safe", return_value=True),
                mock.patch.object(auto_calibrate.sweep, "seconds_for", return_value=1.0),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    auto_calibrate.run(
                        _FakeArm(),
                        _FakeEye(),
                        mock.MagicMock(K=K, dist=dist, width=16, height=16),
                        auto_calibrate.Options(background="median"),
                        td,
                        _FakeRec(),
                        poses=[np.asarray(sweep.HOME, dtype=float)],
                    )
        self.assertEqual(stopped, [True], "auto_calibrate.run MUST call arm.stop() on interrupted move_sequence")

    # Round 5 P1-1: Planner 5xx with no telemetry triggers E-Stop and returns lock_held=True when /stop fails;
    #               0004_workflows.sql gates $play.body on $play.ok and holds playing lock on lock_held=true.
    def test_r5_p1_planner_5xx_estop_and_sql_lock_held_retention(self):
        cfg = _make_activity_cfg(dry=False, execute=True, planner="http://127.0.0.1:8000")
        calls = []

        class _Store:
            def execution_claim_play(self, _eid):
                return True

            def execution_get(self, _eid):
                return {"exec_id": "e5", "plan_id": "p5", "arm_id": "b601", "status": "playing"}

            def plan_fetch(self, _pid, _max_age):
                return {"expired": False, "bytes": b'{"waypoints":[]}'}

            def execution_fail(self, eid, reason):
                calls.append(("fail", eid, reason))

        # 1a. Planner 502 (no telemetry) + /stop fails (502) -> /stop called AND lock_held=True returned
        def _planner_502_stop_502(url, body, **_kw):
            calls.append(("http", url))
            if url.endswith("/execute"):
                return 502, {"ok": False, "error": "edge socket dropped mid-play"}
            return 502, {"ok": False, "error": "stop failed"}

        with (
            mock.patch.object(act_execute, "http_json", side_effect=_planner_502_stop_502),
            mock.patch.object(act_execute, "_plan_grasp_check_spec", return_value=None),
            mock.patch.object(act_execute, "_start_recorder", return_value=(None, None, None)),
        ):
            res = act_execute.execute(_Store(), cfg, "e5", threading.Lock())
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("lock_held"), "must return lock_held=True when planner 5xx has no telemetry and /stop fails")
        self.assertTrue(any(c[0] == "http" and c[1].endswith("/stop") for c in calls))

        # 1b. Planner 502 (no telemetry) + /stop succeeds (200 ok:true) -> lock_held not set
        calls.clear()

        def _planner_502_stop_200(url, body, **_kw):
            calls.append(("http", url))
            if url.endswith("/execute"):
                return 502, {"ok": False, "error": "edge socket dropped mid-play"}
            return 200, {"ok": True}

        with (
            mock.patch.object(act_execute, "http_json", side_effect=_planner_502_stop_200),
            mock.patch.object(act_execute, "_plan_grasp_check_spec", return_value=None),
            mock.patch.object(act_execute, "_start_recorder", return_value=(None, None, None)),
        ):
            res2 = act_execute.execute(_Store(), cfg, "e5", threading.Lock())
        self.assertFalse(res2["ok"])
        self.assertFalse(res2.get("lock_held", False))
        self.assertTrue(any(c[0] == "http" and c[1].endswith("/stop") for c in calls))

        # 2. Verify 0004_workflows.sql gates $play.body on $play.ok and holds lock on lock_held=true
        sql = (SUBSTRATE / "migrations" / "0004_workflows.sql").read_text(encoding="utf-8")
        self.assertIn("CASE WHEN COALESCE(($play.ok)::boolean, false) THEN ($play.body)::jsonb ELSE NULL END", sql)
        self.assertIn("COALESCE((p_response->>'lock_held')::boolean, false)", sql)

    # Round 6 P1-1: E-Stop on planner 5xx/<200 runs BEFORE media/DB teardown, normalizes non-dict JSON,
    #               and keeps 'playing' lock held fail-closed if teardown raises BaseException.
    def test_r6_p1_estop_precedes_media_teardown_and_handles_non_dict_and_interrupt(self):
        cfg = _make_activity_cfg(dry=False, execute=True, planner="http://127.0.0.1:8000")
        events = []

        class _Store:
            def execution_claim_play(self, _eid):
                return True

            def execution_get(self, _eid):
                return {"exec_id": "e6", "plan_id": "p6", "arm_id": "b601", "status": "playing"}

            def plan_fetch(self, _pid, _max_age):
                return {"expired": False, "bytes": b'{"waypoints":[]}'}

            def execution_fail(self, eid, reason):
                events.append(("execution_fail", eid, reason))

        # 1. Planner 502 (non-dict JSON None) -> /stop MUST be called BEFORE _stop_and_ingest
        #    and must return lock_held=True cleanly (no AttributeError).
        def _planner_502_non_dict(url, body, **_kw):
            if url.endswith("/execute"):
                events.append(("execute", url))
                return 502, None
            events.append(("stop", url))
            return 502, {"ok": False, "error": "edge unreachable"}

        def _fake_stop_and_ingest(*_args, **_kwargs):
            events.append(("stop_and_ingest",))
            return None

        with (
            mock.patch.object(act_execute, "http_json", side_effect=_planner_502_non_dict),
            mock.patch.object(act_execute, "_plan_grasp_check_spec", return_value=None),
            mock.patch.object(act_execute, "_start_recorder", return_value=(None, None, None)),
            mock.patch.object(act_execute, "_stop_and_ingest", side_effect=_fake_stop_and_ingest),
        ):
            res = act_execute.execute(_Store(), cfg, "e6", threading.Lock())
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("lock_held"))
        order = [e[0] for e in events]
        self.assertEqual(order, ["execute", "stop", "stop_and_ingest"],
                         "E-Stop /stop must run BEFORE media/DB teardown (_stop_and_ingest)")

        # 2. Planner 502 (unverified /stop) + KeyboardInterrupt during _stop_and_ingest ->
        #    store.execution_fail MUST NOT be called (playing lock stays held fail-closed).
        events.clear()

        def _interrupt_ingest(*_args, **_kwargs):
            events.append(("stop_and_ingest_interrupt",))
            raise KeyboardInterrupt("operator interrupt during media ingest")

        with (
            mock.patch.object(act_execute, "http_json", side_effect=_planner_502_non_dict),
            mock.patch.object(act_execute, "_plan_grasp_check_spec", return_value=None),
            mock.patch.object(act_execute, "_start_recorder", return_value=(None, None, None)),
            mock.patch.object(act_execute, "_stop_and_ingest", side_effect=_interrupt_ingest),
        ):
            with self.assertRaises(KeyboardInterrupt):
                act_execute.execute(_Store(), cfg, "e6", threading.Lock())
        self.assertEqual([e[0] for e in events], ["execute", "stop", "stop_and_ingest_interrupt"])
        self.assertFalse(any(e[0] == "execution_fail" for e in events),
                         "must not call execution_fail when 5xx E-Stop was unverified and teardown was interrupted")


if __name__ == "__main__":
    unittest.main()
