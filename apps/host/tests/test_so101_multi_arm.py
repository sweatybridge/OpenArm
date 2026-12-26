#!/usr/bin/env python3
"""Offline end-to-end tests for SO-101 kinematics and B601 + SO-101 dual-arm cooperation.

Runs with zero hardware and zero Postgres (uses two loopback mock edge servers
speaking the `rebot-edge` / `so101-edge` HTTP contract).
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HOST_DIR = Path(__file__).resolve().parents[1]
APP_DIR = HOST_DIR / "app"
sys.path.insert(0, str(APP_DIR))

import multi_arm  # noqa: E402
import planner_server  # noqa: E402
import b601_ik  # noqa: E402
import so101_ik  # noqa: E402


class _MockEdgeState:
    def __init__(self, arm_kind: str, ids: list[int], initial_q: list[float]):
        self.arm_kind = arm_kind
        self.ids = list(ids)
        self.q = list(initial_q)
        self.fail_play = False
        self.play_delay_s = 0.0
        self.play_calls: list[dict] = []
        self.play_queries: list[dict] = []
        self.stop_calls: int = 0
        self.lock = threading.Lock()


def _start_mock_edge(state: _MockEdgeState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, payload: dict):
            blob = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, {
                    "ok": True,
                    "version": "0.1.0-mock",
                    "arm_kind": state.arm_kind,
                    "mock": True,
                    "can_up": True,
                    "allow_execute": True,
                    "playing": False,
                })
            elif self.path.startswith("/pose"):
                with state.lock:
                    self._send(200, {
                        "ok": True,
                        "arm_kind": state.arm_kind,
                        "ids": list(state.ids),
                        "q": list(state.q),
                    })
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path.startswith("/play"):
                import urllib.parse
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                if "start_at_ms" in qs:
                    target_ms = int(qs["start_at_ms"][0])
                    while int(time.time() * 1000) < target_ms:
                        time.sleep(0.002)
                started_at_ms = int(time.time() * 1000)
                if state.play_delay_s > 0:
                    time.sleep(state.play_delay_s)
                with state.lock:
                    state.play_calls.append(body)
                    state.play_queries.append({k: v[0] for k, v in qs.items()})
                    if state.fail_play:
                        self._send(500, {"ok": False, "error": f"{state.arm_kind} injected fault"})
                        return
                    wps = body.get("waypoints") or []
                    if wps:
                        state.q = list(wps[-1]["q"])
                self._send(200, {
                    "ok": True,
                    "executed": True,
                    "stopped": False,
                    "output": f"{state.arm_kind} mock played {len(wps)} waypoints",
                    "telemetry": {
                        "version": 1,
                        "arm_kind": state.arm_kind,
                        "ticks": len(wps),
                        "started_at_ms": started_at_ms,
                    },
                })
            elif self.path.startswith("/stop"):
                with state.lock:
                    state.stop_calls += 1
                self._send(200, {"ok": True, "stopping": True})
            else:
                self._send(404, {"ok": False, "error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}"


class TestSo101Kinematics(unittest.TestCase):
    def test_fk_matches_urdf_xml_exactly(self):
        """Verify transcribed SO-101 FK agrees with SO101_Arm.urdf XML to <1e-12 m."""
        root = ET.parse(so101_ik.SO101_URDF_PATH).getroot()
        joints = {}
        for j in root.findall("joint"):
            orig = j.find("origin")
            xyz = [float(x) for x in orig.attrib["xyz"].split()]
            rpy = [float(x) for x in orig.attrib["rpy"].split()]
            joints[j.attrib["name"]] = (xyz, rpy)

        order = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
        for q5 in [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.4, -0.5, 0.7, 0.3, -0.8],
            [-0.9, 0.4, -0.6, -0.5, 1.1],
        ]:
            T = np.eye(4)
            for name, angle in zip(order, q5):
                xyz, rpy = joints[name]
                T = T @ so101_ik.make_transform(xyz, rpy)
                Rz = np.eye(4)
                Rz[:3, :3] = so101_ik._rot_z(angle)
                T = T @ Rz
            tx, tr = joints["gripper_frame_joint"]
            T = T @ so101_ik.make_transform(tx, tr)

            T_mod = so101_ik.forward(q5)
            err = float(np.max(np.abs(T - T_mod)))
            self.assertLess(err, 1e-12, f"URDF vs so101_ik mismatch {err} at {q5}")

    def test_ik_and_trajectory_planning_and_retiming(self):
        q_target_ref = np.array([0.25, -0.35, 0.65, 0.55, 0.0])
        tip = so101_ik.forward(q_target_ref)[:3, 3]
        q_sol, err_m, ok = so101_ik.solve_ik(tip)
        self.assertTrue(ok, f"SO-101 IK failed to converge (err={err_m})")
        self.assertLess(err_m, 0.003)
        self.assertTrue(np.all(q_sol >= so101_ik.LIMITS[:, 0] - 1e-9))
        self.assertTrue(np.all(q_sol <= so101_ik.LIMITS[:, 1] + 1e-9))

        traj = so101_ik.plan_so101_trajectory(
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.5],
            [{"tip": tip.tolist()}],
            gripper_mode="close",
            hold_s=0.2,
            no_return=True,
        )
        self.assertEqual(traj["format"], "rebot-joint-trajectory")
        self.assertEqual(traj["ids"], [1, 2, 3, 4, 5, 6])
        self.assertGreater(len(traj["waypoints"]), 10)
        self.assertAlmostEqual(traj["waypoints"][-1]["q"][5], 0.0, places=3)

        orig_dur = traj["duration_s"]
        stretched = so101_ik.retime_trajectory(traj, orig_dur + 2.0)
        self.assertAlmostEqual(stretched["duration_s"], orig_dur + 2.0, places=3)
        self.assertAlmostEqual(stretched["waypoints"][-1]["t"], orig_dur + 2.0, places=3)

    def test_start_pose_park_sag_margin_and_fail_closed(self):
        q_target_ref = np.array([0.25, -0.35, 0.65, 0.55, 0.0])
        tip = so101_ik.forward(q_target_ref)[:3, 3]
        # Real parked pose where unpowered shoulder_lift sags to -1.807 rad (past -1.745 URDF bound).
        q_parked = [0.1074, -1.8070, 1.6782, 1.3606, -1.5294, 0.0107]
        traj = so101_ik.plan_so101_trajectory(
            q_parked,
            [{"tip": tip.tolist(), "action": "grasp"}],
            hold_s=0.2,
            no_return=True,
        )
        self.assertAlmostEqual(traj["waypoints"][0]["q"][1], -1.8070, places=4)
        self.assertLessEqual(traj["limits"][1][0], -1.8070)
        # Every waypoint stays inside emitted limits; final goal stays inside stock URDF limits.
        for wp in traj["waypoints"]:
            for j, ang in enumerate(wp["q"]):
                lo, hi = traj["limits"][j]
                self.assertGreaterEqual(ang, lo - 1e-6)
                self.assertLessEqual(ang, hi + 1e-6)
        q_final = np.asarray(traj["waypoints"][-1]["q"][:5], dtype=float)
        self.assertTrue(np.all(q_final >= so101_ik.LIMITS[:, 0] - 1e-6))
        self.assertTrue(np.all(q_final <= so101_ik.LIMITS[:, 1] + 1e-6))

        # Custom FinRay gripper opened to 1.99 rad (within 0.30 rad gripper margin) succeeds.
        traj_open = so101_ik.plan_so101_trajectory(
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.99],
            [{"tip": tip.tolist(), "action": "grasp"}],
            no_return=True,
        )
        self.assertGreaterEqual(traj_open["limits"][5][1], 1.99)

        # Excessive arm excursion (> 0.15 rad past URDF limit) fails closed.
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_trajectory(
                [0.0, -2.20, 0.0, 0.0, 0.0, 0.0],
                [{"tip": tip.tolist()}],
            )
        # Excessive gripper excursion (> 0.30 rad past URDF limit) fails closed.
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_trajectory(
                [0.0, 0.0, 0.0, 0.0, 0.0, 2.50],
                [{"tip": tip.tolist()}],
            )

    def test_world_arm_frame_roundtrip_and_inter_arm_clearance(self):
        s_pose = [0.60, 0.0, 0.0, 0.0, 0.0, math.pi]
        pt_world = np.array([0.35, 0.05, 0.18])
        pt_arm = so101_ik.transform_world_to_arm(pt_world, s_pose)
        back = so101_ik.transform_arm_to_world(pt_arm, s_pose)
        self.assertLess(float(np.linalg.norm(back - pt_world)), 1e-12)

        # Far apart (1.2 m separation): guaranteed safe.
        clear = so101_ik.inter_arm_capsule_clearance(
            [0.0, 0.3, 0.3, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -0.4, 0.6, 0.5, 0.0],
            [1.20, 0.0, 0.0, 0.0, 0.0, math.pi],
        )
        self.assertFalse(clear["collision"])
        self.assertGreater(clear["min_clearance_m"], 0.3)

        # Same base location (0.0 m separation): guaranteed collision!
        collide = so101_ik.inter_arm_capsule_clearance(
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        self.assertTrue(collide["collision"])
        self.assertLessEqual(collide["min_clearance_m"], 0.0)


class TestDualArmOrchestration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.b601_state = _MockEdgeState("b601", [1, 2, 3, 4, 5, 6, 7], [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9])
        self.so101_state = _MockEdgeState("so101", [1, 2, 3, 4, 5, 6], [0.0, -0.3, 0.5, 0.4, 0.0, 1.5])
        self.b601_srv, self.b601_url = _start_mock_edge(self.b601_state)
        self.so101_srv, self.so101_url = _start_mock_edge(self.so101_state)

        self._saved = {
            "EDGE_URL": planner_server.EDGE_URL,
            "EXECUTE": planner_server.EXECUTE,
            "OUT_DIR": planner_server.OUT_DIR,
            "TELEMETRY_DIR": planner_server.TELEMETRY_DIR,
            "PG_DSN": planner_server.PG_DSN,
            "_pg_mirror": planner_server._pg_mirror,
            "SO101_EDGE_URL": os.environ.get("SO101_EDGE_URL"),
            "SO101_BASE_POSE": os.environ.get("SO101_BASE_POSE"),
        }
        planner_server.EDGE_URL = self.b601_url
        planner_server.EXECUTE = True
        planner_server.OUT_DIR = Path(self.tmp.name) / "out"
        planner_server.TELEMETRY_DIR = Path(self.tmp.name) / "telemetry"
        planner_server.PG_DSN = ""
        planner_server._pg_mirror = None
        os.environ["SO101_EDGE_URL"] = self.so101_url
        os.environ["SO101_BASE_POSE"] = "0.90,0.0,0.0,0.0,0.0,3.14159265"

    def tearDown(self):
        self.b601_srv.shutdown()
        self.b601_srv.server_close()
        self.so101_srv.shutdown()
        self.so101_srv.server_close()
        planner_server.EDGE_URL = self._saved["EDGE_URL"]
        planner_server.EXECUTE = self._saved["EXECUTE"]
        planner_server.OUT_DIR = self._saved["OUT_DIR"]
        planner_server.TELEMETRY_DIR = self._saved["TELEMETRY_DIR"]
        planner_server.PG_DSN = self._saved["PG_DSN"]
        planner_server._pg_mirror = self._saved["_pg_mirror"]
        for k in ("SO101_EDGE_URL", "SO101_BASE_POSE"):
            if self._saved[k] is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = self._saved[k]
        self.tmp.cleanup()

    def test_single_arm_so101_plan_fk_and_execute(self):
        fk = planner_server.fk_one({"arm": "so101", "q": [0.0, -0.3, 0.5, 0.4, 0.0, 1.5]})
        self.assertTrue(fk["ok"])
        self.assertEqual(fk["arm"], "so101")
        self.assertEqual(len(fk["tip_m"]), 3)

        tip = so101_ik.forward([0.2, -0.4, 0.6, 0.5, 0.0])[:3, 3].tolist()
        planned = planner_server.plan_targets({
            "arm": "so101",
            "targets": [{"tip": tip}],
            "gripper": "close",
            "options": {"hold_s": 0.1},
        })
        self.assertTrue(planned["ok"])
        self.assertEqual(planned["arm"], "so101")

        executed = planner_server.execute_one({"id": planned["id"], "fast": True})
        self.assertTrue(executed["ok"])
        self.assertTrue(executed["executed"])
        self.assertEqual(len(self.so101_state.play_calls), 1)
        self.assertEqual(len(self.b601_state.play_calls), 0)

    def test_dual_arm_simultaneous_plan_execute_and_partner_abort(self):
        # Build clean synthetic B601 + SO-101 trajectories directly through execute_group_trajectories
        # AND test plan_group collision refusal + partner-abort stop fanout.
        b_traj = {
            "format": "rebot-joint-trajectory",
            "arm_id": "b601",
            "ids": [1, 2, 3, 4, 5, 6, 7],
            "control_hz": 50,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9]},
                {"t": 0.5, "q": [0.1, 0.5, 0.6, -0.3, 0.0, 0.0, 4.9]},
            ],
        }
        s_traj = so101_ik.plan_so101_trajectory(
            self.so101_state.q,
            [{"tip": so101_ik.forward([0.1, -0.35, 0.55, 0.45, 0.0])[:3, 3].tolist()}],
            approach_m=0.0,
            move_s=0.5,
            hold_s=0.1,
        )
        reg = planner_server.get_arm_registry()
        # 1. Safe sweep at 0.90 m separation
        chk_ok = multi_arm.check_inter_arm_trajectories(
            b_traj, s_traj, reg["b601"].base_pose, reg["so101"].base_pose, min_clearance_m=0.02
        )
        self.assertTrue(chk_ok["safe"], f"Expected safe clearance: {chk_ok}")

        # 2. Collision sweep when placed right on top of each other (0.05 m separation)
        chk_bad = multi_arm.check_inter_arm_trajectories(
            b_traj, s_traj, [0, 0, 0, 0, 0, 0], [0.05, 0, 0, 0, 0, math.pi], min_clearance_m=0.02
        )
        self.assertFalse(chk_bad["safe"], f"Expected collision detection: {chk_bad}")

        # 3. Synchronized simultaneous execution sends identical start_at_ms and reports sync_offset_ms
        res = multi_arm.execute_group_trajectories(
            "20261208T000000Z-abc123",
            "simultaneous",
            reg,
            {"b601": b_traj, "so101": s_traj},
            play_query_for=lambda spec: "fast=1" if spec.kind == "so101" else "kp=50",
            start_lead_ms=80,
        )
        self.assertTrue(res["ok"], f"Group execution failed: {res}")
        self.assertTrue(res["executed"])
        self.assertEqual(len(self.b601_state.play_calls), 1)
        self.assertEqual(len(self.so101_state.play_calls), 1)
        self.assertIn("start_at_ms", res)
        self.assertEqual(
            self.b601_state.play_queries[-1].get("start_at_ms"),
            str(res["start_at_ms"]),
        )
        self.assertEqual(
            self.so101_state.play_queries[-1].get("start_at_ms"),
            str(res["start_at_ms"]),
        )
        self.assertIn("sync_offset_ms", res)
        self.assertLessEqual(res["sync_offset_ms"], 50)

        # 4. Rendezvous mode transitions through a_arrived -> b_arrived -> release
        rv_events = []
        rv_res = multi_arm.execute_group_trajectories(
            "20261208T000001Z-def456",
            "rendezvous",
            reg,
            {"b601": b_traj, "so101": s_traj},
            play_query_for=lambda spec: "",
            on_rendezvous_event=lambda ev: (rv_events.append(ev) or ev),
        )
        self.assertTrue(rv_res["ok"])
        self.assertEqual(rv_events, ["a_arrived", "b_arrived", "release"])

        # 5. Partner-abort safety: if b601 faults, so101 immediately receives POST /stop
        self.b601_state.fail_play = True
        self.so101_state.play_delay_s = 0.05
        self.so101_state.stop_calls = 0
        abort_res = multi_arm.execute_group_trajectories(
            "20261208T000002Z-789abc",
            "simultaneous",
            reg,
            {"b601": b_traj, "so101": s_traj},
            play_query_for=lambda spec: "",
        )
        self.assertFalse(abort_res["ok"])
        self.assertTrue(abort_res.get("partner_stopped", {}).get("so101"))
        self.assertGreaterEqual(self.so101_state.stop_calls, 1)

    def test_planner_http_handler_multi_arm_routes(self):
        """Exercise real HTTP endpoints on planner_server.Handler for dual-arm operation."""
        import urllib.request

        srv = ThreadingHTTPServer(("127.0.0.1", 0), planner_server.Handler)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def call(method: str, path: str, body=None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"} if body is not None else {}
                req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=10) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read())

            st, health = call("GET", "/health")
            self.assertEqual(st, 200)
            self.assertTrue(health["arms"]["b601"]["ok"])
            self.assertTrue(health["arms"]["so101"]["ok"])

            st, pose = call("GET", "/pose?arm=so101")
            self.assertEqual(st, 200)
            self.assertEqual(pose["arm"], "so101")
            self.assertEqual(pose["pose"]["ids"], [1, 2, 3, 4, 5, 6])

            st, clr = call("POST", "/check_inter_arm", {
                "b601_q": [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9],
                "so101_q": [0.0, -0.3, 0.5, 0.4, 0.0, 1.5],
            })
            self.assertEqual(st, 200)
            self.assertFalse(clr["collision"])

            st, stop_res = call("POST", "/stop", {"arm": "all"})
            self.assertEqual(st, 200)
            self.assertTrue(stop_res["ok"])
            self.assertGreaterEqual(self.b601_state.stop_calls, 1)
            self.assertGreaterEqual(self.so101_state.stop_calls, 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_horizontal_side_approach_ik_and_left_right_jaw_roll(self):
        # At r=0.33 m, z=0.025 m, horizontal side-approach keeps wrist low and
        # locks wrist_roll to ±pi/2 (closest to seed -1.529 -> -pi/2) so FinRay jaws open left-right.
        tip = np.array([0.33, 0.0, 0.025])
        q_seed = np.array([0.1, -0.5, 0.8, 0.5, -1.529])
        q_sol, err_m, ok = so101_ik.solve_ik(tip, q_seed, approach_dir="horizontal")
        self.assertTrue(ok, f"Horizontal IK failed (err={err_m})")
        self.assertLess(err_m, 0.002)
        self.assertAlmostEqual(float(q_sol[4]), -0.5 * math.pi, places=4)
        T, links = so101_ik.forward(q_sol, with_links=True)
        # Tool +Z points horizontally along +X (not straight down into table/cap).
        self.assertGreater(float(T[0, 2]), 0.90)
        self.assertLess(abs(float(T[2, 2])), 0.20)
        # Gripper base stays low (< 60 mm) clear below a top-down B601.
        self.assertLess(float(links[5][2]), 0.06)

        # Horizontal trajectory pulls pre-approach back radially (same z), supports per-target hold_s,
        # and prepends start_delay_s cleanly without stretching.
        traj = so101_ik.plan_so101_trajectory(
            [0.0, 0.0, 0.0, 0.0, -1.529, 0.0],
            [
                {"tip": [0.33, 0.0, 0.025], "action": "grasp", "hold_s": 2.0, "approach_dir": "horizontal", "approach_m": 0.03},
                {"tip": [0.33, 0.0, 0.025], "action": "release", "hold_s": 0.1, "approach_dir": "horizontal", "approach_m": 0.0},
            ],
            start_delay_s=1.5,
            no_return=True,
        )
        self.assertEqual(len(traj["hold_windows"]), 2)
        self.assertGreater(traj["hold_windows"][0]["t_start"], 1.5)
        self.assertAlmostEqual(
            traj["hold_windows"][0]["t_end"] - traj["hold_windows"][0]["t_start"], 2.0, places=2
        )
        self.assertAlmostEqual(
            traj["hold_windows"][1]["t_end"] - traj["hold_windows"][1]["t_start"], 0.1, places=2
        )

    def test_pg_store_conn_and_dict_row_inter_arm(self):
        class _FakeConn:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def execute(self, sql, params=None):
                self._sql = sql
                return self
            def fetchone(self):
                if "rebot_inter_arm_path_safe" in self._sql:
                    return {"res": {"safe": True, "min_clearance_m": 0.042, "worst_t_s": 1.0,
                                    "b601_link": "link6", "so101_link": "gripper"}}
                return {"res": {"collision": False, "min_clearance_m": 0.055,
                                "b601_link": "link6", "so101_link": "gripper"}}

        class _FakeStore:
            def conn(self):
                return _FakeConn()

        pose_res = multi_arm.check_inter_arm_pose(
            [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9],
            [0.0, -0.3, 0.5, 0.4, 0.0, 1.5],
            pg_store=_FakeStore(),
        )
        self.assertEqual(pose_res["backend"], "parry3d")
        self.assertFalse(pose_res["collision"])

        dummy_b = {"waypoints": [{"t": 0.0, "q": [0.0]*7}, {"t": 1.0, "q": [0.0]*7}]}
        dummy_s = {"waypoints": [{"t": 0.0, "q": [0.0]*6}, {"t": 1.0, "q": [0.0]*6}]}
        path_res = multi_arm.check_inter_arm_trajectories(
            dummy_b, dummy_s, pg_store=_FakeStore()
        )
        self.assertEqual(path_res["backend"], "parry3d")
        self.assertTrue(path_res["safe"])

    def test_single_target_action_twist_routes_to_sequence_and_pad_align(self):
        # Verify prepend_dwell shifts hold_windows and capture.targets without stretching motion.
        base_traj = {
            "control_hz": 50,
            "duration_s": 2.0,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                {"t": 2.0, "q": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
            ],
            "hold_windows": [{"marker": 1, "t_start": 0.5, "t_end": 1.5}],
            "capture": {"targets": [{"hold_t_start": 0.5, "hold_t_end": 1.5}]},
        }
        delayed = so101_ik.prepend_dwell(base_traj, 4.0)
        self.assertAlmostEqual(delayed["duration_s"], 6.0, places=3)
        self.assertAlmostEqual(delayed["hold_windows"][0]["t_start"], 4.5, places=3)
        self.assertAlmostEqual(delayed["hold_windows"][0]["t_end"], 5.5, places=3)
        self.assertAlmostEqual(delayed["capture"]["targets"][0]["hold_t_start"], 4.5, places=3)
        # Verify single-target action="twist" with gripper="none" routes to sequence planning (not single-target hover).
        seen = {}
        class _FakeMirrorStore:
            def plan_one(self, ws, pose, target_arg, opts, arm):
                seen["target_arg"] = target_arg
                return {"plan_id": "20261223T000000Z-abcdef", "summary": {"waypoints": 100, "duration_s": 2.0}}
        class _FakeMirror:
            store = _FakeMirrorStore()

        orig_pg = planner_server.pg_mirror
        try:
            planner_server.pg_mirror = lambda: _FakeMirror()
            planner_server.plan_targets({
                "targets": [{"tip": [0.4, 0.0, 0.05], "action": "twist", "twist_deg": 360}],
                "tip_offset_m": 0.0,
                "gripper": "none",
                "pose": {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0]*7},
            })
        finally:
            planner_server.pg_mirror = orig_pg
        self.assertIsInstance(seen.get("target_arg"), list)
        self.assertEqual(seen["target_arg"][0]["action"], "twist")

    def test_pitch_down_gripper_pacing_vel_cap_and_pg_episode_persist(self):
        # 1. pitch_down_deg tilts horizontal tool +Z downward and rejects invalid values.
        q_p, err_p, ok_p = so101_ik.solve_ik(
            [0.31, 0.0, 0.02], approach_dir="horizontal", pitch_down_deg=14.0
        )
        self.assertTrue(ok_p, f"horizontal pitch_down IK failed (err={err_p})")
        T_p = so101_ik.forward(q_p)
        pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, -float(T_p[2, 2])))))
        self.assertAlmostEqual(pitch_deg, 14.0, delta=3.0)
        for bad in (float("nan"), 90.0, -60.0, True):
            with self.assertRaises(ValueError):
                so101_ik.solve_ik([0.31, 0.0, 0.02], approach_dir="horizontal", pitch_down_deg=bad)

        # 2. gripper_s bounds and arm velocity cap (including return_home).
        for bad_gs in (float("nan"), 0.05, 30.0, True):
            with self.assertRaises(ValueError):
                so101_ik.plan_so101_trajectory(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [{"tip": [0.31, 0.0, 0.03], "action": "grasp"}],
                    gripper_s=bad_gs,
                )
        q_start = [0.0, -1.6, 1.5, 1.2, -1.57, 0.0]
        traj = so101_ik.plan_so101_trajectory(
            q_start,
            [{"tip": [0.31, 0.0, 0.03], "action": "grasp", "approach_dir": "horizontal", "pitch_down_deg": 14.0, "approach_m": 0.0, "hold_s": 0.2}],
            no_return=False,
        )
        # Peak arm velocity across entire trajectory (incl. return) respects cosine peak pi/2 * MAX_ARM_MEAN_VEL_RAD_S.
        wps = traj["waypoints"]
        max_vel = 0.0
        for a, b in zip(wps, wps[1:]):
            dt = b["t"] - a["t"]
            if dt > 1e-6:
                dq = max(abs(b["q"][j] - a["q"][j]) for j in range(5))
                max_vel = max(max_vel, dq / dt)
        self.assertLessEqual(max_vel, (math.pi / 2.0) * so101_ik.MAX_ARM_MEAN_VEL_RAD_S + 0.05)

        # 3. _save_plan_payload creates parent PG episode before mirroring plan (avoids FK error on SO-101).
        order = []
        class _FakeStore:
            def create_episode(self, eid, ws, arms, kind="execution"):
                order.append(("create_episode", eid, ws, list(arms), kind))
        class _FakeMirror:
            store = _FakeStore()
            def mirror_plan(self, pid, eid, arm_id, raw, summary):
                order.append(("mirror_plan", pid, eid, arm_id))

        orig_pg = planner_server.pg_mirror
        try:
            planner_server.pg_mirror = lambda: _FakeMirror()
            loc, _ = planner_server._save_plan_payload("20261223T100000Z-abc123", "so101", traj, {})
        finally:
            planner_server.pg_mirror = orig_pg
        self.assertEqual(loc, "pg:evidence.plan/20261223T100000Z-abc123")
        self.assertEqual([c[0] for c in order], ["create_episode", "mirror_plan"])
        self.assertEqual(order[0][3], ["so101"])

        # 4. Hover staging before grasp pre-opens jaws at the start pose BEFORE moving arm joints.
        staged = so101_ik.plan_so101_trajectory(
            q_start,
            [
                {"tip": [0.28, 0.0, 0.06], "action": "hover", "approach_m": 0.0, "hold_s": 0.1},
                {"tip": [0.31, 0.0, 0.03], "action": "grasp", "approach_dir": "horizontal", "pitch_down_deg": 14.0, "approach_m": 0.0, "hold_s": 0.2},
            ],
            no_return=True,
        )
        # Find the first waypoint where any arm joint moves > 1e-3 rad; gripper must already be open.
        first_arm_move = next(
            w for w in staged["waypoints"]
            if max(abs(w["q"][j] - q_start[j]) for j in range(5)) > 1e-3
        )
        self.assertAlmostEqual(first_arm_move["q"][5], so101_ik.GRIPPER["motor6_open"], places=3)

        # Conversely, hover staging before release (carrying an object) must NOT pre-open.
        carrying = so101_ik.plan_so101_trajectory(
            q_start,
            [
                {"tip": [0.28, 0.0, 0.06], "action": "hover", "approach_m": 0.0, "hold_s": 0.1},
                {"tip": [0.31, 0.0, 0.03], "action": "release", "approach_m": 0.0, "hold_s": 0.1},
            ],
            no_return=True,
        )
        first_carry_move = next(
            w for w in carrying["waypoints"]
            if max(abs(w["q"][j] - q_start[j]) for j in range(5)) > 1e-3
        )
        self.assertAlmostEqual(first_carry_move["q"][5], 0.0, places=3)

        # 5. Vertical SO-101 twist respects _grip_dur (not hardcoded 0.6s) and keeps vertical IK on lift.
        tw = so101_ik.plan_so101_trajectory(
            q_start,
            [{
                "tip": [0.22, 0.0, 0.05],
                "action": "twist",
                "approach_dir": "vertical",
                "approach_m": 0.04,
                "twist_deg": 400.0,
                "twist_step_deg": 200.0,
                "twist_lift_mm": 6.0,
                "twist_release": False,
            }],
            no_return=True,
        )
        tw_wps = tw["waypoints"]
        # Check gripper close duration on turn 1 is ~2.5s (not 0.6s).
        g_closes = [i for i in range(1, len(tw_wps)) if tw_wps[i]["q"][5] < tw_wps[i - 1]["q"][5] - 1e-4]
        self.assertTrue(g_closes)
        # First contiguous close run duration:
        c0 = g_closes[0]
        c1 = c0
        while c1 + 1 < len(tw_wps) and tw_wps[c1 + 1]["q"][5] < tw_wps[c1]["q"][5] - 1e-4:
            c1 += 1
        close_dur = tw_wps[c1]["t"] - tw_wps[c0 - 1]["t"]
        self.assertGreaterEqual(close_dur, 2.0)
        # Every waypoint stays within joint limits.
        for wp in tw_wps:
            for j, ang in enumerate(wp["q"]):
                lo, hi = tw["limits"][j]
                self.assertGreaterEqual(ang, lo - 1e-6)
                self.assertLessEqual(ang, hi + 1e-6)

        # 6. insert_dwell_at_grasp holds stationary after grasp_check and shifts subsequent markers.
        fake_b601 = {
            "control_hz": 50,
            "duration_s": 4.0,
            "waypoints": [
                {"t": round(i * 0.02, 4), "q": [0.0, 1.0, 0.5, 0.2, 0.0, 0.0, 4.9 if i < 50 or i > 150 else 1.4], "tau": [0.0]*7}
                for i in range(201)
            ],
            "grasp_checks": [{"marker": 1, "t_start": 1.8, "t_end": 2.0, "close_end_t": 1.5, "target_q": 1.4}],
            "capture": {
                "targets": [
                    {"action": "grasp", "hold_t_start": 1.0, "hold_t_end": 2.0},
                    {"action": "release", "hold_t_start": 3.0, "hold_t_end": 3.5},
                ]
            },
        }
        held = so101_ik.insert_dwell_at_grasp(fake_b601, 10.0)
        self.assertAlmostEqual(held["duration_s"], 14.0, places=2)
        # Marker-1 grasp check stays at [1.8, 2.0] (before the 10s dwell).
        self.assertAlmostEqual(held["grasp_checks"][0]["t_end"], 2.0, places=3)
        # Marker-1 hold_t_end extends to 12.0; marker-2 shifts to [13.0, 13.5].
        self.assertAlmostEqual(held["capture"]["targets"][0]["hold_t_end"], 12.0, places=3)
        self.assertAlmostEqual(held["capture"]["targets"][1]["hold_t_start"], 13.0, places=3)
        # All inserted waypoints during [2.0, 12.0] have identical q and closed gripper 1.4.
        mid_wps = [w for w in held["waypoints"] if 2.0 <= w["t"] <= 12.0]
        self.assertGreater(len(mid_wps), 490)
        for w in mid_wps:
            self.assertAlmostEqual(w["q"][6], 1.4, places=4)

    def test_partner_static_q_clearance_check(self):
        # Single-arm SO-101 plan checked against a stationary B601 pose (two-stage closed-loop guard).
        tip = so101_ik.forward([0.1, -0.35, 0.55, 0.4, 0.0])[:3, 3].tolist()
        # Safe separation (bases 0.90 m apart): succeeds and returns inter_arm report.
        safe_plan = planner_server.plan_targets({
            "arm": "so101",
            "targets": [{"tip": tip}],
            "gripper": "none",
            "options": {"hold_s": 0.1},
            "partner_static_q": {
                "arm": "b601",
                "q": [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9],
                "min_clearance_m": 0.015,
            },
        })
        self.assertTrue(safe_plan["ok"])
        self.assertIn("inter_arm", safe_plan)
        self.assertTrue(safe_plan["inter_arm"]["safe"])

        # Overlapping base poses -> fails closed with HTTP 422.
        with self.assertRaises(planner_server.GatewayError) as ctx:
            planner_server.plan_targets({
                "arm": "so101",
                "targets": [{"tip": tip}],
                "gripper": "none",
                "options": {"hold_s": 0.1},
                "partner_static_q": {
                    "arm": "b601",
                    "q": [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9],
                    "min_clearance_m": 0.015,
                    "base_poses": {
                        "b601": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        "so101": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    },
                },
            })
        self.assertEqual(ctx.exception.status, 422)

        # Invalid partner_static_q.q length -> fails closed with HTTP 400.
        with self.assertRaises(planner_server.GatewayError) as ctx_bad:
            planner_server.plan_targets({
                "arm": "so101",
                "targets": [{"tip": tip}],
                "gripper": "none",
                "partner_static_q": {"arm": "b601", "q": [0.0, 0.0]},
            })
        self.assertEqual(ctx_bad.exception.status, 400)

    def test_so101_return_home_planner_and_http_route(self):
        # 1. plan_so101_home from outstretched hover lifts clear before folding,
        # ends strictly inside stock URDF limits at HOME_Q6, and closes gripper last.
        q_out = [0.603, 0.911, 1.304, -1.772, -1.569, 1.493]
        traj = so101_ik.plan_so101_home(q_out)
        wps = traj["waypoints"]
        self.assertGreater(len(wps), 100)
        q_end = np.asarray(wps[-1]["q"], dtype=float)
        np.testing.assert_allclose(q_end, so101_ik.HOME_Q6, atol=1e-4)

        # Verify monotonic lift above +0.10 m without dipping below start Z - 2 mm.
        z0 = float(so101_ik.forward(q_out[:5])[:3, 3][2])
        zs = [float(so101_ik.forward(w["q"][:5])[:3, 3][2]) for w in wps[::5]]
        self.assertGreater(max(zs), 0.10)
        self.assertGreaterEqual(min(zs), min(z0, float(so101_ik.forward(so101_ik.HOME_Q6[:5])[:3, 3][2])) - 0.002)

        # Gripper stays open while arm moves, then closes over >= 2.0 s after arm arrives at home.
        grip_starts = [i for i in range(1, len(wps)) if abs(wps[i]["q"][5] - wps[i - 1]["q"][5]) > 1e-4]
        self.assertTrue(grip_starts)
        first_g = grip_starts[0]
        np.testing.assert_allclose(wps[first_g - 1]["q"][:5], so101_ik.HOME_Q6[:5], atol=1e-3)
        grip_dur = wps[-1]["t"] - wps[first_g - 1]["t"]
        self.assertGreaterEqual(grip_dur, 2.0)

        # 2. Returning from sagged park pose clamps return target inside stock LIMITS
        # (never driving shoulder_lift back past -1.745 into the mechanical stop).
        q_sagged = [0.127, -1.812, 1.677, 1.359, -1.566, 0.02]
        tip = so101_ik.forward([0.2, -0.4, 0.6, 0.5, 0.0])[:3, 3].tolist()
        t_ret = so101_ik.plan_so101_trajectory(q_sagged, [{"tip": tip, "action": "hover"}])
        q_ret_end = np.asarray(t_ret["waypoints"][-1]["q"][:5], dtype=float)
        self.assertTrue(np.all(q_ret_end >= so101_ik.LIMITS[:, 0] - 1e-6))
        self.assertTrue(np.all(q_ret_end <= so101_ik.LIMITS[:, 1] + 1e-6))

        # 3. Already-home start pose does not needlessly unfold high.
        t_already = so101_ik.plan_so101_home(so101_ik.HOME_Q6)
        self.assertLess(t_already["duration_s"], 1.0)

        # 4. Out-of-bounds custom home_q6 fails closed.
        with self.assertRaises(ValueError):
            so101_ik.plan_so101_home(so101_ik.HOME_Q6, home_q6=[0.0, -2.5, 0.0, 0.0, 0.0, 0.0])

        # 5. planner_server.home_arm_request: dry_run, execute, REBOT_EXECUTE=0 -> 403, and parry3d 422.
        self.so101_state.q = list(q_out)
        dry = planner_server.home_arm_request({"arm": "so101", "dry_run": True})
        self.assertTrue(dry["ok"])
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["summary"]["action"], "home")

        ran = planner_server.home_arm_request({
            "arm": "so101",
            "fast": True,
            "partner_static_q": {
                "arm": "b601",
                "q": [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9],
                "min_clearance_m": 0.015,
            },
        })
        self.assertTrue(ran["ok"])
        self.assertTrue(ran["executed"])
        self.assertTrue(ran["inter_arm"]["safe"])

        # Colliding static partner -> fail closed 422.
        with self.assertRaises(planner_server.GatewayError) as ctx_col:
            planner_server.home_arm_request({
                "arm": "so101",
                "dry_run": True,
                "partner_static_q": {
                    "arm": "b601",
                    "q": [0.0, 0.4, 0.6, -0.3, 0.0, 0.0, 4.9],
                    "min_clearance_m": 0.015,
                    "base_poses": {
                        "b601": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        "so101": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    },
                },
            })
        self.assertEqual(ctx_col.exception.status, 422)

        # Disabled execution -> fail closed 403.
        saved_exec = planner_server.EXECUTE
        try:
            planner_server.EXECUTE = False
            with self.assertRaises(planner_server.GatewayError) as ctx_403:
                planner_server.home_arm_request({"arm": "so101"})
            self.assertEqual(ctx_403.exception.status, 403)
        finally:
            planner_server.EXECUTE = saved_exec

    def test_b601_gripper_max_torque_query_validation(self):
        # Valid limit is forwarded cleanly to rebot-edge /play query string.
        q_ok = planner_server._b601_play_query({"gripper_max_torque": 1.5})
        self.assertIn("gripper_max_torque=1.500", q_ok)
        # Named force profiles resolve cleanly, and explicit torque takes precedence.
        self.assertIn("gripper_max_torque=1.500", planner_server._b601_play_query({"gripper_force_profile": "gentle"}))
        self.assertIn("gripper_max_torque=2.200", planner_server._b601_play_query({"gripper_force_profile": "STANDARD"}))
        self.assertIn("gripper_max_torque=3.500", planner_server._b601_play_query({"gripper_force_profile": "firm"}))
        self.assertIn(
            "gripper_max_torque=1.800",
            planner_server._b601_play_query({"gripper_force_profile": "firm", "gripper_max_torque": 1.8}),
        )
        # Unknown profile fails closed with HTTP 400.
        with self.assertRaises(planner_server.GatewayError) as ctx_prof:
            planner_server._b601_play_query({"gripper_force_profile": "crush"})
        self.assertEqual(ctx_prof.exception.status, 400)
        # Omitted value does not inject gripper_max_torque (edge uses its server default).
        q_default = planner_server._b601_play_query({})
        self.assertNotIn("gripper_max_torque", q_default)
        # Invalid values (bool, <= 0, < 0.5, > 6.0, NaN) fail closed with HTTP 400.
        for bad in (True, 0, -1.0, 0.2, 6.5, float("nan"), "not-a-num"):
            with self.assertRaises(planner_server.GatewayError) as ctx:
                planner_server._b601_play_query({"gripper_max_torque": bad})
            self.assertEqual(ctx.exception.status, 400, f"expected 400 for {bad!r}")

    def test_twist_rewind_lift_open_width_and_probe_lift_planning(self):
        # Validate compact_targets fail-closed rules for the new twist fields.
        for bad_target in (
            {"tip": [0.35, 0.0, 0.14], "action": "twist", "twist_rewind_lift_mm": -5.0},
            {"tip": [0.35, 0.0, 0.14], "action": "twist", "twist_rewind_lift_mm": 95.0},
            {"tip": [0.35, 0.0, 0.14], "action": "twist", "twist_open_width_mm": 5.0},
            {"tip": [0.35, 0.0, 0.14], "action": "twist", "twist_probe_lift_mm": 45.0},
        ):
            with self.assertRaises(planner_server.GatewayError) as ctx:
                planner_server.compact_targets({"targets": [bad_target], "gripper": "alternate"})
            self.assertEqual(ctx.exception.status, 400)

        try:
            import plan_to_target as ptt
        except ImportError:
            self.skipTest("pinocchio/plan_to_target not installed in this container")

        import b601_ik
        import uncap_probe

        pose = {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.9]}
        opts = ptt.Options(tool_axis="x+", approach=0.06, tip_m=0.165, hold_s=0.4)
        tip = [0.40, 0.0, 0.06]

        # 1. Multi-turn twist (270 deg in 150 deg steps -> 2 turns) with compact open width (55 mm)
        #    and lifted rewind (30 mm): jaw stays <= 55 mm during work, and j6 rewind occurs >= 25 mm
        #    above the cap height!
        traj_doc, _summary = ptt.plan_sequence(
            pose,
            [{
                "format": "rebot-target",
                "version": 1,
                "point": tip,
                "point_frame": "tip",
                "action": "twist",
                "close_width_mm": 20.0,
                "twist_deg": 270.0,
                "twist_step_deg": 150.0,
                "twist_open_width_mm": 55.0,
                "twist_rewind_lift_mm": 30.0,
                "twist_release": True,
            }],
            opts,
        )
        wps = traj_doc["waypoints"]
        qs = np.array([wp["q"] for wp in wps], dtype=float)
        open_55_rad = ptt.MOTOR7_CLOSED + 55.0 * ptt.GRIPPER_RAD_PER_MM
        # After descending near the cap (within 50 mm XY and < +45 mm Z of cap), jaws never exceed 55 mm.
        ee_pts = np.array([b601_ik.forward(q[:6])[:3, 3] for q in qs], dtype=float)
        tip_zs = ee_pts[:, 2] - opts.tip_m
        xy_dist = np.hypot(ee_pts[:, 0] - tip[0], ee_pts[:, 1] - tip[1])
        near_cap = (xy_dist < 0.05) & (tip_zs < (tip[2] + 0.045))
        self.assertTrue(np.any(near_cap))
        self.assertLessEqual(float(np.max(qs[near_cap, 6])), open_55_rad + 0.02)

        # Locate the j6 rewind leg (negative dq6 while jaws are open between the two positive strokes).
        dq6 = np.diff(qs[:, 5])
        rewind_idx = np.flatnonzero((dq6 < -0.01) & (qs[:-1, 6] > (ptt.MOTOR7_CLOSED + 30.0 * ptt.GRIPPER_RAD_PER_MM)))
        self.assertGreater(rewind_idx.size, 3, "expected a multi-turn j6 rewind segment")
        min_rewind_z = float(np.min(tip_zs[rewind_idx]))
        self.assertGreaterEqual(
            min_rewind_z - tip[2],
            0.024,
            f"expected lifted rewind >= 24 mm above cap, got {(min_rewind_z - tip[2]) * 1000:.1f} mm",
        )

        # 2. Single-turn twist with twist_probe_lift_mm=12.0 produces valid closed-jaw probe windows.
        probe_doc, _ = ptt.plan_sequence(
            pose,
            [{
                "format": "rebot-target",
                "version": 1,
                "point": tip,
                "point_frame": "tip",
                "action": "twist",
                "close_width_mm": 20.0,
                "twist_deg": 90.0,
                "twist_step_deg": 90.0,
                "twist_open_width_mm": 55.0,
                "twist_probe_lift_mm": 12.0,
                "twist_release": True,
            }],
            opts,
        )
        win = uncap_probe.extract_twist_probe_windows(probe_doc)
        self.assertGreaterEqual(win["probe_lift_mm"], 10.0)
        self.assertLess(win["twist"][1], win["probe_lift"][0])
        self.assertLessEqual(win["probe_hold"][0], win["probe_hold"][1])

        # 3. twist_open_width_mm narrower than close_width_mm fails closed.
        with self.assertRaises(ptt.PlanError):
            ptt.plan_sequence(
                pose,
                [{
                    "format": "rebot-target",
                    "version": 1,
                    "point": tip,
                    "point_frame": "tip",
                    "action": "twist",
                    "close_width_mm": 40.0,
                    "twist_deg": 90.0,
                    "twist_open_width_mm": 35.0,
                }],
                opts,
            )

    def test_uncap_probe_closed_loop_detection_and_safety_gates(self):
        import b601_ik
        import uncap_probe

        # Build a synthetic single-stroke twist + 12 mm closed-jaw probe trajectory (no Pinocchio needed).
        # Compute two poses that differ by +12 mm in tip z using b601_ik.
        q_base = np.array([0.0, 0.70, 1.35, -0.48, 0.0, -0.785], dtype=float)
        # Small shoulder/elbow adjustment producing ~+15 mm vertical rise at tool tip.
        q_lift = q_base.copy()
        q_lift[1] -= 0.045
        q_lift[2] -= 0.020
        q_lift[3] += 0.065
        q_lift[5] = 0.785
        dz_mm = (float(b601_ik.forward(q_lift)[2, 3]) - float(b601_ik.forward(q_base)[2, 3])) * 1000.0
        self.assertGreater(dz_mm, 5.0, f"synthetic lift too small: {dz_mm:.1f} mm")

        q_tw_end = q_base.copy()
        q_tw_end[5] = 0.785
        tau_nom = [0.0, 4.0, 3.0, 1.0, 0.2, 0.0, 0.0]

        def make_traj():
            wps = []
            # t=0.0..0.5: open at cap
            for i in range(6):
                wps.append({"t": round(0.1 * i, 3), "q": list(q_base) + [2.25], "tau": tau_nom})
            # t=0.6..1.0: closed settle (pre-twist baseline)
            for i in range(5):
                wps.append({"t": round(0.6 + 0.1 * i, 3), "q": list(q_base) + [0.80], "tau": tau_nom})
            # t=1.1..2.0: twist j6 from -0.785 -> +0.785
            for i in range(1, 11):
                q = q_base.copy()
                q[5] = -0.785 + (1.57 * i / 10.0)
                wps.append({"t": round(1.0 + 0.1 * i, 3), "q": list(q) + [0.80], "tau": tau_nom})
            # t=2.1..2.8: closed-jaw probe lift to q_lift
            for i in range(1, 9):
                q = q_tw_end + (q_lift - q_tw_end) * (i / 8.0)
                wps.append({"t": round(2.0 + 0.1 * i, 3), "q": list(q) + [0.80], "tau": tau_nom})
            # t=2.9..3.3: stationary lifted probe hold (still closed!)
            for i in range(1, 6):
                wps.append({"t": round(2.8 + 0.1 * i, 3), "q": list(q_lift) + [0.80], "tau": tau_nom})
            # t=3.4..3.8: open jaws to 55 mm
            for i in range(1, 6):
                wps.append({"t": round(3.3 + 0.1 * i, 3), "q": list(q_lift) + [2.25], "tau": tau_nom})
            return {"format": "rebot-joint-trajectory", "ids": [1, 2, 3, 4, 5, 6, 7], "waypoints": wps}

        traj_doc = make_traj()
        win = uncap_probe.extract_twist_probe_windows(traj_doc)
        self.assertGreater(win["probe_lift_mm"], 5.0)

        def synth_telemetry(mode: str) -> dict:
            samples = []
            for wp in traj_doc["waypoints"]:
                t = wp["t"]
                cmd = list(wp["q"])
                meas = list(cmd)
                # Static +0.6 Nm gravity-model offset on j2 (should cancel against pre-twist baseline!).
                tau = [0.0, 4.6, 3.0, 1.0, 0.2, 0.0, 0.0]
                in_tw = win["twist"][0] <= t <= win["twist"][1]
                in_lift = win["probe_lift"][0] <= t <= win["probe_lift"][1]
                in_hold = win["probe_hold"][0] <= t <= win["probe_hold"][1]
                if cmd[6] < 1.5:
                    meas[6] = 1.15  # cap held at 28 mm
                    tau[6] = -1.85  # closing torque holding cap
                if in_tw:
                    tau[5] = 0.45 if mode == "resisted" else (0.20 if mode == "slip" else 0.05)
                if mode == "resisted" and (in_lift or in_hold):
                    tau[1] += 2.40  # strong upward pull resistance on j2
                    meas[1] += 0.09
                elif mode == "slip" and (in_lift or in_hold):
                    meas[6] = 0.04  # jaws slipped off cap and closed onto empty air!
                    tau[6] = -0.05
                samples.append({"t": t, "cmd": cmd, "meas": meas, "tau": tau})
            return {"samples": samples, "grasp_slips": []}

        # 1. Pure classifier covers resisted, jaw_slip, and detached strokes cleanly.
        res_resist = uncap_probe.evaluate_uncap_cycle(traj_doc, synth_telemetry("resisted"), windows=win)
        self.assertFalse(res_resist["detached"])
        self.assertEqual(res_resist["verdict"], "still_threaded_resistance")

        res_slip = uncap_probe.evaluate_uncap_cycle(traj_doc, synth_telemetry("slip"), windows=win)
        self.assertFalse(res_slip["detached"])
        self.assertEqual(res_slip["verdict"], "still_threaded_jaw_slip")

        res_det = uncap_probe.evaluate_uncap_cycle(traj_doc, synth_telemetry("detached"), windows=win)
        self.assertTrue(res_det["detached"])
        self.assertEqual(res_det["verdict"], "detached")
        self.assertTrue(res_det["free_spin_tq6"])


        # 4. SO-101 partner load spike alone prevents false-positive detachment.
        so101_res = uncap_probe.evaluate_uncap_cycle(
            traj_doc,
            synth_telemetry("detached"),
            windows=win,
            so101_baseline_loads=[1.0, 2.0, 2.0, 1.5, 1.0, 12.0],
            so101_probe_samples=[{"t": win["probe_hold"][0], "load_pct": [1.2, 16.5, 3.0, 2.0, 1.0, 12.0]}],
        )
        self.assertFalse(so101_res["detached"])
        self.assertEqual(so101_res["verdict"], "still_threaded_resistance")
        self.assertAlmostEqual(so101_res["so101_load_delta_pct"], 14.5, places=1)

        # 5. Atomic integration: planner_server.execute_one() automatically detects a probe-lift
        #    trajectory and attaches `probe_result` + `grasp_summary` to the standard /execute response.
        plan_id = "20261226T000001Z-abcdef"
        planner_server.OUT_DIR.mkdir(parents=True, exist_ok=True)
        (planner_server.OUT_DIR / f"{plan_id}.json").write_text(json.dumps(traj_doc), encoding="utf-8")
        orig_edge_req = planner_server.edge_request
        try:
            def fake_edge_req(method, path, body=None, timeout=30, arm=None):
                if method == "POST" and path.startswith("/play"):
                    self.assertIn("gripper_max_torque=2.200", path)
                    return 200, {"ok": True, "executed": True, "telemetry": synth_telemetry("detached")}
                return orig_edge_req(method, path, body=body, timeout=timeout, arm=arm)

            planner_server.edge_request = fake_edge_req
            ex_res = planner_server.execute_one({
                "id": plan_id,
                "gripper_force_profile": "standard",
                "monitor_partner": False,
            })
        finally:
            planner_server.edge_request = orig_edge_req
        self.assertTrue(ex_res["ok"])
        self.assertTrue(ex_res["executed"])
        self.assertIn("probe_result", ex_res)
        self.assertTrue(ex_res["probe_result"]["detached"])
        self.assertEqual(ex_res["probe_result"]["verdict"], "detached")
        self.assertIn("grasp_summary", ex_res)

        # 8. P1 #6: missing probe-lift samples or missing `tau` MUST fail closed (never detached=True).
        no_lift_samples = [s for s in synth_telemetry("detached")["samples"] if s["t"] < win["probe_lift"][0]]
        res_empty_lift = uncap_probe.evaluate_uncap_cycle(
            traj_doc, {"samples": no_lift_samples, "grasp_slips": []}, windows=win
        )
        self.assertFalse(res_empty_lift["detached"])
        self.assertEqual(res_empty_lift["verdict"], "inconclusive_missing_probe_samples")

        no_tau_samples = [
            {"t": s["t"], "cmd": s["cmd"], "meas": s["meas"]}
            for s in synth_telemetry("detached")["samples"]
        ]
        res_no_tau = uncap_probe.evaluate_uncap_cycle(
            traj_doc, {"samples": no_tau_samples, "grasp_slips": []}, windows=win
        )
        self.assertFalse(res_no_tau["detached"])
        self.assertEqual(res_no_tau["verdict"], "inconclusive_missing_probe_samples")

    def test_object_priors_grasp_summary_and_mcp_runtime_tools(self):
        import asyncio
        import object_priors
        import runtime_tools

        # 1. ObjectPriorStore: upsert, exact key lookup, diameter lookup, fail-closed validation.
        store = planner_server._prior_store()
        self.assertIsNone(store.lookup(object_key="amber-vial-29mm"))
        saved = store.upsert({
            "object_key": "Amber Vial 29mm",
            "cap_diameter_mm": 29.0,
            "stiffness_nm_per_rad": 18.5,
            "recommended_force_profile": "standard",
            "uncap_turns": 1.25,
            "breakaway_tq6_nm": 0.42,
        })
        self.assertEqual(saved["object_key"], "amber-vial-29mm")
        self.assertEqual(saved["sample_count"], 1)

        hit_key = store.lookup(object_key="amber-vial-29mm")
        self.assertIsNotNone(hit_key)
        self.assertEqual(hit_key["match_kind"], "exact_key")
        self.assertAlmostEqual(hit_key["uncap_turns"], 1.25, places=3)

        hit_diam = store.lookup(cap_diameter_mm=31.0, tolerance_mm=4.0)
        self.assertIsNotNone(hit_diam)
        self.assertEqual(hit_diam["match_kind"], "diameter_mm")
        self.assertIsNone(store.lookup(cap_diameter_mm=45.0, tolerance_mm=4.0))

        with self.assertRaises(ValueError):
            store.upsert({"object_key": "bad", "recommended_force_profile": "crush"})

        # 2. summarize_grasp_telemetry classifies gentle / firm / standard cleanly.
        gs_soft = planner_server.summarize_grasp_telemetry({
            "gripper_contacts": [{"reason": "deformation_cap", "stiffness_nm_per_rad": 6.5, "deformation_rad": 0.16}],
            "samples": [{"tau": [0, 0, 0, 0, 0, 0.12, -1.1]}],
        })
        self.assertEqual(gs_soft["suggested_profile"], "gentle")
        self.assertEqual(gs_soft["latched_reason"], "deformation_cap")

        gs_slip = planner_server.summarize_grasp_telemetry({
            "gripper_contacts": [
                {"reason": "max_torque", "stiffness_nm_per_rad": 25.0},
                {"reason": "slip_escalate"},
                {"reason": "slip_escalate"},
            ],
            "samples": [{"tau": [0, 0, 0, 0, 0, 0.35, -2.1]}],
        })
        self.assertEqual(gs_slip["suggested_profile"], "firm")
        self.assertEqual(gs_slip["slip_escalations"], 2)

        # 3. Planner /priors request helpers round-trip.
        up = planner_server.priors_upsert_request({
            "cap_diameter_mm": 29.0,
            "uncap_turns": 1.5,
            "recommended_force_profile": "gentle",
        })
        self.assertTrue(up["ok"])
        got = planner_server.priors_get_request({"cap_diameter_mm": ["29"]})
        self.assertTrue(got["found"])
        self.assertTrue(got["calibrated"])

        # 4. Runtime tools manifest & MCP JSON-RPC 2.0 handler.
        manifest = runtime_tools.runtime_tools_manifest()
        self.assertTrue(manifest["ok"])
        self.assertIn("twist_probe_lift_mm=12", manifest["protocol_instructions"])
        self.assertIn("lookup_object_prior", manifest["protocol_instructions"])
        self.assertIn("save_object_prior", manifest["protocol_instructions"])

        async def fake_call(name, args):
            if name == "lookup_object_prior":
                return True, {"ok": True, "found": False, "calibrated": False, "prior": None}
            return False, {"ok": False, "error": "boom"}

        init_resp = asyncio.run(runtime_tools.handle_mcp_rpc(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            call_tool_fn=fake_call,
        ))
        self.assertIn("twist_probe_lift_mm=12", init_resp["result"]["instructions"])

        list_resp = asyncio.run(runtime_tools.handle_mcp_rpc(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            call_tool_fn=fake_call,
        ))
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertNotIn("probe_uncap", tool_names)
        self.assertTrue({"lookup_object_prior", "save_object_prior", "plan_and_execute_twist", "plan_and_execute_grasp", "stop_arms"}.issubset(tool_names))

        call_resp = asyncio.run(runtime_tools.handle_mcp_rpc(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "lookup_object_prior", "arguments": {"object_key": "new-bottle"}}},
            call_tool_fn=fake_call,
        ))
        self.assertFalse(call_resp["result"]["isError"])
        self.assertFalse(call_resp["result"]["structuredContent"]["calibrated"])

        bad_resp = asyncio.run(runtime_tools.handle_mcp_rpc(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nonexistent_tool", "arguments": {}}},
            call_tool_fn=fake_call,
        ))
        self.assertEqual(bad_resp["error"]["code"], -32602)

        notif_resp = asyncio.run(runtime_tools.handle_mcp_rpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            call_tool_fn=fake_call,
        ))
        self.assertIsNone(notif_resp)

    def test_mcp_and_planner_p1_safety_gates(self):
        import asyncio
        import threading as _threading
        import capture_server

        # P1-2: planner_server rejects NaN in float options and bool in tip_offset_m
        orig_pg_mirror = planner_server.pg_mirror
        planner_server.pg_mirror = lambda: object()
        try:
            with self.assertRaises(planner_server.GatewayError):
                planner_server.request_options({"options": {"min_z": float("nan")}})
            with self.assertRaises(planner_server.GatewayError):
                planner_server.request_options({"options": {"max_reach": float("inf")}})
        finally:
            planner_server.pg_mirror = orig_pg_mirror
        with self.assertRaises(planner_server.GatewayError):
            planner_server.request_tip_offset({"tip_offset_m": True})

        stop_ev = _threading.Event()
        fake_app = {
            "execute": True,
            "tip_m": 0.035,
            "min_z": 0.04,
            "vertical_min_z": 0.015,
            "tool_axis": "z-",
            "task_stop_event": stop_ev,
        }
        seen_plans = []
        orig_planner_call = capture_server.planner_call

        async def fake_planner_call(app, path, body=None, timeout=30, method="POST", sid=""):
            seen_plans.append((path, body))
            if path == "/stop":
                return 200, {"ok": True}
            return 200, {"ok": True, "id": "20261226T000001Z-abc123", "summary": {}}

        capture_server.planner_call = fake_planner_call
        try:
            # P1-1: spoofed start pose MUST be rejected when execute=True
            ok_pose, pay_pose = asyncio.run(capture_server._dispatch_mcp_tool(
                fake_app, "sid", "plan_and_execute_twist",
                {"execute": True, "tip": [0.3, 0.0, 0.1], "twist_deg": 90, "pose": {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0] * 7}},
            ))
            self.assertFalse(ok_pose)
            self.assertIn("pose", pay_pose["error"])

            # P1-2: shortening tip_offset_m below calibrated host tip_m MUST be rejected
            ok_tip, pay_tip = asyncio.run(capture_server._dispatch_mcp_tool(
                fake_app, "sid", "plan_and_execute_twist",
                {"execute": False, "tip": [0.3, 0.0, 0.1], "twist_deg": 90, "tip_offset_m": 0.0},
            ))
            self.assertFalse(ok_tip)
            self.assertIn("tip_offset_m", pay_tip["error"])

            # P1-2: disallowed option (max_reach) MUST be rejected via MCP
            ok_opt, pay_opt = asyncio.run(capture_server._dispatch_mcp_tool(
                fake_app, "sid", "plan_and_execute_grasp",
                {"execute": False, "targets": [{"tip": [0.3, 0.0, 0.1]}], "options": {"max_reach": 5.0}},
            ))
            self.assertFalse(ok_opt)
            self.assertIn("max_reach", pay_opt["error"])

            # P1-2: tool_axis='x+' with entry='front' MUST enforce horizontal min_z (0.04), not vertical_min_z (0.015)
            seen_plans.clear()
            ok_front, _ = asyncio.run(capture_server._dispatch_mcp_tool(
                fake_app, "sid", "plan_and_execute_grasp",
                {"execute": False, "targets": [{"tip": [0.3, 0.0, 0.1]}], "options": {"tool_axis": "x+", "entry": "front", "min_z": 0.015}},
            ))
            self.assertTrue(ok_front)
            self.assertEqual(seen_plans[0][1]["options"]["min_z"], 0.04)

            # Pass 2: tool_axis='z-' with entry='vertical' MUST also enforce horizontal min_z (0.04)
            seen_plans.clear()
            ok_zv, _ = asyncio.run(capture_server._dispatch_mcp_tool(
                fake_app, "sid", "plan_and_execute_grasp",
                {"execute": False, "targets": [{"tip": [0.3, 0.0, 0.1]}], "options": {"tool_axis": "z-", "entry": "vertical", "min_z": 0.015}},
            ))
            self.assertTrue(ok_zv)
            self.assertEqual(seen_plans[0][1]["options"]["min_z"], 0.04)

            # Pass 2: arm='so101' accepts tip_offset_m=0.0 cleanly
            seen_plans.clear()
            ok_so, _ = asyncio.run(capture_server._dispatch_mcp_tool(
                fake_app, "sid", "plan_and_execute_grasp",
                {"execute": False, "arm": "so101", "targets": [{"tip": [0.25, 0.0, 0.1]}], "tip_offset_m": 0.0},
            ))
            self.assertTrue(ok_so)
            self.assertEqual(seen_plans[0][1]["tip_offset_m"], 0.0)

            # Pass 2: summarize_grasp_telemetry never emits NaN or crashes on malformed tau/contacts
            gs_nan = planner_server.summarize_grasp_telemetry({
                "gripper_contacts": [{"reason": "torque_limit", "stiffness_nm_per_rad": float("nan"), "deformation_rad": None}],
                "samples": [{"tau": [0, 0, 0, 0, 0, float("nan"), float("inf")]}],
            })
            json.dumps(gs_nan, allow_nan=False)

            # P1-3: MCP stop_arms MUST set app["task_stop_event"]
            self.assertFalse(stop_ev.is_set())
            ok_stop, _ = asyncio.run(capture_server._dispatch_mcp_tool(fake_app, "sid", "stop_arms", {"arm": "all"}))
            self.assertTrue(ok_stop)
            self.assertTrue(stop_ev.is_set())
        finally:
            capture_server.planner_call = orig_planner_call


if __name__ == "__main__":
    unittest.main(verbosity=2)
