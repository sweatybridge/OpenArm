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
import rebot_ik  # noqa: E402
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
