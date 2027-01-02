#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic CPU unit & integration tests for SO-101 leader internet teleop.

Covers both follower targets:
- SO-101 leader -> SO-101 follower (joint-space, pose-match gate, relative clutch, limits)
- SO-101 leader -> B601-RS follower (relative Cartesian IK, gripper mapping, min_z,
  gravity feedforward, inter-arm collision hold)
- TeleopManager lease/auth/execute gating and end-to-end HTTP loop against a mock edge server
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent / "app"
HOST_LIB_DIR = Path(__file__).resolve().parents[2] / "host" / "lib"
for _p in (APP_DIR, HOST_LIB_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import multi_arm  # noqa: E402
import b601_ik  # noqa: E402
import so101_ik  # noqa: E402
import teleop  # noqa: E402


class TestOneEuroFilter(unittest.TestCase):
    def test_smooths_high_frequency_jitter_and_tracks_ramp(self):
        flt = teleop.OneEuroFilter(min_cutoff=1.5, beta=0.05)
        raw_vals = []
        filt_vals = []
        rng = np.random.default_rng(7)
        for i in range(60):
            t = i * 0.02
            true_v = 0.0
            noisy = np.array([true_v + rng.normal(0.0, 0.05)])
            raw_vals.append(noisy[0])
            filt_vals.append(flt.filter(noisy, t)[0])
        self.assertLess(np.std(filt_vals[10:]), np.std(raw_vals[10:]))


class TestSo101ToSo101Teleop(unittest.TestCase):
    def test_smooth_align_prevents_snap_then_tracks(self):
        cfg = teleop.TeleopConfig(
            arm_id="so101",
            arm_kind="so101",
            hz=50,
            pose_match_tol_rad=0.15,
            align_vel_rad_s=0.6,
            max_step_rad=0.08,
        )
        self.assertEqual(cfg.mode, "joint")
        sess = teleop.TeleopSession("s1", cfg, initial_follower_q=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.8]))

        # Far leader pose must ease gently in aligning mode instead of snapping
        r1 = sess.process_frame({"seq": 1, "q": [0.8, 0.0, 0.0, 0.0, 0.0, 0.8], "clutch": True}, now_s=1.00)
        self.assertEqual(r1["state"], "aligning")
        self.assertTrue(r1["send_to_edge"])
        self.assertLessEqual(abs(r1["q_cmd"][0]), 0.6 / 50.0 + 1e-5)
        self.assertGreater(r1["match_err_rad"], 0.15)
        self.assertEqual(r1["match_joint"], "shoulder_pan")
        self.assertEqual(r1["match_joint_idx"], 1)
        self.assertAlmostEqual(r1["match_delta_rad"], 0.8, places=3)
        self.assertEqual(len(r1["q_leader"]), 6)

        # Bring leader within tolerance -> unlocks tracking
        r2 = sess.process_frame({"seq": 2, "q": [0.05, 0.0, 0.0, 0.0, 0.0, 0.7], "clutch": True}, now_s=1.02)
        # Filter still blends from 0.8, so feed a few matched ticks
        for seq in range(3, 18):
            r2 = sess.process_frame(
                {"seq": seq, "q": [0.02, 0.0, 0.0, 0.0, 0.0, 0.7], "clutch": True},
                now_s=1.0 + seq * 0.02,
            )
        self.assertEqual(r2["state"], "tracking")
        self.assertTrue(r2["send_to_edge"])

        # Stale seq must be dropped cleanly
        r_stale = sess.process_frame({"seq": 10, "q": [0.5, 0.0, 0.0, 0.0, 0.0, 0.7], "clutch": True}, now_s=1.40)
        self.assertTrue(r_stale["dropped"])
        self.assertFalse(r_stale["send_to_edge"])

        # Toggling off sends an immediate hold setpoint and re-arms smooth alignment
        r_rel = sess.process_frame({"seq": 20, "q": [0.9, 0.0, 0.0, 0.0, 0.0, 0.7], "clutch": False}, now_s=1.42)
        self.assertEqual(r_rel["state"], "disengaged")
        self.assertTrue(r_rel["send_to_edge"])
        self.assertTrue(r_rel.get("clutch_release_hold"))

        # Subsequent disengaged frame inside keepalive window does not spam edge
        r_idle = sess.process_frame({"seq": 21, "q": [0.9, 0.0, 0.0, 0.0, 0.0, 0.7], "clutch": False}, now_s=1.44)
        self.assertFalse(r_idle["send_to_edge"])

        # Holding disengaged past keepalive interval (< watchdog_ms/2) refreshes edge watchdog
        r_ka = sess.process_frame({"seq": 22, "q": [0.9, 0.0, 0.0, 0.0, 0.0, 0.7], "clutch": False}, now_s=1.60)
        self.assertEqual(r_ka["state"], "disengaged")
        self.assertTrue(r_ka["send_to_edge"])
        self.assertTrue(r_ka["keepalive"])
        self.assertEqual(r_ka["q_cmd"], r_rel["q_cmd"])

        r_re = sess.process_frame({"seq": 23, "q": [0.9, 0.0, 0.0, 0.0, 0.0, 0.7], "clutch": True}, now_s=1.62)
        self.assertEqual(r_re["state"], "aligning")
        self.assertTrue(r_re["send_to_edge"])
        self.assertLessEqual(abs(r_re["q_cmd"][0] - r_rel["q_cmd"][0]), 0.6 / 50.0 + 1e-5)

    def test_slew_limit_and_joint_limits_enforced(self):
        cfg = teleop.TeleopConfig(
            arm_id="so101",
            arm_kind="so101",
            max_step_rad=0.05,
        )
        sess = teleop.TeleopSession("s2", cfg, initial_follower_q=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5]))
        sess.process_frame({"seq": 1, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": True}, now_s=1.00)
        r = sess.process_frame({"seq": 2, "q": [5.0, 0.0, 0.0, 0.0, 0.0, 3.0], "clutch": True}, now_s=1.02)
        self.assertEqual(r["state"], "tracking")
        # Must not jump by more than max_step_rad in one tick
        self.assertLessEqual(abs(r["q_cmd"][0] - 0.0), 0.05 + 1e-6)
        self.assertLessEqual(r["q_cmd"][5], so101_ik.GRIPPER["upper"] + 1e-6)

    def test_initial_follower_q_past_urdf_stop_clamped_for_keepalives(self):
        cfg = teleop.TeleopConfig(arm_id="so101", arm_kind="so101")
        sess = teleop.TeleopSession(
            "s_clamp",
            cfg,
            initial_follower_q=np.array([0.05, -1.804, 1.68, 1.35, -1.59, 2.05]),
        )
        self.assertAlmostEqual(sess.q_cmd[1], float(so101_ik.LIMITS[1, 0]), places=5)
        self.assertAlmostEqual(sess.q_cmd[5], float(so101_ik.GRIPPER["upper"]), places=5)

        r1 = sess.process_frame({"seq": 1, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": False}, now_s=1.00)
        self.assertFalse(r1["send_to_edge"])
        r2 = sess.process_frame({"seq": 2, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": False}, now_s=1.20)
        self.assertTrue(r2["send_to_edge"])
        self.assertTrue(r2["keepalive"])
        for i in range(5):
            self.assertGreaterEqual(r2["q_cmd"][i], float(so101_ik.LIMITS[i, 0]) - 1e-5)
            self.assertLessEqual(r2["q_cmd"][i], float(so101_ik.LIMITS[i, 1]) + 1e-5)
        self.assertGreaterEqual(r2["q_cmd"][5], float(so101_ik.GRIPPER["lower"]) - 1e-5)
        self.assertLessEqual(r2["q_cmd"][5], float(so101_ik.GRIPPER["upper"]) + 1e-5)

    def test_smooth_align_gradually_slews_to_leader_and_halts_on_clutch_release(self):
        cfg = teleop.TeleopConfig(
            arm_id="so101",
            arm_kind="so101",
            hz=50,
            align_vel_rad_s=0.6,
            max_step_rad=0.08,
        )
        q_init = np.array([0.05, -1.74533, 1.68, 1.35, -1.59, 0.015])
        sess = teleop.TeleopSession("s_align", cfg, initial_follower_q=q_init)
        max_align_step = 0.6 / 50.0  # 0.012 rad/tick

        r1 = sess.process_frame({"seq": 1, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": True}, now_s=1.00)
        self.assertEqual(r1["state"], "aligning")
        self.assertTrue(r1["send_to_edge"])
        self.assertEqual(r1["match_joint"], "shoulder_lift")
        self.assertLessEqual(float(np.max(np.abs(np.asarray(r1["q_cmd"]) - q_init))), max_align_step + 1e-5)

        q_mid = np.asarray(r1["q_cmd"], dtype=float)
        r_rel = sess.process_frame({"seq": 2, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": False}, now_s=1.02)
        self.assertEqual(r_rel["state"], "disengaged")
        self.assertTrue(r_rel["send_to_edge"])
        self.assertTrue(r_rel.get("clutch_release_hold"))
        np.testing.assert_allclose(r_rel["q_cmd"], q_mid, atol=1e-5)

        # Re-engage clutch toward a pose where j2 is past the URDF soft stop (-1.95 < -1.74533).
        # Clamped target ensures alignment still converges cleanly into tracking.
        prev_q = q_mid.copy()
        target_q = [0.0, -1.95, 0.0, 0.0, 0.0, 0.5]
        last = r_rel
        for seq in range(3, 185):
            last = sess.process_frame(
                {"seq": seq, "q": target_q, "clutch": True},
                now_s=1.0 + seq * 0.02,
            )
            cur_q = np.asarray(last["q_cmd"], dtype=float)
            if last["state"] == "aligning":
                self.assertLessEqual(float(np.max(np.abs(cur_q - prev_q))), max_align_step + 1e-5)
            prev_q = cur_q

        self.assertEqual(last["state"], "tracking")
        for i in range(5):
            self.assertGreaterEqual(last["q_cmd"][i], float(so101_ik.LIMITS[i, 0]) - 1e-5)
            self.assertLessEqual(last["q_cmd"][i], float(so101_ik.LIMITS[i, 1]) + 1e-5)
        self.assertGreaterEqual(last["q_cmd"][5], float(so101_ik.GRIPPER["lower"]) - 1e-5)
        self.assertLessEqual(last["q_cmd"][5], float(so101_ik.GRIPPER["upper"]) + 1e-5)


class TestSo101ToB601CartesianTeleop(unittest.TestCase):
    def test_clutch_relative_cartesian_retargeting_and_gripper_map(self):
        # B601 valid mid-workspace seed pose (joint2, joint3 in [0.00, 3.14])
        q_b601_init = np.array([0.0, 1.0, 1.2, 0.2, 0.0, 0.0, 2.0])
        self.assertTrue(b601_ik.within_limits(q_b601_init[:6]))
        cfg = teleop.TeleopConfig(
            arm_id="b601",
            arm_kind="b601",
            pos_scale=1.2,
            max_step_rad=0.08,
            min_z=0.02,
        )
        self.assertEqual(cfg.mode, "cartesian")
        sess = teleop.TeleopSession("s3", cfg, initial_follower_q=q_b601_init)

        # Disengaged clutch holds steady
        r0 = sess.process_frame({"seq": 1, "q": [0.0, 0.2, -0.2, 0.0, 0.0, 0.0], "clutch": False}, now_s=1.00)
        self.assertEqual(r0["state"], "disengaged")
        self.assertFalse(r0["send_to_edge"])

        # Engage clutch with mismatched leader gripper (1.5 -> 4.90 vs follower 2.0):
        # soft-takeover holds follower gripper at 2.0 until leader matches it.
        r1 = sess.process_frame({"seq": 2, "q": [0.0, 0.2, -0.2, 0.0, 0.0, 1.5], "clutch": True}, now_s=1.02)
        self.assertEqual(r1["state"], "tracking")
        self.assertTrue(r1["send_to_edge"])
        self.assertTrue(r1.get("gripper_waiting_match"))
        self.assertAlmostEqual(r1["q_cmd"][6], 2.0, places=4)
        self.assertEqual(len(r1["q_cmd"]), 7)
        self.assertEqual(len(r1["tau_ff"]), 7)

        # Match leader gripper near 2.0/4.9*1.5 ~= 0.61 rad -> unlocks gripper, then open to 1.5
        p_before = b601_ik.forward(np.asarray(r1["q_cmd"][:6]))[:3, 3]
        last = r1
        for seq in range(3, 12):
            last = sess.process_frame(
                {"seq": seq, "q": [0.15, 0.2, -0.2, 0.0, 0.0, 0.61], "clutch": True},
                now_s=1.0 + seq * 0.02,
            )
        for seq in range(12, 35):
            last = sess.process_frame(
                {"seq": seq, "q": [0.30, 0.2, -0.2, 0.0, 0.0, 1.5], "clutch": True},
                now_s=1.0 + seq * 0.02,
            )
        p_after = b601_ik.forward(np.asarray(last["q_cmd"][:6]))[:3, 3]
        self.assertGreater(float(np.linalg.norm(p_after - p_before)), 0.02)
        self.assertTrue(b601_ik.within_limits(np.asarray(last["q_cmd"][:6])))
        # Gripper should have unlocked and slewed toward open (4.90 rad)
        self.assertGreater(last["q_cmd"][6], 2.5)
        self.assertLessEqual(last["q_cmd"][6], b601_ik.GRIPPER["motor7_open"] + 1e-6)

    def test_gripper_mapping_bounds(self):
        self.assertAlmostEqual(teleop.map_so101_gripper_to_b601(0.0), 0.0, places=4)
        self.assertAlmostEqual(teleop.map_so101_gripper_to_b601(1.5), 4.90, places=4)
        self.assertAlmostEqual(teleop.map_so101_gripper_to_b601(-1.0), 0.0, places=4)
        self.assertAlmostEqual(teleop.map_so101_gripper_to_b601(5.0), 4.90, places=4)

    def test_inter_arm_collision_hold_triggers_when_overlapping(self):
        # Place both arms at the same origin so they collide
        q_b601 = np.array([0.0, 0.8, 0.9, 0.1, 0.0, 0.0, 2.0])
        self.assertTrue(b601_ik.within_limits(q_b601[:6]))
        cfg = teleop.TeleopConfig(
            arm_id="b601",
            arm_kind="b601",
            inter_arm_min_clearance_m=0.05,
        )
        sess = teleop.TeleopSession(
            "s4",
            cfg,
            initial_follower_q=q_b601,
            b601_base_pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            so101_base_pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        )
        r = sess.process_frame(
            {"seq": 1, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": True},
            now_s=1.0,
            partner_q=[0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
        )
        self.assertEqual(r["state"], "collision_hold")
        self.assertFalse(r["send_to_edge"])


class _MockEdgeState:
    def __init__(self, arm_kind: str, q_init: list[float]):
        self.arm_kind = arm_kind
        self.q = list(q_init)
        self.active = False
        self.setpoints: list[dict] = []
        self.stops = 0


def _start_mock_edge(state: _MockEdgeState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: A002
            return

        def _send(self, code: int, doc: dict):
            raw = json.dumps(doc).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            if self.path == "/pose":
                self._send(200, {"ok": True, "ids": list(range(1, len(state.q) + 1)), "q": state.q})
            else:
                self._send(404, {"ok": False})

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if self.path == "/teleop/start":
                state.active = True
                self._send(200, {"ok": True, "arm_kind": state.arm_kind})
            elif self.path == "/teleop/setpoint":
                if not state.active:
                    self._send(409, {"ok": False, "error": "not active"})
                    return
                state.setpoints.append(body)
                state.q = list(body["q"])
                self._send(200, {"ok": True, "q_meas": state.q, "watchdog_tripped": False})
            elif self.path in ("/teleop/stop", "/stop"):
                state.active = False
                state.stops += 1
                self._send(200, {"ok": True, "stopping": True})
            else:
                self._send(404, {"ok": False})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


class TestTeleopManagerEndToEnd(unittest.TestCase):
    def test_manager_drives_both_b601_and_so101_and_enforces_lease(self):
        b_state = _MockEdgeState("b601", [0.0, 1.0, 1.2, 0.2, 0.0, 0.0, 2.0])
        s_state = _MockEdgeState("so101", [0.0, 0.0, 0.0, 0.0, 0.0, 0.8])
        b_srv, b_url = _start_mock_edge(b_state)
        s_srv, s_url = _start_mock_edge(s_state)
        try:
            arms = {
                "b601": multi_arm.ArmSpec("b601", "b601", b_url),
                "so101": multi_arm.ArmSpec("so101", "so101", s_url, base_pose=tuple(multi_arm.DEFAULT_SO101_BASE_POSE)),
            }
            execute_flag = [False]
            mgr = teleop.TeleopManager(
                get_arms=lambda: arms,
                is_execute_enabled=lambda: execute_flag[0],
            )

            # Gate off -> PermissionError
            with self.assertRaises(PermissionError):
                mgr.start({"arm": "b601"})

            execute_flag[0] = True
            started = mgr.start({"arm": "b601"})
            self.assertTrue(started["ok"])
            self.assertEqual(started["mode"], "cartesian")
            sid = started["session_id"]

            # Second concurrent session refused
            with self.assertRaises(RuntimeError):
                mgr.start({"arm": "so101"})

            # Stream a frame to B601
            f1 = mgr.frame({"session_id": sid, "seq": 1, "q": [0.0, 0.1, -0.1, 0.0, 0.0, 0.9], "clutch": True})
            self.assertTrue(f1["edge_ok"])
            self.assertEqual(len(b_state.setpoints), 1)

            # Stop B601 -> now start SO-101
            stopped = mgr.stop()
            self.assertTrue(stopped["stopped"])
            self.assertEqual(b_state.stops, 1)

            started_s = mgr.start({"arm": "so101"})
            self.assertEqual(started_s["mode"], "joint")
            f2 = mgr.frame({
                "session_id": started_s["session_id"],
                "seq": 1,
                "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.8],
                "clutch": True,
            })
            self.assertTrue(f2["edge_ok"])
            self.assertEqual(len(s_state.setpoints), 1)
            mgr.stop()
            self.assertEqual(s_state.stops, 1)
        finally:
            b_srv.shutdown()
            b_srv.server_close()
            s_srv.shutdown()
            s_srv.server_close()


class TestWebRTCTeleopTransport(unittest.TestCase):
    def test_parse_ice_servers_defaults_csv_and_turn_json(self):
        import teleop_webrtc

        self.assertEqual(
            teleop_webrtc.parse_ice_servers(""),
            [{"urls": [teleop_webrtc.DEFAULT_STUN_URL]}],
        )
        self.assertEqual(
            teleop_webrtc.parse_ice_servers("stun:a.example:3478, stun:b.example:3478"),
            [{"urls": ["stun:a.example:3478", "stun:b.example:3478"]}],
        )
        turn = teleop_webrtc.parse_ice_servers(
            json.dumps([{"urls": "turns:t.example:5349", "username": "u", "credential": "p"}])
        )
        self.assertEqual(
            turn,
            [{"urls": ["turns:t.example:5349"], "username": "u", "credential": "p"}],
        )

    def test_select_ice_host_addresses_filters_apipa_and_virtual_switches(self):
        import teleop_webrtc

        raw = ["169.254.246.239", "192.168.50.243", "172.23.16.1", "127.0.0.1", "fe80::1", "2401:7400::1"]
        defaults = ["192.168.50.243", "2401:7400::1"]
        self.assertEqual(
            teleop_webrtc.select_ice_host_addresses(raw, default_ips=defaults),
            ["192.168.50.243", "2401:7400::1"],
        )
        self.assertEqual(
            teleop_webrtc.select_ice_host_addresses(raw, use_ipv6=False, default_ips=defaults),
            ["192.168.50.243"],
        )
        # Offline fallback: still drop APIPA, loopback, and link-local addresses.
        self.assertEqual(
            teleop_webrtc.select_ice_host_addresses(raw, default_ips=[]),
            ["192.168.50.243", "172.23.16.1", "2401:7400::1"],
        )
        self.assertEqual(
            teleop_webrtc.select_ice_host_addresses(raw, explicit_ips_raw="10.0.0.5, 169.254.1.2"),
            ["10.0.0.5"],
        )

    def test_latest_wins_forwarder_coalesces_backlog(self):
        import asyncio
        import teleop_webrtc

        seen_seqs: list[int] = []
        replies: list[dict] = []

        async def _run():
            gate = asyncio.Event()

            async def slow_forward(payload: dict):
                seen_seqs.append(payload["seq"])
                if payload["seq"] == 1:
                    await gate.wait()
                return 200, {"ok": True, "seq": payload["seq"], "state": "tracking"}

            fwd = teleop_webrtc.LatestWinsForwarder("sid1", slow_forward, replies.append)
            fwd.start()
            fwd.submit({"seq": 1, "q": [0.0] * 6})
            await asyncio.sleep(0.01)  # seq 1 is now in flight
            # Burst seq 2, 3, 4 while seq 1 is blocked -> 2 and 3 must coalesce into 4
            fwd.submit({"seq": 2, "q": [0.0] * 6})
            fwd.submit({"seq": 3, "q": [0.0] * 6})
            fwd.submit({"seq": 4, "q": [0.0] * 6})
            gate.set()
            await asyncio.sleep(0.03)
            await fwd.close()
            return fwd.coalesced_drops

        drops = asyncio.run(_run())
        self.assertEqual(seen_seqs, [1, 4])
        self.assertEqual(drops, 2)
        self.assertEqual([r["seq"] for r in replies], [1, 4])

    def test_webrtc_peer_routes_datachannel_frames_and_cleans_up(self):
        import asyncio
        import teleop_webrtc

        class _FakeEmitter:
            def __init__(self):
                self._handlers: dict[str, list] = {}

            def on(self, name: str):
                def _dec(fn):
                    self._handlers.setdefault(name, []).append(fn)
                    return fn
                return _dec

            def emit(self, name: str, *args):
                for fn in self._handlers.get(name, []):
                    fn(*args)

        class _FakeChannel(_FakeEmitter):
            def __init__(self, label: str = "teleop"):
                super().__init__()
                self.label = label
                self.readyState = "open"
                self.sent: list[dict] = []

            def send(self, text: str):
                self.sent.append(json.loads(text))

        class _FakePC(_FakeEmitter):
            def __init__(self):
                super().__init__()
                self.connectionState = "connected"
                self.closed = False

            async def close(self):
                self.closed = True
                self.connectionState = "closed"

        async def _run():
            pc = _FakePC()
            ch = _FakeChannel("teleop")
            junk_ch = _FakeChannel("unknown")
            closed_pids: list[str] = []

            async def forward(payload):
                return 200, {"ok": True, "seq": payload["seq"], "state": "tracking"}

            async def on_close(pid):
                closed_pids.append(pid)

            peer = teleop_webrtc.WebRTCTeleopPeer(pc, "pid_rtc", forward, on_close, handshake_timeout_s=0)
            pc.emit("datachannel", junk_ch)
            pc.emit("datachannel", ch)
            ch.emit("message", "x" * 5000)
            ch.emit("message", json.dumps({"seq": 7, "q": [0.0] * 6, "clutch": True}))
            await asyncio.sleep(0.03)
            ch.emit("message", json.dumps({"type": "stop"}))
            await asyncio.sleep(0.03)
            return ch.sent, closed_pids, pc.closed, peer

        sent, closed_pids, pc_closed, _peer = asyncio.run(_run())
        self.assertEqual(sent[0]["ok"], False)
        self.assertIn("too large", sent[0]["error"])
        self.assertEqual(sent[1], {"ok": True, "seq": 7, "state": "tracking"})
        self.assertEqual(closed_pids, ["pid_rtc"])
        self.assertTrue(pc_closed)


class TestBrowserWebSerialTeleopJS(unittest.TestCase):
    def test_feetech_packet_framing_parsing_and_calibration_in_node(self):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        teleop_js = (APP_DIR.parent / "web" / "teleop.js").resolve()
        script = f"""
        const assert = require('assert');
        const T = require({json.dumps(str(teleop_js))});

        // 1. Write torque_enable=0 packet for ID 1: FF FF 01 04 03 28 00 CF
        const w = T.buildWritePacket(1, T.ADDR_TORQUE_ENABLE, [0]);
        assert.deepStrictEqual(Array.from(w), [0xff, 0xff, 0x01, 0x04, 0x03, 0x28, 0x00, 0xcf]);

        // 2. Sync read present_position (addr 56, len 2) for IDs 1..6
        const sr = T.buildSyncReadPacket(T.ADDR_PRESENT_POSITION, 2, [1, 2, 3, 4, 5, 6]);
        assert.strictEqual(sr[0], 0xff);
        assert.strictEqual(sr[1], 0xff);
        assert.strictEqual(sr[2], 0xfe);
        assert.strictEqual(sr[4], 0x82);
        assert.strictEqual(sr[sr.length - 1], T.feetechChecksum(sr.subarray(0, sr.length - 1)));

        // 3. Parse two status replies with leading noise + trailing partial frame
        function makeStatus(id, pos) {{
          const lo = pos & 0xff, hi = (pos >> 8) & 0xff;
          const body = new Uint8Array([0xff, 0xff, id, 4, 0, lo, hi, 0]);
          body[7] = T.feetechChecksum(body.subarray(0, 7));
          return body;
        }}
        const p1 = makeStatus(1, 2047);
        const p2 = makeStatus(6, 3000);
        const stream = new Uint8Array([0x00, 0x12, ...p1, ...p2, 0xff, 0xff, 0x02]);
        const parsed = T.parseStatusPackets(stream);
        assert.strictEqual(parsed.packets.length, 2);
        assert.strictEqual(parsed.packets[0].id, 1);
        assert.strictEqual(parsed.packets[0].params[0] | (parsed.packets[0].params[1] << 8), 2047);
        assert.strictEqual(parsed.packets[1].id, 6);
        assert.strictEqual(parsed.packets[1].params[0] | (parsed.packets[1].params[1] << 8), 3000);
        assert.deepStrictEqual(Array.from(parsed.remaining), [0xff, 0xff, 0x02]);

        // 4. ticksToRadians with gripper calibration
        const q = T.ticksToRadians(
          {{ 1: 2047, 2: 2047 + 1024, 3: 2047 - 1024, 4: 2047, 5: 2047, 6: 3000 }},
          {{ gripper: {{ id: 6, range_min: 2000, range_max: 3000 }} }}
        );
        assert.strictEqual(q[0], 0);
        assert.ok(Math.abs(q[1] - Math.PI / 2) < 1e-4);
        assert.ok(Math.abs(q[2] + Math.PI / 2) < 1e-4);
        assert.strictEqual(q[5], 1.5);

        // 5. WebSerialFeetechBus._readPackets must reuse one in-flight read() across timeouts
        (async () => {{
          let readCalls = 0;
          let deliver = null;
          const fakePort = {{
            async open() {{}},
            async close() {{}},
            writable: {{ getWriter: () => ({{ async write() {{}}, releaseLock() {{}} }}) }},
            readable: {{
              getReader: () => ({{
                read() {{
                  readCalls += 1;
                  return new Promise((resolve) => {{ deliver = resolve; }});
                }},
                async cancel() {{}},
                releaseLock() {{}},
              }}),
            }},
          }};
          const bus = new T.WebSerialFeetechBus(fakePort, {{ ids: [1] }});
          await bus.port.open({{ baudRate: 1000000 }});
          bus._writer = fakePort.writable.getWriter();
          bus._reader = fakePort.readable.getReader();

          // First read times out with no bytes yet (starts read #1)
          const r1 = await bus._readPackets(1, 15);
          assert.strictEqual(r1.length, 0);
          assert.strictEqual(readCalls, 1);

          // Deliver reply for ID 1 while second _readPackets awaits the SAME read #1
          setTimeout(() => deliver({{ value: makeStatus(1, 2047), done: false }}), 5);
          const r2 = await bus._readPackets(1, 50);
          assert.strictEqual(r2.length, 1);
          assert.strictEqual(r2[0].id, 1);
          assert.strictEqual(readCalls, 1, 'must reuse single pending read() across timeouts');
          await bus.close();
          console.log('NODE_TELEOP_JS_OK');
        }})().catch((err) => {{ console.error(err); process.exit(1); }});
        """
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        self.assertIn("NODE_TELEOP_JS_OK", proc.stdout)


class TestTeleopHardeningRegressions(unittest.TestCase):
    def test_latest_wins_forwarder_keeps_higher_seq_on_out_of_order_udp(self):
        import asyncio
        import teleop_webrtc

        seen_seqs: list[int] = []

        async def _run():
            gate = asyncio.Event()

            async def slow_forward(payload: dict):
                seen_seqs.append(payload["seq"])
                if payload["seq"] == 1:
                    await gate.wait()
                return 200, {"ok": True, "seq": payload["seq"]}

            fwd = teleop_webrtc.LatestWinsForwarder("sid_ooo", slow_forward, lambda _r: None)
            fwd.start()
            fwd.submit({"seq": 1, "q": [0.0] * 6})
            await asyncio.sleep(0.01)
            # Newer seq 5 arrives first, then stale out-of-order seq 3 arrives
            fwd.submit({"seq": 5, "q": [0.0] * 6})
            fwd.submit({"seq": 3, "q": [0.0] * 6})
            gate.set()
            await asyncio.sleep(0.03)
            await fwd.close()

        asyncio.run(_run())
        self.assertEqual(seen_seqs, [1, 5])

    def test_manager_clears_session_on_edge_fault_or_409(self):
        b_state = _MockEdgeState("b601", [0.0, 1.0, 1.2, 0.2, 0.0, 0.0, 2.0])
        b_srv, b_url = _start_mock_edge(b_state)
        try:
            arms = {"b601": multi_arm.ArmSpec("b601", "b601", b_url)}
            mgr = teleop.TeleopManager(get_arms=lambda: arms, is_execute_enabled=lambda: True)
            started = mgr.start({"arm": "b601"})
            sid = started["session_id"]
            # Simulate edge aborting independently (e.g., motor fault)
            b_state.active = False
            res = mgr.frame({"session_id": sid, "seq": 1, "q": [0.0] * 6, "clutch": True})
            self.assertFalse(res["edge_ok"])
            self.assertFalse(mgr.status()["active"])
        finally:
            b_srv.shutdown()
            b_srv.server_close()

    def test_client_eeprom_auto_calibration_in_node(self):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        js_path = Path(__file__).resolve().parent.parent / "web" / "teleop.js"
        script = f"""
        const assert = require('assert');
        const T = require({json.dumps(str(js_path))});

        function makeReply(id, params) {{
          const body = new Uint8Array(params.length + 6);
          body[0] = 0xff; body[1] = 0xff; body[2] = id; body[3] = params.length + 2; body[4] = 0;
          for (let i = 0; i < params.length; i += 1) body[5 + i] = params[i] & 0xff;
          body[body.length - 1] = T.feetechChecksum(body.subarray(0, body.length - 1));
          return body;
        }}

        function mergeBytes(chunks) {{
          const total = chunks.reduce((n, r) => n + r.length, 0);
          const merged = new Uint8Array(total);
          let off = 0;
          for (const r of chunks) {{ merged.set(r, off); off += r.length; }}
          return merged;
        }}

        function makeFakePort(limitsById, gripTick, homingOffsetsById = {{}}) {{
          const queue = [];
          let waiter = null;
          const state = {{ closed: false }};
          const push = (bytes) => {{
            if (waiter) {{
              const w = waiter;
              waiter = null;
              w({{ value: bytes, done: false }});
            }} else {{
              queue.push(bytes);
            }}
          }};
          const port = {{
            state,
            async open() {{}},
            async close() {{ state.closed = true; }},
            writable: {{
              getWriter: () => ({{
                async write(pkt) {{
                  const id = pkt[2];
                  const inst = pkt[4];
                  if (inst === 0x03) {{
                    push(makeReply(id, []));
                  }} else if (inst === 0x82 && pkt[5] === T.ADDR_MIN_POSITION_LIMIT && pkt[6] === 4) {{
                    const replies = [];
                    for (let sid = 1; sid <= 6; sid += 1) {{
                      const lim = limitsById[sid];
                      if (!lim) continue;
                      replies.push(makeReply(sid, [
                        lim[0] & 0xff, (lim[0] >> 8) & 0xff,
                        lim[1] & 0xff, (lim[1] >> 8) & 0xff,
                      ]));
                    }}
                    if (replies.length) push(mergeBytes(replies));
                  }} else if (inst === 0x02 && pkt[5] === T.ADDR_MIN_POSITION_LIMIT && pkt[6] === 4) {{
                    const lim = limitsById[id];
                    if (lim) {{
                      push(makeReply(id, [
                        lim[0] & 0xff, (lim[0] >> 8) & 0xff,
                        lim[1] & 0xff, (lim[1] >> 8) & 0xff,
                      ]));
                    }}
                  }} else if (inst === 0x02 && pkt[5] === T.ADDR_HOMING_OFFSET && pkt[6] === 2) {{
                    const off = homingOffsetsById[id] || 0;
                    push(makeReply(id, [off & 0xff, (off >> 8) & 0xff]));
                  }} else if (inst === 0x82 && pkt[5] === T.ADDR_PRESENT_POSITION) {{
                    const replies = [];
                    for (let sid = 1; sid <= 6; sid += 1) {{
                      const pos = sid === 6 ? gripTick : 2047;
                      replies.push(makeReply(sid, [pos & 0xff, (pos >> 8) & 0xff]));
                    }}
                    push(mergeBytes(replies));
                  }}
                }},
                releaseLock() {{}},
              }}),
            }},
            readable: {{
              getReader: () => ({{
                read() {{
                  if (queue.length > 0) return Promise.resolve({{ value: queue.shift(), done: false }});
                  return new Promise((resolve) => {{ waiter = resolve; }});
                }},
                async cancel() {{
                  if (waiter) {{ const w = waiter; waiter = null; w({{ done: true }}); }}
                }},
                releaseLock() {{}},
              }}),
            }},
          }};
          return port;
        }}

        (async () => {{
          // 1. All 6 servos calibrated -> succeeds and maps gripper [2000..3000] to [0..1.5] rad
          const goodLimits = {{
            1: [800, 3300], 2: [900, 3200], 3: [950, 3150],
            4: [900, 3200], 5: [500, 3600], 6: [2000, 3000],
          }};
          const busCal = new T.WebSerialFeetechBus(makeFakePort(goodLimits, 2500));
          await busCal.open();
          assert.deepStrictEqual(busCal.calibration.gripper, {{ id: 6, range_min: 2000, range_max: 3000 }});
          const qCal = await busCal.readRadians();
          assert.strictEqual(qCal[0], 0);
          assert.strictEqual(qCal[5], 0.75);
          await busCal.close();

          // 2. Uncalibrated servo (ID 2 still factory 0..4095, ID 6 span too narrow) -> rejected & port closed
          const badLimits = {{
            1: [800, 3300], 2: [0, 4095], 3: [950, 3150],
            4: [900, 3200], 5: [500, 3600], 6: [2000, 2050],
          }};
          const badPort = makeFakePort(badLimits, 2047);
          const busBad = new T.WebSerialFeetechBus(badPort);
          let errMsg = '';
          try {{
            await busBad.open();
          }} catch (err) {{
            errMsg = String(err.message || err);
          }}
          assert.ok(errMsg.includes('uncalibrated') && errMsg.includes('2') && errMsg.includes('6'), 'unexpected error: ' + errMsg);
          assert.strictEqual(badPort.state.closed, true, 'serial port must be closed on rejection');

          // 3. LeRobot calibrated full-turn ID 5 (0..4095 + non-zero Homing_Offset) -> accepted
          const fullTurnLimits = {{
            1: [800, 3300], 2: [900, 3200], 3: [950, 3150],
            4: [900, 3200], 5: [0, 4095], 6: [2000, 3000],
          }};
          const busFullTurn = new T.WebSerialFeetechBus(makeFakePort(fullTurnLimits, 2500, {{ 5: 0x0962 }}));
          await busFullTurn.open();
          assert.deepStrictEqual(busFullTurn.calibration.wrist_roll, {{ id: 5, range_min: 0, range_max: 4095 }});
          await busFullTurn.close();

          // 4. Factory uncalibrated full-turn ID 5 (0..4095 + zero or -0 Homing_Offset) -> rejected
          for (const zeroOff of [0, 0x0800]) {{
            const uncalPort5 = makeFakePort(fullTurnLimits, 2047, {{ 5: zeroOff }});
            const busUncal5 = new T.WebSerialFeetechBus(uncalPort5);
            let err5 = '';
            try {{
              await busUncal5.open();
            }} catch (err) {{
              err5 = String(err.message || err);
            }}
            assert.ok(err5.includes('uncalibrated') && err5.includes('5'), 'expected uncalibrated ID 5 for offset ' + zeroOff + ', got: ' + err5);
            assert.strictEqual(uncalPort5.state.closed, true, 'serial port must be closed on ID 5 rejection');
          }}

          console.log('EEPROM_AUTO_CAL_OK');
        }})().catch((err) => {{ console.error(err); process.exit(1); }});
        """
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        self.assertIn("EEPROM_AUTO_CAL_OK", proc.stdout)

    def test_standalone_teleop_server_routes_auth_and_offer_lifecycle(self):
        import asyncio
        from unittest import mock
        from aiohttp.test_utils import TestClient, TestServer
        import teleop_server
        import teleop_video
        import teleop_webrtc

        s_state = _MockEdgeState("so101", [0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        s_srv, s_url = _start_mock_edge(s_state)

        async def _run():
            arms = {"so101": multi_arm.ArmSpec("so101", "so101", s_url)}
            app = teleop_server.create_app(
                token="teleop-secret",
                execute=True,
                arms=arms,
                default_video_source=teleop_video.VideoSourceSpec(mode="usb", usb_device="/dev/video0"),
            )
            stub_peers: dict[str, object] = {}

            class _StubPeer:
                def __init__(self, pid: str, forward_fn, on_close):
                    self.peer_id = pid
                    self._forward_fn = forward_fn
                    self._on_close = on_close
                    self._closed = False
                    self.events: list[dict] = []

                def send_event(self, payload: dict):
                    self.events.append(payload)

                async def close(self):
                    if self._closed:
                        return
                    self._closed = True
                    await self._on_close(self.peer_id)

            async def _fake_accept(offer_sdp, offer_type, peer_id, forward_fn, on_close, **kwargs):
                p = _StubPeer(peer_id, forward_fn, on_close)
                stub_peers[peer_id] = p
                return p, {"sdp": "v=0\r\n", "type": "answer"}

            async with TestClient(TestServer(app)) as client:
                # 1. Public health + static UI assets
                r_health = await client.get("/health")
                self.assertEqual(r_health.status, 200)
                h = await r_health.json()
                self.assertTrue(h["ok"])
                self.assertTrue(h["auth_required"])
                self.assertEqual(h["video"]["mode"], "usb")
                self.assertEqual([a["id"] for a in h["arms"]], ["so101"])

                for asset in ("/", "/teleop.js", "/webcodecs-player.js"):
                    r_a = await client.get(asset, headers={"Accept-Encoding": "gzip"})
                    self.assertEqual(r_a.status, 200, f"failed to fetch {asset}")
                    self.assertEqual(r_a.headers.get("Cache-Control"), "no-cache")
                    self.assertEqual(r_a.headers.get("Vary"), "Accept-Encoding")
                    self.assertEqual(r_a.headers.get("Content-Encoding"), "gzip")
                    etag = r_a.headers.get("ETag", "")
                    self.assertTrue(etag.startswith('W/"'), f"missing weak ETag for {asset}")
                    body_gz = await r_a.read()
                    self.assertTrue(body_gz, f"empty body for {asset}")

                    r_304 = await client.get(asset, headers={"If-None-Match": etag})
                    self.assertEqual(r_304.status, 304, f"expected 304 for {asset}")

                    r_raw = await client.get(asset, headers={"Accept-Encoding": "identity"})
                    self.assertEqual(r_raw.status, 200)
                    self.assertIsNone(r_raw.headers.get("Content-Encoding"))
                    self.assertEqual(await r_raw.read(), body_gz)

                # 2. Protected endpoints reject missing/wrong/query token
                r_unauth = await client.get("/teleop/status")
                self.assertEqual(r_unauth.status, 401)
                r_q = await client.get("/teleop/status?token=teleop-secret")
                self.assertEqual(r_q.status, 401)
                r_ice_unauth = await client.get("/teleop/ice")
                self.assertEqual(r_ice_unauth.status, 401)

                headers = {"X-Rebot-Token": "teleop-secret"}
                r_ice = await client.get("/teleop/ice", headers=headers)
                self.assertEqual(r_ice.status, 200)
                self.assertTrue((await r_ice.json())["ice_servers"])

                r_st = await client.get("/teleop/status", headers=headers)
                self.assertEqual(r_st.status, 200)
                self.assertFalse((await r_st.json())["active"])

                # 3. Invalid video_source rejected with 400
                r_bad_vid = await client.post(
                    "/teleop/webrtc/offer",
                    headers=headers,
                    json={"sdp": "v=0\r\n", "type": "offer", "video_source": "/etc/passwd"},
                )
                self.assertEqual(r_bad_vid.status, 400)
                self.assertFalse(s_state.active)

                # 4. Two viewers connect simultaneously WITHOUT claiming arm control
                with mock.patch.object(teleop_webrtc, "accept_webrtc_offer", side_effect=_fake_accept):
                    r_a = await client.post(
                        "/teleop/webrtc/offer",
                        headers=headers,
                        json={"sdp": "v=0\r\n", "type": "offer", "video_source": "none"},
                    )
                    self.assertEqual(r_a.status, 200)
                    peer_a_id = (await r_a.json())["peer_id"]

                    r_b = await client.post(
                        "/teleop/webrtc/offer",
                        headers=headers,
                        json={"sdp": "v=0\r\n", "type": "offer", "video_source": "none"},
                    )
                    self.assertEqual(r_b.status, 200)
                    peer_b_id = (await r_b.json())["peer_id"]

                self.assertFalse(s_state.active)
                h2 = await (await client.get("/health")).json()
                self.assertEqual(h2["viewers"], 2)

                # 5. Peer A claims exclusive control -> Peer B gets 409 & its frames get 403
                r_claim_a = await client.post(
                    "/teleop/start",
                    headers=headers,
                    json={"peer_id": peer_a_id, "arm": "so101"},
                )
                self.assertEqual(r_claim_a.status, 200)
                sid_a = (await r_claim_a.json())["session_id"]
                self.assertTrue(s_state.active)

                r_claim_b = await client.post(
                    "/teleop/start",
                    headers=headers,
                    json={"peer_id": peer_b_id, "arm": "so101"},
                )
                self.assertEqual(r_claim_b.status, 409)

                # Mismatched gripper (1.5 vs initial 0.5) must ease gently in aligning mode instead of snapping
                code_a_wait, reply_a_wait = await stub_peers[peer_a_id]._forward_fn(
                    {"seq": 1, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 1.5], "clutch": True}
                )
                self.assertEqual(code_a_wait, 200)
                self.assertEqual(reply_a_wait["state"], "aligning")
                self.assertLessEqual(abs(reply_a_wait["q_cmd"][5] - 0.5), 0.6 / 50.0 + 1e-5)

                # Disengage to reset filter, then engage with matched pose including gripper
                await stub_peers[peer_a_id]._forward_fn(
                    {"seq": 2, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.55], "clutch": False}
                )
                code_a, reply_a = await stub_peers[peer_a_id]._forward_fn(
                    {"seq": 3, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.55], "clutch": True}
                )
                self.assertEqual(code_a, 200)
                self.assertEqual(reply_a["state"], "tracking")
                self.assertGreater(reply_a["q_cmd"][5], 0.5)

                code_b, _ = await stub_peers[peer_b_id]._forward_fn(
                    {"seq": 1, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "clutch": True}
                )
                self.assertEqual(code_b, 403)

                # Wrong session_id returns 403 (never 500 or closing peer A); non-owner stop is a no-op
                r_wrong_sid = await client.post(
                    "/teleop/stop",
                    headers=headers,
                    json={"session_id": "wrong-sid"},
                )
                self.assertEqual(r_wrong_sid.status, 403)
                self.assertTrue(s_state.active)

                r_non_owner = await client.post(
                    "/teleop/stop",
                    headers=headers,
                    json={"peer_id": peer_b_id},
                )
                self.assertEqual(r_non_owner.status, 200)
                self.assertFalse((await r_non_owner.json())["stopped"])
                self.assertTrue(s_state.active)

                # 6. Peer A releases control -> video peers stay alive & Peer B immediately takes over
                r_rel_a = await client.post(
                    "/teleop/stop",
                    headers=headers,
                    json={"peer_id": peer_a_id, "session_id": sid_a},
                )
                self.assertEqual(r_rel_a.status, 200)
                self.assertTrue((await r_rel_a.json())["stopped"])
                self.assertFalse(s_state.active)
                self.assertFalse(stub_peers[peer_a_id]._closed)
                self.assertFalse(stub_peers[peer_b_id]._closed)

                r_claim_b2 = await client.post(
                    "/teleop/start",
                    headers=headers,
                    json={"peer_id": peer_b_id, "arm": "so101"},
                )
                self.assertEqual(r_claim_b2.status, 200)
                self.assertTrue(s_state.active)

                # Global emergency stop frees control from any client
                r_estop = await client.post(
                    "/teleop/stop",
                    headers=headers,
                    json={"emergency": True},
                )
                self.assertEqual(r_estop.status, 200)
                self.assertTrue((await r_estop.json())["stopped"])
                self.assertFalse(s_state.active)

        try:
            asyncio.run(_run())
        finally:
            s_srv.shutdown()
            s_srv.server_close()

    def test_start_uses_edge_initial_q_and_unreachable_edge_returns_502(self):
        import asyncio
        from aiohttp.test_utils import TestClient, TestServer
        import teleop_server
        import teleop_video

        pose_calls = 0

        def _fake_edge(spec, method, path, body=None, timeout=10.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "arm_kind": "so101", "initial_q": [0.1, 0.2, 0.0, 0.0, 0.0, 0.6]}
            if path == "/teleop/stop":
                return 200, {"ok": True, "stopping": True}
            raise AssertionError(f"unexpected edge call {method} {path}")

        def _fail_dump(_spec):
            nonlocal pose_calls
            pose_calls += 1
            raise AssertionError("GET /pose must not be called when /teleop/start returns initial_q")

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:1")}
        mgr = teleop.TeleopManager(
            get_arms=lambda: arms,
            is_execute_enabled=lambda: True,
            edge_request_fn=_fake_edge,
            dump_pose_fn=_fail_dump,
        )
        started = mgr.start({"arm": "so101"})
        self.assertEqual(pose_calls, 0)
        self.assertEqual(started["initial_q"], [0.1, 0.2, 0.0, 0.0, 0.0, 0.6])
        mgr.stop()

        async def _check_502():
            app = teleop_server.create_app(
                token="sec",
                execute=True,
                arms={"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:1")},
                default_video_source=teleop_video.VideoSourceSpec(mode="none"),
            )
            async with TestClient(TestServer(app)) as client:
                r = await client.post(
                    "/teleop/start",
                    headers={"X-Rebot-Token": "sec"},
                    json={"arm": "so101"},
                )
                self.assertEqual(r.status, 502)

        asyncio.run(_check_502())


class TestSafetyKernelInvariants(unittest.TestCase):
    """Automated invariants ensuring untrusted browser/network events cannot wedge or bypass safety."""

    def test_omitted_clutch_fails_closed(self):
        cfg = teleop.TeleopConfig(arm_id="so101", arm_kind="so101")
        sess = teleop.TeleopSession("s-fail-closed", cfg, np.zeros(6))
        reply = sess.process_frame({"seq": 1, "q": [0.5, 0.5, 0.5, 0.5, 0.5, 1.0]}, now_s=1.0)
        self.assertEqual(reply["state"], "disengaged")
        self.assertEqual(reply["q_cmd"], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_peer_disconnect_during_inflight_start_aborts_and_stops_edge(self):
        entered_edge_start = threading.Event()
        release_edge_start = threading.Event()
        edge_calls: list[str] = []

        def _slow_edge(_spec, _method, path, body=None, timeout=10.0):
            edge_calls.append(path)
            if path == "/teleop/start":
                entered_edge_start.set()
                release_edge_start.wait(timeout=3.0)
                return 200, {"ok": True, "arm_kind": "so101", "initial_q": [0.0] * 6}
            if path == "/teleop/stop":
                return 200, {"ok": True, "stopping": True}
            return 200, {"ok": True}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:1")}
        mgr = teleop.TeleopManager(
            get_arms=lambda: arms,
            is_execute_enabled=lambda: True,
            edge_request_fn=_slow_edge,
        )

        outcome: dict[str, object] = {}

        def _run_start():
            try:
                outcome["res"] = mgr.start({"arm": "so101"}, owner_peer_id="peer-A")
            except Exception as exc:  # noqa: BLE001
                outcome["err"] = exc

        t = threading.Thread(target=_run_start)
        t.start()
        self.assertTrue(entered_edge_start.wait(timeout=2.0))

        # Unrelated peer disconnecting must NOT abort peer-A's start.
        other_stop = mgr.stop(owner_peer_id="peer-B")
        self.assertFalse(other_stop["stopped"])

        # Owning peer disconnecting mid-start MUST abort and stop edge cleanly.
        owner_stop = mgr.stop(owner_peer_id="peer-A")
        self.assertTrue(owner_stop["stopped"])
        self.assertTrue(owner_stop.get("aborted_start"))
        release_edge_start.set()
        t.join(timeout=3.0)

        self.assertIsInstance(outcome.get("err"), RuntimeError)
        self.assertIn("/teleop/stop", edge_calls)
        self.assertIsNone(mgr.active_arm_id())
        self.assertFalse(mgr.status()["starting"])

    def test_edge_error_rolls_back_q_cmd_and_connection_error_releases_lease(self):
        mode = ["503"]

        def _flaky_edge(_spec, _method, path, body=None, timeout=10.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "arm_kind": "so101", "initial_q": [0.0] * 6}
            if path == "/teleop/setpoint":
                if mode[0] == "503":
                    return 503, {"ok": False, "error": "transient busy"}
                if mode[0] == "conn":
                    raise RuntimeError("unreachable") from OSError("network down")
                return 200, {"ok": True, "q_cmd": body["q"], "q_meas": body["q"]}
            return 200, {"ok": True}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:1")}
        mgr = teleop.TeleopManager(
            get_arms=lambda: arms,
            is_execute_enabled=lambda: True,
            edge_request_fn=_flaky_edge,
        )
        started = mgr.start({"arm": "so101"})
        sid = started["session_id"]

        # Direct API session (owner_peer_id=None) must reject frames omitting session_id.
        with self.assertRaises(PermissionError):
            mgr.frame({"seq": 1, "q": [0.1, 0.0, 0.0, 0.0, 0.0, 1.0], "clutch": True})

        # Transient 503 must roll back session.q_cmd so server never diverges from edge.
        r1 = mgr.frame({"session_id": sid, "seq": 1, "q": [0.1, 0.0, 0.0, 0.0, 0.0, 1.0], "clutch": True})
        self.assertFalse(r1["edge_ok"])
        self.assertEqual(mgr.status()["session"]["q_cmd"], [0.0] * 6)

        # Edge ConnectionError must immediately release the control lease.
        mode[0] = "conn"
        with self.assertRaises(ConnectionError):
            mgr.frame({"session_id": sid, "seq": 2, "q": [0.1, 0.0, 0.0, 0.0, 0.0, 1.0], "clutch": True})
        self.assertIsNone(mgr.active_arm_id())

    def test_idle_reaper_releases_frozen_operator_lease(self):
        stop_calls = []

        def _fake_edge(_spec, _method, path, body=None, timeout=10.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "arm_kind": "so101", "initial_q": [0.0] * 6}
            if path == "/teleop/stop":
                stop_calls.append(True)
                return 200, {"ok": True, "stopping": True}
            return 200, {"ok": True}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:1")}
        mgr = teleop.TeleopManager(
            get_arms=lambda: arms,
            is_execute_enabled=lambda: True,
            edge_request_fn=_fake_edge,
        )
        mgr.start({"arm": "so101"}, owner_peer_id="frozen-peer")
        t0 = mgr._session.last_rx_monotonic
        self.assertIsNone(mgr.reap_idle_session(now_s=t0 + 5.0))
        self.assertEqual(mgr.active_arm_id(), "so101")

        reaped = mgr.reap_idle_session(now_s=t0 + 15.0)
        self.assertIsNotNone(reaped)
        self.assertTrue(reaped["stopped"])
        self.assertIsNone(mgr.active_arm_id())
        self.assertEqual(len(stop_calls), 1)

    def test_server_policy_ignores_client_safety_overrides_caps_peers_and_guards_lan(self):
        import asyncio
        import os
        from aiohttp.test_utils import TestClient, TestServer
        import teleop_server
        import teleop_video

        seen_start_bodies: list[dict] = []

        def _fake_edge(_spec, _method, path, body=None, timeout=10.0):
            if path == "/teleop/start":
                seen_start_bodies.append(dict(body or {}))
                return 200, {"ok": True, "arm_kind": "so101", "initial_q": [0.0] * 6}
            return 200, {"ok": True, "stopping": True}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:1")}
        mgr = teleop.TeleopManager(
            get_arms=lambda: arms,
            is_execute_enabled=lambda: True,
            edge_request_fn=_fake_edge,
        )

        async def _run():
            app = teleop_server.create_app(
                token="sec",
                execute=True,
                arms=arms,
                manager=mgr,
                default_video_source=teleop_video.VideoSourceSpec(mode="none"),
                max_peers=1,
            )
            async with TestClient(TestServer(app)) as client:
                headers = {"X-Rebot-Token": "sec"}
                # Client attempts to loosen hz, watchdog_ms, pos_scale, and align_vel_rad_s -> must be ignored.
                r = await client.post(
                    "/teleop/start",
                    headers=headers,
                    json={"arm": "so101", "hz": 100, "watchdog_ms": 2000, "pos_scale": 3.0, "align_vel_rad_s": 5.0},
                )
                self.assertEqual(r.status, 200)
                body = await r.json()
                self.assertEqual(body["watchdog_ms"], teleop.DEFAULT_WATCHDOG_MS)
                self.assertEqual(seen_start_bodies[-1]["hz"], teleop.DEFAULT_HZ)
                self.assertEqual(seen_start_bodies[-1]["watchdog_ms"], teleop.DEFAULT_WATCHDOG_MS)
                self.assertEqual(mgr._session.config.align_vel_rad_s, teleop.DEFAULT_ALIGN_VEL_RAD_S)
                await client.post("/teleop/stop", headers=headers, json={"emergency": True})

                # Client attempting arbitrary RTSP SSRF on /teleop/webrtc/offer must get 400.
                r_ssrf = await client.post(
                    "/teleop/webrtc/offer",
                    headers=headers,
                    json={"sdp": "v=0", "type": "offer", "video_source": "rtsp://10.0.0.1:554/stream"},
                )
                self.assertEqual(r_ssrf.status, 400)

                # MAX_PEERS cap enforced with 503.
                app[teleop_server.APP_PEERS]["p1"] = object()
                r_cap = await client.post(
                    "/teleop/webrtc/offer",
                    headers=headers,
                    json={"sdp": "v=0", "type": "offer"},
                )
                self.assertEqual(r_cap.status, 503)
                app[teleop_server.APP_PEERS].clear()

        asyncio.run(_run())

        # Non-loopback REBOT_EXECUTE=1 without REBOT_TOKEN must be refused (exit code 2).
        with unittest.mock.patch.dict(os.environ, {"REBOT_EXECUTE": "1", "REBOT_TOKEN": "", "REBOT_ALLOW_NO_TOKEN": "0"}):
            rc = teleop_server.main(["--host", "0.0.0.0", "--port", "8444"])
            self.assertEqual(rc, 2)

        # Single-arm SO101_EDGE_URL without REBOT_EDGE_URL must NOT register a phantom b601 partner.
        with unittest.mock.patch.dict(
            os.environ,
            {"SO101_EDGE_URL": "http://192.168.1.50:8082", "REBOT_EDGE_URL": "", "REBOT_ARMS_JSON": ""},
            clear=False,
        ):
            app_single = teleop_server.create_app(
                token="sec",
                execute=True,
                default_video_source=teleop_video.VideoSourceSpec(mode="none"),
            )
            self.assertEqual(list(app_single[teleop_server.APP_ARMS_FN]().keys()), ["so101"])

    def test_usb_disconnect_during_claim_control_releases_lease_in_node(self):
        import subprocess

        js_path = APP_DIR.parent / "web" / "teleop.js"
        script = f"""
const assert = require('assert');
const T = require({json.dumps(str(js_path))});

(async () => {{
  const released = [];
  let triggerDisconnect = null;
  let resolveClaim = null;

  // Stub WebSerialFeetechBus.requestAndOpen to simulate a live port that disconnects mid-claimControl
  const origOpen = T.WebSerialFeetechBus.requestAndOpen;
  T.WebSerialFeetechBus.requestAndOpen = async () => ({{
    calibration: {{}},
    _closed: false,
    setDisconnectListener(fn) {{ triggerDisconnect = fn; }},
    async close() {{ this._closed = true; }},
    async readRadians() {{ return [0, 0, 0, 0, 0, 0]; }},
  }});

  const fakePeer = {{
    isOpen: () => true,
    claimControl: () => new Promise((resolve) => {{ resolveClaim = resolve; }}),
    releaseControl: async (opts) => {{ released.push(opts); }},
    sendPose: () => true,
  }};

  const startPromise = T.startLeaderControl({{ peer: fakePeer, arm: 'b601', hz: 50 }});
  // Yield so requestAndOpen finishes and claimControl is in flight
  await new Promise((r) => setTimeout(r, 10));
  assert.ok(triggerDisconnect, 'disconnect listener must be installed');
  assert.ok(resolveClaim, 'claimControl must be in flight');

  // Pull the USB cable BEFORE claimControl resolves
  triggerDisconnect();
  resolveClaim({{ sessionId: 'sid-leaked-check', arm: 'b601', mode: 'cartesian' }});

  let failed = false;
  try {{
    await startPromise;
  }} catch (err) {{
    failed = /disconnected/i.test(String(err.message));
  }}
  T.WebSerialFeetechBus.requestAndOpen = origOpen;
  assert.strictEqual(failed, true, 'startLeaderControl must reject when USB unplugged mid-claim');
  assert.ok(
    released.some((r) => r.sessionId === 'sid-leaked-check'),
    'must release newly claimed sessionId when USB unplugged mid-claim: ' + JSON.stringify(released)
  );
  console.log('USB_UNPLUG_MID_CLAIM_OK');
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
        proc = subprocess.run(
            ["node", "-e", script],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"node failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        self.assertIn("USB_UNPLUG_MID_CLAIM_OK", proc.stdout)

    def test_p0_velocity_ceiling_independent_of_hz(self):
        cfg_100 = teleop.TeleopConfig(arm_id="b601", arm_kind="b601", hz=100, max_step_rad=0.12)
        self.assertLessEqual(cfg_100.max_step_rad * 100.0, teleop.MAX_VEL_RAD_S + 1e-9)

    def test_p1_b601_post_ik_tip_min_z_guard_blocks_table_dip(self):
        q_seed = np.array([0.0, 1.0, 1.2, 0.2, 0.0, 0.0, 2.0])
        cfg = teleop.TeleopConfig(arm_id="b601", arm_kind="b601", min_z=0.50, max_step_rad=0.08)
        sess = teleop.TeleopSession("s_minz", cfg, initial_follower_q=q_seed)
        prev_tip_z, _ = sess._b601_z_margins(q_seed[:6])

        sess.config.min_z = prev_tip_z + 0.05
        sess.process_frame({"seq": 1, "q": [0.0, 0.2, -0.2, 0.0, 0.0, 0.6], "clutch": True}, now_s=1.0)
        q_lower = q_seed[:6].copy()
        q_lower[1] = max(0.0, q_lower[1] - 0.05)
        low_tip_z, _ = sess._b601_z_margins(q_lower)
        if low_tip_z >= prev_tip_z:
            q_lower[1] = min(3.14, q_seed[1] + 0.05)
            low_tip_z, _ = sess._b601_z_margins(q_lower)
        self.assertLess(low_tip_z, prev_tip_z)

        orig_ik = teleop.b601_ik.ik
        try:
            teleop.b601_ik.ik = lambda *_a, **_kw: (q_lower, {"pos_err": 0.03, "reason": "converged"})
            res = sess.process_frame({"seq": 2, "q": [0.0, 0.2, -0.2, 0.0, 0.0, 0.6], "clutch": True}, now_s=1.02)
        finally:
            teleop.b601_ik.ik = orig_ik

        self.assertEqual(res["state"], "collision_hold")
        self.assertIn("tip_z_m", res)
        self.assertLess(res["tip_z_m"], sess.config.min_z)

    def test_p1_partner_pose_unavailable_fails_closed_by_default(self):
        def _fake_edge(_spec, _method, path, body=None, timeout=10.0):
            return 200, {"ok": True, "arm_kind": "b601", "initial_q": [0.0, 1.0, 1.2, 0.2, 0.0, 0.0, 2.0]}

        def _fail_partner(_spec):
            raise ConnectionError("partner edge offline")

        arms = {
            "b601": multi_arm.ArmSpec("b601", "b601", "http://127.0.0.1:8081"),
            "so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082"),
        }
        mgr = teleop.TeleopManager(
            get_arms=lambda: arms,
            is_execute_enabled=lambda: True,
            edge_request_fn=_fake_edge,
            dump_pose_fn=_fail_partner,
        )
        with self.assertRaises(ConnectionError):
            mgr.start({"arm": "b601"})
        self.assertIsNone(mgr.active_arm_id())

        # Explicit opt-in succeeds and surfaces partner_collision_guard="unavailable"
        started = mgr.start({"arm": "b601", "allow_unverified_partner": True})
        self.assertEqual(started["partner_collision_guard"], "unavailable")
        self.assertEqual(mgr.status()["session"]["partner_collision_guard"], "unavailable")
        mgr.stop()

    def test_p1_self_collision_guard_real_kinematics_blocks_inward_fold_without_false_holds(self):
        # Normal extended poses on both B601 and SO-101 must have positive self-clearance.
        cfg_b = teleop.TeleopConfig(arm_id="b601", arm_kind="b601")
        sess_b = teleop.TeleopSession("s_self_b", cfg_b, initial_follower_q=np.array([0.0, 1.0, 1.2, 0.2, 0.0, 0.0, 2.0]))
        self.assertGreater(sess_b._self_collision_clearance(sess_b.q_cmd), 0.02)

        cfg_s = teleop.TeleopConfig(arm_id="so101", arm_kind="so101", max_step_rad=0.08)
        sess_s = teleop.TeleopSession("s_self_s", cfg_s, initial_follower_q=np.array([0.0, 0.3, -0.3, 0.2, 0.0, 0.6]))
        self.assertGreater(sess_s._self_collision_clearance(sess_s.q_cmd), 0.05)

        # Normal low-in-front-of-base poses must not false-trigger collision_hold when dipping downward.
        for q_low in (
            np.array([0.19, -1.00, 1.22, 1.20, -1.57, 0.0]),
            np.array([0.0, -0.7, 1.2, 1.1, 0.0, 0.0]),
        ):
            self.assertGreater(sess_s._self_collision_clearance(q_low), 0.01)

        # Folding SO-101 wrist tightly back into the shoulder must yield negative clearance and block during aligning.
        folded = np.array([0.0, -1.5, 1.6, 1.4, 0.0, 0.6])
        self.assertLess(sess_s._self_collision_clearance(folded), 0.0)
        sess_align = teleop.TeleopSession("s_align_col", cfg_s, initial_follower_q=folded)
        r_align_hold = sess_align.process_frame(
            {"seq": 1, "q": [0.0, -1.5, 1.6, 1.65, 0.0, 0.6], "clutch": True},
            now_s=1.0,
        )
        self.assertEqual(r_align_hold["state"], "collision_hold")
        self.assertLess(r_align_hold["self_clearance_m"], 0.0)

        # Once aligned in 1:1 matched SO-101 tracking, skip self-collision hold.
        sess_direct = teleop.TeleopSession("s_direct", cfg_s, initial_follower_q=folded)
        r_trk = sess_direct.process_frame(
            {"seq": 1, "q": [0.0, -1.5, 1.6, 1.45, 0.0, 0.6], "clutch": True},
            now_s=1.0,
        )
        self.assertEqual(r_trk["state"], "tracking")

    def test_p1_clutch_release_sends_immediate_hold_and_retries_on_transient_503(self):
        fail_next = {"status": None}
        sent_setpoints: list[dict] = []

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "initial_q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5]}
            if path == "/teleop/setpoint":
                if fail_next["status"] is not None:
                    return fail_next["status"], {"ok": False, "error": "transient busy"}
                sent_setpoints.append(dict(body or {}))
                return 200, {"ok": True, "q_meas": (body or {}).get("q", [0.0] * 6)}
            if path == "/teleop/stop":
                return 200, {"ok": True}
            return 404, {"ok": False}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:9999")}
        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge)
        start = mgr.start({"arm": "so101", "watchdog_ms": 250})
        sid = start["session_id"]

        # Engage clutch with matched pose including gripper.
        r1 = mgr.frame({"session_id": sid, "seq": 1, "q": [0.05, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": True})
        self.assertEqual(r1["state"], "tracking")
        self.assertTrue(r1["send_to_edge"])

        # Simulate transient 503 on the clutch release frame.
        fail_next["status"] = 503
        r_rel_fail = mgr.frame({"session_id": sid, "seq": 2, "q": [0.2, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": False})
        self.assertTrue(r_rel_fail.get("clutch_release_hold"))
        self.assertFalse(r_rel_fail["edge_ok"])

        # Clear transient fault -> next disengaged frame must immediately retry sending hold setpoint.
        fail_next["status"] = None
        r_rel_ok = mgr.frame({"session_id": sid, "seq": 3, "q": [0.2, 0.0, 0.0, 0.0, 0.0, 0.5], "clutch": False})
        self.assertEqual(r_rel_ok["state"], "disengaged")
        self.assertTrue(r_rel_ok["send_to_edge"])
        self.assertTrue(r_rel_ok["edge_ok"])
        self.assertEqual(r_rel_ok["q_cmd"], r1["q_cmd"])
        self.assertEqual(sent_setpoints[-1]["q"], r1["q_cmd"])
        mgr.stop(session_id=sid)

    def test_p1_seq_bounds_and_emergency_stop_fanout_when_untracked(self):
        cfg = teleop.TeleopConfig(arm_id="so101", arm_kind="so101")
        sess = teleop.TeleopSession(session_id="s-seq", config=cfg, initial_follower_q=np.zeros(6))
        with self.assertRaises(ValueError):
            sess.process_frame({"seq": -1, "q": [0.0] * 6, "clutch": False}, now_s=1.0)
        with self.assertRaises(ValueError):
            sess.process_frame({"seq": (1 << 63), "q": [0.0] * 6, "clutch": False}, now_s=1.0)
        ok_res = sess.process_frame({"seq": 1, "q": [0.0] * 6, "clutch": False}, now_s=1.0)
        self.assertFalse(ok_res["dropped"])

        stopped_arms: list[str] = []

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/stop":
                stopped_arms.append(spec.arm_id)
                return 200, {"ok": True, "stopping": True}
            return 404, {"ok": False}

        arms = {
            "b601": multi_arm.ArmSpec("b601", "b601", "http://127.0.0.1:8081"),
            "so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082"),
        }
        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge)
        noop = mgr.stop()
        self.assertFalse(noop["stopped"])
        self.assertEqual(stopped_arms, [])

        estop = mgr.stop(emergency=True)
        self.assertTrue(estop["stopped"])
        self.assertTrue(estop["emergency_fanout"])
        self.assertEqual(set(stopped_arms), {"b601", "so101"})

    def test_p1_teleop_server_refuses_silent_tls_downgrade(self):
        import teleop_server

        with self.assertRaises(ValueError):
            teleop_server._build_ssl_context("/tmp/only-cert.pem", "")
        with self.assertRaises(FileNotFoundError):
            teleop_server._build_ssl_context("/nonexistent/cert.pem", "/nonexistent/key.pem")
        rc = teleop_server.main([
            "--host", "127.0.0.1",
            "--cert", "/nonexistent/cert.pem",
            "--key", "/nonexistent/key.pem",
        ])
        self.assertEqual(rc, 2)

    def test_p1_estop_during_partner_pose_lookup_prevents_edge_start(self):
        in_dump = threading.Event()
        release_dump = threading.Event()
        edge_calls: list[tuple[str, str]] = []

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            edge_calls.append((spec.arm_id, path))
            if path == "/teleop/stop":
                return 200, {"ok": True}
            if path == "/teleop/start":
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            return 200, {"ok": True}

        def slow_dump(spec):
            in_dump.set()
            release_dump.wait(timeout=3.0)
            return {"q": [0.0] * 7}

        arms = {
            "b601": multi_arm.ArmSpec("b601", "b601", "http://127.0.0.1:8081"),
            "so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082"),
        }
        mgr = teleop.TeleopManager(
            lambda: arms, lambda: True, edge_request_fn=fake_edge, dump_pose_fn=slow_dump
        )
        start_err: list[Exception] = []

        def run_start():
            try:
                mgr.start({"arm": "so101", "watchdog_ms": 250})
            except Exception as exc:
                start_err.append(exc)

        t = threading.Thread(target=run_start)
        t.start()
        self.assertTrue(in_dump.wait(timeout=2.0))
        estop = mgr.stop(emergency=True)
        self.assertTrue(estop["stopped"])
        release_dump.set()
        t.join(timeout=3.0)

        self.assertEqual(len(start_err), 1)
        self.assertIn("aborted", str(start_err[0]).lower())
        # Must NEVER have called /teleop/start on edge after E-Stop.
        self.assertFalse(any(p == "/teleop/start" for _, p in edge_calls))

    def test_p1_emergency_stop_always_fans_out_even_after_session_error_clear(self):
        stop_calls: list[str] = []

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            if path == "/teleop/stop":
                stop_calls.append(spec.arm_id)
                return 200, {"ok": True}
            return 200, {"ok": True}

        arms = {
            "b601": multi_arm.ArmSpec("b601", "b601", "http://127.0.0.1:8081"),
            "so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082"),
        }
        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge)
        mgr.start({"arm": "so101", "allow_unverified_partner": True})
        res = mgr.stop(emergency=True)
        self.assertTrue(res["stopped"])
        self.assertTrue(res["emergency_fanout"])
        self.assertEqual(set(stop_calls), {"b601", "so101"})

    def test_p1_start_abort_cleanup_holds_lock_until_edge_stop_completes(self):
        in_start = threading.Event()
        release_start = threading.Event()
        in_abort_stop = threading.Event()
        release_abort_stop = threading.Event()
        second_start_err: list[Exception] = []

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                in_start.set()
                release_start.wait(timeout=3.0)
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            if path == "/teleop/stop":
                if not in_abort_stop.is_set() and release_start.is_set():
                    in_abort_stop.set()
                    release_abort_stop.wait(timeout=3.0)
                return 200, {"ok": True}
            return 200, {"ok": True}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082")}
        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge)
        first_err: list[Exception] = []

        def run_first():
            try:
                mgr.start({"arm": "so101"}, owner_peer_id="peer-a")
            except Exception as exc:
                first_err.append(exc)

        t1 = threading.Thread(target=run_first)
        t1.start()
        self.assertTrue(in_start.wait(timeout=2.0))
        # Abort start while /teleop/start is in flight.
        mgr.stop(emergency=False, owner_peer_id="peer-a")
        release_start.set()
        self.assertTrue(in_abort_stop.wait(timeout=2.0))
        # While Peer A's abort /teleop/stop is still running, Peer B must be refused.
        try:
            mgr.start({"arm": "so101"}, owner_peer_id="peer-b")
        except Exception as exc:
            second_start_err.append(exc)
        release_abort_stop.set()
        t1.join(timeout=3.0)

        self.assertEqual(len(first_err), 1)
        self.assertEqual(len(second_start_err), 1)
        self.assertIn("starting", str(second_start_err[0]).lower())

    def test_p1_frame_edge_errors_and_connection_error_send_best_effort_stop(self):
        stop_calls: list[str] = []
        mode = {"behavior": "503"}

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            if path == "/teleop/setpoint":
                if mode["behavior"] == "503":
                    return 503, {"ok": False, "error": "edge overloaded"}
                raise ConnectionError("edge unreachable")
            if path == "/teleop/stop":
                stop_calls.append(spec.arm_id)
                return 200, {"ok": True}
            return 200, {"ok": True}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082")}
        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge)
        sid = mgr.start({"arm": "so101"})["session_id"]
        for seq in range(1, teleop.MAX_CONSECUTIVE_EDGE_ERRORS + 1):
            r = mgr.frame({"session_id": sid, "seq": seq, "q": [0.02, 0.0, 0.0, 0.0, 0.0, 0.0], "clutch": True})
        self.assertTrue(r.get("session_released"))
        self.assertEqual(stop_calls, ["so101"])

        stop_calls.clear()
        mode["behavior"] = "conn"
        sid2 = mgr.start({"arm": "so101"})["session_id"]
        with self.assertRaises(ConnectionError):
            mgr.frame({"session_id": sid2, "seq": 1, "q": [0.02, 0.0, 0.0, 0.0, 0.0, 0.0], "clutch": True})
        self.assertIsNone(mgr._session)
        self.assertEqual(stop_calls, ["so101"])

    def test_p1_strict_bool_clutch_and_allow_unverified_partner(self):
        cfg = teleop.TeleopConfig(arm_id="so101", arm_kind="so101")
        sess = teleop.TeleopSession("s-bool", cfg, initial_follower_q=np.zeros(6))
        for seq, bad_clutch in enumerate(["false", "0", 1, [False], {"on": False}, None], start=1):
            r = sess.process_frame({"seq": seq, "q": [0.05, 0.0, 0.0, 0.0, 0.0, 0.0], "clutch": bad_clutch}, now_s=float(seq))
            self.assertEqual(r["state"], "disengaged", f"bad clutch {bad_clutch!r} must fail closed")
            self.assertEqual(r["q_cmd"], [0.0] * 6)

        arms = {
            "b601": multi_arm.ArmSpec("b601", "b601", "http://127.0.0.1:8081"),
            "so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082"),
        }
        mgr = teleop.TeleopManager(
            lambda: arms,
            lambda: True,
            edge_request_fn=lambda *a, **kw: (200, {"ok": True}),
            dump_pose_fn=lambda spec: (_ for _ in ()).throw(RuntimeError("partner down")),
        )
        with self.assertRaises(ConnectionError):
            mgr.start({"arm": "so101", "allow_unverified_partner": "false"})

    def test_p1_leader_q_bounds_and_nan_overflow_fail_closed(self):
        cfg = teleop.TeleopConfig(arm_id="so101", arm_kind="so101")
        with self.assertRaises(ValueError):
            teleop.TeleopSession("s-nan0", cfg, initial_follower_q=np.array([float("nan")] + [0.0] * 5))
        sess = teleop.TeleopSession("s-bounds", cfg, initial_follower_q=np.zeros(6))
        # Extreme finite angles (which previously overflowed OneEuroFilter to NaN) and bools must be rejected.
        for bad_q in (
            [1e308, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [True, 0.0, 0.0, 0.0, 0.0, 0.0],
            [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0],
        ):
            with self.assertRaises(ValueError):
                sess.process_frame({"seq": 1, "q": bad_q, "clutch": True}, now_s=1.0)
        # Non-finite partner_q must fail closed in inter-arm collision check.
        safe, clr = sess._check_inter_arm(np.zeros(6), [float("nan")] * 6)
        self.assertFalse(safe)
        self.assertEqual(clr, float("-inf"))
        # Non-finite points in capsule self-clearance must fail closed.
        self.assertEqual(
            teleop.TeleopSession._capsule_self_clearance([np.array([float("nan"), 0.0, 0.0]), np.zeros(3)], (0.03,)),
            float("-inf"),
        )

    def test_p1_frame_burst_edge_q_cmd_anchor_dropped_and_full_filter_rollback(self):
        cfg = teleop.TeleopConfig(arm_id="so101", arm_kind="so101", hz=50, max_step_rad=0.08)
        sess = teleop.TeleopSession("s-dt", cfg, initial_follower_q=np.array([0.0, 0.3, -0.3, 0.2, 0.0, 0.5]))
        # Engage at t=1.0
        r1 = sess.process_frame({"seq": 1, "q": [0.05, 0.3, -0.3, 0.2, 0.0, 0.5], "clutch": True}, now_s=1.0)
        self.assertEqual(r1["state"], "tracking")
        # Rapid 2 ms burst (1/10th of nominal 20 ms tick): step must be scaled by dt (~0.008 rad), not full 0.08 rad!
        r2 = sess.process_frame({"seq": 2, "q": [0.5, 0.3, -0.3, 0.2, 0.0, 0.5], "clutch": True}, now_s=1.002)
        self.assertLessEqual(abs(r2["q_cmd"][0] - r1["q_cmd"][0]), 0.012)

        # Full rollback on edge 503 during clutch True->False must NOT restore matched=True,
        # and edge_resp["dropped"]=True must roll back q_cmd and filter state completely.
        edge_mode = {"status": 200, "dropped": False, "edge_q_cmd": None}

        def fake_edge(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "initial_q": [0.0, 0.3, -0.3, 0.2, 0.0, 0.5]}
            if path == "/teleop/setpoint":
                if edge_mode["status"] != 200:
                    return edge_mode["status"], {"ok": False, "error": "busy"}
                if edge_mode["dropped"]:
                    return 200, {"ok": True, "dropped": True}
                q_echo = edge_mode["edge_q_cmd"] or list((body or {}).get("q", [0.0] * 6))
                return 200, {"ok": True, "q_cmd": q_echo, "q_meas": q_echo}
            return 200, {"ok": True}

        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082")}
        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge)
        sid = mgr.start({"arm": "so101", "hz": 50})["session_id"]
        # Match and track with edge lagging behind at q[0] = 0.02
        edge_mode["edge_q_cmd"] = [0.02, 0.3, -0.3, 0.2, 0.0, 0.5]
        mgr.frame({"session_id": sid, "seq": 1, "q": [0.05, 0.3, -0.3, 0.2, 0.0, 0.5], "clutch": True})
        # Dropped frame must roll back q_cmd & filter state
        q_before_drop = list(mgr._session.q_cmd)
        filt_before_drop = mgr._session.filter.snapshot()
        edge_mode["dropped"] = True
        r_drop = mgr.frame({"session_id": sid, "seq": 2, "q": [0.15, 0.3, -0.3, 0.2, 0.0, 0.5], "clutch": True})
        self.assertTrue(r_drop.get("dropped"))
        self.assertEqual(list(mgr._session.q_cmd), q_before_drop)
        self.assertTrue(np.allclose(mgr._session.filter._x_prev, filt_before_drop[0]))

        # Clutch release with transient 503 must anchor to edge_q_cmd and NOT leave matched=True
        edge_mode["dropped"] = False
        edge_mode["status"] = 503
        r_rel_fail = mgr.frame({"session_id": sid, "seq": 3, "q": [0.8, 0.3, -0.3, 0.2, 0.0, 0.5], "clutch": False})
        self.assertFalse(r_rel_fail["edge_ok"])
        self.assertFalse(mgr._session.matched)
        self.assertTrue(mgr._session._hold_resend_pending)
        # Re-engaging with moved leader (0.8 rad away) must enter aligning, not jump straight to tracking!
        edge_mode["status"] = 200
        edge_mode["edge_q_cmd"] = None
        r_re = mgr.frame({"session_id": sid, "seq": 4, "q": [0.8, 0.3, -0.3, 0.2, 0.0, 0.5], "clutch": True})
        self.assertEqual(r_re["state"], "aligning")
        mgr.stop(session_id=sid)

    def test_p1_so101_teleop_worktop_min_z_guard_blocks_dip_and_allows_lift(self):
        # Start near low pose where dipping q[1] further pushes tip below worktop min_z=0.05.
        q_low = np.array([0.0, 1.30, 0.0, 0.0, 0.0, 0.5])
        tip_z_low, _ = teleop.TeleopSession._so101_z_margins(q_low[:5])
        self.assertLess(tip_z_low, 0.05)

        cfg = teleop.TeleopConfig(arm_id="so101", arm_kind="so101", min_z=0.05, max_step_rad=0.08)
        sess_dip = teleop.TeleopSession("s-floor-dip", cfg, initial_follower_q=q_low)
        # Moving further downward (q[1] -> 1.40) must trigger collision_hold.
        r_dip = sess_dip.process_frame({"seq": 1, "q": [0.0, 1.40, 0.0, 0.0, 0.0, 0.5], "clutch": True}, now_s=1.0)
        self.assertEqual(r_dip["state"], "collision_hold")
        self.assertIn("tip_z_m", r_dip)

        # Moving upward (q[1] -> 1.22) must be allowed to recover above the worktop.
        sess_lift = teleop.TeleopSession("s-floor-lift", cfg, initial_follower_q=q_low)
        r_lift = sess_lift.process_frame({"seq": 1, "q": [0.0, 1.22, 0.0, 0.0, 0.0, 0.5], "clutch": True}, now_s=1.0)
        self.assertEqual(r_lift["state"], "tracking")

    def test_p1_browser_estop_and_connect_gates(self):
        import subprocess

        repo_root = Path(__file__).resolve().parents[3]
        idx_path = repo_root / "apps" / "teleop" / "web" / "index.html"
        idx_src = idx_path.read_text(encoding="utf-8")
        self.assertIn('ev.code === "Escape" || ev.key === "Escape"', idx_src)
        self.assertIn("{ capture: true }", idx_src)
        self.assertIn('window.addEventListener("contextmenu", disengageTracking)', idx_src)
        self.assertIn('document.visibilityState === "visible" && document.hasFocus()', idx_src)
        self.assertIn("const gen = controlGen;", idx_src)

        node_script = r"""
const { startLeaderControl, WebSerialFeetechBus } = require('./apps/teleop/web/teleop.js');

(async () => {
  let released = [];
  let closed = 0;
  let claimCalls = 0;

  // 1. E-Stop during in-flight stop() teardown must STILL invoke releaseControl({ emergency: true }).
  WebSerialFeetechBus.requestAndOpen = async () => ({
    setDisconnectListener() {},
    readPositionsRad: async () => [0, 0, 0, 0, 0, 0],
    close: async () => {
      closed += 1;
      await new Promise((r) => setTimeout(r, 40));
    },
  });

  const peer1 = {
    peerId: 'p1',
    isOpen: () => true,
    claimControl: async () => ({ ok: true, session_id: 's1', arm: 'so101', mode: 'joint' }),
    releaseControl: async (opts) => { released.push(opts); return { ok: true, status: 200 }; },
    sendPose: () => true,
  };
  const ctrl = await startLeaderControl({ peer: peer1, arm: 'so101' });
  const pNorm = ctrl.stop({ emergency: false, notifyServer: false });
  const pEstop = ctrl.stop({ emergency: true, notifyServer: true });
  await Promise.all([pNorm, pEstop]);
  if (!released.some((r) => r.emergency === true)) {
    throw new Error('E-Stop during teardown was swallowed');
  }

  // 2. Peer disconnect / cancel during requestAndOpen must NEVER call claimControl.
  let canceled = false;
  WebSerialFeetechBus.requestAndOpen = async () => {
    canceled = true;
    return {
      setDisconnectListener() {},
      readPositionsRad: async () => [0, 0, 0, 0, 0, 0],
      close: async () => { closed += 1; },
    };
  };
  const peer2 = {
    peerId: 'p2',
    isOpen: () => true,
    claimControl: async () => { claimCalls += 1; return { ok: true, session_id: 's2' }; },
    releaseControl: async () => ({ ok: true }),
    sendPose: () => true,
  };
  let failed = false;
  try {
    await startLeaderControl({ peer: peer2, arm: 'so101', isCancelled: () => canceled });
  } catch {
    failed = true;
  }
  if (!failed || claimCalls !== 0) {
    throw new Error('requestAndOpen cancel did not prevent claimControl');
  }
  console.log('OK');
})().catch((err) => { console.error(err); process.exit(1); });
"""
        proc = subprocess.run(
            ["node", "-e", node_script],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)

    def test_r2_p1_protocol_error_rollback_and_estop_failure_surfacing(self):
        import http.client
        import subprocess

        # 1. Non-ConnectionError transport/protocol failures (IncompleteRead, JSONDecodeError, non-dict)
        #    in frame() must roll back session state, clear active session, send /teleop/stop, and raise ConnectionError.
        for label, err_fn in (
            ("incomplete_read", lambda: (_ for _ in ()).throw(http.client.IncompleteRead(b""))),
            ("json_decode", lambda: (_ for _ in ()).throw(json.JSONDecodeError("bad", "", 0))),
            ("non_dict", lambda: (200, ["not-a-dict"])),
        ):
            stops: list[str] = []

            def fake_edge(spec, method, path, body=None, timeout=5.0, _fn=err_fn, _stops=stops):
                if path == "/teleop/start":
                    return 200, {"ok": True, "initial_q": [0.0] * 6}
                if path == "/teleop/setpoint":
                    return _fn()
                if path == "/teleop/stop":
                    _stops.append(spec.arm_id)
                    return 200, {"ok": True}
                return 200, {"ok": True}

            arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082")}
            mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge)
            sid = mgr.start({"arm": "so101"})["session_id"]
            sess = mgr._session
            with self.assertRaises(ConnectionError, msg=f"{label} must normalize to ConnectionError"):
                mgr.frame({"session_id": sid, "seq": 1, "q": [0.05, 0.0, 0.0, 0.0, 0.0, 0.0], "clutch": True})
            self.assertIsNone(mgr._session, f"{label} must release active session")
            self.assertEqual(list(sess.q_cmd), [0.0] * 6, f"{label} must roll back speculative q_cmd")
            self.assertEqual(stops, ["so101"], f"{label} must issue best-effort /teleop/stop")

        # 2. Verify teleop_server.py and index.html surface emergency_stop_failed and guard autoEngagePending.
        repo_root = Path(__file__).resolve().parents[3]
        srv_src = (repo_root / "apps" / "teleop" / "app" / "teleop_server.py").read_text(encoding="utf-8")
        self.assertIn('reason="emergency_stop_failed"', srv_src)
        idx_src = (repo_root / "apps" / "teleop" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('msg.reason === "emergency_stop_failed"', idx_src)
        self.assertIn("!hasEstopFailedBanner()", idx_src)
        self.assertIn("!videoStalled && isVideoBlocked() && document.visibilityState === \"visible\" && document.hasFocus()", idx_src)
        self.assertIn("err && err.estopFailed", idx_src)

        # 3. Verify teleop.js attaches err.estopFailed when cancel-during-start emergency stop fails.
        node_script = r"""
const { startLeaderControl, WebSerialFeetechBus } = require('./apps/teleop/web/teleop.js');
(async () => {
  let canceled = false;
  WebSerialFeetechBus.requestAndOpen = async () => ({
    setDisconnectListener() {},
    readPositionsRad: async () => [0, 0, 0, 0, 0, 0],
    close: async () => {},
  });
  const peer = {
    peerId: 'p-cancel',
    isOpen: () => true,
    claimControl: async () => { canceled = true; return { ok: true, session_id: 's-cancel', arm: 'so101' }; },
    releaseControl: async () => ({ ok: false, status: 401, error: 'HTTP 401' }),
    sendPose: () => true,
  };
  let caught = null;
  try {
    await startLeaderControl({ peer, arm: 'so101', isCancelled: () => canceled });
  } catch (e) {
    caught = e;
  }
  if (!caught || !caught.estopFailed || !String(caught.estopError).includes('401')) {
    throw new Error('expected estopFailed=true with 401 error');
  }
  console.log('OK');
})().catch((e) => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(["node", "-e", node_script], cwd=str(repo_root), capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)

    def test_r3_p1_stop_502_serialization_shutdown_and_ui_failure_visibility(self):
        import asyncio
        import threading
        import time
        import teleop_server
        import teleop_video
        from aiohttp.test_utils import TestClient, TestServer

        arms = {
            "so101": multi_arm.ArmSpec(
                arm_id="so101", kind="so101", edge_url="http://127.0.0.1:18082",
                edge_token="tok", base_pose=(0.0, 0.0, 0.0, 0.0),
            ),
        }

        # 1. POST /teleop/stop returns HTTP 502 + ok:false when edge stop fails (normal & emergency),
        #    and _on_shutdown fans out emergency=True even when no session is tracked.
        stop_calls: list[str] = []

        def fake_edge_fail_stop(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            if path == "/teleop/stop":
                stop_calls.append(spec.arm_id)
                return 500, {"ok": False, "error": "motor disable failed"}
            return 200, {"ok": True}

        async def _run_http():
            mgr = teleop.TeleopManager(
                lambda: arms,
                lambda: True,
                edge_request_fn=fake_edge_fail_stop,
            )
            app = teleop_server.create_app(
                token="sec",
                execute=True,
                arms=arms,
                manager=mgr,
                default_video_source=teleop_video.VideoSourceSpec(mode="none"),
            )
            async with TestClient(TestServer(app)) as client:
                headers = {"X-Rebot-Token": "sec"}
                r_start = await client.post("/teleop/start", headers=headers, json={"arm": "so101"})
                self.assertEqual(r_start.status, 200)
                sid = (await r_start.json())["session_id"]

                # Normal stop fails on edge -> 502 + ok=False
                r_stop = await client.post("/teleop/stop", headers=headers, json={"session_id": sid})
                self.assertEqual(r_stop.status, 502)
                b_stop = await r_stop.json()
                self.assertFalse(b_stop["ok"])
                self.assertFalse(b_stop["edge_ok"])

                # Emergency stop fails on edge -> 502 + ok=False
                r_estop = await client.post("/teleop/stop", headers=headers, json={"emergency": True})
                self.assertEqual(r_estop.status, 502)
                b_estop = await r_estop.json()
                self.assertFalse(b_estop["ok"])
                self.assertFalse(b_estop["edge_ok"])

                # _on_shutdown must call emergency=True even with no active session
                before = len(stop_calls)
                await teleop_server._on_shutdown(app)
                self.assertGreater(len(stop_calls), before)

        asyncio.run(_run_http())

        # 2. TeleopManager.start() must serialize behind _frame_lock so an in-flight setpoint
        #    from a stopped session completes BEFORE the new /teleop/start reaches the edge.
        order: list[str] = []
        setpoint_entered = threading.Event()
        release_setpoint = threading.Event()

        def fake_edge_ordered(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                order.append("start")
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            if path == "/teleop/setpoint":
                order.append("setpoint_enter")
                setpoint_entered.set()
                release_setpoint.wait(timeout=3.0)
                order.append("setpoint_exit")
                return 200, {"ok": True}
            if path == "/teleop/stop":
                order.append("stop")
                return 200, {"ok": True, "stopping": True}
            return 200, {"ok": True}

        mgr2 = teleop.TeleopManager(
            lambda: arms,
            lambda: True,
            edge_request_fn=fake_edge_ordered,
        )
        s1 = mgr2.start({"arm": "so101"})
        t_frame = threading.Thread(
            target=lambda: mgr2.frame({
                "session_id": s1["session_id"],
                "seq": 1,
                "clutch": True,
                "q": [0.0] * 6,
            })
        )
        t_frame.start()
        self.assertTrue(setpoint_entered.wait(timeout=2.0))

        # Stop session 1 while setpoint is still in flight; then start session 2.
        mgr2.stop(s1["session_id"])
        t_start2 = threading.Thread(target=lambda: mgr2.start({"arm": "so101"}))
        t_start2.start()
        time.sleep(0.05)
        # Session 2 MUST NOT have sent /teleop/start while session 1's setpoint is still in flight.
        self.assertEqual(order.count("start"), 1)
        release_setpoint.set()
        t_frame.join(timeout=2.0)
        t_start2.join(timeout=2.0)
        self.assertEqual(order.count("start"), 2)
        self.assertLess(order.index("setpoint_exit"), len(order) - 1)
        mgr2.stop(emergency=True)

        # 3. Verify teleop.js gates UDP stop on emergency=true and index.html surfaces non-emergency failures.
        repo_root = Path(__file__).resolve().parents[3]
        js_src = (repo_root / "apps" / "teleop" / "web" / "teleop.js").read_text(encoding="utf-8")
        self.assertIn('if (emergency && channel.readyState === "open")', js_src)
        idx_src = (repo_root / "apps" / "teleop" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('setStatus("Disconnecting leader...", "warn")', idx_src)
        self.assertIn('if (!hasEstopFailedBanner()) setStatus("idle");', idx_src)

    def test_r4_p1_watchdog_dropout_reanchor_abort_stop_502_origin_csrf_and_banner(self):
        import asyncio
        from aiohttp.test_utils import TestClient, TestServer
        import teleop_server

        # 1. Watchdog dropout gap (> watchdog_ms) while tracking MUST force a re-anchored
        #    watchdog_hold without surging toward the displaced leader pose (both SO-101 & B601).
        cfg_so = teleop.TeleopConfig(arm_id="so101", arm_kind="so101", hz=50, watchdog_ms=300)
        sess_so = teleop.TeleopSession("s-wd-so", cfg_so, [0.0] * 6)
        r0 = sess_so.process_frame({"seq": 1, "clutch": True, "q": [0.0] * 6}, now_s=10.0)
        self.assertEqual(r0["state"], "tracking")
        self.assertTrue(sess_so.matched)
        sess_so._last_edge_q_cmd = sess_so.q_cmd.copy()
        # Simulate 500 ms dropout (> 300 ms watchdog) while leader shifts 0.4 rad.
        r1 = sess_so.process_frame({"seq": 2, "clutch": True, "q": [0.4, 0.0, 0.0, 0.0, 0.0, 0.0]}, now_s=10.5)
        self.assertEqual(r1["state"], "watchdog_hold")
        self.assertTrue(r1.get("watchdog_tripped"))
        self.assertFalse(sess_so.matched)
        self.assertFalse(sess_so.clutch_active)
        self.assertEqual(r1["q_cmd"][0], 0.0, "must hold at pre-dropout q_cmd on recovery tick")

        # 2. TeleopManager.start() abort/rollback when edge /teleop/stop fails MUST raise EdgeStopError,
        #    and handle_teleop_start MUST return HTTP 502 + broadcast stop_failed.
        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082")}
        start_entered = threading.Event()
        release_start = threading.Event()

        def fake_edge_abort_fail(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                start_entered.set()
                release_start.wait(timeout=3.0)
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            if path == "/teleop/stop":
                return 500, {"ok": False, "error": "servo bus wedged"}
            return 200, {"ok": True}

        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge_abort_fail)
        events: list[dict] = []

        class _FakePeer:
            def send_event(self, ev):
                events.append(ev)

        import teleop_video

        async def _run_http():
            app = teleop_server.create_app(
                token="",
                execute=True,
                arms=arms,
                manager=mgr,
                default_video_source=teleop_video.VideoSourceSpec(mode="none"),
            )
            app[teleop_server.APP_PEERS]["p1"] = _FakePeer()
            async with TestClient(TestServer(app)) as client:
                # 3. Cross-origin POST CSRF must be rejected with 403 even when token == ""
                r_csrf_start = await client.post(
                    "/teleop/start",
                    data='{"arm":"so101"}',
                    headers={"Content-Type": "text/plain", "Origin": "https://evil.example"},
                )
                self.assertEqual(r_csrf_start.status, 403)
                r_csrf_null = await client.post(
                    "/teleop/stop",
                    data="{}",
                    headers={"Content-Type": "text/plain", "Origin": "null"},
                )
                self.assertEqual(r_csrf_null.status, 403)

                # Same-origin POST with matching host+port is allowed.
                same_origin = f"http://{client.host}:{client.port}"
                start_task = asyncio.create_task(
                    client.post(
                        "/teleop/start",
                        json={"arm": "so101", "peer_id": "p1"},
                        headers={"Origin": same_origin},
                    )
                )
                await asyncio.to_thread(start_entered.wait, 2.0)
                # Abort in-flight start via owner stop (can_abort_start bumps _start_gen).
                mgr.stop(owner_peer_id="p1")
                release_start.set()
                resp = await start_task
                self.assertEqual(resp.status, 502)
                data = await resp.json()
                self.assertFalse(data["ok"])
                self.assertIs(data.get("edge_ok"), False)
                self.assertTrue(any(e.get("reason") == "stop_failed" for e in events))

        asyncio.run(_run_http())

        # 4. Verify index.html guards onClose and pollHealth against erasing E-Stop failure banner.
        repo_root = Path(__file__).resolve().parents[3]
        idx_src = (repo_root / "apps" / "teleop" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('if (!hasEstopFailedBanner()) {\n            hudState.textContent = "state: idle";', idx_src)
        self.assertIn('if (!h.execute && !activeControl && !activePeer && !hasEstopFailedBanner())', idx_src)

    def test_r5_p1_start_disconnect_502_and_client_stop_failure_propagation(self):
        import asyncio
        import subprocess
        from aiohttp.test_utils import TestClient, TestServer
        import teleop_server
        import teleop_video

        # 1. Owning peer disconnects right as manager.start() commits AND rollback edge /teleop/stop
        #    fails -> handle_teleop_start MUST return HTTP 502 with edge_ok: False.
        arms = {"so101": multi_arm.ArmSpec("so101", "so101", "http://127.0.0.1:8082")}
        start_entered = threading.Event()
        release_start = threading.Event()

        def fake_edge_disc_fail(spec, method, path, body=None, timeout=5.0):
            if path == "/teleop/start":
                start_entered.set()
                release_start.wait(timeout=3.0)
                return 200, {"ok": True, "initial_q": [0.0] * 6}
            if path == "/teleop/stop":
                return 500, {"ok": False, "error": "edge wedged"}
            return 200, {"ok": True}

        mgr = teleop.TeleopManager(lambda: arms, lambda: True, edge_request_fn=fake_edge_disc_fail)

        class _FakePeer:
            def send_event(self, ev):
                pass

        async def _run_http():
            app = teleop_server.create_app(
                token="",
                execute=True,
                arms=arms,
                manager=mgr,
                default_video_source=teleop_video.VideoSourceSpec(mode="none"),
            )
            app[teleop_server.APP_PEERS]["p1"] = _FakePeer()
            async with TestClient(TestServer(app)) as client:
                task = asyncio.create_task(client.post("/teleop/start", json={"arm": "so101", "peer_id": "p1"}))
                await asyncio.to_thread(start_entered.wait, 2.0)
                # Peer disconnects right as start finishes (without aborting via mgr.stop yet)
                app[teleop_server.APP_PEERS].pop("p1", None)
                release_start.set()
                resp = await task
                self.assertEqual(resp.status, 502)
                doc = await resp.json()
                self.assertFalse(doc["ok"])
                self.assertIs(doc.get("edge_ok"), False)

        asyncio.run(_run_http())

        # 2. JS: non-cancel start rollback failure tags err.estopFailed, and automatic
        #    USB-disconnect stop passes releaseResult={ok:false} to onStop(releaseResult).
        repo_root = Path(__file__).resolve().parents[3]
        node_script = r"""
const { startLeaderControl, WebSerialFeetechBus } = require('./apps/teleop/web/teleop.js');
(async () => {
  // 2a. Peer closes during claimControl (wasCanceled === false) & rollback stop fails -> err.estopFailed === true
  let open = true;
  WebSerialFeetechBus.requestAndOpen = async () => ({
    setDisconnectListener() {},
    readRadians: async () => [0, 0, 0, 0, 0, 0],
    close: async () => {},
  });
  const peerA = {
    peerId: 'pa',
    isOpen: () => open,
    claimControl: async () => { open = false; return { sessionId: 'sa', arm: 'so101', mode: 'joint' }; },
    releaseControl: async () => ({ ok: false, status: 502, error: 'edge stop failed' }),
    sendPose: () => true,
  };
  let caughtA = null;
  try {
    await startLeaderControl({ peer: peerA, arm: 'so101', isCancelled: () => false });
  } catch (e) {
    caughtA = e;
  }
  if (!caughtA || caughtA.estopFailed !== true) {
    throw new Error('non-cancel rollback stop failure did not set err.estopFailed=true');
  }

  // 2b. Leader USB disconnect triggers stop() and passes failed releaseResult to onStop(releaseResult)
  let discCb = null;
  WebSerialFeetechBus.requestAndOpen = async () => ({
    setDisconnectListener(fn) { discCb = fn; },
    readRadians: async () => [0, 0, 0, 0, 0, 0],
    close: async () => {},
  });
  const peerB = {
    peerId: 'pb',
    isOpen: () => true,
    claimControl: async () => ({ sessionId: 'sb', arm: 'so101', mode: 'joint' }),
    releaseControl: async () => ({ ok: false, status: 502, error: 'usb disconnect edge fail' }),
    sendPose: () => true,
  };
  let stopArg = null;
  await startLeaderControl({
    peer: peerB,
    arm: 'so101',
    onError: () => {},
    onStop: (res) => { stopArg = res; },
  });
  discCb();
  await new Promise((r) => setTimeout(r, 30));
  if (!stopArg || stopArg.ok !== false) {
    throw new Error('onStop did not receive failed releaseResult: ' + JSON.stringify(stopArg));
  }
  console.log('OK');
})().catch((err) => { console.error(err); process.exit(1); });
"""
        proc = subprocess.run(
            ["node", "-e", node_script],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)

        # 3. Verify claimControl tags edge_ok === false and index.html onStop surfaces showEstopFailed
        js_src = (repo_root / "apps" / "teleop" / "web" / "teleop.js").read_text(encoding="utf-8")
        self.assertIn("if (doc.edge_ok === false || (doc.edge_errors && Object.keys(doc.edge_errors).length > 0))", js_src)
        idx_src = (repo_root / "apps" / "teleop" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("onStop: (releaseResult) => {", idx_src)
        self.assertIn("const stopFailed = Boolean(releaseResult && releaseResult.ok === false);", idx_src)

    def test_r6_p1_concurrent_stop_awaits_in_flight_release_and_onstop_surfaces_failure(self):
        import subprocess

        repo_root = Path(__file__).resolve().parents[3]
        node_script = r"""
const { startLeaderControl, WebSerialFeetechBus } = require('./apps/teleop/web/teleop.js');
(async () => {
  let discCb = null;
  let resolveRelease = null;
  WebSerialFeetechBus.requestAndOpen = async () => ({
    setDisconnectListener(fn) { discCb = fn; },
    readRadians: async () => [0, 0, 0, 0, 0, 0],
    close: async () => {},
  });
  const peer = {
    peerId: 'p-r6',
    isOpen: () => true,
    claimControl: async () => ({ sessionId: 's-r6', arm: 'so101', mode: 'joint' }),
    releaseControl: () => new Promise((resolve) => { resolveRelease = resolve; }),
    sendPose: () => true,
  };
  let onStopArg = null;
  const ctrl = await startLeaderControl({
    peer,
    arm: 'so101',
    onError: () => {},
    onStop: (res) => { onStopArg = res; },
  });
  // Trigger automatic USB-disconnect stop (releaseControl stays pending).
  discCb();
  await new Promise((r) => setTimeout(r, 10));
  // Concurrent Disconnect Leader click calls stop({ emergency: false, notifyServer: true }).
  let concurrentSettled = false;
  const concurrentP = ctrl.stop({ emergency: false, notifyServer: true }).then((res) => {
    concurrentSettled = true;
    return res;
  });
  await new Promise((r) => setTimeout(r, 15));
  if (concurrentSettled) {
    throw new Error('concurrent stop() returned synthetic ok:true before in-flight releaseControl resolved');
  }
  resolveRelease({ ok: false, status: 502, error: 'edge stop failed' });
  const concurrentRes = await concurrentP;
  if (!concurrentRes || concurrentRes.ok !== false || concurrentRes.status !== 502) {
    throw new Error('concurrent stop() masked failure: ' + JSON.stringify(concurrentRes));
  }
  if (!onStopArg || onStopArg.ok !== false) {
    throw new Error('onStop did not receive failed releaseResult: ' + JSON.stringify(onStopArg));
  }
  console.log('OK');
})().catch((err) => { console.error(err); process.exit(1); });
"""
        proc = subprocess.run(
            ["node", "-e", node_script],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)

        idx_src = (repo_root / "apps" / "teleop" / "web" / "index.html").read_text(encoding="utf-8")
        on_stop_idx = idx_src.index("onStop: (releaseResult) => {")
        on_stop_body = idx_src[on_stop_idx : on_stop_idx + 450]
        estop_pos = on_stop_body.index("showEstopFailed(")
        gen_guard_pos = on_stop_body.index("if (myCtrlGen !== controlGen) return;")
        self.assertLess(
            estop_pos,
            gen_guard_pos,
            "onStop must call showEstopFailed before the myCtrlGen !== controlGen early return",
        )


if __name__ == "__main__":
    unittest.main()
