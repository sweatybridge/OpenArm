#!/usr/bin/env python3
"""Comprehensive offline safety tests for gateway (planner + capture + MCP + calibration) and UI.

Covers all 4 P0 and 9 P1 safety invariants:
  P0-1: POST /home execute gate (capture_server + planner_server)
  P0-2: REBOT_SHADOW=1 and shadow=true never dispatch /play to edge
  P0-3: Strict boolean `execute` enforcement across library/MCP/UI (rejects "false", "0", 1)
  P0-4: Cross-arm routing verification (execute_one, execute_group, handle_execute, chained tasks)
  P1-5: E-Stop 502 propagation and parallel "all" fan-out without /health pre-flight
  P1-6: Always-visible E-Stop above overlays, Escape hotkey, unified stop, loud failure (live/phone/viewer)
  P1-7: Monotonic stop_epoch post-stop launch guard across planner, capture, library, MCP, calibration, UI
  P1-8: Single-use plan/group consumption, pose-override dry-run-only enforcement, per-arm lock contention,
        and move_one failing closed on edge stopped=True
  P1-9: Rendezvous sequential inter-arm collision sweep and custom arm-ID fail-closed (422)
  P1-10: Client options allowlist/clamping and _is_vertical_request entry gating
  P1-12: Rig-pinned skill rig_match gating (409 unless allow_rig_mismatch=True) and UI confirm-mode exact plan
  P1-13: move_one strict finite gripper validation and post-sag path_safe verification
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
HOST_DIR = TESTS_DIR.parent
WEB_DIR = HOST_DIR / "web"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aiohttp import web
import numpy as np

import auto_calibrate
import capture_server
import capture.calibration as capture_calibration
import capture.common as capture_common
import capture.library_routes as capture_library_routes
import capture.mcp as capture_mcp
import capture.planning as capture_planning
import library
import multi_arm
import planner_server
import planner.groups as planner_groups
import planner.state as planner_state
import sweep


def _run(coro):
    return asyncio.run(coro)


class _FakeRequest:
    def __init__(self, app, body=None, match_info=None, headers=None, raw_text=None):
        self.app = app
        self._body = body
        self._raw_text = raw_text
        self.match_info = dict(match_info or {})
        self.headers = dict(headers or {})

    async def json(self):
        if self._body is None:
            raise json.JSONDecodeError("empty", "", 0)
        return self._body

    async def text(self):
        if self._raw_text is not None:
            return self._raw_text
        if self._body is None:
            return ""
        return json.dumps(self._body)


def _resp_json(resp) -> tuple[int, dict]:
    return resp.status, json.loads(resp.text)


def _make_capture_app(td: Path, *, execute: bool = True, rig_fp: str | None = "rig-live-1") -> dict:
    (td / "captures").mkdir(parents=True, exist_ok=True)
    (td / "out").mkdir(parents=True, exist_ok=True)
    (td / "oracle").mkdir(parents=True, exist_ok=True)
    (td / "calib").mkdir(parents=True, exist_ok=True)
    return {
        "captures": td / "captures",
        "out_dir": td / "out",
        "oracle_dir": td / "oracle",
        "calib": td / "calib",
        "library": library.LibraryStore(td / "library"),
        "recent_plans": {},
        "recent_plan_groups": {},
        "recent_executions": {},
        "task_stop_event": asyncio.Event(),
        "stop_epoch": 0,
        "stop_waiters": set(),
        "rig": (SimpleNamespace(fingerprint=rig_fp) if rig_fp is not None else None),
        "arm_id": "b601",
        "execute": execute,
        "tip_m": 0.035,
        "tool_axis": "z-",
        "yaw": 0.0,
        "plane_z": 0.0,
        "min_z": 0.04,
        "vertical_min_z": 0.0,
        "pg_store": None,
        "workflow_url": "",
        "planner": "http://127.0.0.1:8080",
        "planner_token": "",
        "camera": "rtsp://mediamtx:8554/phone",
        "mediamtx_api": "http://127.0.0.1:9997",
        "recordings": td / "recordings",
        "accuracy_map_path": td / "calib" / "accuracy-map.json",
        "calibrating": False,
        "progress": None,
        "calibration_started": 0.0,
        "last_calibration": None,
        "identify_last": None,
    }


def _sample_b601_traj(*, arm_id: str = "b601", arm_kind: str = "b601", dry_run_only: bool = False) -> dict:
    doc = {
        "ids": [1, 2, 3, 4, 5, 6, 7],
        "arm_id": arm_id,
        "arm_kind": arm_kind,
        "duration_s": 1.0,
        "waypoints": [
            {"t": 0.0, "q": [0.0, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]},
            {"t": 1.0, "q": [0.05, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]},
        ],
    }
    if dry_run_only:
        doc["dry_run_only"] = True
    return doc


def _sample_so101_traj(*, arm_id: str = "so101", arm_kind: str = "so101", dry_run_only: bool = False) -> dict:
    doc = {
        "ids": [1, 2, 3, 4, 5, 6],
        "arm_id": arm_id,
        "arm_kind": arm_kind,
        "duration_s": 1.0,
        "waypoints": [
            {"t": 0.0, "q": [0.0, -0.2, 0.3, 0.1, 0.0, 0.2]},
            {"t": 1.0, "q": [0.05, -0.2, 0.3, 0.1, 0.0, 0.2]},
        ],
    }
    if dry_run_only:
        doc["dry_run_only"] = True
    return doc


def _two_arm_registry() -> dict[str, multi_arm.ArmSpec]:
    return {
        "b601": multi_arm.ArmSpec(
            arm_id="b601", kind="b601", edge_url="http://b601.local:8081",
            edge_token="", base_pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
        "so101": multi_arm.ArmSpec(
            arm_id="so101", kind="so101", edge_url="http://so101.local:8082",
            edge_token="", base_pose=(0.55, 0.0, 0.0, 0.0, 0.0, math.pi),
        ),
    }


# ---------------------------------------------------------------------------
# P0-1: POST /home execute gate
# ---------------------------------------------------------------------------

class TestP01HomeGate(unittest.TestCase):
    def test_capture_handle_home_blocks_live_when_execute_disabled_and_validates_bools(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=False)
            planner_calls = []

            async def _fake_planner(_app, path, payload, **kw):
                planner_calls.append((path, payload))
                return 200, {"ok": True, "executed": False}

            with mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner):
                # Live /home MUST be refused with 403
                with self.assertRaises(web.HTTPForbidden):
                    _run(capture_server.handle_home(_FakeRequest(app, {"arm": "so101"})))
                self.assertEqual(planner_calls, [])

                # Non-bool dry_run / plan_only / shadow MUST fail with 400
                for bad_body in (
                    {"arm": "so101", "dry_run": "true"},
                    {"arm": "so101", "plan_only": 1},
                    {"arm": "so101", "shadow": "false"},
                ):
                    with self.assertRaises(web.HTTPBadRequest):
                        _run(capture_server.handle_home(_FakeRequest(app, bad_body)))

                # Strict dry_run=True is allowed even when REBOT_EXECUTE=0
                st, pay = _resp_json(_run(capture_server.handle_home(
                    _FakeRequest(app, {"arm": "so101", "dry_run": True})
                )))
                self.assertEqual(st, 200)
                self.assertTrue(pay["ok"])
                self.assertEqual(len(planner_calls), 1)

    def test_planner_home_arm_request_blocks_live_when_execute_disabled_and_rejects_live_pose_override(self):
        with (
            mock.patch.object(planner_server, "EXECUTE", False),
            mock.patch.object(planner_server, "SHADOW", False),
        ):
            with self.assertRaises(planner_server.GatewayError) as ctx:
                planner_server.home_arm_request({"arm": "so101"})
            self.assertEqual(ctx.exception.status, 403)

        with (
            mock.patch.object(planner_server, "EXECUTE", True),
            mock.patch.object(planner_server, "SHADOW", False),
        ):
            with self.assertRaises(planner_server.GatewayError) as ctx:
                planner_server.home_arm_request({"arm": "so101", "pose": [0, 0, 0, 0, 0, 0]})
            self.assertEqual(ctx.exception.status, 409)


# ---------------------------------------------------------------------------
# P0-2: REBOT_SHADOW=1 and shadow=true never dispatch /play
# ---------------------------------------------------------------------------

class TestP02ShadowMode(unittest.TestCase):
    def test_planner_execute_one_and_group_and_move_one_and_home_never_call_edge_play_in_shadow(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            pid = "20261227T110000Z-a00001"
            gid = "20261227T110001Z-a00002"
            pid_s = "20261227T110002Z-a00003"
            (out_dir / f"{pid}.json").write_text(json.dumps(_sample_b601_traj()), encoding="utf-8")
            (out_dir / f"{pid_s}.json").write_text(json.dumps(_sample_so101_traj()), encoding="utf-8")
            group_doc = {
                "group_id": gid,
                "sync": "simultaneous",
                "plans": {"b601": pid, "so101": pid_s},
            }
            (out_dir / f"{gid}.group.json").write_text(json.dumps(group_doc), encoding="utf-8")

            edge_calls = []

            def _fake_edge(method, path, body=None, timeout=30, arm=None):
                edge_calls.append((method, path, arm))
                if path == "/pose":
                    return 200, {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]}
                raise AssertionError(f"shadow mode must NEVER call edge {method} {path}")

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", False),
                mock.patch.object(planner_server, "SHADOW", True),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "edge_request", side_effect=_fake_edge),
                mock.patch.object(planner_groups, "get_arm_registry", return_value=_two_arm_registry()),
                mock.patch.object(planner_server, "get_arm_registry", return_value=_two_arm_registry()),
                mock.patch("planner.edge.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch("planner.execution._audit_plan_for_shadow", return_value={"ok": True, "warnings": []}),
                mock.patch("planner.groups._audit_plan_for_shadow", return_value={"ok": True, "warnings": []}),
                mock.patch("planner.planning._audit_plan_for_shadow", return_value={"ok": True, "warnings": []}),
            ):
                res_exec = planner_server.execute_one({"id": pid})
                self.assertTrue(res_exec["ok"])
                self.assertTrue(res_exec["shadow"])
                self.assertFalse(res_exec["executed"])

                res_grp = planner_server.execute_group_request({"group_id": gid})
                self.assertTrue(res_grp["ok"])
                self.assertTrue(res_grp["shadow"])
                self.assertFalse(res_grp["executed"])

                safe_q = list(sweep.HOME)
                with mock.patch.object(sweep, "path_safe", return_value=True):
                    res_move = planner_server.move_one({"q": safe_q})
                self.assertTrue(res_move["ok"])
                self.assertTrue(res_move["shadow"])
                self.assertFalse(res_move["executed"])

                # Also verify per-request shadow=true with REBOT_SHADOW=0 and REBOT_EXECUTE=0
                with mock.patch.object(planner_server, "SHADOW", False):
                    res_req_shadow = planner_server.execute_one({"id": pid, "shadow": True})
                    self.assertTrue(res_req_shadow["shadow"])
                    self.assertFalse(res_req_shadow["executed"])

                # Ensure /play was never called
                self.assertFalse(any("/play" in path for _, path, _ in edge_calls))

    def test_capture_handle_execute_validates_shadow_bool_and_skips_workflow_and_oracle(self):
        with tempfile.TemporaryDirectory() as td:
            app_off = _make_capture_app(Path(td), execute=False)
            with self.assertRaises(web.HTTPForbidden):
                _run(capture_server.handle_execute(_FakeRequest(app_off, {"id": "20261227T110000Z-abc123"})))

            app = _make_capture_app(Path(td), execute=True)
            app["pg_store"] = object()
            app["workflow_url"] = "http://127.0.0.1:9999"
            calls = []

            async def _fake_planner(_app, path, payload, **kw):
                calls.append((path, payload))
                return 200, {"ok": True, "executed": False, "shadow": True}

            async def _forbid_oracle(*_a, **_kw):
                raise AssertionError("shadow execute must not call oracle_prepare")

            with (
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner),
                mock.patch.object(capture_server, "oracle_prepare", side_effect=_forbid_oracle),
            ):
                with self.assertRaises(web.HTTPBadRequest):
                    _run(capture_server.handle_execute(
                        _FakeRequest(app, {"id": "20261227T110000Z-abc123", "shadow": "true"})
                    ))

                st, pay = _resp_json(_run(capture_server.handle_execute(
                    _FakeRequest(app, {"id": "20261227T110000Z-abc123", "shadow": True})
                )))
                self.assertEqual(st, 200)
                self.assertTrue(pay["shadow"])
                self.assertFalse(pay["executed"])
                self.assertEqual(len(calls), 1)


# ---------------------------------------------------------------------------
# P0-3: Strict boolean `execute` enforcement
# ---------------------------------------------------------------------------

class TestP03StrictBooleanExecute(unittest.TestCase):
    def test_library_replay_and_task_run_reject_non_bool_execute(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            sk = app["library"].create_skill(
                name="Pick Mug",
                spec={
                    "targets": [{"tip": [0.40, 0.0, 0.06], "action": "grasp"}],
                    "options": {"tool_axis": "z-"},
                    "provenance": {"rig_fingerprint": "rig-live-1"},
                },
                current_rig_fingerprint="rig-live-1",
            )
            tk = app["library"].create_task(
                name="Mug Task",
                mode="sequential",
                steps=[{"skill_id": sk["skill_id"]}],
            )
            for bad_val in ("false", "0", 1, 0, "true", []):
                with self.assertRaises(web.HTTPBadRequest, msg=f"replay must reject execute={bad_val!r}"):
                    _run(capture_server.handle_library_skill_replay(
                        _FakeRequest(app, {"execute": bad_val}, match_info={"id": sk["skill_id"]})
                    ))
                with self.assertRaises(web.HTTPBadRequest, msg=f"task_run must reject execute={bad_val!r}"):
                    _run(capture_server.handle_library_task_run(
                        _FakeRequest(app, {"execute": bad_val}, match_info={"id": tk["task_id"]})
                    ))

            # allow_rig_mismatch must also be strict bool
            with self.assertRaises(web.HTTPBadRequest):
                _run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": False, "allow_rig_mismatch": "true"}, match_info={"id": sk["skill_id"]})
                ))
            with self.assertRaises(web.HTTPBadRequest):
                _run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": False, "allow_rig_mismatch": 1}, match_info={"id": tk["task_id"]})
                ))


# ---------------------------------------------------------------------------
# P0-4: Cross-arm routing
# ---------------------------------------------------------------------------

class TestP04CrossArmRouting(unittest.TestCase):
    def test_planner_execute_one_refuses_arm_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            pid_so = "20261227T111000Z-b00001"
            (out_dir / f"{pid_so}.json").write_text(json.dumps(_sample_so101_traj()), encoding="utf-8")

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch("planner.edge.get_arm_registry", return_value=_two_arm_registry()),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx:
                    planner_server.execute_one({"id": pid_so, "arm": "b601"})
                self.assertEqual(ctx.exception.status, 409)
                self.assertIn("disagrees", str(ctx.exception))

    def test_chained_so101_task_routes_to_so101_and_skips_b601_workflow(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            # Even if pg_store + workflow_url are set, SO-101 must NOT enter B601 execute_workflow!
            app["pg_store"] = object()
            app["workflow_url"] = "http://127.0.0.1:9999"

            sk_s1 = app["library"].create_skill(
                name="SO1",
                arm_id="so101",
                spec={
                    "targets": [{"tip": [0.35, 0.0, 0.06], "action": "grasp"}],
                    "options": {"tool_axis": "z-"},
                    "provenance": {"arm_id": "so101", "rig_fingerprint": "rig-live-1"},
                },
                current_rig_fingerprint="rig-live-1",
            )
            sk_s2 = app["library"].create_skill(
                name="SO2",
                arm_id="so101",
                spec={
                    "targets": [{"tip": [0.38, 0.05, 0.06], "action": "release"}],
                    "options": {"tool_axis": "z-"},
                    "provenance": {"arm_id": "so101", "rig_fingerprint": "rig-live-1"},
                },
                current_rig_fingerprint="rig-live-1",
            )
            sk_b = app["library"].create_skill(
                name="B1",
                arm_id="b601",
                spec={
                    "targets": [{"tip": [0.40, 0.0, 0.06], "action": "grasp"}],
                    "options": {"tool_axis": "z-"},
                    "provenance": {"arm_id": "b601", "rig_fingerprint": "rig-live-1"},
                },
                current_rig_fingerprint="rig-live-1",
            )

            # Mixing b601 + so101 in chained mode MUST be refused
            with self.assertRaises(library.LibraryError):
                library.fuse_task_skills(
                    {sk_b["skill_id"]: sk_b, sk_s1["skill_id"]: sk_s1},
                    [{"skill_id": sk_b["skill_id"]}, {"skill_id": sk_s1["skill_id"]}],
                )

            fused = library.fuse_task_skills(
                {sk_s1["skill_id"]: sk_s1, sk_s2["skill_id"]: sk_s2},
                [{"skill_id": sk_s1["skill_id"]}, {"skill_id": sk_s2["skill_id"]}],
            )
            self.assertEqual(fused["arm_id"], "so101")

            so_task = app["library"].create_task(
                name="Chained SO101",
                mode="chained",
                steps=[{"skill_id": sk_s1["skill_id"]}, {"skill_id": sk_s2["skill_id"]}],
            )

            calls = []

            async def _fake_planner(_app, path, payload, **kw):
                calls.append((path, payload))
                if path == "/plan":
                    return 200, {"id": "20261227T111111Z-so101c", "execute": True, "summary": {"markers": 2}}
                if path == "/execute":
                    return 200, {"ok": True, "executed": True}
                return 200, {"ok": True}

            with mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner):
                st, res = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True}, match_info={"id": so_task["task_id"]})
                )))
                self.assertEqual(st, 200)
                self.assertTrue(res["ok"])
                self.assertEqual(res["arm_id"], "so101")
                plan_calls = [p for path, p in calls if path == "/plan"]
                exec_calls = [p for path, p in calls if path == "/execute"]
                self.assertEqual(plan_calls[0]["arm"], "so101")
                self.assertEqual(exec_calls[0]["arm"], "so101")


# ---------------------------------------------------------------------------
# P1-5: E-Stop 502 propagation & parallel "all" fan-out
# ---------------------------------------------------------------------------

class TestP15EStopPropagationAndFanout(unittest.TestCase):
    def test_planner_stop_playback_parallel_fanout_and_502_on_partial_failure(self):
        reg = _two_arm_registry()

        def _slow_ok_edge(method, path, body=None, timeout=30, arm=None):
            time.sleep(0.12)
            return 200, {"ok": True, "stopped": True}

        with (
            mock.patch("planner.edge.get_arm_registry", return_value=reg),
            mock.patch.object(planner_server, "edge_request", side_effect=_slow_ok_edge),
        ):
            t0 = time.monotonic()
            res = planner_server.stop_playback({})  # omitted arm defaults to "all"
            elapsed = time.monotonic() - t0
            self.assertTrue(res["ok"])
            self.assertEqual(res["arm"], "all")
            self.assertEqual(set(res["arms"].keys()), {"b601", "so101"})
            # Parallel fan-out of 2 x 0.12s sleeps completes well under 0.22s
            self.assertLess(elapsed, 0.22)

        def _partial_fail_edge(method, path, body=None, timeout=30, arm=None):
            if arm == "so101":
                return 500, {"ok": False, "error": "serial bus wedged"}
            return 200, {"ok": True}

        with (
            mock.patch("planner.edge.get_arm_registry", return_value=reg),
            mock.patch.object(planner_server, "edge_request", side_effect=_partial_fail_edge),
        ):
            with self.assertRaises(planner_server.GatewayError) as ctx:
                planner_server.stop_playback({"arm": "all"})
            self.assertEqual(ctx.exception.status, 502)
            self.assertIn("so101", str(ctx.exception))

    def test_capture_handle_stop_defaults_to_all_without_health_and_propagates_502(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            calls = []

            async def _failing_planner(_app, path, payload, **kw):
                calls.append((path, payload))
                if path == "/health":
                    raise AssertionError("handle_stop must NEVER block on GET /health")
                return 502, {"ok": False, "error": "edge unreachable"}

            before_epoch = capture_common.get_stop_epoch(app)
            with mock.patch.object(capture_server, "planner_call", side_effect=_failing_planner):
                st, pay = _resp_json(_run(capture_server.handle_stop(_FakeRequest(app, {}))))
            self.assertEqual(st, 502)
            self.assertFalse(pay["ok"])
            self.assertEqual(pay["arm"], "all")
            self.assertEqual(capture_common.get_stop_epoch(app), before_epoch + 1)
            self.assertEqual(calls, [("/stop", {"arm": "all"})])


# ---------------------------------------------------------------------------
# P1-7: Monotonic stop_epoch post-stop launch guard across all paths
# ---------------------------------------------------------------------------

class TestP17StopEpochGuards(unittest.TestCase):
    def test_planner_check_stop_epoch_rejects_stale_epoch_with_409(self):
        ep = planner_state.get_stop_epoch()
        planner_state.bump_stop_epoch()
        with self.assertRaises(planner_server.GatewayError) as ctx:
            planner_state.check_stop_epoch(ep, context="test_exec")
        self.assertEqual(ctx.exception.status, 409)

    def test_capture_handle_execute_aborts_if_stop_fires_during_oracle_prepare(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            calls = []

            async def _fake_oracle_prepare(_app, _pid):
                capture_common.bump_stop_epoch(_app)
                return {"holds": []}

            async def _fake_planner(_app, path, payload, **kw):
                calls.append((path, payload))
                return 200, {"ok": True, "executed": True}

            with (
                mock.patch.object(capture_server, "oracle_prepare", side_effect=_fake_oracle_prepare),
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner),
            ):
                st, pay = _resp_json(_run(capture_server.handle_execute(
                    _FakeRequest(app, {"id": "20261227T112233Z-abcdef"})
                )))
            self.assertEqual(st, 409)
            self.assertFalse(pay["ok"])
            self.assertTrue(pay["stopped"])
            self.assertEqual(calls, [])

    def test_library_replay_and_task_run_abort_with_409_when_stop_epoch_advances_during_plan(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            sk = app["library"].create_skill(
                name="StopTest",
                spec={
                    "targets": [{"tip": [0.40, 0.0, 0.06], "action": "grasp"}],
                    "options": {"tool_axis": "z-"},
                    "provenance": {"rig_fingerprint": "rig-live-1"},
                },
                current_rig_fingerprint="rig-live-1",
            )
            tk_chain = app["library"].create_task(
                name="ChainStop", mode="chained", steps=[{"skill_id": sk["skill_id"]}]
            )
            tk_seq = app["library"].create_task(
                name="SeqStop", mode="sequential", steps=[{"skill_id": sk["skill_id"]}, {"skill_id": sk["skill_id"]}]
            )

            exec_calls = []

            async def _stop_during_plan(_app, path, payload, **kw):
                if path == "/plan":
                    capture_common.bump_stop_epoch(_app)
                    return 200, {"id": "20261227T112500Z-stp001", "execute": True, "summary": {"markers": 1}}
                exec_calls.append((path, payload))
                return 200, {"ok": True, "executed": True}

            with mock.patch.object(capture_server, "planner_call", side_effect=_stop_during_plan):
                st1, r1 = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": True}, match_info={"id": sk["skill_id"]})
                )))
                self.assertEqual(st1, 409)
                self.assertTrue(r1["stopped"])
                self.assertFalse(r1["executed"])

                st2, r2 = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True}, match_info={"id": tk_chain["task_id"]})
                )))
                self.assertEqual(st2, 409)
                self.assertTrue(r2["stopped"])

                st3, r3 = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True}, match_info={"id": tk_seq["task_id"]})
                )))
                self.assertEqual(st3, 409)
                self.assertTrue(r3["stopped"])

            self.assertEqual(exec_calls, [])

    def test_mcp_dispatch_aborts_before_execute_when_stop_fires_during_plan(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            exec_calls = []

            async def _stop_on_plan(_app, path, payload, **kw):
                if path == "/plan":
                    capture_common.bump_stop_epoch(_app)
                    return 200, {"ok": True, "id": "20261227T113000Z-mcp001"}
                exec_calls.append(path)
                return 200, {"ok": True, "executed": True}

            with mock.patch.object(capture_server, "planner_call", side_effect=_stop_on_plan):
                ok_tw, res_tw = _run(capture_mcp._dispatch_mcp_tool(
                    app, "sid-1", "plan_and_execute_twist",
                    {"tip": [0.40, 0.0, 0.05], "twist_deg": 90, "execute": True},
                ))
                self.assertFalse(ok_tw)
                self.assertEqual(res_tw.get("status"), 409)
                self.assertTrue(res_tw.get("stopped"))

                ok_gr, res_gr = _run(capture_mcp._dispatch_mcp_tool(
                    app, "sid-2", "plan_and_execute_grasp",
                    {"targets": [{"tip": [0.40, 0.0, 0.06]}], "execute": True},
                ))
                self.assertFalse(ok_gr)
                self.assertEqual(res_gr.get("status"), 409)
                self.assertTrue(res_gr.get("stopped"))

            self.assertEqual(exec_calls, [])

    def test_calibration_sweep_coverage_and_cartesian_abort_on_stop_epoch(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            app["marker"] = {"size_m": 0.08, "at": [0.2, 0.0, 0.0]}

            # 1) run_sweep aborts with RuntimeError("aborted by E-Stop") before auto_calibrate.run
            fake_eye = mock.MagicMock()
            fake_eye.read.return_value = np.zeros((48, 64, 3), dtype=np.uint8)

            def _bump_on_open(*_a, **_kw):
                capture_common.bump_stop_epoch(app)
                return fake_eye

            with (
                mock.patch.object(capture_calibration.camera_mod, "open_source", side_effect=_bump_on_open),
                mock.patch.object(capture_calibration.calib_mod, "load", return_value=SimpleNamespace(image_size=(64, 48), raw={})),
                mock.patch.object(capture_server, "stream_turn", return_value=0),
                mock.patch.object(capture_calibration.locator, "upright_frame", side_effect=lambda p, f, t: (f, SimpleNamespace(image_size=(64, 48)), 0)),
                mock.patch.object(capture_calibration.mediamtx, "path_from_camera", return_value="phone"),
                mock.patch.object(capture_calibration.mediamtx, "Recorder", return_value=mock.MagicMock()),
                mock.patch.object(capture_calibration.auto_calibrate, "run") as mock_run,
            ):
                with self.assertRaisesRegex(RuntimeError, "aborted by E-Stop"):
                    capture_calibration.run_sweep(app, app["camera"], Path(td) / "c.json", {"confirm": True})
                mock_run.assert_not_called()

            # 2) run_coverage aborts before arm.move_sequence
            fake_arm = mock.MagicMock()
            fake_arm.pose.return_value = {"q": [0.0, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]}

            async def _bump_on_oracle(_app, _pid):
                capture_common.bump_stop_epoch(_app)
                return {"holds": []}

            with (
                mock.patch.object(capture_calibration.auto_calibrate, "ArmGateway", return_value=fake_arm),
                mock.patch.object(capture_calibration, "_accuracy_map", return_value={}),
                mock.patch.object(capture_calibration, "_oracle_tool_tip", return_value=np.zeros(3)),
                mock.patch.object(capture_calibration.identify_mod, "coverage_poses", return_value=[np.zeros(6)]),
                mock.patch.object(capture_calibration.identify_mod, "coverage_plan", return_value={
                    "targets": [[0.0] * 6], "seconds": [1.0], "hold": 0.5, "gripper": 1.0
                }),
                mock.patch.object(capture_server, "oracle_prepare", side_effect=_bump_on_oracle),
            ):
                with self.assertRaisesRegex(RuntimeError, "aborted by E-Stop"):
                    _run(capture_calibration.run_coverage(app, {}, "sid-cov"))
                fake_arm.move_sequence.assert_not_called()

            # 3) run_cartesian_coverage aborts before /execute
            exec_calls = []

            async def _fake_plan_only(_app, path, payload, **kw):
                if path == "/plan":
                    return 200, {"ok": True, "id": "20261227T113500Z-ccov01", "summary": {}}
                exec_calls.append(path)
                return 200, {"ok": True, "executed": True}

            with (
                mock.patch.object(capture_calibration, "_accuracy_map", return_value={}),
                mock.patch.object(capture_calibration.identify_mod, "coverage_cells", return_value=[{"cell": "c1"}]),
                mock.patch.object(capture_calibration.identify_mod, "cartesian_targets", return_value=(
                    [{"cell": "c1", "need": 1.0, "point": [0.4, 0.0, 0.06]}], {}
                )),
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_plan_only),
                mock.patch.object(capture_server, "oracle_prepare", side_effect=_bump_on_oracle),
            ):
                with self.assertRaisesRegex(RuntimeError, "aborted by E-Stop"):
                    _run(capture_calibration.run_cartesian_coverage(app, {"poses": 1}, "sid-ccov"))
                self.assertEqual(exec_calls, [])


# ---------------------------------------------------------------------------
# P1-8: Single-use plans/groups, dry_run_only pose override, per-arm lock, move_one stopped=True
# ---------------------------------------------------------------------------

class TestP18PlanLifecycleLocksAndMoveStopped(unittest.TestCase):
    def test_single_use_plan_and_dry_run_only_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            pid = "20261227T114000Z-c00001"
            pid_dry = "20261227T114001Z-c00002"
            (out_dir / f"{pid}.json").write_text(json.dumps(_sample_b601_traj()), encoding="utf-8")
            (out_dir / f"{pid_dry}.json").write_text(
                json.dumps(_sample_b601_traj(dry_run_only=True)), encoding="utf-8"
            )

            def _ok_edge(method, path, body=None, timeout=30, arm=None):
                if path == "/health":
                    return 200, {"ok": True, "can_up": True}
                if path.startswith("/play"):
                    return 200, {"ok": True, "executed": True, "stopped": False}
                return 200, {"ok": True}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "edge_request", side_effect=_ok_edge),
                mock.patch("planner.edge.get_arm_registry", return_value=_two_arm_registry()),
            ):
                # Pose-override dry_run_only plan MUST be refused with 409
                with self.assertRaises(planner_server.GatewayError) as ctx_dry:
                    planner_server.execute_one({"id": pid_dry})
                self.assertEqual(ctx_dry.exception.status, 409)
                self.assertIn("dry-run only", str(ctx_dry.exception))

                # First execution succeeds; second replay of the same plan_id MUST fail with 409
                r1 = planner_server.execute_one({"id": pid})
                self.assertTrue(r1["ok"])
                with self.assertRaises(planner_server.GatewayError) as ctx_dup:
                    planner_server.execute_one({"id": pid})
                self.assertEqual(ctx_dup.exception.status, 409)
                self.assertIn("already been executed", str(ctx_dup.exception))

    def test_per_arm_lock_contention_returns_409_while_other_arm_succeeds(self):
        entered = threading.Event()
        release = threading.Event()
        results = {}

        def _holder():
            with planner_state.acquire_arm_locks(["b601"]):
                entered.set()
                release.wait(timeout=5.0)

        t = threading.Thread(target=_holder)
        t.start()
        try:
            self.assertTrue(entered.wait(timeout=2.0))
            with self.assertRaises(planner_server.GatewayError) as ctx:
                with planner_state.acquire_arm_locks(["b601"]):
                    pass
            self.assertEqual(ctx.exception.status, 409)

            # Different arm (so101) can still acquire its own lock concurrently
            with planner_state.acquire_arm_locks(["so101"]):
                results["so101_ok"] = True
            self.assertTrue(results.get("so101_ok"))
        finally:
            release.set()
            t.join(timeout=2.0)

    def test_move_one_fails_closed_when_edge_returns_stopped_true(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            tel_dir = Path(td) / "tel"
            tel_dir.mkdir(parents=True, exist_ok=True)

            def _edge_stopped(method, path, body=None, timeout=30, arm=None):
                if path == "/pose":
                    return 200, {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]}
                if path == "/health":
                    return 200, {"ok": True, "can_up": True}
                if path.startswith("/play"):
                    return 200, {"ok": True, "stopped": True, "note": "halted mid-move"}
                return 200, {"ok": True}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "TELEMETRY_DIR", tel_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "edge_request", side_effect=_edge_stopped),
                mock.patch.object(sweep, "path_safe", return_value=True),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx:
                    planner_server.move_one({"q": list(sweep.HOME)})
                self.assertEqual(ctx.exception.status, 409)
                self.assertTrue(ctx.exception.extra.get("stopped"))


# ---------------------------------------------------------------------------
# P1-9: Rendezvous sequential collision sweep & custom arm-ID fail-closed
# ---------------------------------------------------------------------------

class TestP19RendezvousSweepAndCustomArmFailClosed(unittest.TestCase):
    def test_rendezvous_builds_sequential_pair_trajectories_and_checks_custom_arm_ids(self):
        # Verify rendezvous time-concatenation: arm1 moves [0, d1] while arm2 holds initial q,
        # then arm2 moves [d1, d1+d2] while arm1 holds final q.
        t_b = _sample_b601_traj()
        t_s = _sample_so101_traj()
        pair = planner_groups._build_rendezvous_pair_trajs("b601", t_b, "so101", t_s)
        self.assertIn("b601", pair)
        self.assertIn("so101", pair)
        self.assertAlmostEqual(pair["b601"]["waypoints"][-1]["t"], 2.0, places=3)
        self.assertAlmostEqual(pair["so101"]["waypoints"][-1]["t"], 2.0, places=3)

        # Custom arm-ID pair with unsupported kinds (e.g. two b601 arms) MUST fail closed with 422
        custom_reg = {
            "left_b601": multi_arm.ArmSpec(
                arm_id="left_b601", kind="b601", edge_url="http://left:8081",
                edge_token="", base_pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            ),
            "right_b601": multi_arm.ArmSpec(
                arm_id="right_b601", kind="b601", edge_url="http://right:8081",
                edge_token="", base_pose=(0.6, 0.0, 0.0, 0.0, 0.0, math.pi),
            ),
        }
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            counter = [0]

            def _fake_plan_targets(req):
                counter[0] += 1
                pid = f"20261227T11450{counter[0]}Z-cust0{counter[0]}"
                (out_dir / f"{pid}.json").write_text(json.dumps(_sample_b601_traj()), encoding="utf-8")
                return {"ok": True, "id": pid, "summary": {"duration_s": 1.0, "waypoints": 2}}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "plan_targets", side_effect=_fake_plan_targets),
                mock.patch.object(planner_groups, "get_arm_registry", return_value=custom_reg),
                mock.patch("planner.edge.get_arm_registry", return_value=custom_reg),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx:
                    planner_server.plan_group_request({
                        "sync": "simultaneous",
                        "arms": {
                            "left_b601": {"targets": [{"tip": [0.4, 0.0, 0.06]}], "tip_offset_m": 0.035},
                            "right_b601": {"targets": [{"tip": [0.4, 0.0, 0.06]}], "tip_offset_m": 0.035},
                        },
                    })
                self.assertEqual(ctx.exception.status, 422)
                self.assertIn("no inter-arm collision checker", str(ctx.exception))


# ---------------------------------------------------------------------------
# P1-10: Client options allowlist/clamping & _is_vertical_request
# ---------------------------------------------------------------------------

class TestP110OptionsAllowlistAndVerticalFloor(unittest.TestCase):
    def test_planner_request_options_allowlist_and_monotonic_clamps(self):
        fake_fp = SimpleNamespace(Options=planner_state._GatewayOptions)
        with mock.patch("planner.planning._file_planner", return_value=fake_fp):
            # Disallowed host options MUST raise 400
            for bad_opt in ({"urdf": "/etc/passwd"}, {"calib_dir": "/tmp"}, {"extra": "x"}, {"unknown_key": 1}):
                with self.assertRaises(planner_server.GatewayError):
                    planner_server.request_options({"options": bad_opt})

            # Safety ceilings are clamped monotonically
            opts = planner_server.request_options({
                "options": {"max_reach": 5.0, "max_z": 9.0, "ik_pos_tol": 0.5}
            })
            self.assertLessEqual(opts.max_reach, 0.75)
            self.assertLessEqual(opts.max_z, 0.95)
            self.assertLessEqual(opts.ik_pos_tol, 0.015)

    def test_capture_sanitize_options_and_is_vertical_request(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            # x+ with entry='front' is NOT a vertical request -> keeps horizontal min_z floor (0.04)
            self.assertFalse(capture_planning._is_vertical_request(
                app, {"options": {"tool_axis": "x+", "entry": "front"}}
            ))
            # x+ with entry='vertical' or omitted IS a vertical request
            self.assertTrue(capture_planning._is_vertical_request(
                app, {"options": {"tool_axis": "x+", "entry": "vertical"}}
            ))
            self.assertTrue(capture_planning._is_vertical_request(
                app, {"options": {"tool_axis": "x+"}}
            ))

            # Attempting to drop min_z below host floor is clamped; disallowed keys raise 400
            with self.assertRaises(web.HTTPBadRequest):
                capture_planning._prepare_arm_sequence_body(
                    app,
                    {"targets": [{"tip": [0.40, 0.0, 0.06]}], "options": {"urdf": "/tmp/evil.urdf"}},
                    arm_id="b601",
                )
            prepared, err = capture_planning._prepare_arm_sequence_body(
                app,
                {
                    "targets": [{"tip": [0.40, 0.0, 0.06]}],
                    "options": {"tool_axis": "x+", "entry": "front", "min_z": -1.0, "max_reach": 99.0, "ik_pos_tol": 1.0},
                },
                arm_id="b601",
            )
            self.assertIsNone(err)
            self.assertGreaterEqual(prepared["plan_options"]["min_z"], 0.04)
            self.assertLessEqual(prepared["plan_options"]["max_reach"], 0.75)
            self.assertLessEqual(prepared["plan_options"]["ik_pos_tol"], 0.015)


# ---------------------------------------------------------------------------
# P1-12: rig_match gating on skill replay & task run
# ---------------------------------------------------------------------------

class TestP112RigMatchGating(unittest.TestCase):
    def test_rig_pinned_skill_refused_with_409_on_mismatch_or_missing_rig_unless_overridden(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True, rig_fp="rig-old")
            sk = app["library"].create_skill(
                name="Pinned Skill",
                spec={
                    "targets": [{"tip": [0.40, 0.0, 0.06], "action": "grasp"}],
                    "options": {"tool_axis": "z-"},
                    "provenance": {"rig_fingerprint": "rig-old"},
                },
                current_rig_fingerprint="rig-old",
            )
            tk = app["library"].create_task(
                name="Pinned Task", mode="sequential", steps=[{"skill_id": sk["skill_id"]}]
            )

            async def _fake_planner(_app, path, payload, **kw):
                if path == "/plan":
                    return 200, {"id": "20261227T115000Z-rig001", "execute": True, "summary": {"markers": 1}}
                if path == "/execute":
                    return 200, {"ok": True, "executed": True}
                return 200, {"ok": True}

            with mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner):
                # 1) Active rig changed -> execute=True refused with 409; execute=False allowed
                app["rig"] = SimpleNamespace(fingerprint="rig-new")
                st_dry, res_dry = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": False}, match_info={"id": sk["skill_id"]})
                )))
                self.assertEqual(st_dry, 200)
                self.assertFalse(res_dry["rig_match"])

                st_blk, res_blk = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": True}, match_info={"id": sk["skill_id"]})
                )))
                self.assertEqual(st_blk, 409)
                self.assertFalse(res_blk["executed"])

                st_tblk, res_tblk = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True}, match_info={"id": tk["task_id"]})
                )))
                self.assertEqual(st_tblk, 409)
                self.assertFalse(res_tblk["executed"])

                # 2) Active rig missing (None) -> pinned skill STILL refused with 409
                app["rig"] = None
                st_none, _ = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": True}, match_info={"id": sk["skill_id"]})
                )))
                self.assertEqual(st_none, 409)

                # 3) Explicit strict bool allow_rig_mismatch=True overrides gate
                st_ok, res_ok = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": True, "allow_rig_mismatch": True}, match_info={"id": sk["skill_id"]})
                )))
                self.assertEqual(st_ok, 200)
                self.assertTrue(res_ok["executed"])

                st_tok, res_tok = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True, "allow_rig_mismatch": True}, match_info={"id": tk["task_id"]})
                )))
                self.assertEqual(st_tok, 200)
                self.assertTrue(res_tok["executed"])


# ---------------------------------------------------------------------------
# P1-13: move_one finite gripper & post-sag path_safe check
# ---------------------------------------------------------------------------

class TestP113MoveOneGripperAndPostSagPathSafe(unittest.TestCase):
    def test_move_one_rejects_non_finite_or_out_of_range_gripper(self):
        def _fake_dump():
            return {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]}

        with (
            mock.patch.object(planner_server, "EXECUTE", True),
            mock.patch.object(planner_server, "SHADOW", False),
            mock.patch.object(planner_server, "pg_mirror", return_value=None),
            mock.patch.object(planner_server, "dump_pose", side_effect=_fake_dump),
        ):
            for bad_g in (float("nan"), float("inf"), True, "1.0", -0.5, 9.0):
                with self.assertRaises(planner_server.GatewayError) as ctx:
                    planner_server.move_one({"q": list(sweep.HOME), "gripper": bad_g, "dry_run": True})
                self.assertEqual(ctx.exception.status, 400)

    def test_move_one_rechecks_path_safe_after_sag_compensation(self):
        def _fake_dump():
            return {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]}

        # First path_safe call (pre-sag) passes; second path_safe call (post-sag) fails -> 422!
        path_safe_calls = []

        def _fake_path_safe(start, end):
            path_safe_calls.append((start, end))
            return len(path_safe_calls) == 1

        with (
            mock.patch.object(planner_server, "EXECUTE", True),
            mock.patch.object(planner_server, "SHADOW", False),
            mock.patch.object(planner_server, "pg_mirror", return_value=None),
            mock.patch.object(planner_server, "dump_pose", side_effect=_fake_dump),
            mock.patch.object(sweep, "unpark_pose", side_effect=lambda q: np.asarray(q, dtype=float)),
            mock.patch.object(sweep, "path_safe", side_effect=_fake_path_safe),
        ):
            with self.assertRaises(planner_server.GatewayError) as ctx:
                planner_server.move_one({"q": list(sweep.HOME), "dry_run": True})
            self.assertEqual(ctx.exception.status, 422)
            self.assertIn("sag-compensated", str(ctx.exception))
            self.assertEqual(len(path_safe_calls), 2)


# ---------------------------------------------------------------------------
# P0-3 / P1-6 / P1-7 / P1-12: Static verification of live.html, phone.html, viewer.js
# ---------------------------------------------------------------------------

class TestWebUISafetyStaticChecks(unittest.TestCase):
    def test_live_phone_viewer_safety_invariants(self):
        live_html = (WEB_DIR / "live.html").read_text(encoding="utf-8")
        phone_html = (WEB_DIR / "phone.html").read_text(encoding="utf-8")
        viewer_js = (WEB_DIR / "viewer.js").read_text(encoding="utf-8")

        # P0-3
        self.assertNotIn("execute !== false", live_html)
        self.assertEqual(live_html.count("const willExecute = execute === true;"), 2)

        # P1-6
        m_stop = re.search(r'<button[^>]*id="stopAll"[^>]*>', live_html)
        self.assertIsNotNone(m_stop)
        self.assertNotIn("hidden", m_stop.group(0))
        self.assertNotIn("stopAllButton.hidden = !anyPlaying", live_html)
        self.assertRegex(live_html, r"#stopAll\s*\{[^}]*z-index:\s*(?:[7-9]\d|\d{3,})")
        self.assertIn('triggerEmergencyStop("escape_hotkey")', live_html)
        self.assertIn('triggerEmergencyStop("agent_stop")', live_html)
        self.assertIn("LIB.runningAbort.abort()", live_html)
        self.assertIn("E-STOP FAILED", live_html)

        m_phone_stop = re.search(r'<button[^>]*id="stopAll"[^>]*>', phone_html)
        self.assertIsNotNone(m_phone_stop)
        self.assertNotIn("hidden", m_phone_stop.group(0))
        self.assertIn('body: JSON.stringify({ arm: "all" })', phone_html)

        self.assertIn('RebotApi.postJson("/stop", { arm: "all" }', viewer_js)
        self.assertIn('estopButton.dataset.action = "estop"', viewer_js)
        self.assertNotIn("onExecute", viewer_js)

        # P1-7
        self.assertIn("let stopGen = 0;", live_html)
        self.assertIn("myStopGen !== stopGen", live_html)
        self.assertIn("let stopGen = 0;", phone_html)
        self.assertIn("myStopGen !== stopGen", phone_html)

        # P1-12
        self.assertIn("function evaluatePolicyFailClosed(", live_html)
        self.assertIn("executeApprovedPlan(dryRes.plan_id", live_html)
        self.assertIn("executeApprovedGroup(dryRes.group_id", live_html)
        self.assertIn("runManualMoveWithPolicy({ reverse: false })", live_html)
        self.assertIn("runManualMoveWithPolicy({ reverse: true })", live_html)
        self.assertIn('runLibraryWithPolicy("skill", sk)', live_html)
        self.assertIn('runLibraryWithPolicy("task", tk)', live_html)
        # Round 2: rig_match gate in confirm flows + viewer.js Escape E-Stop
        self.assertIn("dryRes.rig_match === false", live_html)
        self.assertIn('ev.key === "Escape" && (running || posting)', viewer_js)


class TestRound2GatewayAndUISafety(unittest.TestCase):
    def test_execute_group_refuses_if_member_plan_already_consumed(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            p_b601 = "20261227T120001Z-aaa001"
            p_so101 = "20261227T120002Z-bbb002"
            gid = "20261227T120003Z-ccc003"
            (out_dir / f"{p_b601}.json").write_text(
                json.dumps({"arm_id": "b601", "arm_kind": "b601", "ids": [1, 2, 3, 4, 5, 6, 7],
                            "waypoints": [{"t": 0.0, "q": [0.0] * 7}]}),
                encoding="utf-8",
            )
            (out_dir / f"{p_so101}.json").write_text(
                json.dumps({"arm_id": "so101", "arm_kind": "so101", "ids": [1, 2, 3, 4, 5, 6],
                            "waypoints": [{"t": 0.0, "q": [0.0] * 6}]}),
                encoding="utf-8",
            )
            (out_dir / f"{gid}.group.json").write_text(
                json.dumps({
                    "group_id": gid,
                    "sync": "simultaneous",
                    "created_at": time.time(),
                    "plans": {"b601": p_b601, "so101": p_so101},
                }),
                encoding="utf-8",
            )
            # Mark member plan already executed before execute_group_request
            self.assertTrue(planner_server.try_consume_plan(p_b601))
            reg = {
                "b601": multi_arm.ArmSpec(arm_id="b601", kind="b601", edge_url="http://127.0.0.1:8081", edge_token="", base_pose=(0.0, 0.0, 0.0, 0.0)),
                "so101": multi_arm.ArmSpec(arm_id="so101", kind="so101", edge_url="http://127.0.0.1:8082", edge_token="", base_pose=(0.5, 0.0, 0.0, 0.0)),
            }
            with (
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch("planner.groups.get_arm_registry", return_value=reg),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx:
                    planner_server.execute_group_request({"group_id": gid})
                self.assertEqual(ctx.exception.status, 409)
                self.assertIn(p_b601, str(ctx.exception))

    def test_execute_and_group_strict_fast_and_speed_validation(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            pid = "20261227T120004Z-ddd004"
            (out_dir / f"{pid}.json").write_text(
                json.dumps({"arm_id": "so101", "arm_kind": "so101", "ids": [1, 2, 3, 4, 5, 6],
                            "waypoints": [{"t": 0.0, "q": [0.0] * 6}]}),
                encoding="utf-8",
            )
            reg = {
                "so101": multi_arm.ArmSpec(arm_id="so101", kind="so101", edge_url="http://127.0.0.1:8082", edge_token="", base_pose=(0.5, 0.0, 0.0, 0.0)),
            }
            with (
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch("planner.edge.get_arm_registry", return_value=reg),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx1:
                    planner_server.execute_one({"id": pid, "arm": "so101", "fast": "false"})
                self.assertEqual(ctx1.exception.status, 400)
                for bad_speed in (True, "1.0", -1.0, 0.0, float("nan"), 10.0):
                    with self.assertRaises(planner_server.GatewayError) as ctx2:
                        planner_server.execute_one({"id": pid, "arm": "so101", "speed": bad_speed})
                    self.assertEqual(ctx2.exception.status, 400)
                # Plan must NOT have been consumed by invalid requests
                self.assertFalse(planner_server.is_plan_consumed(pid))

    def test_dry_run_rig_mismatched_skill_plan_cannot_bypass_via_direct_execute(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = library.LibraryStore(root / "lib")
            spec = {
                "targets": [{"tip": [0.40, 0.0, 0.08], "action": "press"}],
                "options": {"tool_axis": "x+", "entry": "vertical"},
                "provenance": {"source_exec_id": "20261227T120005Z-eee005", "rig_fingerprint": "rig-old", "arm_id": "b601"},
            }
            sk = store.create_skill(name="Pinned Skill", spec=spec, current_rig_fingerprint="rig-old")
            app = _make_capture_app(root, execute=True)
            app["library"] = store
            app["rig"] = SimpleNamespace(fingerprint="rig-new")

            calls = []

            async def _fake_planner_call(_app, path, body=None, **_kw):
                calls.append((path, body))
                if path == "/plan":
                    return 200, {"ok": True, "id": "20261227T120006Z-fff006", "execute": True, "summary": {}}
                return 200, {"ok": True, "executed": True}

            with mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner_call):
                st_dry, res_dry = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": False}, match_info={"id": sk["skill_id"]})
                )))
                self.assertEqual(st_dry, 200)
                self.assertFalse(res_dry["rig_match"])
                self.assertFalse(res_dry["can_execute"])
                pid = res_dry["plan_id"]

                # Direct POST /execute without allow_rig_mismatch=True must be refused (409)
                st_exec, res_exec = _resp_json(_run(capture_server.handle_execute(
                    _FakeRequest(app, {"id": pid})
                )))
                self.assertEqual(st_exec, 409)
                self.assertFalse(res_exec["executed"])
                self.assertFalse(any(p == "/execute" for p, _ in calls))

                # Explicit strict bool allow_rig_mismatch=True permits execution
                st_ok, res_ok = _resp_json(_run(capture_server.handle_execute(
                    _FakeRequest(app, {"id": pid, "allow_rig_mismatch": True})
                )))
                self.assertEqual(st_ok, 200)
                self.assertTrue(res_ok["executed"])

    def test_handle_execute_group_aborts_on_stop_epoch_during_recorder_start(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            calls = []

            from capture.common import bump_stop_epoch as _bump_capture_stop_epoch

            def _start_rec_and_stop(a):
                _bump_capture_stop_epoch(a)
                return [("cam1", object())], time.time()

            async def _fake_planner_call(_app, path, body=None, **_kw):
                calls.append(path)
                return 200, {"ok": True, "executed": True}

            with (
                mock.patch("capture.planning._start_group_recorders", side_effect=_start_rec_and_stop),
                mock.patch("capture.planning._stop_and_ingest_group_recorders", return_value={}),
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner_call),
            ):
                st, res = _resp_json(_run(capture_server.handle_execute_group(
                    _FakeRequest(app, {"group_id": "20261227T120007Z-abc123"})
                )))
                self.assertEqual(st, 409)
                self.assertTrue(res["stopped"])
                self.assertEqual(calls, [])


class TestRound3GatewayAndUISafety(unittest.TestCase):
    def test_r3_p1_1_shadow_propagation_across_execute_home_mcp_library_and_calibration(self):
        import os
        import library as library_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = library_mod.LibraryStore(root / "library")
            spec = {
                "arm_id": "b601",
                "targets": [{"point": [0.35, 0.0, 0.12], "action": "grasp"}],
                "options": {"min_z": 0.05},
            }
            sk = store.create_skill(name="Shadow Skill", spec=spec)
            task = store.create_task(
                name="Shadow Seq Task",
                mode="sequential",
                steps=[{"skill_id": sk["skill_id"]}],
            )
            app = _make_capture_app(root, execute=True)
            app["library"] = store
            app["camera"] = "rtsp://127.0.0.1:8554/cam"
            app["rig"] = SimpleNamespace(fingerprint="rig-a")

            forwarded = []

            async def _fake_planner_call(_app, path, body=None, **_kw):
                forwarded.append((path, dict(body or {})))
                if path == "/plan":
                    return 200, {"ok": True, "id": "20261227T130001Z-abc001", "execute": True, "summary": {}}
                if path == "/execute":
                    return 200, {"ok": True, "executed": False, "shadow": bool((body or {}).get("shadow")), "audit": {"ok": True}}
                if path == "/home":
                    return 200, {"ok": True, "executed": False, "shadow": bool((body or {}).get("shadow"))}
                return 200, {"ok": True}

            with (
                mock.patch.dict(os.environ, {"REBOT_SHADOW": "1"}),
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner_call),
            ):
                # 1a. handle_execute must inject shadow=True when REBOT_SHADOW=1
                st, _ = _resp_json(_run(capture_server.handle_execute(
                    _FakeRequest(app, {"id": "20261227T130001Z-abc001"})
                )))
                self.assertEqual(st, 200)
                self.assertTrue(forwarded[-1][1].get("shadow"))

                # 1b. handle_home must inject shadow=True when REBOT_SHADOW=1
                st_h, _ = _resp_json(_run(capture_server.handle_home(
                    _FakeRequest(app, {"arm": "so101"})
                )))
                self.assertEqual(st_h, 200)
                self.assertTrue(forwarded[-1][1].get("shadow"))

                # 1c. MCP home_arm and plan_and_execute_grasp must inject shadow=True
                from capture import mcp as capture_mcp
                ok_home, _ = _run(capture_mcp._dispatch_mcp_tool(
                    app, "s1", "home_arm", {"arm": "so101", "execute": True}
                ))
                self.assertTrue(ok_home)
                self.assertEqual(forwarded[-1][0], "/home")
                self.assertTrue(forwarded[-1][1].get("shadow"))

                ok_grasp, _ = _run(capture_mcp._dispatch_mcp_tool(
                    app,
                    "s1",
                    "plan_and_execute_grasp",
                    {"arm": "b601", "execute": True, "targets": [{"point": [0.35, 0.0, 0.12]}]},
                ))
                self.assertTrue(ok_grasp)
                self.assertEqual(forwarded[-1][0], "/execute")
                self.assertTrue(forwarded[-1][1].get("shadow"))

                # 1d. handle_calibrate and handle_identify_run(coverage) must be refused (403) in REBOT_SHADOW=1
                with self.assertRaises(web.HTTPForbidden):
                    _run(capture_server.handle_calibrate(_FakeRequest(app, {"confirm": True})))
                with self.assertRaises(web.HTTPForbidden):
                    _run(capture_server.handle_identify_run(_FakeRequest(app, {"mode": "coverage", "confirm": True})))

            # 1e. Per-request shadow=True on library skill replay & task run (even when REBOT_SHADOW=0)
            forwarded.clear()
            with (
                mock.patch.dict(os.environ, {"REBOT_SHADOW": "0"}),
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner_call),
            ):
                st_sk, res_sk = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": True, "shadow": True}, match_info={"id": sk["skill_id"]})
                )))
                self.assertEqual(st_sk, 200)
                self.assertTrue(res_sk.get("shadow"))
                self.assertFalse(res_sk.get("executed"))
                exec_calls = [b for p, b in forwarded if p == "/execute"]
                self.assertTrue(exec_calls and exec_calls[-1].get("shadow") is True)

                forwarded.clear()
                st_tk, res_tk = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True, "shadow": True}, match_info={"id": task["task_id"]})
                )))
                self.assertEqual(st_tk, 200)
                self.assertFalse(res_tk.get("executed"))
                exec_calls = [b for p, b in forwarded if p == "/execute"]
                self.assertTrue(exec_calls and exec_calls[-1].get("shadow") is True)

    def test_r3_p1_2_sequential_task_runner_aborts_on_edge_stopped_without_retry_or_skip(self):
        import library as library_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = library_mod.LibraryStore(root / "library")
            spec = {
                "arm_id": "b601",
                "targets": [{"point": [0.35, 0.0, 0.12], "action": "grasp"}],
                "options": {"min_z": 0.05},
            }
            sk1 = store.create_skill(name="Step1", spec=spec)
            sk2 = store.create_skill(name="Step2", spec=spec)
            task = store.create_task(
                name="Retry Skip Task",
                mode="sequential",
                stop_on_error=False,
                steps=[
                    {"skill_id": sk1["skill_id"], "on_fail": "retry_once"},
                    {"skill_id": sk2["skill_id"], "on_fail": "skip"},
                ],
            )
            app = _make_capture_app(root, execute=True)
            app["library"] = store

            exec_count = 0

            async def _fake_planner_call(_app, path, body=None, **_kw):
                nonlocal exec_count
                if path == "/plan":
                    return 200, {"ok": True, "id": f"20261227T13000{exec_count}Z-abc002", "execute": True, "summary": {}}
                if path == "/execute":
                    exec_count += 1
                    # Simulate direct planner/edge E-Stop (HTTP 200, ok=False, stopped=True)
                    # without bumping capture_server's stop_epoch!
                    return 200, {"ok": False, "executed": False, "stopped": True, "error": "halted on edge"}
                return 200, {"ok": True}

            with mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner_call):
                st, res = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True}, match_info={"id": task["task_id"]})
                )))
                self.assertEqual(exec_count, 1, "stopped step must NOT retry or advance to Step2")
                self.assertTrue(res["stopped"])
                self.assertFalse(res["ok"])
                self.assertEqual(len(res["steps"]), 1)

            # Also verify planner check_stop_epoch includes stopped=True in 409 payload
            ep = planner_server.get_stop_epoch()
            planner_server.bump_stop_epoch()
            with self.assertRaises(planner_server.GatewayError) as ctx:
                planner_server.check_stop_epoch(ep, context="test")
            self.assertEqual(ctx.exception.status, 409)
            self.assertTrue(ctx.exception.payload().get("stopped"))

    def test_r3_p1_3_escape_estop_active_during_tap_execute_and_library_skill_replay(self):
        viewer_js = (WEB_DIR / "viewer.js").read_text(encoding="utf-8")
        # Rig onRun must track running/posting and clear both in finally for Escape E-Stop
        m = re.search(r"async function onRun\b[\s\S]*?finally\s*\{\s*running = false;\s*posting = false;", viewer_js)
        self.assertIsNotNone(m, "Rig onRun must set running/posting and clear both in finally")
        self.assertIn("running = true;", m.group(0))
        self.assertIn("posting = true;", m.group(0))

        live_html = (WEB_DIR / "live.html").read_text(encoding="utf-8")
        m_sk = re.search(r"async function replaySkill\b[\s\S]*?finally\s*\{[\s\S]*?LIB\.runningAbort", live_html)
        self.assertIsNotNone(m_sk, "live.html replaySkill must track LIB.runningAbort for Escape E-Stop")

    def test_r3_p1_4_strict_min_clearance_and_hover_m_validation(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_capture_app(Path(td), execute=True)
            app["hover_m"] = 0.05
            app["vertical_hover_m"] = 0.02
            # handle_sequence_group must reject bool / string min_clearance_m
            for bad in (False, True, "0.0", "0.02", float("nan"), -0.01):
                with self.assertRaises(web.HTTPBadRequest):
                    _run(capture_server.handle_sequence_group(_FakeRequest(app, {
                        "arms": {"b601": {"targets": [{"point": [0.3, 0.0, 0.1]}]}},
                        "min_clearance_m": bad,
                    })))

            # handle_plan must reject bool / string / NaN / Inf / negative hover_m
            cap_id = "20261227T130005Z-abc005"
            cap_dir = app["captures"] / cap_id
            cap_dir.mkdir(parents=True, exist_ok=True)
            (cap_dir / "frame.jpg").write_bytes(b"fake")
            fake_calib = SimpleNamespace(K=np.eye(3), dist=np.zeros(5))
            fake_target = {"T_base_cam": np.eye(4).tolist(), "tap": {"u": 100.0, "v": 100.0}, "image_size": [640, 480]}
            with (
                mock.patch("capture.planning.resolve_calibration", return_value=cap_dir / "calib.json"),
                mock.patch("capture.planning.locate_options", return_value=SimpleNamespace(annotate="")),
                mock.patch("capture.planning.locator.locate_capture", return_value=dict(fake_target)),
                mock.patch("capture.planning.calib_mod.load", return_value=fake_calib),
            ):
                for bad_h in (False, True, "0.1", float("nan"), float("inf"), -0.05):
                    with self.assertRaises(web.HTTPBadRequest):
                        _run(capture_server.handle_plan(_FakeRequest(app, {
                            "capture": cap_id,
                            "hover_m": bad_h,
                        })))

    def test_r3_p1_5_move_one_consumes_move_id_and_rechecks_stop_epoch_after_io(self):
        # 1. Verify move_one consumes move_id so subsequent execute_one rejects replay with 409,
        #    and aborts if /stop fires during _check_edge_can_up.
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            plan_id = "20261227T130009Z-abc009"
            played = []

            def _fake_edge(method, path, body=None, timeout=10.0, arm=None):
                if path.startswith("/play"):
                    played.append((method, path))
                    return 200, {"ok": True, "executed": True, "stopped": False, "telemetry": {}}
                return 200, {"ok": True}

            fake_pose = {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0] * 7}

            with (
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "PG_DSN", ""),
                mock.patch.object(planner_server, "dump_pose", return_value=fake_pose),
                mock.patch.object(planner_server, "edge_request", side_effect=_fake_edge),
                mock.patch("planner.planning._check_edge_can_up", return_value=None),
                mock.patch("planner.planning.sweep.unpark_pose", return_value=np.zeros(6)),
                mock.patch("planner.planning.sweep.path_safe", return_value=(True, {})),
                mock.patch("planner.planning.sweep.gravity_sag", return_value=np.zeros(6)),
                mock.patch("planner.planning.traj.chain_series", return_value={"waypoints": [{"t": 0.0, "q": [0.0] * 7}, {"t": 0.5, "q": [0.05] + [0.0] * 6}]}),
                mock.patch("planner.planning.traj.validate", return_value={"ok": True}),
            ):
                res = planner_server.move_one({"id": plan_id, "targets": [[0.05, 0.0, 0.0, 0.0, 0.0, 0.0]]})
                self.assertTrue(res["ok"])
                self.assertEqual(len(played), 1)

                # Replaying the consumed move_id via execute_one must fail with 409
                with self.assertRaises(planner_server.GatewayError) as ctx_rep:
                    planner_server.execute_one({"id": plan_id})
                self.assertEqual(ctx_rep.exception.status, 409)

            # E-Stop firing inside _check_edge_can_up must abort move_one before POST /play
            played.clear()
            plan_id2 = "20261227T130010Z-abc010"

            def _can_up_then_stop(arm=None):
                planner_server.bump_stop_epoch()

            with (
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "PG_DSN", ""),
                mock.patch.object(planner_server, "dump_pose", return_value=fake_pose),
                mock.patch.object(planner_server, "edge_request", side_effect=_fake_edge),
                mock.patch("planner.planning._check_edge_can_up", side_effect=_can_up_then_stop),
                mock.patch("planner.planning.sweep.unpark_pose", return_value=np.zeros(6)),
                mock.patch("planner.planning.sweep.path_safe", return_value=(True, {})),
                mock.patch("planner.planning.sweep.gravity_sag", return_value=np.zeros(6)),
                mock.patch("planner.planning.traj.chain_series", return_value={"waypoints": [{"t": 0.0, "q": [0.0] * 7}, {"t": 0.5, "q": [0.05] + [0.0] * 6}]}),
                mock.patch("planner.planning.traj.validate", return_value={"ok": True}),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx_st:
                    planner_server.move_one({"id": plan_id2, "targets": [[0.05, 0.0, 0.0, 0.0, 0.0, 0.0]]})
                self.assertEqual(ctx_st.exception.status, 409)
                self.assertEqual(played, [], "POST /play must not fire if E-Stop occurred during _check_edge_can_up")


# ---------------------------------------------------------------------------
# Round 4 P1: CSRF, base_poses dry_run_only, group-member 409, stop-epoch race, /run Escape
# ---------------------------------------------------------------------------

class TestRound4GatewayAndUISafety(unittest.TestCase):
    def test_r4_p1_1_csrf_and_content_type_blocked_on_planner_and_capture(self):
        import io
        from email.message import Message

        # 1. planner_server._check_csrf + _body Content-Type enforcement
        def _make_handler(headers_dict, body_bytes=b'{"q":[0,0,0,0,0,0]}'):
            h = planner_server.Handler.__new__(planner_server.Handler)
            msg = Message()
            for k, v in headers_dict.items():
                msg[k] = v
            if body_bytes and "Content-Length" not in headers_dict:
                msg["Content-Length"] = str(len(body_bytes))
            h.headers = msg
            h.rfile = io.BytesIO(body_bytes)
            return h

        # Cross-site Sec-Fetch-Site -> 403
        with self.assertRaises(planner_server.GatewayError) as c1:
            _make_handler({"Host": "127.0.0.1:8000", "Sec-Fetch-Site": "cross-site"})._check_csrf()
        self.assertEqual(c1.exception.status, 403)

        # Cross-origin Origin -> 403
        with self.assertRaises(planner_server.GatewayError) as c2:
            _make_handler({"Host": "127.0.0.1:8000", "Origin": "https://evil.example"})._check_csrf()
        self.assertEqual(c2.exception.status, 403)

        # Origin: null -> 403
        with self.assertRaises(planner_server.GatewayError) as c3:
            _make_handler({"Host": "127.0.0.1:8000", "Origin": "null"})._check_csrf()
        self.assertEqual(c3.exception.status, 403)

        # Same-origin Origin + Host -> allowed
        _make_handler({"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8000", "Sec-Fetch-Site": "same-origin"})._check_csrf()

        # Non-empty body with text/plain -> 415
        with self.assertRaises(planner_server.GatewayError) as c4:
            _make_handler({"Host": "127.0.0.1:8000", "Content-Type": "text/plain"})._body()
        self.assertEqual(c4.exception.status, 415)

        # Valid application/json body -> parsed
        parsed = _make_handler({"Host": "127.0.0.1:8000", "Content-Type": "application/json; charset=utf-8"})._body()
        self.assertIn("q", parsed)

        # 2. capture_server token_middleware CSRF + Content-Type enforcement even when token == ""
        from capture import common as capture_common

        async def _run_capture_csrf():
            mw = capture_common.token_middleware("")

            class _Req:
                def __init__(self, method="POST", path="/home", headers=None, host="127.0.0.1:8443", content_length=12, content_type="application/json"):
                    self.method = method
                    self.path = path
                    self.headers = headers or {}
                    self.host = host
                    self.scheme = "http"
                    self.content_length = content_length
                    self.content_type = content_type

            async def _ok_handler(_req):
                return capture_common.web.json_response({"ok": True})

            r_xsite = await mw(_Req(headers={"Sec-Fetch-Site": "cross-site"}), _ok_handler)
            self.assertEqual(r_xsite.status, 403)
            r_xorig = await mw(_Req(headers={"Origin": "https://evil.example"}), _ok_handler)
            self.assertEqual(r_xorig.status, 403)
            r_txt = await mw(_Req(content_type="text/plain"), _ok_handler)
            self.assertEqual(r_txt.status, 415)
            # Non-JSON upload /capture with multipart is allowed when same-origin
            r_cap = await mw(_Req(path="/capture", content_type="multipart/form-data"), _ok_handler)
            self.assertEqual(r_cap.status, 200)
            # Same-origin application/json passes
            r_ok = await mw(_Req(headers={"Origin": "http://127.0.0.1:8443", "Sec-Fetch-Site": "same-origin"}), _ok_handler)
            self.assertEqual(r_ok.status, 200)

        asyncio.run(_run_capture_csrf())

    def test_r4_p1_2_and_3_base_poses_dry_run_only_and_standalone_group_member_refused(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # 1. Live /home with partner_static_q.base_poses override must fail closed with 409
            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx_home:
                    planner_server.home_arm_request({
                        "arm": "so101",
                        "partner_static_q": {
                            "arm": "b601",
                            "q": [0.0] * 7,
                            "base_poses": {"b601": [0, 0, 0, 0, 0, 0], "so101": [5.0, 5.0, 0, 0, 0, 0]},
                        },
                    })
                self.assertEqual(ctx_home.exception.status, 409)

            # 2. plan_group_request with base_poses override marks group and member plans dry_run_only,
            #    and normal group member plan is refused standalone via POST /execute (409).
            fake_b = _sample_b601_traj()
            fake_s = _sample_so101_traj()
            fake_s_summary = {"arm": "so101", "duration_s": 1.0, "waypoints": 2}

            def _fake_plan_targets(body):
                pid = planner_server.new_id()
                (out_dir / f"{pid}.json").write_text(json.dumps(fake_b), encoding="utf-8")
                return {"ok": True, "id": pid, "summary": {"duration_s": 1.0, "waypoints": 2}}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "plan_targets", side_effect=_fake_plan_targets),
                mock.patch("planner.edge.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch("planner.groups.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch.object(multi_arm, "plan_so101_request", side_effect=lambda *_a, **_kw: (dict(fake_s), dict(fake_s_summary))),
                mock.patch.object(multi_arm, "check_inter_arm_trajectories", return_value={"safe": True, "min_clearance_m": 0.2}),
            ):
                grp_override = planner_server.plan_group_request({
                    "sync": "rendezvous",
                    "frame": "arm",
                    "base_poses": {"b601": [0, 0, 0, 0, 0, 0], "so101": [5.0, 5.0, 0, 0, 0, 0]},
                    "arms": {
                        "b601": {"targets": [{"tip": [0.3, 0.0, 0.2]}], "gripper": "none"},
                        "so101": {"targets": [{"tip": [0.2, 0.0, 0.1]}]},
                    },
                })
                self.assertTrue(grp_override.get("dry_run_only"))
                with self.assertRaises(planner_server.GatewayError) as ctx_g_dry:
                    planner_server.execute_group_request({"group_id": grp_override["group_id"]})
                self.assertEqual(ctx_g_dry.exception.status, 409)

                # Normal group (no base_poses override): member plan MUST be refused standalone via execute_one
                grp_real = planner_server.plan_group_request({
                    "sync": "rendezvous",
                    "frame": "arm",
                    "arms": {
                        "b601": {"targets": [{"tip": [0.3, 0.0, 0.2]}], "gripper": "none"},
                        "so101": {"targets": [{"tip": [0.2, 0.0, 0.1]}]},
                    },
                })
                self.assertFalse(grp_real.get("dry_run_only", False))
                with self.assertRaises(planner_server.GatewayError) as ctx_member:
                    planner_server.execute_one({"id": grp_real["plans"]["so101"]})
                self.assertEqual(ctx_member.exception.status, 409)
                self.assertIn("belongs to multi-arm group", str(ctx_member.exception))

    def test_r4_p1_4_and_5_rendezvous_stop_epoch_abort_and_live_run_escape_estop(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            gid = "20261228T150000Z-abcdef"
            pid_b = "20261228T150000Z-ab0001"
            pid_s = "20261228T150000Z-ab0002"
            (out_dir / f"{pid_b}.json").write_text(json.dumps({**_sample_b601_traj(), "group_id": gid}), encoding="utf-8")
            (out_dir / f"{pid_s}.json").write_text(json.dumps({**_sample_so101_traj(), "group_id": gid}), encoding="utf-8")
            (out_dir / f"{gid}.group.json").write_text(json.dumps({
                "group_id": gid,
                "sync": "rendezvous",
                "created_at": time.time(),
                "plans": {"b601": pid_b, "so101": pid_s},
            }), encoding="utf-8")

            dispatched = []
            stopped_arms = []

            def _fake_arm_req(spec, method, path, body=None, timeout=30.0):
                if path == "/stop":
                    stopped_arms.append(spec.arm_id)
                    return 200, {"ok": True}
                dispatched.append(spec.arm_id)
                if spec.arm_id == "b601":
                    # Simulate operator pressing E-Stop right as arm 1 finishes!
                    planner_server.bump_stop_epoch()
                    return 200, {"ok": True, "executed": True, "stopped": False}
                return 200, {"ok": True, "executed": True, "stopped": False}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch("planner.edge.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch("planner.groups.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch.object(multi_arm, "arm_edge_request", side_effect=_fake_arm_req),
            ):
                res = planner_server.execute_group_request({"group_id": gid})
            self.assertFalse(res["ok"])
            self.assertEqual(dispatched, ["b601"], "so101 MUST NOT be dispatched after E-Stop bumped stop_epoch")
            self.assertIn("b601", stopped_arms)
            self.assertIn("so101", stopped_arms)

        # Verify live.html tracks CHAT.toolInFlight in /run slash command AND LIB.runningAbort in toolRunLibraryItem
        live_html = (Path(__file__).resolve().parents[3] / "apps" / "host" / "web" / "live.html").read_text(encoding="utf-8")
        self.assertIn('CHAT.toolInFlight = true;\n      let res;\n      try {\n        res = await runToolWithPolicy("run_library_item"', live_html)
        self.assertIn('const ac = args.execute === true ? new AbortController() : null;\n  if (ac && typeof LIB !== "undefined") LIB.runningAbort = ac;', live_html)

    def test_r5_p1_creation_stop_epoch_binding_and_cross_arm_forgery_guard(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            fake_b = _sample_b601_traj()
            fake_s = _sample_so101_traj()
            fake_s_summary = {"arm": "so101", "duration_s": 1.0, "waypoints": 2}

            # 1. Pre-E-Stop single-arm plan and group MUST be refused (409) after /stop even
            #    when POST /execute or POST /execute_group omits stop_epoch; shadow=True stays allowed.
            def _fake_plan_targets(body):
                pid = planner_server.new_id()
                (out_dir / f"{pid}.json").write_text(json.dumps(dict(fake_b)), encoding="utf-8")
                return {"ok": True, "id": pid, "summary": {"duration_s": 1.0, "waypoints": 2}}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "plan_targets", side_effect=_fake_plan_targets),
                mock.patch("planner.edge.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch("planner.groups.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch.object(multi_arm, "plan_so101_request", side_effect=lambda *_a, **_kw: (dict(fake_s), dict(fake_s_summary))),
                mock.patch.object(multi_arm, "check_inter_arm_trajectories", return_value={"safe": True, "min_clearance_m": 0.2}),
            ):
                # Plan single-arm SO-101 trajectory via real plan_targets (outside mock)
                from planner import planning as planner_planning
                p_single = planner_planning.plan_targets({
                    "arm": "so101",
                    "targets": [{"tip": [0.2, 0.0, 0.1]}],
                })
                # Plan multi-arm group via plan_group_request
                p_group = planner_server.plan_group_request({
                    "sync": "rendezvous",
                    "frame": "arm",
                    "arms": {
                        "b601": {"targets": [{"tip": [0.3, 0.0, 0.2]}], "gripper": "none"},
                        "so101": {"targets": [{"tip": [0.2, 0.0, 0.1]}]},
                    },
                })
                # E-Stop occurs before execute!
                planner_server.bump_stop_epoch()

                with self.assertRaises(planner_server.GatewayError) as ctx_s:
                    planner_server.execute_one({"id": p_single["id"]})
                self.assertEqual(ctx_s.exception.status, 409)
                self.assertTrue((ctx_s.exception.extra or {}).get("stopped"))

                # Shadow audit of the same pre-E-Stop plan is still permitted
                sh_s = planner_server.execute_one({"id": p_single["id"], "shadow": True})
                self.assertTrue(sh_s["ok"] and sh_s["shadow"])

                with self.assertRaises(planner_server.GatewayError) as ctx_g:
                    planner_server.execute_group_request({"group_id": p_group["group_id"]})
                self.assertEqual(ctx_g.exception.status, 409)
                self.assertTrue((ctx_g.exception.extra or {}).get("stopped"))

                # Shadow audit of the same pre-E-Stop group is still permitted
                sh_g = planner_server.execute_group_request({"group_id": p_group["group_id"], "shadow": True})
                self.assertTrue(sh_g["ok"] and sh_g["shadow"])

                # 2a. Nested arm mismatch (arms.b601.arm = "so101" or arms.so101.arm = "b601") -> 400
                with self.assertRaises(planner_server.GatewayError) as ctx_nest1:
                    planner_server.plan_group_request({
                        "sync": "simultaneous",
                        "arms": {
                            "b601": {"arm": "so101", "targets": [{"tip": [0.22, 0.0, 0.10]}]},
                            "so101": {"targets": [{"tip": [0.22, 0.0, 0.10]}]},
                        },
                    })
                self.assertEqual(ctx_nest1.exception.status, 400)

                with self.assertRaises(planner_server.GatewayError) as ctx_nest2:
                    planner_server.plan_group_request({
                        "sync": "simultaneous",
                        "arms": {
                            "b601": {"targets": [{"tip": [0.3, 0.0, 0.2]}]},
                            "so101": {"arm": "b601", "targets": [{"tip": [0.22, 0.0, 0.10]}]},
                        },
                    })
                self.assertEqual(ctx_nest2.exception.status, 400)

            # 2b. Even if planner returns an SO-101 6-DOF trajectory under b601 slot, refuse with 409
            def _forged_so101_plan(body):
                pid = planner_server.new_id()
                (out_dir / f"{pid}.json").write_text(json.dumps(dict(fake_s)), encoding="utf-8")
                return {"ok": True, "id": pid, "summary": {"duration_s": 1.0, "waypoints": 2}}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "plan_targets", side_effect=_forged_so101_plan),
                mock.patch("planner.edge.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch("planner.groups.get_arm_registry", return_value=_two_arm_registry()),
                mock.patch.object(multi_arm, "plan_so101_request", side_effect=lambda *_a, **_kw: (dict(fake_s), dict(fake_s_summary))),
            ):
                with self.assertRaises(planner_server.GatewayError) as ctx_kind:
                    planner_server.plan_group_request({
                        "sync": "simultaneous",
                        "arms": {
                            "b601": {"targets": [{"tip": [0.3, 0.0, 0.2]}]},
                            "so101": {"targets": [{"tip": [0.22, 0.0, 0.10]}]},
                        },
                    })
                self.assertEqual(ctx_kind.exception.status, 409)

    def test_r6_p1_move_stop_epoch_and_non_default_b601_arm_routing(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            reg = dict(_two_arm_registry())
            reg["b601_right"] = multi_arm.ArmSpec(
                arm_id="b601_right",
                kind="b601",
                edge_url="http://127.0.0.1:18089",
                base_pose=(0.6, 0.0, 0.0, 0.0),
            )
            fake_b = _sample_b601_traj()
            fake_s = _sample_so101_traj()
            fake_s_summary = {"arm": "so101", "duration_s": 1.0, "waypoints": 2}
            dumped_arms: list[str] = []

            def _fake_dump_pose(arm="b601"):
                dumped_arms.append(arm)
                return {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.3, 0.4, 0.0, 0.2, 0.0, 2.0]}

            class _FakeFilePlanner:
                Options = planner_server._GatewayOptions

                class PlanError(Exception):
                    pass

                @staticmethod
                def plan(_pose, _target, _opts):
                    return dict(fake_b), {"duration_s": 1.0, "waypoints": 2}

                @staticmethod
                def plan_sequence(_pose, _targets, _opts):
                    return dict(fake_b), {"duration_s": 1.0, "waypoints": 2, "markers": 1}

            played_arms: list[str] = []

            def _fake_edge_req(method, path, body=None, timeout=15.0, arm="b601"):
                if path.startswith("/play"):
                    played_arms.append(arm)
                    return 200, {"ok": True, "stopped": False, "telemetry": {}}
                if path == "/health":
                    return 200, {"ok": True, "can_up": True}
                return 200, {"ok": True}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(planner_server, "dump_pose", side_effect=_fake_dump_pose),
                mock.patch("planner.planning._file_planner", return_value=_FakeFilePlanner),
                mock.patch("planner.edge.get_arm_registry", return_value=reg),
                mock.patch("planner.groups.get_arm_registry", return_value=reg),
                mock.patch("planner.execution.get_arm_registry", return_value=reg),
                mock.patch("planner.execution._call_edge_request", side_effect=_fake_edge_req),
                mock.patch.object(multi_arm, "plan_so101_request", side_effect=lambda *_a, **_kw: (dict(fake_s), dict(fake_s_summary))),
                mock.patch.object(multi_arm, "check_inter_arm_trajectories", return_value={"safe": True, "min_clearance_m": 0.25}),
            ):
                # 1. move_one(dry_run=True) binds creation stop_epoch so E-Stop invalidates POST /execute.
                mv = planner_server.move_one({
                    "q": [0.0, 0.3, 0.4, 0.0, 0.2, 0.0],
                    "dry_run": True,
                })
                self.assertTrue(mv["ok"])
                planner_server.bump_stop_epoch()
                with self.assertRaises(planner_server.GatewayError) as ctx_mv:
                    planner_server.execute_one({"id": mv["id"]})
                self.assertEqual(ctx_mv.exception.status, 409)
                self.assertTrue((ctx_mv.exception.extra or {}).get("stopped"))

                # move_one rejects non-b601 arm with 400.
                with self.assertRaises(planner_server.GatewayError) as ctx_mv_arm:
                    planner_server.move_one({
                        "arm": "so101",
                        "q": [0.0, 0.3, 0.4, 0.0, 0.2, 0.0],
                        "dry_run": True,
                    })
                self.assertEqual(ctx_mv_arm.exception.status, 400)

                # 2. Single-arm plan_targets for non-default B601 arm 'b601_right' dumps 'b601_right',
                #    stamps arm_id='b601_right', rejects execute on 'b601' (409), and executes on 'b601_right'.
                dumped_arms.clear()
                pl = planner_server.plan_targets({
                    "arm": "b601_right",
                    "targets": [{"tip": [0.3, 0.0, 0.2]}],
                    "tip_offset_m": 0.035,
                    "gripper": "none",
                })
                self.assertEqual(pl["arm"], "b601_right")
                self.assertEqual(dumped_arms, ["b601_right"])

                with self.assertRaises(planner_server.GatewayError) as ctx_wrong_arm:
                    planner_server.execute_one({"id": pl["id"], "arm": "b601"})
                self.assertEqual(ctx_wrong_arm.exception.status, 409)

                ex = planner_server.execute_one({"id": pl["id"]})
                self.assertTrue(ex["ok"])
                self.assertEqual(played_arms, ["b601_right"])

                # 3. plan_group_request for 'b601_right' forwards arm='b601_right' (never stripping to 'b601').
                dumped_arms.clear()
                grp = planner_server.plan_group_request({
                    "sync": "simultaneous",
                    "frame": "arm",
                    "arms": {
                        "b601_right": {
                            "targets": [{"tip": [0.3, 0.0, 0.2]}],
                            "tip_offset_m": 0.035,
                            "gripper": "none",
                        },
                        "so101": {"targets": [{"tip": [0.2, 0.0, 0.1]}]},
                    },
                })
                self.assertTrue(grp["ok"])
                self.assertEqual(dumped_arms, ["b601_right"])

    def test_r7_p1_b601_world_frame_transform_and_capture_min_z_for_non_default_b601(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            reg = dict(_two_arm_registry())
            reg["b601_right"] = multi_arm.ArmSpec(
                arm_id="b601_right",
                kind="b601",
                edge_url="http://127.0.0.1:18089",
                base_pose=(0.55, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
            fake_b = _sample_b601_traj()
            fake_s = _sample_so101_traj()
            fake_s_summary = {"arm": "so101", "duration_s": 1.0, "waypoints": 2}
            seen_targets: list[dict] = []

            class _CaptureFilePlanner:
                Options = planner_server._GatewayOptions

                class PlanError(Exception):
                    pass

                @staticmethod
                def plan(_pose, target, _opts):
                    seen_targets.append(dict(target))
                    return dict(fake_b), {"duration_s": 1.0, "waypoints": 2}

                @staticmethod
                def plan_sequence(_pose, targets, _opts):
                    seen_targets.extend(dict(t) for t in targets)
                    return dict(fake_b), {"duration_s": 1.0, "waypoints": 2, "markers": len(targets)}

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(
                    planner_server,
                    "dump_pose",
                    return_value={"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.3, 0.4, 0.0, 0.2, 0.0, 2.0]},
                ),
                mock.patch("planner.planning._file_planner", return_value=_CaptureFilePlanner),
                mock.patch("planner.edge.get_arm_registry", return_value=reg),
                mock.patch("planner.groups.get_arm_registry", return_value=reg),
                mock.patch.object(multi_arm, "plan_so101_request", side_effect=lambda *_a, **_kw: (dict(fake_s), dict(fake_s_summary))),
                mock.patch.object(multi_arm, "check_inter_arm_trajectories", return_value={"safe": True, "min_clearance_m": 0.25}),
            ):
                # 1. Single-arm POST /plan with arm='b601_right' and frame='world' converts tip & via via base_pose.
                seen_targets.clear()
                pl = planner_server.plan_targets({
                    "arm": "b601_right",
                    "frame": "world",
                    "targets": [{"tip": [0.85, 0.0, 0.20], "via": [[0.85, 0.0, 0.30]]}],
                    "tip_offset_m": 0.035,
                    "gripper": "alternate",
                })
                self.assertTrue(pl["ok"])
                self.assertEqual(len(seen_targets), 1)
                self.assertAlmostEqual(seen_targets[0]["point"][0], 0.30, places=4)
                self.assertAlmostEqual(seen_targets[0]["via"][0][0], 0.30, places=4)

                # Invalid frame must be rejected with 400.
                with self.assertRaises(planner_server.GatewayError) as ctx_frame:
                    planner_server.plan_targets({
                        "arm": "b601_right",
                        "frame": "bogus",
                        "targets": [{"tip": [0.85, 0.0, 0.20]}],
                        "tip_offset_m": 0.035,
                        "gripper": "none",
                    })
                self.assertEqual(ctx_frame.exception.status, 400)

                # 2. plan_group_request with frame='world' and nested arm_body['frame']='world'
                #    MUST convert b601_right tip ONCE (0.85 -> 0.30), never twice (not -0.25).
                seen_targets.clear()
                grp = planner_server.plan_group_request({
                    "sync": "simultaneous",
                    "frame": "world",
                    "arms": {
                        "b601_right": {
                            "frame": "world",
                            "targets": [{"tip": [0.85, 0.0, 0.20]}],
                            "tip_offset_m": 0.035,
                            "gripper": "none",
                        },
                        "so101": {"targets": [{"tip": [0.2, 0.0, 0.1]}]},
                    },
                })
                self.assertTrue(grp["ok"])
                self.assertEqual(len(seen_targets), 1)
                self.assertAlmostEqual(seen_targets[0]["point"][0], 0.30, places=4)

        # 3. capture._prepare_arm_sequence_body classifies 'b601_right' as B601 (enforcing app['min_z']=0.11,
        #    forwarding arm='b601_right' and frame='world'), while 'so101' keeps plane_z+0.005=0.055.
        from capture.planning import _prepare_arm_sequence_body

        fake_app = {
            "plane_z": 0.05,
            "min_z": 0.11,
            "vertical_min_z": 0.08,
            "tool_axis": "horizontal",
            "yaw": 0.0,
            "tip_m": 0.035,
            "_arms_cache": {"arms": {"b601_right": {"kind": "b601"}, "so101": {"kind": "so101"}}},
        }
        prep_low, err_low = _prepare_arm_sequence_body(
            fake_app,
            {"arm": "b601_right", "targets": [{"tip": [0.85, 0.0, 0.07]}]},
            arm_id="b601_right",
            frame="world",
        )
        self.assertIsNone(prep_low)
        self.assertIsNotNone(err_low)
        self.assertIn("0.110", err_low["error"])

        prep_ok, err_ok = _prepare_arm_sequence_body(
            fake_app,
            {"arm": "b601_right", "targets": [{"tip": [0.85, 0.0, 0.15]}]},
            arm_id="b601_right",
            frame="world",
        )
        self.assertIsNone(err_ok)
        self.assertEqual(prep_ok["plan_req"]["arm"], "b601_right")
        self.assertEqual(prep_ok["plan_req"]["frame"], "world")
        self.assertAlmostEqual(prep_ok["plan_req"]["options"]["min_z"], 0.11, places=4)

        prep_so, err_so = _prepare_arm_sequence_body(
            fake_app,
            {"arm": "so101", "targets": [{"tip": [0.20, 0.0, 0.07]}]},
            arm_id="so101",
            frame="world",
        )
        self.assertIsNone(err_so)
        self.assertAlmostEqual(prep_so["plan_req"]["options"]["min_z"], 0.055, places=4)

    def test_r8_p1_simultaneous_speed_refusal_and_per_arm_frame_validation(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            reg = dict(_two_arm_registry())
            reg["b601_right"] = multi_arm.ArmSpec(
                arm_id="b601_right",
                kind="b601",
                edge_url="http://127.0.0.1:18089",
                base_pose=(0.55, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
            fake_b = _sample_b601_traj()
            fake_s = _sample_so101_traj()
            fake_s_summary = {"arm": "so101", "duration_s": 1.0, "waypoints": 2}
            seen_b_targets: list[dict] = []
            seen_so_frames: list[str] = []

            class _CaptureFilePlanner:
                Options = planner_server._GatewayOptions

                class PlanError(Exception):
                    pass

                @staticmethod
                def plan(_pose, target, _opts):
                    seen_b_targets.append(dict(target))
                    return dict(fake_b), {"duration_s": 1.0, "waypoints": 2}

                @staticmethod
                def plan_sequence(_pose, targets, _opts):
                    seen_b_targets.extend(dict(t) for t in targets)
                    return dict(fake_b), {"duration_s": 1.0, "waypoints": 2, "markers": len(targets)}

            def _capture_so101(req_body, _spec):
                seen_so_frames.append(str(req_body.get("frame")))
                return dict(fake_s), dict(fake_s_summary)

            with (
                mock.patch.object(planner_server, "OUT_DIR", out_dir),
                mock.patch.object(planner_server, "EXECUTE", True),
                mock.patch.object(planner_server, "SHADOW", False),
                mock.patch.object(planner_server, "pg_mirror", return_value=None),
                mock.patch.object(
                    planner_server,
                    "dump_pose",
                    return_value={"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.3, 0.4, 0.0, 0.2, 0.0, 2.0]},
                ),
                mock.patch("planner.planning._file_planner", return_value=_CaptureFilePlanner),
                mock.patch("planner.edge.get_arm_registry", return_value=reg),
                mock.patch("planner.groups.get_arm_registry", return_value=reg),
                mock.patch.object(multi_arm, "plan_so101_request", side_effect=_capture_so101),
                mock.patch.object(multi_arm, "check_inter_arm_trajectories", return_value={"safe": True, "min_clearance_m": 0.25}),
            ):
                # 1a. Per-arm B601 frame='world' under top-level frame='arm' MUST transform (0.85 -> 0.30).
                seen_b_targets.clear()
                seen_so_frames.clear()
                grp_sim = planner_server.plan_group_request({
                    "sync": "simultaneous",
                    "frame": "arm",
                    "arms": {
                        "b601_right": {
                            "frame": "world",
                            "targets": [{"tip": [0.85, 0.0, 0.20]}],
                            "tip_offset_m": 0.035,
                            "gripper": "none",
                        },
                        "so101": {"targets": [{"tip": [0.20, 0.0, 0.10]}]},
                    },
                })
                self.assertTrue(grp_sim["ok"])
                self.assertAlmostEqual(seen_b_targets[0]["point"][0], 0.30, places=4)
                self.assertEqual(seen_so_frames, ["arm"])

                # 1b. Per-arm B601 frame='arm' under top-level frame='world' MUST NOT transform (stays 0.30),
                #     and empty arms.so101.frame="" MUST inherit top-level frame='world'.
                seen_b_targets.clear()
                seen_so_frames.clear()
                grp_rv = planner_server.plan_group_request({
                    "sync": "rendezvous",
                    "frame": "world",
                    "arms": {
                        "b601_right": {
                            "frame": "arm",
                            "targets": [{"tip": [0.30, 0.0, 0.20]}],
                            "tip_offset_m": 0.035,
                            "gripper": "none",
                        },
                        "so101": {"frame": "", "targets": [{"tip": [0.20, 0.0, 0.10]}]},
                    },
                })
                self.assertTrue(grp_rv["ok"])
                self.assertAlmostEqual(seen_b_targets[0]["point"][0], 0.30, places=4)
                self.assertEqual(seen_so_frames, ["world"])

                # 1c. Invalid per-arm frame in plan_group_request and single-arm SO-101 plan_targets -> 400.
                with self.assertRaises(planner_server.GatewayError) as ctx_gf:
                    planner_server.plan_group_request({
                        "sync": "simultaneous",
                        "frame": "world",
                        "arms": {
                            "b601_right": {"frame": "base", "targets": [{"tip": [0.30, 0.0, 0.20]}]},
                            "so101": {"targets": [{"tip": [0.20, 0.0, 0.10]}]},
                        },
                    })
                self.assertEqual(ctx_gf.exception.status, 400)

                with self.assertRaises(planner_server.GatewayError) as ctx_sf:
                    planner_server.plan_targets({
                        "arm": "so101",
                        "frame": "wrold",
                        "targets": [{"tip": [0.20, 0.0, 0.10]}],
                    })
                self.assertEqual(ctx_sf.exception.status, 400)

                # 2. execute_group_request MUST reject speed != 1.0 and fast=True for sync='simultaneous' (400),
                #    while still allowing them for sync='rendezvous'.
                with self.assertRaises(planner_server.GatewayError) as ctx_sp:
                    planner_server.execute_group_request({"group_id": grp_sim["group_id"], "speed": 2.0})
                self.assertEqual(ctx_sp.exception.status, 400)

                with self.assertRaises(planner_server.GatewayError) as ctx_fa:
                    planner_server.execute_group_request({"group_id": grp_sim["group_id"], "fast": True})
                self.assertEqual(ctx_fa.exception.status, 400)

                # Rendezvous group still permits speed=1.5 (mock edge execution).
                with mock.patch.object(
                    multi_arm,
                    "arm_edge_request",
                    return_value=(200, {"ok": True, "executed": True, "stopped": False, "telemetry": {}}),
                ):
                    rv_res = planner_server.execute_group_request({"group_id": grp_rv["group_id"], "speed": 1.5})
                self.assertTrue(rv_res["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
