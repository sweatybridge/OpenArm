#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Postgres substrate parity & RPC tests for all 4 migrated capabilities:
  1. Rolling EWMA world.object_priors + pgvector visual lookup
  2. Rust pgrx probe telemetry & grasp summary parity + evidence.record_probe_telemetry + regrading
  3. Rust pgrx SO-101 FK / trajectory / return-home parity + plan_so101_one / plan_so101_home_one
  4. Durable eval.probe_routing_run / eval.probe_routing_case tracking
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
SUBSTRATE_DIR = TESTS_DIR.parent
HOST_DIR = SUBSTRATE_DIR.parent
APP_DIR = HOST_DIR / "lib"
GATEWAY_DIR = HOST_DIR / "gateway"
if str(GATEWAY_DIR) not in sys.path:
    sys.path.insert(0, str(GATEWAY_DIR))
for p in (str(SUBSTRATE_DIR), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import b601_ik  # noqa: E402
import object_priors  # noqa: E402
import planner_server  # noqa: E402
import probe_telemetry  # noqa: E402
import so101_ik  # noqa: E402
import store as substrate_store  # noqa: E402


def _ik_q(xyz: tuple[float, float, float], j6: float = 0.0) -> list[float]:
    R = np.diag([1.0, -1.0, -1.0])
    target = b601_ik.pose(np.array(xyz, dtype=float), R)
    seed = np.array([0.0, 0.4, 0.8, 0.3, 0.2, 0.0], dtype=float)
    res = b601_ik.ik(target, seed)
    q = res[0] if isinstance(res, tuple) else res
    assert q is not None, f"IK failed for {xyz}"
    out = [float(v) for v in q[:6]]
    out[5] = float(j6)
    return out


def _interp(q0: list[float], q1: list[float], t0: float, t1: float, steps: int) -> list[dict]:
    out = []
    for k in range(steps):
        a = float(k) / float(max(1, steps - 1))
        out.append({
            "t": round(t0 + a * (t1 - t0), 3),
            "q": [q0[i] + a * (q1[i] - q0[i]) for i in range(7)],
            "tau": [0.0] * 7,
        })
    return out


def _sample(t: float, q: list[float], tau: list[float] | None = None, offset: list[float] | None = None) -> dict:
    meas = list(q)
    if offset:
        for i, dv in enumerate(offset):
            meas[i] += float(dv)
    s = {"t": round(float(t), 3), "cmd": list(q), "meas": meas}
    if tau is not None:
        s["tau"] = [float(v) for v in tau]
    return s


def test_rolling_priors_and_pgvector(st: substrate_store.SubstrateStore) -> None:
    ws = "test-priors-pg"
    priors = object_priors.ObjectPriorStore(Path("/tmp/unused-priors.json"), pg_store=st, workspace_id=ws)

    emb1 = [0.0] * 768
    emb1[0] = 1.0
    emb1[1] = 0.05

    r1 = priors.upsert({
        "object_key": "amber-vial-29mm",
        "cap_diameter_mm": 29.0,
        "stiffness_nm_per_rad": 30.0,
        "uncap_turns": 1.5,
        "breakaway_tq6_nm": 0.60,
        "closure_type": "screw",
        "payload_class": "light",
        "recommended_force_profile": "standard",
        "embedding": emb1,
    })
    assert r1["sample_count"] == 1
    assert r1["closure_type"] == "screw"
    assert r1["has_embedding"] is True

    # Second sample should blend via EWMA (alpha=0.35), not blindly overwrite.
    r2 = priors.upsert({
        "object_key": "amber-vial-29mm",
        "stiffness_nm_per_rad": 20.0,
        "uncap_turns": 2.0,
    })
    assert r2["sample_count"] == 2
    assert abs(r2["stiffness_nm_per_rad"] - 26.5) < 0.05, r2
    assert abs(r2["uncap_turns"] - 1.675) < 0.01, r2
    assert abs(r2["uncap_turns_min"] - 1.5) < 1e-6
    assert abs(r2["uncap_turns_max"] - 2.0) < 1e-6

    # Lookup 1: exact key
    f_key = priors.lookup(object_key="amber-vial-29mm")
    assert f_key is not None and f_key["match_kind"] == "exact_key"

    # Lookup 2: visual pgvector cosine match without object_key
    query_emb = [0.0] * 768
    query_emb[0] = 0.99
    query_emb[1] = 0.08
    f_vis = priors.lookup(embedding=query_emb, cap_diameter_mm=30.0)
    assert f_vis is not None and f_vis["match_kind"] == "visual_embedding", f_vis
    assert f_vis["cosine_distance"] is not None and f_vis["cosine_distance"] < 0.05

    # Lookup 3: diameter match fallback
    f_diam = priors.lookup(cap_diameter_mm=30.5)
    assert f_diam is not None and f_diam["match_kind"] == "diameter_mm", f_diam
    print("ok   rolling EWMA object_priors + pgvector visual lookup")


def test_probe_telemetry_parity_and_regrade(st: substrate_store.SubstrateStore) -> None:
    urdf = st.read_robot_urdf()
    assert urdf, "world.robot_model must be seeded"

    # 1) summarize_grasp_telemetry parity
    tel_gs = {
        "gripper_contacts": [
            {"reason": "deformation_cap", "stiffness_nm_per_rad": 8.4, "deformation_rad": 0.11},
        ],
        "grasp_slips": [],
        "samples": [{"t": 0.5, "tau": [0.0, 0.1, 0.1, 0.0, 0.0, 0.42, -1.35]}],
    }
    py_gs = planner_server.summarize_grasp_telemetry(tel_gs)
    pg_gs = st.scalar("SELECT rebot_summarize_grasp_telemetry(%s::jsonb)", (json.dumps(tel_gs),))
    assert pg_gs == py_gs, f"grasp_summary mismatch:\nPG={pg_gs}\nPY={py_gs}"

    # 2) twist_detachment (snap + screw) parity
    q_open = _ik_q((0.26, 0.0, 0.14), j6=0.0) + [2.5]
    q_close = _ik_q((0.26, 0.0, 0.14), j6=0.0) + [0.6]
    q_tw = _ik_q((0.26, 0.0, 0.14), j6=math.radians(20.0)) + [0.6]
    q_lift = _ik_q((0.26, 0.0, 0.152), j6=math.radians(20.0)) + [0.6]
    q_rel = list(q_lift[:6]) + [2.5]
    tw_traj = {
        "waypoints": (
            _interp(q_open, q_close, 0.0, 0.5, 5)
            + _interp(q_close, q_close, 0.6, 1.0, 4)
            + _interp(q_close, q_tw, 1.1, 2.0, 8)
            + _interp(q_tw, q_lift, 2.1, 3.0, 8)
            + _interp(q_lift, q_lift, 3.1, 3.5, 4)
            + _interp(q_lift, q_rel, 3.6, 4.1, 4)
        ),
        "capture": {"targets": [{"action": "twist", "hold_t_start": 0.6, "hold_t_end": 4.1}]},
    }
    tw_tel = {
        "gripper_contacts": [{"reason": "torque_cap", "stiffness_nm_per_rad": 26.0, "deformation_rad": 0.02}],
        "samples": [_sample(wp["t"], wp["q"], tau=[0.0, 0.1, 0.1, 0.05, 0.05, 0.05, -0.9]) for wp in tw_traj["waypoints"]],
    }
    py_tw = probe_telemetry.evaluate_trajectory_probe(tw_traj, tw_tel)
    pg_tw = st.scalar("SELECT rebot_evaluate_probe(%s, %s::jsonb, %s::jsonb)", (urdf, json.dumps(tw_traj), json.dumps(tw_tel)))
    for k in ("probe_kind", "detached", "verdict", "closure_hint", "cap_held_in_lift"):
        assert pg_tw[k] == py_tw[k], f"twist_detachment mismatch on {k}: PG={pg_tw[k]} PY={py_tw[k]}"

    # 3) press_contact (actuated_click) parity
    q_ab = _ik_q((0.28, 0.0, 0.18)) + [0.05]
    q_bt = _ik_q((0.28, 0.0, 0.14)) + [0.05]
    pr_traj = {
        "waypoints": (
            _interp(q_ab, q_ab, 0.0, 0.4, 4)
            + _interp(q_ab, q_bt, 0.5, 1.5, 8)
            + _interp(q_bt, q_bt, 1.6, 2.2, 5)
            + _interp(q_bt, q_ab, 2.3, 3.1, 6)
        ),
        "capture": {"targets": [{"action": "press", "hold_t_start": 1.6, "hold_t_end": 2.2}]},
    }
    pr_tel = {
        "samples": [
            _sample(
                wp["t"], wp["q"],
                tau=[0.0, 1.1 if 0.5 <= wp["t"] < 1.6 else (0.45 if 1.6 <= wp["t"] <= 2.2 else 0.05), 0.1, 0.05, 0.05, 0.0, 0.0],
            )
            for wp in pr_traj["waypoints"]
        ],
    }
    py_pr = probe_telemetry.evaluate_trajectory_probe(pr_traj, pr_tel)
    pg_pr = st.scalar("SELECT rebot_evaluate_probe(%s, %s::jsonb, %s::jsonb)", (urdf, json.dumps(pr_traj), json.dumps(pr_tel)))
    assert pg_pr["probe_kind"] == "press_contact" and pg_pr["verdict"] == py_pr["verdict"] == "actuated_click"

    # 4) slide_friction (snagged_or_blocked) parity
    q_a = _ik_q((0.25, -0.04, 0.14)) + [0.5]
    q_b = _ik_q((0.25, 0.05, 0.14)) + [0.5]
    sl_traj = {
        "waypoints": _interp(q_a, q_a, 0.0, 0.4, 4) + _interp(q_a, q_b, 0.5, 2.0, 10) + _interp(q_b, q_b, 2.1, 2.5, 4),
        "capture": {"targets": [
            {"action": "grasp", "hold_t_start": 0.0, "hold_t_end": 0.4},
            {"action": "slide_to", "hold_t_start": 2.0, "hold_t_end": 2.5},
        ]},
    }
    sl_tel = {
        "samples": [
            _sample(
                wp["t"], wp["q"],
                tau=[2.1 if 0.5 <= wp["t"] <= 2.0 else 0.1, 0.1, 0.1, 0.05, 0.05, 0.0, -0.8],
                offset=[0.09 if 0.5 <= wp["t"] <= 2.0 else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
            for wp in sl_traj["waypoints"]
        ],
    }
    py_sl = probe_telemetry.evaluate_trajectory_probe(sl_traj, sl_tel)
    pg_sl = st.scalar("SELECT rebot_evaluate_probe(%s, %s::jsonb, %s::jsonb)", (urdf, json.dumps(sl_traj), json.dumps(sl_tel)))
    assert pg_sl["probe_kind"] == "slide_friction" and pg_sl["verdict"] == py_sl["verdict"] == "snagged_or_blocked"

    # 5) grasp_lift with SO-101 partner load spike parity
    q_go = _ik_q((0.26, 0.0, 0.12)) + [2.5]
    q_gc = _ik_q((0.26, 0.0, 0.12)) + [0.6]
    q_gh = _ik_q((0.26, 0.0, 0.20)) + [0.6]
    gl_traj = {
        "waypoints": _interp(q_go, q_gc, 0.0, 0.5, 4) + _interp(q_gc, q_gc, 0.6, 1.1, 5) + _interp(q_gc, q_gh, 1.2, 2.2, 8) + _interp(q_gh, q_gh, 2.3, 2.9, 5),
        "capture": {"targets": [{"action": "grasp", "hold_t_start": 0.6, "hold_t_end": 1.1}]},
    }
    gl_tel = {"samples": [_sample(wp["t"], wp["q"], tau=[0.0, 0.25 if wp["t"] >= 1.2 else 0.05, 0.1, 0.05, 0.05, 0.0, -1.0]) for wp in gl_traj["waypoints"]]}
    so101_base = [5.0] * 6
    so101_snaps = [{"t": 1.6, "load_pct": [5.0, 22.0, 5.0, 5.0, 5.0, 5.0]}]
    py_gl = probe_telemetry.evaluate_trajectory_probe(gl_traj, gl_tel, so101_baseline_loads=so101_base, so101_probe_samples=so101_snaps)
    pg_gl = st.scalar(
        "SELECT rebot_evaluate_probe(%s, %s::jsonb, %s::jsonb, %s::float8[], %s::jsonb)",
        (urdf, json.dumps(gl_traj), json.dumps(gl_tel), so101_base, json.dumps(so101_snaps)),
    )
    assert pg_gl["verdict"] == py_gl["verdict"] == "resisted_or_stuck"
    assert abs(pg_gl["so101_load_delta_pct"] - py_gl["so101_load_delta_pct"]) < 1e-6

    # 6) Single-round-trip evidence.record_probe_telemetry + evidence.regrade_probe_observations
    pid = st.scalar(
        "SELECT _plan_persist(%s, %s, %s::jsonb, %s::jsonb, %s::jsonb)",
        ("default", "b601", json.dumps(tw_traj), json.dumps({"waypoints": len(tw_traj["waypoints"])}), json.dumps({})),
    )
    rec = st.record_probe_telemetry(
        "default", pid, pid, "b601",
        json.dumps(tw_tel).encode("utf-8"),
        "default",
    )
    assert rec["obs_id"] is not None
    assert rec["grasp_summary"]["suggested_profile"] == "standard"
    assert rec["probe_result"]["detached"] is True
    assert rec["probe_result"]["closure_hint"] == "snap_or_loose"

    # Retroactively regrade with stricter cap_hold_min_torque_nm=2.0 -> flips to jaw slip!
    regraded = st.regrade_probe_observations("default", probe_kind="twist_detachment", thresholds={"cap_hold_min_torque_nm": 2.0})
    row = next((r for r in regraded if r["plan_id"] == pid), None)
    assert row is not None and row["verdict"] == "still_threaded_jaw_slip", row
    print("ok   Rust pgrx probe telemetry parity + record_probe_telemetry + retroactive regrade")


def test_so101_planner_parity(st: substrate_store.SubstrateStore) -> None:
    # 1) FK parity across 5 poses
    poses = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.2, -0.5, 0.8, 0.4, -1.5708],
        [-0.6, 0.6, -0.7, -0.9, 1.2],
        list(so101_ik.HOME_Q6[:5]),
        [0.1, 0.7, 0.8, -1.4, -1.5708],
    ]
    for q5 in poses:
        py_T = so101_ik.forward(q5)
        pg_fk = st.scalar("SELECT rebot_so101_fk_pose(%s::float8[])", (q5,))
        err = np.linalg.norm(np.array(pg_fk["tip_m"]) - py_T[:3, 3])
        assert err < 1e-10, f"SO-101 FK mismatch {err} for {q5}"

    # 2) plan_so101_one parity (horizontal side grasp + pitch_down_deg + park sag start pose)
    sagged_start = [0.0, -1.80, 1.67, 1.35, -1.5708, 0.0]
    targets = [{"tip": [0.31, 0.0, 0.03], "action": "grasp", "approach_dir": "horizontal", "pitch_down_deg": 14.0, "approach_m": 0.0, "hold_s": 0.2}]
    opts = {"no_return": True}
    py_traj = so101_ik.plan_so101_trajectory(sagged_start, targets, no_return=True)
    pg_res = st.plan_so101_one("default", {"q": sagged_start}, targets, opts, "none", "so101")
    assert pg_res["plan_id"]
    pg_traj = pg_res["payload"]
    assert len(pg_traj["waypoints"]) == len(py_traj["waypoints"]), (len(pg_traj["waypoints"]), len(py_traj["waypoints"]))
    assert abs(pg_traj["duration_s"] - py_traj["duration_s"]) < 1e-3
    assert np.linalg.norm(np.array(pg_traj["end_tcp"]) - np.array(py_traj["end_tcp"])) < 1e-3
    assert st.read_plan_blob(pg_res["plan_id"]) is not None

    # 3) plan_so101_one twist parity (allow +-2 steps for banker's vs half-away rounding on 0.25s*50Hz=12.5)
    tw_targets = [{"tip": [0.26, 0.0, 0.08], "action": "twist", "twist_deg": 90.0, "twist_step_deg": 90.0}]
    py_tw_traj = so101_ik.plan_so101_trajectory([0.0, 0.0, 0.0, 0.0, 0.0, 1.5], tw_targets, no_return=True)
    pg_tw_res = st.plan_so101_one("default", {"q": [0.0, 0.0, 0.0, 0.0, 0.0, 1.5]}, tw_targets, {"no_return": True}, "none", "so101")
    assert abs(len(pg_tw_res["payload"]["waypoints"]) - len(py_tw_traj["waypoints"])) <= 2
    assert abs(pg_tw_res["payload"]["duration_s"] - py_tw_traj["duration_s"]) < 1e-3
    assert np.linalg.norm(np.array(pg_tw_res["payload"]["end_tcp"]) - np.array(py_tw_traj["end_tcp"])) < 1e-4

    # 4) plan_so101_home_one parity (outstretched working pose -> lift-then-fold)
    working_pose = [0.2, 0.5, 0.4, -0.8, -1.5708, 1.2]
    py_home = so101_ik.plan_so101_home(working_pose)
    pg_home_res = st.plan_so101_home_one("default", {"q": working_pose}, {}, "so101")
    pg_home = pg_home_res["payload"]
    assert len(pg_home["waypoints"]) == len(py_home["waypoints"])
    assert abs(pg_home["duration_s"] - py_home["duration_s"]) < 1e-3
    assert np.linalg.norm(np.array(pg_home["end_tcp"]) - np.array(py_home["end_tcp"])) < 1e-4
    print("ok   Rust pgrx SO-101 FK + plan_so101_one + plan_so101_home_one parity")


def test_eval_run_tracking(st: substrate_store.SubstrateStore) -> None:
    rec = st.record_probe_routing_run(
        "default",
        model="test-model",
        mode="offline",
        git_sha="deadbee",
        llm_host="localhost",
        duration_s=1.23,
        cases=[
            {"scenario_name": "screw_cap_uncalibrated", "passed": True, "tool_calls": 4, "duration_s": 0.6, "errors": [], "trace": []},
            {"scenario_name": "press_call_bell", "passed": False, "tool_calls": 2, "duration_s": 0.63, "errors": ["wrong action"], "trace": []},
        ],
    )
    assert rec["run_id"] >= 1
    assert rec["passed_count"] == 1 and rec["total_count"] == 2
    cnt = st.scalar("SELECT count(*) FROM eval.probe_routing_case WHERE run_id = %s", (rec["run_id"],))
    assert int(cnt) == 2
    print("ok   eval.probe_routing_run / eval.probe_routing_case tracking")


def test_stereo_triangulation_and_zero_xml_inter_arm_and_groups(st: substrate_store.SubstrateStore) -> None:
    import extrinsics
    import multi_arm

    # 1) Stereo triangulation exact 3D recovery (with distortion)
    K1 = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    K2 = np.array([[820.0, 0.0, 310.0], [0.0, 820.0, 250.0], [0.0, 0.0, 1.0]])
    dist1 = [-0.08, 0.02, 0.001, -0.001, 0.0]
    dist2 = [-0.05, 0.01, 0.0, 0.0, 0.0]
    T1 = extrinsics.look_at((0.05, -0.45, 0.55), (0.28, 0.0, 0.10))
    T2 = extrinsics.look_at((0.55, 0.35, 0.50), (0.28, 0.0, 0.10))
    pt_true = np.array([0.28, -0.04, 0.11])

    def _proj(K, dist, T, pt):
        p_cam = T[:3, :3].T @ (pt - T[:3, 3])
        x, y = p_cam[0] / p_cam[2], p_cam[1] / p_cam[2]
        r2 = x * x + y * y
        k1, k2, p1, p2, k3 = dist
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return float(K[0, 0] * xd + K[0, 2]), float(K[1, 1] * yd + K[1, 2])

    u1, v1 = _proj(K1, dist1, T1, pt_true)
    u2, v2 = _proj(K2, dist2, T2, pt_true)
    tri = st.triangulate_pixel(
        K1.flatten().tolist(), dist1, T1.flatten().tolist(), u1, v1,
        K2.flatten().tolist(), dist2, T2.flatten().tolist(), u2, v2,
    )
    err_m = float(np.linalg.norm(np.array(tri["point"]) - pt_true))
    assert err_m < 1e-5, f"triangulation error {err_m} m ({tri})"
    assert tri["skew_mm"] < 0.05 and tri["angle_deg"] > 20.0

    # 2) Zero-XML inter-arm collision RPCs using seeded world.robot_model URDFs
    b_q = [0.0, 0.3, 0.6, 0.2, 0.0, 0.0]
    s_q = list(so101_ik.HOME_Q6[:5])
    b_pose = list(multi_arm.DEFAULT_B601_BASE_POSE)
    s_pose = list(multi_arm.DEFAULT_SO101_BASE_POSE)
    pose_chk = multi_arm.check_inter_arm_pose(b_q, s_q, b_pose, s_pose, pg_store=st)
    assert pose_chk["backend"] == "parry3d" and pose_chk["min_clearance_m"] > 0.05, pose_chk

    b_traj = {"waypoints": [{"t": 0.0, "q": b_q + [0.5]}, {"t": 1.0, "q": b_q + [0.5]}]}
    s_traj = {"waypoints": [{"t": 0.0, "q": s_q + [0.0]}, {"t": 1.0, "q": s_q + [0.0]}]}
    path_chk = multi_arm.check_inter_arm_trajectories(b_traj, s_traj, b_pose, s_pose, pg_store=st)
    assert path_chk["backend"] == "parry3d" and path_chk["safe"] is True, path_chk

    # 3) Durable plan_group_save + group_fetch + rendezvous + plan_set_partner/get_partner
    gid = "20261226T180000Z-grp001"
    saved = st.plan_group_save(
        "default",
        gid,
        sync="rendezvous",
        align="pad",
        frame="world",
        base_poses={"b601": b_pose, "so101": s_pose},
        plans={
            "b601": {"plan_id": "20261226T180000Z-b00001", "payload": b_traj},
            "so101": {"plan_id": "20261226T180000Z-s00001", "payload": s_traj},
        },
        summaries={"b601": {"waypoints": 2}, "so101": {"waypoints": 2}},
        inter_arm=path_chk,
        ttl_s=600.0,
    )
    assert saved["rendezvous_id"] is not None
    assert saved["plans"]["b601"] == "20261226T180000Z-b00001"

    fetched = st.group_fetch(gid, max_age_s=600.0)
    assert fetched is not None and fetched["expired"] is False
    assert fetched["sync"] == "rendezvous" and fetched["rendezvous_id"] == saved["rendezvous_id"]
    assert fetched["plans"]["so101"] == "20261226T180000Z-s00001"

    # Member plans automatically get partner_arm + group_id linked in evidence.plan
    assert st.plan_get_partner("20261226T180000Z-b00001") == "so101"
    assert st.plan_set_partner("20261226T180000Z-s00001", "b601") is True
    assert st.plan_get_partner("20261226T180000Z-s00001") == "b601"
    print("ok   rebot_triangulate_pixel + zero-XML inter-arm + durable plan_group/partner_arm")


def main() -> int:
    dsn = os.environ.get("REBOT_PG_DSN", "").strip()
    if not dsn:
        raise SystemExit("REBOT_PG_DSN is required")
    st = substrate_store.SubstrateStore(dsn)
    test_rolling_priors_and_pgvector(st)
    test_probe_telemetry_parity_and_regrade(st)
    test_so101_planner_parity(st)
    test_eval_run_tracking(st)
    test_stereo_triangulation_and_zero_xml_inter_arm_and_groups(st)
    print("ALL PG PROBE / SO-101 / PRIOR / EVAL / GROUP / STEREO PARITY TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
