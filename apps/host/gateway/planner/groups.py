"""Multi-arm inter-arm clearance checks and coordinated group plan/execute orchestration."""
from __future__ import annotations

import json
import logging
import math
import time
import urllib.parse

import multi_arm
import so101_ik
import sweep

from .edge import get_arm_registry
from .execution import _audit_plan_for_shadow, _b601_play_query, summarize_grasp_telemetry
from .state import (
    GatewayError,
    PLAN_ID,
    _load_plan_payload,
    _save_plan_payload,
    acquire_arm_locks,
    cfg,
    check_stop_epoch,
    current_pg_mirror,
    facade,
    get_plan_epoch,
    get_stop_epoch,
    is_plan_dry_run_only,
    is_plan_rejected,
    mark_plan_dry_run_only,
    mark_plan_epoch,
    mark_plan_group_member,
    mark_plan_rejected,
    new_id,
    parse_optional_bool,
    parse_optional_speed,
    parse_shadow_flag,
    save_telemetry,
    try_consume_group,
    try_consume_group_and_plans,
    try_consume_plan,
)


def _arm_kind_for(arm_id: str, reg: dict | None = None) -> str:
    aid = str(arm_id or "").strip()
    if reg and aid in reg:
        return str(reg[aid].kind).strip().lower()
    low = aid.lower()
    if low == "b601" or low.startswith("b601"):
        return "b601"
    if low == "so101" or low.startswith("so101"):
        return "so101"
    return low


def _build_rendezvous_pair_trajs(
    first_id: str,
    first_traj: dict,
    second_id: str,
    second_traj: dict,
) -> dict[str, dict]:
    """Construct time-concatenated sequential trajectories for `sync='rendezvous'`.

    `multi_arm.execute_group_trajectories` executes arms in sorted `arm_id` order:
    `first_id` moves from t=0..T1 while `second_id` holds its start pose, then
    `second_id` moves from t=T1..T1+T2 while `first_id` holds its final pose.
    """
    wps1 = list(first_traj.get("waypoints") or [])
    wps2 = list(second_traj.get("waypoints") or [])
    if not wps1 or not wps2:
        return {first_id: first_traj, second_id: second_traj}
    t1_end = max(0.0, float(wps1[-1]["t"]))
    t2_end = max(0.0, float(wps2[-1]["t"]))
    total_t = round(t1_end + t2_end, 6)

    q1_end = list(wps1[-1]["q"])
    q2_start = list(wps2[0]["q"])

    seq_wps1 = [{"t": float(w["t"]), "q": list(w["q"])} for w in wps1]
    if total_t > t1_end:
        seq_wps1.append({"t": total_t, "q": q1_end})

    seq_wps2 = [{"t": 0.0, "q": q2_start}]
    for w in wps2:
        t_shift = round(t1_end + float(w["t"]), 6)
        if t_shift == 0.0 and len(seq_wps2) == 1 and seq_wps2[0]["q"] == list(w["q"]):
            continue
        seq_wps2.append({"t": t_shift, "q": list(w["q"])})

    t1_doc = dict(first_traj)
    t1_doc["waypoints"] = seq_wps1
    t1_doc["duration_s"] = total_t

    t2_doc = dict(second_traj)
    t2_doc["waypoints"] = seq_wps2
    t2_doc["duration_s"] = total_t
    return {first_id: t1_doc, second_id: t2_doc}


def _check_partner_static_clearance(body, arm_id: str, traj_doc: dict):
    """Optionally validate a single-arm plan against a stationary partner arm pose.

    Used by two-stage closed-loop execution (e.g. SO-101 holds a workpiece while
    cameras re-localize it and B601 plans a motion around the held pose). Fails
    closed (HTTP 422) whenever clearance drops below `min_clearance_m`.
    """
    spec_req = body.get("partner_static_q")
    if spec_req is None:
        return None
    if not isinstance(spec_req, dict):
        raise GatewayError("'partner_static_q' must be an object {arm, q, min_clearance_m?}")
    reg = get_arm_registry()
    partner_arm = str(spec_req.get("arm") or "").strip()
    this_arm = str(arm_id or "b601").strip()
    partner_kind = _arm_kind_for(partner_arm, reg)
    this_kind = _arm_kind_for(this_arm, reg)
    if not partner_arm or partner_arm == this_arm or {this_kind, partner_kind} != {"b601", "so101"}:
        raise GatewayError(
            "'partner_static_q.arm' must be a complementary arm kind ('so101' for b601, 'b601' for so101)"
        )
    raw_q = spec_req.get("q")
    expected_len = (6,) if partner_kind == "so101" else (6, 7)
    if not isinstance(raw_q, list) or len(raw_q) not in expected_len:
        raise GatewayError(
            "'partner_static_q.q' for %s must have %s joint angles"
            % (partner_arm, "/".join(str(n) for n in expected_len))
        )
    partner_q = []
    for idx, val in enumerate(raw_q):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise GatewayError("'partner_static_q.q[%d]' must be a finite number" % idx)
        partner_q.append(float(val))
    raw_min = spec_req.get("min_clearance_m", 0.015)
    if isinstance(raw_min, bool) or not isinstance(raw_min, (int, float)):
        raise GatewayError("'partner_static_q.min_clearance_m' must be a number")
    min_clearance_m = float(raw_min)
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise GatewayError("'partner_static_q.min_clearance_m' must be a non-negative finite number")

    wps = traj_doc.get("waypoints") or []
    dur = float(wps[-1]["t"]) if wps else float(traj_doc.get("duration_s") or 1.0)
    dur = max(0.1, dur)
    partner_traj = {
        "format": "rebot-joint-trajectory",
        "arm_id": partner_arm,
        "arm_kind": partner_kind,
        "duration_s": dur,
        "waypoints": [
            {"t": 0.0, "q": list(partner_q)},
            {"t": dur, "q": list(partner_q)},
        ],
    }

    poses = spec_req.get("base_poses") if isinstance(spec_req.get("base_poses"), dict) else {}
    b_arm_id = this_arm if this_kind == "b601" else partner_arm
    s_arm_id = this_arm if this_kind == "so101" else partner_arm
    b_default = reg[b_arm_id].base_pose if b_arm_id in reg else multi_arm.DEFAULT_B601_BASE_POSE
    s_default = reg[s_arm_id].base_pose if s_arm_id in reg else multi_arm.DEFAULT_SO101_BASE_POSE
    b_pose = multi_arm.parse_base_pose(poses.get(b_arm_id, poses.get("b601")), b_default)
    s_pose = multi_arm.parse_base_pose(poses.get(s_arm_id, poses.get("so101")), s_default)

    b_traj = traj_doc if this_kind == "b601" else partner_traj
    s_traj = traj_doc if this_kind == "so101" else partner_traj
    mirror = current_pg_mirror()
    store = mirror.store if mirror is not None else None
    report = multi_arm.check_inter_arm_trajectories(
        b_traj, s_traj, b_pose, s_pose,
        min_clearance_m=min_clearance_m,
        pg_store=store,
    )
    if not report["safe"]:
        raise GatewayError(
            "inter-arm collision/clearance violation at t=%.2fs (%s <-> %s, clearance=%.1f mm < %.1f mm)"
            % (
                report["worst_t_s"],
                report["b601_link"],
                report["so101_link"],
                report["min_clearance_m"] * 1000.0,
                min_clearance_m * 1000.0,
            ),
            422,
            extra={"inter_arm": report},
        )
    return report


def check_inter_arm_request(body):
    """Read-only B601 <-> SO-101 clearance check at a pair of joint poses."""
    b601_q = body.get("b601_q")
    so101_q = body.get("so101_q")
    if not isinstance(b601_q, list) or not isinstance(so101_q, list):
        raise GatewayError("'b601_q' and 'so101_q' must be joint angle lists")
    reg = get_arm_registry()
    poses = body.get("base_poses") if isinstance(body.get("base_poses"), dict) else {}
    b_pose = poses.get("b601", reg["b601"].base_pose if "b601" in reg else multi_arm.DEFAULT_B601_BASE_POSE)
    s_pose = poses.get("so101", reg["so101"].base_pose if "so101" in reg else multi_arm.DEFAULT_SO101_BASE_POSE)
    mirror = current_pg_mirror()
    store = mirror.store if mirror is not None else None
    try:
        res = multi_arm.check_inter_arm_pose(b601_q, so101_q, b_pose, s_pose, pg_store=store)
    except ValueError as error:
        raise GatewayError(str(error), 400) from error
    return {"ok": True, **res}


def _persist_group_record(group_id: str, record: dict) -> str:
    """Persist a multi-arm plan group to OUT_DIR (offline file-mode fallback)."""
    out_dir = cfg("OUT_DIR")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("%s.group.json" % group_id)
    path.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    return str(path)


def plan_group_request(body):
    """Plan a coordinated B601 + SO-101 motion group with inter-arm collision checking."""
    from .planning import plan_targets  # noqa: PLC0415

    arms_req = body.get("arms")
    if not isinstance(arms_req, dict) or len(arms_req) < 2:
        raise GatewayError("'arms' must be an object with at least two arms (e.g. b601 and so101)")
    sync_mode = str(body.get("sync") or "simultaneous").strip().lower()
    if sync_mode not in ("simultaneous", "rendezvous"):
        raise GatewayError("'sync' must be 'simultaneous' or 'rendezvous'")
    align_mode = str(body.get("align") or "retime").strip().lower()
    if align_mode not in ("retime", "pad", "none"):
        raise GatewayError("'align' must be 'retime', 'pad', or 'none'")
    frame = str(body.get("frame") or "world").strip().lower()
    if frame not in ("world", "arm"):
        raise GatewayError("'frame' must be 'world' or 'arm'")
    raw_min_clr = body.get("min_clearance_m", 0.015)
    if isinstance(raw_min_clr, bool) or not isinstance(raw_min_clr, (int, float)):
        raise GatewayError("'min_clearance_m' must be a non-negative finite number")
    min_clearance_m = float(raw_min_clr)
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise GatewayError("'min_clearance_m' must be a non-negative finite number")

    plan_epoch = get_stop_epoch()
    reg = get_arm_registry()
    base_poses_override = body.get("base_poses") if isinstance(body.get("base_poses"), dict) else {}
    planned_trajs = {}
    planned_summaries = {}
    resolved_base_poses = {}
    intermediate_plan_ids: list[str] = []
    any_pose_override = bool(base_poses_override)
    call_plan_targets = getattr(facade(), "plan_targets", plan_targets)

    def _retire_intermediate_plans() -> None:
        out_dir = cfg("OUT_DIR")
        for ipid in intermediate_plan_ids:
            mark_plan_rejected(ipid)
            try:
                p = out_dir / ("%s.json" % ipid)
                if p.is_file():
                    p.unlink()
            except OSError:
                pass

    try:
        for arm_id, arm_body in arms_req.items():
            if arm_id not in reg:
                raise GatewayError("arm '%s' is not configured (available: %s)"
                                   % (arm_id, ", ".join(sorted(reg))), 404)
            if not isinstance(arm_body, dict):
                raise GatewayError("arms.%s must be a JSON object" % arm_id)
            nested_arm = str(arm_body.get("arm") or "").strip()
            if nested_arm and nested_arm != arm_id:
                raise GatewayError(
                    "arms.%s.arm (%r) disagrees with arm key %r" % (arm_id, nested_arm, arm_id),
                    400,
                )
            if arm_body.get("pose") is not None or arm_body.get("base_pose") is not None:
                any_pose_override = True
            spec = reg[arm_id]
            base_pose = multi_arm.parse_base_pose(base_poses_override.get(arm_id), spec.base_pose)
            resolved_base_poses[arm_id] = list(base_pose)
            raw_arm_frame = arm_body.get("frame")
            if raw_arm_frame is not None and not isinstance(raw_arm_frame, str):
                raise GatewayError("arms.%s.frame must be 'world' or 'arm'" % arm_id, 400)
            arm_frame = (
                raw_arm_frame.strip().lower()
                if isinstance(raw_arm_frame, str) and raw_arm_frame.strip()
                else frame
            )
            if arm_frame not in ("world", "arm"):
                raise GatewayError("arms.%s.frame must be 'world' or 'arm'" % arm_id, 400)

            if spec.kind == "so101":
                req_copy = dict(arm_body)
                req_copy.pop("arm", None)
                raw_delay = req_copy.pop("start_delay_s", 0.0)
                if isinstance(raw_delay, bool):
                    raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id)
                try:
                    delay_s = float(raw_delay or 0.0)
                except (TypeError, ValueError) as error:
                    raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id) from error
                if not math.isfinite(delay_s) or not (0.0 <= delay_s <= 120.0):
                    raise GatewayError("arms.%s.start_delay_s must be in [0, 120]" % arm_id)
                req_copy["frame"] = arm_frame
                req_copy["base_pose"] = list(base_pose)
                try:
                    traj_doc, summary = multi_arm.plan_so101_request(req_copy, spec)
                except (ValueError, RuntimeError) as error:
                    raise GatewayError("so101 plan failed: %s" % error, 422) from error
                if delay_s > 0.0:
                    traj_doc = so101_ik.prepend_dwell(traj_doc, delay_s)
                    summary["duration_s"] = traj_doc.get("duration_s", summary.get("duration_s"))
                    summary["waypoints"] = len(traj_doc.get("waypoints") or [])
                traj_doc["arm_id"] = arm_id
                traj_doc["arm_kind"] = spec.kind
                planned_trajs[arm_id] = traj_doc
                planned_summaries[arm_id] = summary
            else:
                req_copy = dict(arm_body)
                req_copy.pop("arm", None)
                if arm_id != "b601":
                    req_copy["arm"] = arm_id
                raw_delay = req_copy.pop("start_delay_s", 0.0)
                raw_grasp_hold = req_copy.pop("grasp_hold_s", 0.0)
                if isinstance(raw_delay, bool):
                    raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id)
                if isinstance(raw_grasp_hold, bool):
                    raise GatewayError("arms.%s.grasp_hold_s must be a number" % arm_id)
                try:
                    delay_s = float(raw_delay or 0.0)
                except (TypeError, ValueError) as error:
                    raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id) from error
                try:
                    grasp_hold_s = float(raw_grasp_hold or 0.0)
                except (TypeError, ValueError) as error:
                    raise GatewayError("arms.%s.grasp_hold_s must be a number" % arm_id) from error
                if not math.isfinite(delay_s) or not (0.0 <= delay_s <= 120.0):
                    raise GatewayError("arms.%s.start_delay_s must be in [0, 120]" % arm_id)
                if not math.isfinite(grasp_hold_s) or not (0.0 <= grasp_hold_s <= 120.0):
                    raise GatewayError("arms.%s.grasp_hold_s must be in [0, 120]" % arm_id)
                req_copy["targets"] = multi_arm.convert_targets_frame(
                    arm_body.get("targets") or [], arm_frame, base_pose
                )
                req_copy.pop("frame", None)
                req_copy.pop("base_pose", None)
                req_copy.setdefault("gripper", "none")
                res = call_plan_targets(req_copy)
                if res.get("id"):
                    intermediate_plan_ids.append(str(res["id"]))
                traj_doc = _load_plan_payload(res["id"])
                got_kind = str(traj_doc.get("arm_kind") or "b601").strip().lower()
                if got_kind != spec.kind:
                    raise GatewayError(
                        "arms.%s planned trajectory arm_kind %r disagrees with expected kind %r"
                        % (arm_id, got_kind, spec.kind),
                        409,
                    )
                got_ids = traj_doc.get("ids") or []
                if spec.kind == "b601" and len(got_ids) != 7:
                    raise GatewayError(
                        "arms.%s planned trajectory has %d joint ids (expected 7 for b601)"
                        % (arm_id, len(got_ids)),
                        409,
                    )
                if grasp_hold_s > 0.0:
                    try:
                        traj_doc = so101_ik.insert_dwell_at_grasp(traj_doc, grasp_hold_s)
                    except ValueError as error:
                        raise GatewayError("arms.%s.grasp_hold_s failed: %s" % (arm_id, error), 422) from error
                    res["summary"]["duration_s"] = traj_doc.get("duration_s", res["summary"].get("duration_s"))
                    res["summary"]["waypoints"] = len(traj_doc.get("waypoints") or [])
                if delay_s > 0.0:
                    traj_doc = so101_ik.prepend_dwell(traj_doc, delay_s)
                    res["summary"]["duration_s"] = traj_doc.get("duration_s", res["summary"].get("duration_s"))
                    res["summary"]["waypoints"] = len(traj_doc.get("waypoints") or [])
                traj_doc["arm_id"] = arm_id
                traj_doc["arm_kind"] = spec.kind
                planned_trajs[arm_id] = traj_doc
                planned_summaries[arm_id] = res["summary"]

        # In simultaneous mode with align="retime" (default), stretch shorter trajectories
        # to match the longest arm without speeding up either arm. With align="pad" or "none",
        # preserve exact per-arm phase timings (e.g. fast clamp + hold while partner twists).
        if sync_mode == "simultaneous" and align_mode == "retime":
            max_dur = max(float(t["waypoints"][-1]["t"]) for t in planned_trajs.values())
            for arm_id, tdoc in list(planned_trajs.items()):
                aligned = so101_ik.retime_trajectory(tdoc, max_dur)
                aligned["arm_id"] = arm_id
                aligned["arm_kind"] = reg[arm_id].kind
                planned_trajs[arm_id] = aligned
                planned_summaries[arm_id]["duration_s"] = aligned.get("duration_s", max_dur)

        # P1-9: Inter-arm collision sweep across EVERY pair matched by spec.kind (fail closed
        # with 422 if any multi-arm pair lacks an inter-arm geometry checker). For sync="rendezvous",
        # evaluate sequential time-concatenated trajectories matching execution order.
        inter_arm_report = None
        mirror = current_pg_mirror()
        store = mirror.store if mirror is not None else None
        ordered_arms = sorted(planned_trajs.keys())
        for i in range(len(ordered_arms)):
            for j in range(i + 1, len(ordered_arms)):
                a1, a2 = ordered_arms[i], ordered_arms[j]
                k1, k2 = reg[a1].kind, reg[a2].kind
                if {k1, k2} != {"b601", "so101"}:
                    raise GatewayError(
                        "no inter-arm collision checker available for arm pair %s (%s) <-> %s (%s)"
                        % (a1, k1, a2, k2),
                        422,
                    )
                if sync_mode == "rendezvous":
                    pair_trajs = _build_rendezvous_pair_trajs(a1, planned_trajs[a1], a2, planned_trajs[a2])
                else:
                    pair_trajs = {a1: planned_trajs[a1], a2: planned_trajs[a2]}
                b_id = a1 if k1 == "b601" else a2
                s_id = a2 if b_id == a1 else a1
                pair_report = multi_arm.check_inter_arm_trajectories(
                    pair_trajs[b_id],
                    pair_trajs[s_id],
                    resolved_base_poses[b_id],
                    resolved_base_poses[s_id],
                    min_clearance_m=min_clearance_m,
                    pg_store=store,
                )
                if not pair_report["safe"]:
                    raise GatewayError(
                        "inter-arm collision/clearance violation at t=%.2fs (%s <-> %s, clearance=%.1f mm < %.1f mm)"
                        % (
                            pair_report["worst_t_s"],
                            pair_report["b601_link"],
                            pair_report["so101_link"],
                            pair_report["min_clearance_m"] * 1000.0,
                            min_clearance_m * 1000.0,
                        ),
                        422,
                        extra={"inter_arm": pair_report},
                    )
                if inter_arm_report is None or pair_report["min_clearance_m"] < inter_arm_report["min_clearance_m"]:
                    inter_arm_report = pair_report
    except Exception:
        _retire_intermediate_plans()
        raise

    # Retire intermediate single-arm plans now that final group plans will be saved.
    _retire_intermediate_plans()

    group_id = new_id()
    for tdoc in planned_trajs.values():
        tdoc["group_id"] = group_id
        tdoc["stop_epoch"] = plan_epoch
        if any_pose_override:
            tdoc["dry_run_only"] = True
    plan_ids = {arm_id: new_id() for arm_id in planned_trajs}
    pg_group_saved = False
    rv_id = None
    max_age_s = cfg("MAX_AGE_S")
    if mirror is not None and hasattr(mirror.store, "plan_group_save"):
        try:
            plans_payload = {
                arm_id: {"plan_id": plan_ids[arm_id], "payload": tdoc}
                for arm_id, tdoc in planned_trajs.items()
            }
            pg_res = mirror.store.plan_group_save(
                cfg("PG_WORKSPACE"),
                group_id,
                sync=sync_mode,
                align=align_mode,
                frame=frame,
                base_poses=resolved_base_poses,
                plans=plans_payload,
                summaries=planned_summaries,
                inter_arm=inter_arm_report,
                ttl_s=max_age_s,
            )
            if isinstance(pg_res, dict):
                plan_ids = pg_res.get("plans") or plan_ids
                rv_id = pg_res.get("rendezvous_id")
                pg_group_saved = True
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG plan_group_save for %s failed, falling back to disk: %s", group_id, exc)

    if not pg_group_saved:
        for arm_id, tdoc in planned_trajs.items():
            _save_plan_payload(plan_ids[arm_id], arm_id, tdoc, planned_summaries[arm_id])
        record = {
            "group_id": group_id,
            "sync": sync_mode,
            "align": align_mode,
            "frame": frame,
            "created_at": time.time(),
            "stop_epoch": plan_epoch,
            "base_poses": resolved_base_poses,
            "plans": plan_ids,
            "summaries": planned_summaries,
            "inter_arm": inter_arm_report,
        }
        if any_pose_override:
            record["dry_run_only"] = True
        _persist_group_record(group_id, record)
        rv_id = record.get("rendezvous_id")

    mark_plan_epoch(group_id, plan_epoch)
    for pid in plan_ids.values():
        mark_plan_group_member(pid, group_id)
        mark_plan_epoch(pid, plan_epoch)
    if any_pose_override:
        mark_plan_dry_run_only(group_id)
        for pid in plan_ids.values():
            mark_plan_dry_run_only(pid)

    resp = {
        "ok": True,
        "group_id": group_id,
        "sync": sync_mode,
        "align": align_mode,
        "plans": plan_ids,
        "summaries": planned_summaries,
        "inter_arm": inter_arm_report,
        "rendezvous_id": rv_id,
        "execute": cfg("EXECUTE"),
    }
    if any_pose_override:
        resp["dry_run_only"] = True
    return resp


def execute_group_request(body):
    """Execute a planned multi-arm group with synchronized start and partner-abort `/stop`."""
    if not isinstance(body, dict):
        raise GatewayError("body must be a JSON object", 400)
    shadow = parse_shadow_flag(body)
    if not shadow and not cfg("EXECUTE"):
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    group_id = str(body.get("group_id") or "")
    if not PLAN_ID.match(group_id):
        raise GatewayError("'group_id' must be a valid plan group id")
    if is_plan_rejected(group_id):
        raise GatewayError("plan group %s was rejected by safety checks and cannot be executed" % group_id, 409)

    record = None
    mirror = current_pg_mirror()
    max_age_s = cfg("MAX_AGE_S")
    if mirror is not None and hasattr(mirror.store, "group_fetch"):
        try:
            fetched = mirror.store.group_fetch(group_id, max_age_s=max_age_s)
            if isinstance(fetched, dict):
                if fetched.get("expired"):
                    raise GatewayError(
                        "plan group %s is %.0f s old (limit %.0f s): plan again"
                        % (group_id, float(fetched.get("age_s") or max_age_s), max_age_s),
                        409,
                    )
                record = fetched
        except GatewayError:
            raise
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG group_fetch for %s failed, checking disk fallback: %s", group_id, exc)

    if record is None:
        group_path = cfg("OUT_DIR") / ("%s.group.json" % group_id)
        if not group_path.is_file():
            raise GatewayError("no plan group %s found" % group_id, 404)
        record = json.loads(group_path.read_text(encoding="utf-8"))
        age = time.time() - float(record.get("created_at") or group_path.stat().st_mtime)
        if age > max_age_s:
            raise GatewayError("plan group %s is %.0f s old (limit %.0f s): plan again"
                               % (group_id, age, max_age_s), 409)

    reg = get_arm_registry()
    arm_specs = {}
    arm_trajs = {}
    for arm_id, pid in record["plans"].items():
        if arm_id not in reg:
            raise GatewayError("arm '%s' is no longer configured" % arm_id, 503)
        if is_plan_rejected(pid):
            raise GatewayError("plan %s in group %s was rejected by safety checks" % (pid, group_id), 409)
        spec = reg[arm_id]
        tdoc = _load_plan_payload(pid)
        traj_arm_id = str(tdoc.get("arm_id") or "").strip()
        traj_arm_kind = str(tdoc.get("arm_kind") or "").strip().lower()
        if traj_arm_id and traj_arm_id != arm_id:
            raise GatewayError(
                "group %s arm '%s' disagrees with plan %s arm_id '%s'" % (group_id, arm_id, pid, traj_arm_id),
                409,
            )
        if traj_arm_kind and traj_arm_kind != spec.kind:
            raise GatewayError(
                "group %s arm '%s' (kind=%s) disagrees with plan %s arm_kind '%s'"
                % (group_id, arm_id, spec.kind, pid, traj_arm_kind),
                409,
            )
        arm_specs[arm_id] = spec
        arm_trajs[arm_id] = tdoc

    if shadow:
        audits = {aid: _audit_plan_for_shadow(tdoc) for aid, tdoc in arm_trajs.items()}
        audit_ok = all(bool(a.get("ok", True)) for a in audits.values())
        return {
            "ok": True,
            "group_id": group_id,
            "sync": str(record.get("sync") or "simultaneous"),
            "executed": False,
            "shadow": True,
            "arms": {
                aid: {"ok": True, "executed": False, "shadow": True, "audit": audits[aid]}
                for aid in arm_trajs
            },
            "audit": {"ok": audit_ok, "arms": audits},
            "log": "shadow mode: group trajectories audited without commanding arms",
        }

    # P1-8: Refuse to execute any group planned with a synthetic caller-supplied pose override.
    if is_plan_dry_run_only(group_id, record) or any(
        is_plan_dry_run_only(pid, arm_trajs[aid]) for aid, pid in record["plans"].items()
    ):
        raise GatewayError(
            "plan group %s was created with a synthetic 'pose' or 'base_poses' override and is dry-run only" % group_id,
            409,
        )

    start_epoch = get_stop_epoch()
    plan_epochs = [get_plan_epoch(group_id, record)] + [
        get_plan_epoch(pid, arm_trajs[aid]) for aid, pid in record["plans"].items()
    ]
    for pe in plan_epochs:
        if pe is not None:
            check_stop_epoch(pe, context="group %s" % group_id)
            start_epoch = pe
    req_epoch = body.get("stop_epoch")
    if req_epoch is not None:
        if isinstance(req_epoch, bool) or not isinstance(req_epoch, int):
            raise GatewayError("'stop_epoch' must be an integer", 400)
        check_stop_epoch(req_epoch, context="group %s" % group_id)

    so101_fast = parse_optional_bool(body, "fast", default=False)
    so101_speed = parse_optional_speed(body, "speed")
    sync_mode = str(record.get("sync") or "simultaneous").strip().lower()
    if sync_mode == "simultaneous" and (
        so101_fast or (so101_speed is not None and abs(so101_speed - 1.0) > 1e-6)
    ):
        raise GatewayError(
            "single-arm 'speed'/'fast' scaling is forbidden for sync='simultaneous' groups "
            "(invalidates time-synchronized inter-arm collision checks)",
            400,
        )
    b601_query = _b601_play_query(body) if any(s.kind != "so101" for s in arm_specs.values()) else ""

    def query_for(spec: multi_arm.ArmSpec) -> str:
        check_stop_epoch(start_epoch, context="group %s" % group_id)
        if spec.kind == "so101":
            qp = {}
            if so101_fast:
                qp["fast"] = "1"
            if so101_speed is not None:
                qp["speed"] = f"{so101_speed:.4f}"
            return urllib.parse.urlencode(qp)
        return b601_query

    rv_id = record.get("rendezvous_id")

    def on_rv(event: str):
        check_stop_epoch(start_epoch, context="group %s" % group_id)
        if rv_id is None or mirror is None:
            return event
        try:
            res = mirror.store.rendezvous_transition(rv_id, event)
        except Exception as exc:  # noqa: BLE001
            logging.warning("rendezvous_transition(%s, %s) failed: %s", rv_id, event, exc)
            res = None
        check_stop_epoch(start_epoch, context="group %s" % group_id)
        return res

    raw_lead = body.get("start_lead_ms", 350)
    if isinstance(raw_lead, bool):
        raise GatewayError("'start_lead_ms' must be an integer in 0..15000")
    try:
        start_lead_ms = max(0, min(15_000, int(raw_lead)))
    except (TypeError, ValueError) as error:
        raise GatewayError("'start_lead_ms' must be an integer in 0..15000") from error

    with acquire_arm_locks(list(arm_specs.keys())):
        check_stop_epoch(start_epoch, context="group %s" % group_id)
        consumed_ok, consume_err = try_consume_group_and_plans(group_id, list(record["plans"].values()))
        if not consumed_ok:
            raise GatewayError(consume_err or ("plan group %s has already been executed; plan again" % group_id), 409)

        result = multi_arm.execute_group_trajectories(
            group_id,
            str(record.get("sync") or "simultaneous"),
            arm_specs,
            arm_trajs,
            play_query_for=query_for,
            play_timeout=cfg("PLAY_TIMEOUT"),
            start_lead_ms=start_lead_ms,
            on_rendezvous_event=on_rv,
            should_abort=lambda: get_stop_epoch() != start_epoch,
        )
    for arm_id, arm_res in result["arms"].items():
        tel = arm_res.get("telemetry")
        if tel is not None:
            pid = record["plans"][arm_id]
            pg_done = False
            if (
                mirror is not None
                and arm_specs[arm_id].kind == "b601"
                and isinstance(tel, dict)
                and hasattr(mirror.store, "record_probe_telemetry")
            ):
                try:
                    rec = mirror.store.record_probe_telemetry(
                        cfg("PG_WORKSPACE"),
                        pid,
                        pid,
                        cfg("PG_ARM"),
                        json.dumps(tel, separators=(",", ":")).encode("utf-8"),
                        sweep.format_kp_spec(tel.get("kp")),
                        aborted=not bool(arm_res.get("ok")),
                    )
                    if isinstance(rec, dict):
                        if rec.get("grasp_summary") is not None:
                            arm_res["grasp_summary"] = rec["grasp_summary"]
                        if rec.get("probe_result") is not None:
                            arm_res["probe_result"] = rec["probe_result"]
                        pg_done = True
                except Exception as exc:  # noqa: BLE001
                    logging.warning("PG record_probe_telemetry for group %s/%s failed: %s", group_id, arm_id, exc)
            if not pg_done:
                save_telemetry(pid, tel)
                gs = summarize_grasp_telemetry(tel)
                if gs is not None:
                    arm_res["grasp_summary"] = gs
    return result
