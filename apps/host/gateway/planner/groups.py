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
from .execution import _b601_play_query, summarize_grasp_telemetry
from .state import (
    GatewayError,
    PLAN_ID,
    _load_plan_payload,
    _save_plan_payload,
    cfg,
    current_pg_mirror,
    facade,
    new_id,
    save_telemetry,
)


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
    partner_arm = str(spec_req.get("arm") or "").strip().lower()
    this_arm = (arm_id or "b601").strip().lower()
    if {this_arm, partner_arm} != {"b601", "so101"}:
        raise GatewayError(
            "'partner_static_q.arm' must be the complementary arm ('so101' for b601, 'b601' for so101)"
        )
    raw_q = spec_req.get("q")
    expected_len = (6,) if partner_arm == "so101" else (6, 7)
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
        "arm_kind": partner_arm,
        "duration_s": dur,
        "waypoints": [
            {"t": 0.0, "q": list(partner_q)},
            {"t": dur, "q": list(partner_q)},
        ],
    }

    reg = get_arm_registry()
    poses = spec_req.get("base_poses") if isinstance(spec_req.get("base_poses"), dict) else {}
    b_default = reg["b601"].base_pose if "b601" in reg else multi_arm.DEFAULT_B601_BASE_POSE
    s_default = reg["so101"].base_pose if "so101" in reg else multi_arm.DEFAULT_SO101_BASE_POSE
    b_pose = multi_arm.parse_base_pose(poses.get("b601"), b_default)
    s_pose = multi_arm.parse_base_pose(poses.get("so101"), s_default)

    b_traj = traj_doc if this_arm == "b601" else partner_traj
    s_traj = traj_doc if this_arm == "so101" else partner_traj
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
    min_clearance_m = float(body.get("min_clearance_m", 0.015))
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise GatewayError("'min_clearance_m' must be a non-negative finite number")

    reg = get_arm_registry()
    base_poses_override = body.get("base_poses") if isinstance(body.get("base_poses"), dict) else {}
    planned_trajs = {}
    planned_summaries = {}
    resolved_base_poses = {}
    call_plan_targets = getattr(facade(), "plan_targets", plan_targets)

    for arm_id, arm_body in arms_req.items():
        if arm_id not in reg:
            raise GatewayError("arm '%s' is not configured (available: %s)"
                               % (arm_id, ", ".join(sorted(reg))), 404)
        if not isinstance(arm_body, dict):
            raise GatewayError("arms.%s must be a JSON object" % arm_id)
        spec = reg[arm_id]
        base_pose = multi_arm.parse_base_pose(base_poses_override.get(arm_id), spec.base_pose)
        resolved_base_poses[arm_id] = list(base_pose)

        if spec.kind == "so101":
            req_copy = dict(arm_body)
            raw_delay = req_copy.pop("start_delay_s", 0.0)
            if isinstance(raw_delay, bool):
                raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id)
            try:
                delay_s = float(raw_delay or 0.0)
            except (TypeError, ValueError) as error:
                raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id) from error
            if not math.isfinite(delay_s) or not (0.0 <= delay_s <= 120.0):
                raise GatewayError("arms.%s.start_delay_s must be in [0, 120]" % arm_id)
            req_copy.setdefault("frame", frame)
            req_copy["base_pose"] = list(base_pose)
            try:
                traj_doc, summary = multi_arm.plan_so101_request(req_copy, spec)
            except (ValueError, RuntimeError) as error:
                raise GatewayError("so101 plan failed: %s" % error, 422) from error
            if delay_s > 0.0:
                traj_doc = so101_ik.prepend_dwell(traj_doc, delay_s)
                summary["duration_s"] = traj_doc.get("duration_s", summary.get("duration_s"))
                summary["waypoints"] = len(traj_doc.get("waypoints") or [])
            planned_trajs[arm_id] = traj_doc
            planned_summaries[arm_id] = summary
        else:
            req_copy = dict(arm_body)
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
                arm_body.get("targets") or [], frame, base_pose
            )
            req_copy.setdefault("gripper", "none")
            res = call_plan_targets(req_copy)
            traj_doc = _load_plan_payload(res["id"])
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
            planned_trajs[arm_id] = traj_doc
            planned_summaries[arm_id] = res["summary"]

    # In simultaneous mode with align="retime" (default), stretch shorter trajectories
    # to match the longest arm without speeding up either arm. With align="pad" or "none",
    # preserve exact per-arm phase timings (e.g. fast clamp + hold while partner twists).
    if sync_mode == "simultaneous" and align_mode == "retime":
        max_dur = max(float(t["waypoints"][-1]["t"]) for t in planned_trajs.values())
        for arm_id, tdoc in list(planned_trajs.items()):
            aligned = so101_ik.retime_trajectory(tdoc, max_dur)
            planned_trajs[arm_id] = aligned
            planned_summaries[arm_id]["duration_s"] = aligned.get("duration_s", max_dur)

    # Inter-arm collision sweep for B601 <-> SO-101 pairs.
    inter_arm_report = None
    mirror = current_pg_mirror()
    if "b601" in planned_trajs and "so101" in planned_trajs:
        store = mirror.store if mirror is not None else None
        inter_arm_report = multi_arm.check_inter_arm_trajectories(
            planned_trajs["b601"],
            planned_trajs["so101"],
            resolved_base_poses["b601"],
            resolved_base_poses["so101"],
            min_clearance_m=min_clearance_m,
            pg_store=store,
        )
        if not inter_arm_report["safe"]:
            raise GatewayError(
                "inter-arm collision/clearance violation at t=%.2fs (%s <-> %s, clearance=%.1f mm < %.1f mm)"
                % (
                    inter_arm_report["worst_t_s"],
                    inter_arm_report["b601_link"],
                    inter_arm_report["so101_link"],
                    inter_arm_report["min_clearance_m"] * 1000.0,
                    min_clearance_m * 1000.0,
                ),
                422,
                extra={"inter_arm": inter_arm_report},
            )

    group_id = new_id()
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
            "base_poses": resolved_base_poses,
            "plans": plan_ids,
            "summaries": planned_summaries,
            "inter_arm": inter_arm_report,
        }
        _persist_group_record(group_id, record)
        rv_id = record.get("rendezvous_id")

    return {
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


def execute_group_request(body):
    """Execute a planned multi-arm group with synchronized start and partner-abort `/stop`."""
    if not cfg("EXECUTE"):
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    group_id = str(body.get("group_id") or "")
    if not PLAN_ID.match(group_id):
        raise GatewayError("'group_id' must be a valid plan group id")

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
        arm_specs[arm_id] = reg[arm_id]
        arm_trajs[arm_id] = _load_plan_payload(pid)

    def query_for(spec: multi_arm.ArmSpec) -> str:
        if spec.kind == "so101":
            qp = {}
            if body.get("fast"):
                qp["fast"] = "1"
            return urllib.parse.urlencode(qp)
        return _b601_play_query(body)

    rv_id = record.get("rendezvous_id")

    def on_rv(event: str):
        if rv_id is None or mirror is None:
            return event
        try:
            return mirror.store.rendezvous_transition(rv_id, event)
        except Exception as exc:  # noqa: BLE001
            logging.warning("rendezvous_transition(%s, %s) failed: %s", rv_id, event, exc)
            return None

    raw_lead = body.get("start_lead_ms", 350)
    try:
        start_lead_ms = max(0, min(15_000, int(raw_lead)))
    except (TypeError, ValueError) as error:
        raise GatewayError("'start_lead_ms' must be an integer in 0..15000") from error

    result = multi_arm.execute_group_trajectories(
        group_id,
        str(record.get("sync") or "simultaneous"),
        arm_specs,
        arm_trajs,
        play_query_for=query_for,
        play_timeout=cfg("PLAY_TIMEOUT"),
        start_lead_ms=start_lead_ms,
        on_rendezvous_event=on_rv,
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
