"""Single-arm execution, shadow audit, grasp telemetry summary, and B601 play query builder."""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
import time
import urllib.parse

import probe_telemetry
import sweep
import uncap_probe

from .edge import dump_pose, edge_request, get_arm_registry, get_arm_spec
from .state import (
    GatewayError,
    PLAN_ID,
    ROOT,
    _get_plan_partner,
    _load_plan_payload,
    cfg,
    current_pg_mirror,
    facade,
    save_telemetry,
)

GRIPPER_FORCE_PROFILES = {
    "gentle": 1.5,    # hollow caps, paper cups, fragile/soft objects
    "standard": 2.2,  # plastic bottles, boxes, everyday bench objects
    "firm": 3.5,      # heavy/dense rigid tools and full containers
}


def _audit_plan_for_shadow(trajectory):
    """Run the trajectory saturation audit without touching hardware."""
    tests_dir = str(ROOT / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import check_trajectory_log  # noqa: PLC0415
    return check_trajectory_log.audit_trajectory(trajectory)


def summarize_grasp_telemetry(telemetry) -> dict | None:
    """Extract compact contact, stiffness, deformation, and slip signals for agents."""
    if not isinstance(telemetry, dict):
        return None
    contacts = [c for c in (telemetry.get("gripper_contacts") or []) if isinstance(c, dict)]
    slips = [s for s in (telemetry.get("grasp_slips") or []) if isinstance(s, dict)]
    samples = [s for s in (telemetry.get("samples") or []) if isinstance(s, dict)]
    if not contacts and not slips and not samples:
        return None

    latched_reason = None
    stiffness = None
    max_deform = None
    slip_escalations = 0
    for c in contacts:
        r = c.get("reason")
        if r:
            latched_reason = str(r)
        if r == "slip_escalate":
            slip_escalations += 1
        raw_k = c.get("stiffness_nm_per_rad")
        if not isinstance(raw_k, bool) and isinstance(raw_k, (int, float)) and math.isfinite(float(raw_k)):
            stiffness = round(float(raw_k), 2)
        raw_d = c.get("deformation_rad")
        if not isinstance(raw_d, bool) and isinstance(raw_d, (int, float)) and math.isfinite(float(raw_d)):
            d = float(raw_d)
            max_deform = round(d if max_deform is None else max(max_deform, d), 4)

    peak_j7 = 0.0
    peak_tq6 = 0.0
    for s in samples:
        tau = s.get("tau")
        if isinstance(tau, list):
            if len(tau) >= 6:
                v5 = tau[5]
                if not isinstance(v5, bool) and isinstance(v5, (int, float)) and math.isfinite(float(v5)):
                    peak_tq6 = max(peak_tq6, abs(float(v5)))
            if len(tau) >= 7:
                v6 = tau[6]
                if not isinstance(v6, bool) and isinstance(v6, (int, float)) and math.isfinite(float(v6)):
                    peak_j7 = max(peak_j7, max(0.0, -float(v6)))

    if latched_reason == "deformation_cap" or (stiffness is not None and stiffness < 12.0):
        suggested_profile = "gentle"
    elif slip_escalations >= 2 or len(slips) > 0:
        suggested_profile = "firm"
    else:
        suggested_profile = "standard"

    return {
        "contacts_count": len(contacts),
        "latched_reason": latched_reason,
        "stiffness_nm_per_rad": stiffness,
        "deformation_rad": max_deform,
        "slip_escalations": slip_escalations,
        "grasp_slips": len(slips),
        "peak_j7_torque_nm": round(peak_j7, 3),
        "peak_tq6_nm": round(peak_tq6, 3),
        "suggested_profile": suggested_profile,
    }


def _b601_play_query(body) -> str:
    """Build `/play` query params for B601, validating `gripper_max_torque` / `gripper_force_profile`."""
    params = {
        "kp": str(body.get("kp") or cfg("KP")),
        "kd": str(body.get("kd") or cfg("KD")),
    }
    raw_tq = body.get("gripper_max_torque")
    if raw_tq is None:
        raw_prof = body.get("gripper_force_profile")
        if raw_prof is None:
            raw_prof = (os.environ.get("REBOT_GRIPPER_FORCE_PROFILE") or "").strip() or None
        if raw_prof is not None:
            prof = str(raw_prof).strip().lower()
            if prof not in GRIPPER_FORCE_PROFILES:
                raise GatewayError(
                    "'gripper_force_profile' must be one of %s (got %r)"
                    % (", ".join(sorted(GRIPPER_FORCE_PROFILES)), raw_prof)
                )
            raw_tq = GRIPPER_FORCE_PROFILES[prof]
    if raw_tq is None:
        env_tq = (os.environ.get("REBOT_GRIPPER_MAX_TORQUE") or "").strip()
        if env_tq:
            raw_tq = env_tq
    if raw_tq is not None:
        if isinstance(raw_tq, bool):
            raise GatewayError("'gripper_max_torque' must be a finite number in [0.5, 6.0] Nm")
        try:
            tq_nm = float(raw_tq)
        except (TypeError, ValueError) as error:
            raise GatewayError("'gripper_max_torque' must be a finite number in [0.5, 6.0] Nm") from error
        if not math.isfinite(tq_nm) or not (0.5 <= tq_nm <= 6.0):
            raise GatewayError("'gripper_max_torque' must be in [0.5, 6.0] Nm (got %r)" % (raw_tq,))
        params["gripper_max_torque"] = f"{tq_nm:.3f}"
    return urllib.parse.urlencode(params)


def execute_one(body):
    shadow = bool(body.get("shadow")) or cfg("SHADOW")
    if not shadow and not cfg("EXECUTE"):
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    plan_id = str(body.get("id") or "")
    if not PLAN_ID.match(plan_id):
        raise GatewayError("'id' must be a plan id")
    trajectory = _load_plan_payload(plan_id)
    if shadow:
        audit = _audit_plan_for_shadow(trajectory)
        logging.info("shadow mode plan %s: audit_ok=%s warnings=%d",
                     plan_id, audit.get("ok"), len(audit.get("warnings") or []))
        return {
            "ok": True,
            "id": plan_id,
            "executed": False,
            "shadow": True,
            "stopped": False,
            "grasp_missed": False,
            "audit": audit,
            "log": "shadow mode: trajectory audited without commanding the arm",
        }
    arm_id = str(
        body.get("arm")
        or trajectory.get("arm_id")
        or ("so101" if trajectory.get("arm_kind") == "so101" else "b601")
    ).strip()
    spec = get_arm_spec(arm_id)
    probe_plan = None
    so101_baseline_loads = None
    so101_probe_samples: list[dict] = []
    so101_samples_lock = threading.Lock()
    poll_stop = threading.Event()
    poll_thread = None
    play_timeout = cfg("PLAY_TIMEOUT")
    call_edge = getattr(facade(), "edge_request", edge_request)
    call_dump = getattr(facade(), "dump_pose", dump_pose)
    if spec.kind == "so101":
        qparams = {}
        if body.get("fast"):
            qparams["fast"] = "1"
        if body.get("speed") is not None:
            qparams["speed"] = str(body["speed"])
        path = "/play" + (("?" + urllib.parse.urlencode(qparams)) if qparams else "")
        status, payload = call_edge("POST", path, body=trajectory, timeout=play_timeout, arm=spec.arm_id)
    else:
        query = _b601_play_query(body)
        probe_plan = probe_telemetry.detect_probe_plan(trajectory)
        raw_mon = body.get("monitor_partner")
        has_partner_plan = _get_plan_partner(plan_id) == "so101"
        should_poll_partner = (
            probe_plan is not None
            and probe_plan.get("monitor_partner")
            and raw_mon is not False
            and (
                raw_mon is True
                or has_partner_plan
                or probe_plan.get("probe_kind") == "twist_detachment"
            )
        )
        if should_poll_partner:
            reg = get_arm_registry()
            if "so101" in reg:
                try:
                    partner_pose = call_dump(arm="so101", timeout=1.0)
                    if isinstance(partner_pose.get("load_pct"), list):
                        loads = [float(v) for v in partner_pose["load_pct"]]
                        if all(math.isfinite(v) for v in loads):
                            so101_baseline_loads = loads
                except Exception as exc:  # noqa: BLE001 - best-effort load sampling; collision already checked at /plan
                    logging.debug("execute_one: could not read SO-101 baseline loads for probe: %s", exc)
                if so101_baseline_loads is not None:
                    poll_thread = threading.Thread(
                        target=uncap_probe.poll_partner_loads,
                        args=(
                            lambda: call_dump(arm="so101", timeout=1.0),
                            poll_stop,
                            time.monotonic(),
                            so101_probe_samples,
                        ),
                        kwargs={"lock": so101_samples_lock},
                        daemon=True,
                    )
                    poll_thread.start()
        try:
            status, payload = call_edge("POST", "/play?" + query, body=trajectory, timeout=play_timeout)
        finally:
            if poll_thread is not None:
                poll_stop.set()
                poll_thread.join(timeout=2.0)
    if status != 200:
        # Same rule as /move: an aborted playback's log is evidence, not noise.
        save_telemetry(plan_id, payload.get("telemetry"))
        logging.warning("edge aborted plan %s: %s", plan_id, payload.get("error"))
        raise GatewayError(payload.get("error", "the edge refused the trajectory"), 502)

    stopped = bool(payload.get("stopped"))
    grasp_missed = bool(payload.get("grasp_missed"))
    aborted = stopped or grasp_missed
    logging.info("edge played %s: executed=%s stopped=%s grasp_missed=%s",
                 plan_id, payload.get("executed"), stopped, grasp_missed)
    # The full log as the edge sent it goes to disk for the oracle; the same
    # (already downsampled) block rides in the response next to executed/log.
    telemetry = payload.get("telemetry")
    with so101_samples_lock:
        so101_snapshot = list(so101_probe_samples)

    pg_probe_done = False
    pg_gs = None
    pg_pr = None
    mirror = current_pg_mirror()
    if (
        mirror is not None
        and spec.kind == "b601"
        and isinstance(telemetry, dict)
        and hasattr(mirror.store, "record_probe_telemetry")
    ):
        try:
            raw_tel = json.dumps(telemetry, separators=(",", ":")).encode("utf-8")
            thresh_arg = body.get("probe_thresholds") if isinstance(body.get("probe_thresholds"), dict) else None
            rec = mirror.store.record_probe_telemetry(
                cfg("PG_WORKSPACE"),
                plan_id,
                plan_id,
                cfg("PG_ARM"),
                raw_tel,
                sweep.format_kp_spec(telemetry.get("kp")),
                aborted=aborted,
                so101_baseline=so101_baseline_loads,
                so101_samples=so101_snapshot or None,
                thresholds=thresh_arg,
            )
            if isinstance(rec, dict):
                pg_gs = rec.get("grasp_summary")
                pg_pr = rec.get("probe_result")
                pg_probe_done = True
        except Exception as exc:  # noqa: BLE001 - §8.4: DB failure never fails a move
            logging.warning("PG record_probe_telemetry for %s failed, falling back to Python: %s", plan_id, exc)

    if not pg_probe_done:
        save_telemetry(plan_id, telemetry)

    answer = {
        "ok": not aborted,
        "id": plan_id,
        "executed": False if aborted else bool(payload.get("executed", True)),
        "stopped": stopped,
        "grasp_missed": grasp_missed,
        "log": str(payload.get("output", ""))[-4000:],
    }
    if aborted:
        answer["error"] = str(
            payload.get("error")
            or payload.get("note")
            or ("grasp missed (motor-7 proprioception)" if grasp_missed else "playback stopped early via /stop")
        )
    if telemetry is not None:
        answer["telemetry"] = telemetry
        if pg_probe_done:
            if pg_gs is not None:
                answer["grasp_summary"] = pg_gs
            if pg_pr is not None:
                answer["probe_result"] = pg_pr
        else:
            gs = summarize_grasp_telemetry(telemetry)
            if gs is not None:
                answer["grasp_summary"] = gs
            if probe_plan is not None and not aborted:
                try:
                    thresh = uncap_probe.parse_thresholds(body.get("probe_thresholds"))
                except ValueError:
                    thresh = uncap_probe.ProbeThresholds()
                pr = probe_telemetry.evaluate_trajectory_probe(
                    trajectory,
                    telemetry,
                    probe_plan=probe_plan,
                    so101_baseline_loads=so101_baseline_loads,
                    so101_probe_samples=so101_snapshot,
                    uncap_thresholds=thresh,
                )
                if pr is not None:
                    answer["probe_result"] = pr
    return answer
