#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Heterogeneous multi-arm registry, dual-arm group planner, and synchronized executor.

Coordinates a B601-RS (`rebot-edge`) and an SO-101 (`so101-edge`) as peers in one
shared world frame:
- Arm registry (`ArmSpec`): maps arm_id -> edge URL, token, kind ("b601"|"so101"), base_pose.
- Group planning (`plan_group`): plans each arm in local or shared world coordinates,
  optionally retimes both trajectories to a shared duration, runs exact `parry3d-f64`
  inter-arm collision sweep (via Postgres `rebot_inter_arm_path_safe`, with pure-numpy
  capsule fallback in offline file mode), and persists the group + optional rendezvous row.
- Group execution (`execute_group`):
  * `simultaneous`: barrier-synchronized concurrent `POST /play` with automatic
    partner `POST /stop` fan-out if either arm aborts.
  * `rendezvous`: staged approach -> guarded `coord.rendezvous` state machine
    (`pending -> a_at -> b_at -> confirmed -> released`) -> safe partner stop on fault.
"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import so101_ik

HERE = Path(__file__).resolve().parent
B601_URDF_PATH = HERE / "cad" / "ReBot_Arm_RS.urdf"
SO101_URDF_PATH = HERE / "cad" / "SO101_Arm.urdf"

DEFAULT_B601_BASE_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
# Default workbench layout: SO-101 placed 0.55 m in front of B601 (+X), facing back (-X).
DEFAULT_SO101_BASE_POSE = [0.55, 0.0, 0.0, 0.0, 0.0, math.pi]


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    kind: str  # "b601" | "so101"
    edge_url: str
    edge_token: str = ""
    base_pose: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def parse_base_pose(raw, default=DEFAULT_B601_BASE_POSE) -> tuple[float, ...]:
    if raw is None or raw == "":
        return tuple(float(v) for v in default)
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        vals = [float(p) for p in parts]
    elif isinstance(raw, (list, tuple)):
        vals = [float(v) for v in raw]
    else:
        raise ValueError("base_pose must be a 6-element list or comma-separated string")
    if len(vals) != 6 or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"base_pose must have 6 finite floats [x,y,z,r,p,y], got {raw!r}")
    return tuple(vals)


def load_arm_registry(
    default_b601_url: str,
    default_b601_token: str = "",
    env: dict | None = None,
) -> dict[str, ArmSpec]:
    """Build the arm registry from environment variables.

    Always registers `b601` (preserving single-arm backward compatibility).
    Adds `so101` when `SO101_EDGE_URL` is set, plus any extra entries in `REBOT_ARMS_JSON`.
    """
    src = os.environ if env is None else env
    arms: dict[str, ArmSpec] = {
        "b601": ArmSpec(
            arm_id="b601",
            kind="b601",
            edge_url=default_b601_url.rstrip("/"),
            edge_token=default_b601_token,
            base_pose=parse_base_pose(src.get("B601_BASE_POSE"), DEFAULT_B601_BASE_POSE),
        )
    }
    so101_url = str(src.get("SO101_EDGE_URL") or "").strip().rstrip("/")
    if so101_url:
        arms["so101"] = ArmSpec(
            arm_id="so101",
            kind="so101",
            edge_url=so101_url,
            edge_token=str(src.get("SO101_EDGE_TOKEN") or ""),
            base_pose=parse_base_pose(src.get("SO101_BASE_POSE"), DEFAULT_SO101_BASE_POSE),
        )
    raw_json = str(src.get("REBOT_ARMS_JSON") or "").strip()
    if raw_json:
        try:
            doc = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            logging.warning("Ignoring invalid REBOT_ARMS_JSON: %s", exc)
            doc = {}
        if isinstance(doc, dict):
            for arm_id, cfg in doc.items():
                if not isinstance(cfg, dict) or not cfg.get("url"):
                    continue
                kind = str(cfg.get("kind") or ("so101" if "so101" in arm_id else "b601")).lower()
                default_pose = DEFAULT_SO101_BASE_POSE if kind == "so101" else DEFAULT_B601_BASE_POSE
                arms[arm_id] = ArmSpec(
                    arm_id=arm_id,
                    kind=kind,
                    edge_url=str(cfg["url"]).rstrip("/"),
                    edge_token=str(cfg.get("token") or ""),
                    base_pose=parse_base_pose(cfg.get("base_pose"), default_pose),
                )
    return arms


def arm_edge_request(
    spec: ArmSpec,
    method: str,
    path: str,
    body=None,
    timeout: float = 30.0,
) -> tuple[int, dict]:
    """HTTP call to one arm's edge server (`rebot-edge` or `so101-edge`)."""
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if spec.edge_token:
        headers["X-Rebot-Token"] = spec.edge_token
    req = urllib.request.Request(spec.edge_url + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as answer:
            return answer.status, json.loads(answer.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read() or b"{}")
        except (ValueError, OSError):
            payload = {"ok": False, "error": f"{spec.arm_id} edge returned {error.code}"}
        return error.code, payload
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"cannot reach {spec.arm_id} edge at {spec.edge_url}: {error}") from error


def dump_arm_pose(spec: ArmSpec, timeout: float = 20.0) -> dict:
    status, payload = arm_edge_request(spec, "GET", "/pose", timeout=timeout)
    if status != 200:
        raise RuntimeError(payload.get("error", f"{spec.arm_id} edge refused /pose ({status})"))
    if "ids" not in payload or "q" not in payload:
        raise RuntimeError(f"{spec.arm_id} edge /pose missing ids/q")
    return payload


def _is_db_unavailable_error(exc: Exception) -> bool:
    """True only for DB connectivity/runtime outage errors that merit capsule fallback."""
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return False
    if isinstance(exc, (OSError, ConnectionError, TimeoutError)):
        return True
    mod = type(exc).__module__ or ""
    name = type(exc).__name__
    if mod.startswith("psycopg") and name in (
        "OperationalError", "InterfaceError", "DatabaseError", "PoolTimeout", "PoolClosed",
    ):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(tok in msg for tok in (
            "connect", "pool", "closed", "unavailable", "timeout", "socket", "dsn", "extension",
        ))
    return False


def _validate_traj_waypoints(traj: dict, n_dof: int, label: str) -> None:
    if not isinstance(traj, dict):
        raise ValueError(f"{label} trajectory must be a dict")
    wps = traj.get("waypoints")
    if not isinstance(wps, list) or not wps:
        raise ValueError(f"{label} trajectory must contain non-empty waypoints")
    prev_t: float | None = None
    for idx, wp in enumerate(wps):
        if not isinstance(wp, dict):
            raise ValueError(f"{label} waypoint {idx} must be a dict")
        raw_t = wp.get("t")
        if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
            raise ValueError(f"{label} waypoint {idx} has non-numeric timestamp")
        t_val = float(raw_t)
        if not math.isfinite(t_val) or t_val < 0.0:
            raise ValueError(f"{label} waypoint {idx} has invalid timestamp {raw_t!r} (must be finite and >= 0)")
        if prev_t is not None and t_val < prev_t:
            raise ValueError(
                f"{label} waypoint {idx} timestamp {t_val} precedes previous timestamp {prev_t}"
            )
        prev_t = t_val
        q = wp.get("q")
        if not isinstance(q, (list, tuple)) or len(q) < n_dof:
            raise ValueError(f"{label} waypoint {idx} requires at least {n_dof} joint angles")
        if not all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) for v in q[:n_dof]):
            raise ValueError(f"{label} waypoint {idx} has non-finite joint angles")


def check_inter_arm_pose(
    b601_q,
    so101_q,
    b601_base_pose=DEFAULT_B601_BASE_POSE,
    so101_base_pose=DEFAULT_SO101_BASE_POSE,
    pg_store=None,
) -> dict:
    """Compute exact B601 <-> SO-101 clearance (Postgres parry3d-f64 when available, else capsule)."""
    bq = [float(v) for v in b601_q]
    sq = [float(v) for v in so101_q]
    if len(bq) < 6:
        raise ValueError("b601_q needs at least 6 angles")
    if len(sq) < 5:
        raise ValueError("so101_q needs at least 5 angles")
    if not all(math.isfinite(v) for v in bq):
        raise ValueError("b601_q must contain finite angles")
    if not all(math.isfinite(v) for v in sq):
        raise ValueError("so101_q must contain finite angles")
    b_pose = list(parse_base_pose(b601_base_pose, DEFAULT_B601_BASE_POSE))
    s_pose = list(parse_base_pose(so101_base_pose, DEFAULT_SO101_BASE_POSE))
    b_jaw_m = ((bq[6] / 4.90) if len(bq) >= 7 else 0.0)
    b_jaw_m = max(0.0, min(1.0, b_jaw_m)) * 0.045
    s_jaw_rad = sq[5] if len(sq) >= 6 else 0.0

    if pg_store is not None and hasattr(pg_store, "check_inter_arm_pose_one"):
        try:
            val = pg_store.check_inter_arm_pose_one(
                bq[:6], b_jaw_m, b_pose, sq[:5], s_jaw_rad, s_pose,
            )
            if isinstance(val, dict):
                out = dict(val)
                clr = out.get("min_clearance_m")
                if clr is None or not math.isfinite(float(clr)):
                    out["collision"] = True
                else:
                    out["collision"] = bool(out.get("collision")) or (float(clr) <= 0.0)
                out["backend"] = "parry3d"
                return out
        except Exception as exc:  # noqa: BLE001
            if not _is_db_unavailable_error(exc):
                raise
            logging.warning("PG parry3d inter-arm check unavailable, using fallback: %s", exc)

    out = so101_ik.inter_arm_capsule_clearance(bq[:6], b_pose, sq[:5], s_pose)
    out["backend"] = "capsule"
    return out


def check_inter_arm_trajectories(
    b601_traj: dict,
    so101_traj: dict,
    b601_base_pose=DEFAULT_B601_BASE_POSE,
    so101_base_pose=DEFAULT_SO101_BASE_POSE,
    *,
    min_clearance_m: float = 0.015,
    samples: int = 60,
    pg_store=None,
) -> dict:
    """Time-synchronized B601 <-> SO-101 trajectory collision sweep."""
    if (
        isinstance(min_clearance_m, bool)
        or not isinstance(min_clearance_m, (int, float))
        or not math.isfinite(float(min_clearance_m))
        or float(min_clearance_m) < 0.0
    ):
        raise ValueError(f"min_clearance_m must be finite and >= 0, got {min_clearance_m!r}")
    if isinstance(samples, bool) or int(samples) < 2:
        raise ValueError(f"samples must be >= 2, got {samples!r}")
    _validate_traj_waypoints(b601_traj, 6, "b601")
    _validate_traj_waypoints(so101_traj, 5, "so101")

    b_pose = list(parse_base_pose(b601_base_pose, DEFAULT_B601_BASE_POSE))
    s_pose = list(parse_base_pose(so101_base_pose, DEFAULT_SO101_BASE_POSE))

    if pg_store is not None and hasattr(pg_store, "check_inter_arm_path_one"):
        try:
            val = pg_store.check_inter_arm_path_one(
                b601_traj, b_pose, so101_traj, s_pose,
                min_clearance_m=float(min_clearance_m), samples=int(samples),
            )
            if isinstance(val, dict):
                out = dict(val)
                clr = out.get("min_clearance_m")
                if clr is None or not math.isfinite(float(clr)) or float(clr) < float(min_clearance_m):
                    out["safe"] = False
                else:
                    out["safe"] = bool(out.get("safe"))
                out["backend"] = "parry3d"
                return out
        except Exception as exc:  # noqa: BLE001
            if not _is_db_unavailable_error(exc):
                raise
            logging.warning("PG parry3d inter-arm path check unavailable, using fallback: %s", exc)

    out = so101_ik.inter_arm_path_safe_fallback(
        b601_traj, b_pose, so101_traj, s_pose,
        min_clearance_m=float(min_clearance_m), samples=int(samples),
    )
    out["backend"] = "capsule"
    return out


def convert_targets_frame(targets: list[dict], frame: str, base_pose) -> list[dict]:
    """Convert `targets` from shared `world` coordinates to an arm's local base frame."""
    if frame != "world":
        return targets
    converted = []
    for t in targets:
        item = dict(t)
        item["tip"] = [
            round(float(v), 6)
            for v in so101_ik.transform_world_to_arm(t["tip"], base_pose)
        ]
        if isinstance(t.get("via"), list):
            item["via"] = [
                [round(float(v), 6) for v in so101_ik.transform_world_to_arm(vp, base_pose)]
                for vp in t["via"]
            ]
        converted.append(item)
    return converted


def plan_so101_request(body: dict, spec: ArmSpec, pose_override=None) -> tuple[dict, dict]:
    """Plan one SO-101 target request; returns `(trajectory_dict, summary_dict)`."""
    targets = body.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("'targets' must be a non-empty list of {tip: [x,y,z]}")
    frame = str(body.get("frame") or "arm").lower()
    base_pose = parse_base_pose(body.get("base_pose"), spec.base_pose)
    local_targets = convert_targets_frame(targets, frame, base_pose)

    pose = pose_override or body.get("pose")
    if pose is None:
        pose = dump_arm_pose(spec)
    q = pose["q"] if isinstance(pose, dict) else pose
    opts = body.get("options") if isinstance(body.get("options"), dict) else {}
    gripper = str(body.get("gripper") or "none").lower()

    raw_roll = opts.get("wrist_roll_rad")
    wrist_roll_rad = None if raw_roll is None else float(raw_roll)
    raw_delay = body.get("start_delay_s")
    if raw_delay is None:
        raw_delay = opts.get("start_delay_s", 0.0)
    start_delay_s = float(raw_delay or 0.0)

    raw_home = opts.get("home_q") if opts.get("home_q") is not None else opts.get("return_home_q")
    traj = so101_ik.plan_so101_trajectory(
        q,
        local_targets,
        hz=int(opts.get("hz", 50)),
        approach_m=float(opts.get("approach", 0.04)),
        move_s=float(opts.get("move_s", 1.5)),
        hold_s=float(opts.get("hold_s", 0.4)),
        gripper_mode=gripper,
        no_return=bool(opts.get("no_return", False)),
        return_home_q=raw_home,
        min_z=float(opts.get("min_z", 0.01)),
        approach_dir=str(opts.get("approach_dir") or "auto"),
        wrist_roll_rad=wrist_roll_rad,
        start_delay_s=start_delay_s,
        gripper_s=(
            so101_ik.GRIPPER_STROKE_S
            if opts.get("gripper_s") is None
            else float(opts["gripper_s"])
        ),
        pitch_down_deg=(
            0.0
            if opts.get("pitch_down_deg") is None
            else float(opts["pitch_down_deg"])
        ),
    )
    traj["arm_id"] = spec.arm_id
    summary = {
        "arm": spec.arm_id,
        "arm_kind": "so101",
        "target": local_targets[-1]["tip"],
        "waypoints": len(traj["waypoints"]),
        "duration_s": traj["duration_s"],
        "worst_ik_m": traj["worst_ik_residual_m"],
        "peak_tau": 0.0,
    }
    return traj, summary


def plan_so101_home_request(body: dict, spec: ArmSpec, pose_override=None) -> tuple[dict, dict]:
    """Plan a safe lift-then-fold return-to-home trajectory for SO-101."""
    pose = pose_override or body.get("pose")
    if pose is None:
        pose = dump_arm_pose(spec)
    q = pose["q"] if isinstance(pose, dict) else pose
    opts = body.get("options") if isinstance(body.get("options"), dict) else {}
    home_q = body.get("home_q")
    if home_q is None:
        home_q = opts.get("home_q", so101_ik.HOME_Q6)
    raw_delay = body.get("start_delay_s")
    if raw_delay is None:
        raw_delay = opts.get("start_delay_s", 0.0)
    traj = so101_ik.plan_so101_home(
        q,
        home_q6=home_q,
        hz=int(opts.get("hz", 50)),
        move_s=float(opts.get("move_s", 1.5)),
        gripper_s=(
            so101_ik.GRIPPER_STROKE_S
            if opts.get("gripper_s") is None
            else float(opts["gripper_s"])
        ),
        start_delay_s=float(raw_delay or 0.0),
    )
    traj["arm_id"] = spec.arm_id
    summary = {
        "arm": spec.arm_id,
        "arm_kind": "so101",
        "action": "home",
        "target_q": [round(float(v), 5) for v in traj["waypoints"][-1]["q"]],
        "waypoints": len(traj["waypoints"]),
        "duration_s": traj["duration_s"],
        "worst_ik_m": 0.0,
        "peak_tau": 0.0,
    }
    return traj, summary


def execute_group_trajectories(
    group_id: str,
    sync_mode: str,
    arm_specs: dict[str, ArmSpec],
    arm_trajectories: dict[str, dict],
    *,
    play_query_for: Callable[[ArmSpec], str],
    play_timeout: float = 900.0,
    start_lead_ms: int = 350,
    on_rendezvous_event: Callable[[str], str | None] | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> dict:
    """Execute a multi-arm plan group with synchronized `start_at_ms` and partner-abort `/stop`.

    - `simultaneous`: schedules a shared `start_at_ms = now_ms + start_lead_ms` query param
      on both `/play` calls (when `start_lead_ms > 0`) and dispatches them concurrently.
      If any arm errors/aborts, immediately sends `POST /stop` to every other arm.
    - `rendezvous`: runs arms sequentially in deterministic order (`b601` then `so101`),
      firing `on_rendezvous_event("a_arrived")`, `on_rendezvous_event("b_arrived")`,
      and `on_rendezvous_event("release")` (or `"fault"` + partner `/stop` on error).
    """
    arm_ids = sorted(arm_trajectories.keys())
    if len(arm_ids) < 2:
        raise ValueError("a plan group requires at least two arms")

    scheduled_start_ms: int | None = None
    if sync_mode == "simultaneous" and start_lead_ms > 0:
        scheduled_start_ms = int(time.time() * 1000) + int(start_lead_ms)

    partner_stopped: dict[str, bool] = {}
    partner_lock = threading.Lock()
    abort_event = threading.Event()

    def _check_should_abort() -> bool:
        if abort_event.is_set():
            return True
        if should_abort is not None:
            try:
                if should_abort():
                    abort_event.set()
                    return True
            except Exception:  # noqa: BLE001
                abort_event.set()
                return True
        return False

    def _stop_one(other: str) -> None:
        try:
            st, pay = arm_edge_request(arm_specs[other], "POST", "/stop", timeout=5.0)
            ok = (st == 200 and bool(pay.get("ok", True)))
        except Exception as exc:  # noqa: BLE001
            logging.warning("partner /stop for %s failed: %s", other, exc)
            ok = False
        with partner_lock:
            # Preserve True if an earlier stop succeeded; otherwise record latest status.
            partner_stopped[other] = bool(partner_stopped.get(other) or ok)

    def stop_partners(failed_arm: str | None) -> None:
        targets = [other for other in arm_ids if other != failed_arm]
        if not targets:
            return
        if len(targets) == 1:
            _stop_one(targets[0])
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as sp:
            list(sp.map(_stop_one, targets))

    def run_one(arm_id: str, barrier: threading.Barrier | None = None) -> dict:
        spec = arm_specs[arm_id]
        traj = arm_trajectories[arm_id]
        try:
            if _check_should_abort():
                stop_partners(arm_id)
                return {"ok": False, "executed": False, "stopped": True,
                        "error": "aborted before /play dispatch due to emergency /stop"}
            query = play_query_for(spec)
            if scheduled_start_ms is not None:
                extra = f"start_at_ms={scheduled_start_ms}"
                query = f"{query}&{extra}" if query else extra
            path = "/play" + (("?" + query) if query else "")
            if barrier is not None:
                barrier.wait(timeout=15.0)
        except Exception as exc:  # noqa: BLE001
            abort_event.set()
            if barrier is not None:
                try:
                    barrier.abort()
                except Exception:  # noqa: BLE001
                    pass
            stop_partners(arm_id)
            return {"ok": False, "executed": False, "stopped": bool(getattr(exc, "extra", None) and exc.extra.get("stopped")), "error": str(exc)}

        if _check_should_abort():
            stop_partners(arm_id)
            return {"ok": False, "executed": False, "stopped": True,
                    "error": "aborted before /play dispatch due to stop or partner fault"}

        try:
            st, pay = arm_edge_request(spec, "POST", path, body=traj, timeout=play_timeout)
        except Exception as exc:  # noqa: BLE001
            abort_event.set()
            stop_partners(arm_id)
            return {"ok": False, "executed": False, "error": str(exc)}
        aborted = (st != 200) or (not pay.get("ok", False)) or bool(pay.get("stopped")) or bool(pay.get("grasp_missed"))
        if aborted:
            abort_event.set()
            stop_partners(arm_id)
            return {
                "ok": False,
                "executed": False,
                "stopped": bool(pay.get("stopped")),
                "error": str(pay.get("error") or f"{arm_id} edge returned {st}"),
                "telemetry": pay.get("telemetry"),
            }
        return {
            "ok": True,
            "executed": bool(pay.get("executed", True)),
            "stopped": False,
            "log": str(pay.get("output", ""))[-2000:],
            "telemetry": pay.get("telemetry"),
        }

    results: dict[str, dict] = {}
    rendezvous_states: list[str] = []

    if sync_mode == "rendezvous":
        events = ["a_arrived", "b_arrived"]
        failed = False
        for idx, arm_id in enumerate(arm_ids):
            if _check_should_abort():
                failed = True
                results[arm_id] = {
                    "ok": False,
                    "executed": False,
                    "stopped": True,
                    "error": "aborted before rendezvous arm %s due to emergency /stop" % arm_id,
                }
                if on_rendezvous_event:
                    try:
                        st = on_rendezvous_event("fault")
                        if st:
                            rendezvous_states.append(st)
                    except Exception:  # noqa: BLE001
                        pass
                break
            res = run_one(arm_id, barrier=None)
            results[arm_id] = res
            if not res["ok"]:
                failed = True
                if on_rendezvous_event:
                    try:
                        st = on_rendezvous_event("fault")
                        if st:
                            rendezvous_states.append(st)
                    except Exception:  # noqa: BLE001
                        pass
                break
            if on_rendezvous_event and idx < len(events):
                try:
                    st = on_rendezvous_event(events[idx])
                    if st:
                        rendezvous_states.append(st)
                except Exception as exc:  # noqa: BLE001
                    abort_event.set()
                    failed = True
                    results[arm_id] = {
                        **res,
                        "ok": False,
                        "stopped": True,
                        "error": str(exc),
                    }
                    break
        if not failed and on_rendezvous_event:
            try:
                st = on_rendezvous_event("release")
                if st:
                    rendezvous_states.append(st)
            except Exception:  # noqa: BLE001
                abort_event.set()
                failed = True
    else:
        barrier = threading.Barrier(len(arm_ids))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(arm_ids)) as pool:
            futs = {arm_id: pool.submit(run_one, arm_id, barrier) for arm_id in arm_ids}
            fut_to_arm = {fut: arm_id for arm_id, fut in futs.items()}
            pending = set(futs.values())
            last_stop_sweep = 0.0

            def _stop_all_arms() -> None:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(arm_ids))) as sp:
                    list(sp.map(_stop_one, arm_ids))

            while pending:
                done, pending = concurrent.futures.wait(
                    pending, timeout=0.15, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    aid = fut_to_arm[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        abort_event.set()
                        res = {"ok": False, "executed": False, "error": str(exc)}
                    results[aid] = res
                    if not res.get("ok"):
                        abort_event.set()
                if (_check_should_abort() or abort_event.is_set()) and pending:
                    now_m = time.monotonic()
                    if now_m - last_stop_sweep >= 0.20:
                        last_stop_sweep = now_m
                        _stop_all_arms()

    # Post-execution sweep (both rendezvous and simultaneous): if any arm aborted/failed
    # (including client-side timeout or E-Stop), send /stop to EVERY arm so no timed-out
    # or racing edge keeps moving.
    if abort_event.is_set() or any(not r.get("ok") for r in results.values()):
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(arm_ids))) as sp:
            list(sp.map(_stop_one, arm_ids))

    all_ok = all(r.get("ok") for r in results.values()) and len(results) == len(arm_ids)
    out = {
        "ok": all_ok,
        "group_id": group_id,
        "sync": sync_mode,
        "executed": all_ok and all(r.get("executed") for r in results.values()),
        "stopped": any(bool(r.get("stopped")) for r in results.values()),
        "arms": results,
    }
    if scheduled_start_ms is not None:
        out["start_at_ms"] = scheduled_start_ms
    started_stamps = [
        int(r["telemetry"]["started_at_ms"])
        for r in results.values()
        if isinstance(r.get("telemetry"), dict) and r["telemetry"].get("started_at_ms") is not None
    ]
    if len(started_stamps) >= 2:
        out["sync_offset_ms"] = max(started_stamps) - min(started_stamps)
    with partner_lock:
        if partner_stopped:
            out["partner_stopped"] = dict(partner_stopped)
    if rendezvous_states:
        out["rendezvous_states"] = rendezvous_states
    if not all_ok:
        errs = [f"{a}: {r.get('error', 'failed')}" for a, r in results.items() if not r.get("ok")]
        out["error"] = "; ".join(errs)
    return out
