"""Saved skill/task CRUD endpoints, thumbnail serving, and multi-step task replay runner."""
from __future__ import annotations

from pathlib import Path
import asyncio
import base64
import json
import logging
import os

from aiohttp import web

import library as library_mod
import oracle_vision
import pg_bridge
import vlm_boundary

from .agent import _sse
from .common import (
    CAPTURE_ID,
    _current_rig_fingerprint,
    _hook,
    _remember_execution,
    _remember_plan,
    _remember_plan_group,
    get_stop_epoch,
    parse_strict_bool,
    planner_call,
    register_stop_waiter,
    safe_media_response_meta,
    unregister_stop_waiter,
)
from .planning import _prepare_arm_sequence_body


def _skill_rig_mismatch(skill: dict) -> bool:
    """Return True if a rig-pinned skill does not match the active rig (or no rig is active)."""
    spec = skill.get("spec") if isinstance(skill, dict) else None
    prov = (spec.get("provenance") if isinstance(spec, dict) else None) or {}
    saved_fp = prov.get("rig_fingerprint")
    if not saved_fp:
        return False
    return skill.get("rig_match") is False


def _load_execution_source(app, exec_id: str) -> dict | None:
    """Resolve targets, options, status, and thumbnail for a past execution (RAM -> PG -> file)."""
    rec_exec = (app.get("recent_executions") or {}).get(exec_id)
    rec_plan = (app.get("recent_plans") or {}).get(exec_id)
    if rec_plan is not None:
        return {
            "exec_id": exec_id,
            "targets": rec_plan["targets"],
            "options": rec_plan["options"],
            "rig_fingerprint": rec_plan.get("rig_fingerprint"),
            "arm_id": rec_plan.get("arm_id", app.get("arm_id", "b601")),
            "executed": bool(rec_exec and rec_exec.get("executed")),
            "ok": bool(rec_exec and rec_exec.get("ok")),
            "effect": rec_exec.get("effect") if rec_exec else None,
            "verdict": rec_exec.get("verdict") if rec_exec else None,
            "thumbnail_bytes": rec_exec.get("thumbnail_bytes") if rec_exec else None,
            "thumbnail_sha": None,
        }

    store = app.get("pg_store")
    if store is not None:
        try:
            summary = store.read_execution_summary(exec_id)
            if summary is not None:
                ex_row = summary["execution"]
                plan_row = summary["plan"]
                plan_doc = summary["plan_doc"]
                cap = plan_doc.get("capture") or {}
                targets = cap.get("targets") or []
                opts = {}
                if plan_doc.get("tool_axis"):
                    opts["tool_axis"] = plan_doc["tool_axis"]
                if plan_doc.get("entry"):
                    opts["entry"] = plan_doc["entry"]
                status_str = str((ex_row or {}).get("status") or "").lower()
                executed = ex_row is not None and status_str in ("completed", "done", "ok", "succeeded")
                return {
                    "exec_id": exec_id,
                    "targets": targets,
                    "options": opts,
                    "rig_fingerprint": ((cap.get("rig") or {}).get("fingerprint")
                                        or _current_rig_fingerprint(app)),
                    "arm_id": str((ex_row or {}).get("arm_id") or plan_row.get("arm_id") or app.get("arm_id", "b601")),
                    "executed": executed,
                    "ok": executed,
                    "effect": None,
                    "verdict": None,
                    "thumbnail_bytes": None,
                    "thumbnail_sha": summary["thumbnail_sha"],
                }
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG lookup for execution %s failed: %s", exec_id, exc)

    # File-mode fallback: check out/<exec_id>.json + oracle/<exec_id>.json
    out_file = Path(app["out_dir"]) / (exec_id + ".json")
    if out_file.is_file():
        try:
            plan_doc = json.loads(out_file.read_text(encoding="utf-8"))
            cap = plan_doc.get("capture") or {}
            targets = cap.get("targets") or []
            opts = {}
            if plan_doc.get("tool_axis"):
                opts["tool_axis"] = plan_doc["tool_axis"]
            if plan_doc.get("entry"):
                opts["entry"] = plan_doc["entry"]
            oracle_file = Path(app["oracle_dir"]) / (exec_id + ".json")
            oracle_doc = json.loads(oracle_file.read_text(encoding="utf-8")) if oracle_file.is_file() else None
            executed = bool((rec_exec and rec_exec.get("executed")) or oracle_doc is not None)
            return {
                "exec_id": exec_id,
                "targets": targets,
                "options": opts,
                "rig_fingerprint": _current_rig_fingerprint(app),
                "arm_id": app.get("arm_id", "b601"),
                "executed": executed,
                "ok": executed,
                "effect": rec_exec.get("effect") if rec_exec else None,
                "verdict": (oracle_doc or {}).get("verdict"),
                "thumbnail_bytes": rec_exec.get("thumbnail_bytes") if rec_exec else None,
                "thumbnail_sha": None,
            }
        except (OSError, json.JSONDecodeError):
            pass
    return None


async def _replay_sequence_spec(
    app,
    targets: list[dict],
    options: dict,
    *,
    execute: bool,
    sid: str = "",
    arm_id: str = "b601",
    stop_epoch: int | None = None,
    rig_mismatch: bool = False,
    shadow: bool = False,
) -> tuple[int, dict]:
    """Re-plan a world-frame target spec via `/plan` and optionally execute it."""
    expected_epoch = get_stop_epoch(app) if stop_epoch is None else int(stop_epoch)
    is_shadow = bool(shadow) or (os.environ.get("REBOT_SHADOW", "0") == "1")
    arm_id = str(arm_id or "b601").strip().lower() or "b601"
    body = {"targets": targets, "options": dict(options or {}), "arm": arm_id}
    prepared, err_422 = _prepare_arm_sequence_body(app, body, arm_id=arm_id, frame="world")
    if err_422 is not None:
        return 422, err_422

    planner_targets = prepared["planner_targets"]
    plan_options = prepared["plan_options"]
    plan_req = prepared["plan_req"]
    if arm_id == "b601":
        # Preserve exact legacy /plan payload shape for B601 single-arm replays.
        plan_req.pop("arm", None)

    p_status, plan_payload = await _hook("planner_call", planner_call)(app, "/plan", plan_req, timeout=300, sid=sid)
    if p_status != 200 or not plan_payload.get("id"):
        return p_status, {
            "ok": False, "stage": "plan", "arm": arm_id,
            "error": plan_payload.get("error", "replay plan failed"),
            **({"advice": plan_payload["advice"]} if isinstance(plan_payload.get("advice"), dict) else {}),
        }

    plan_id = str(plan_payload["id"])
    _remember_plan(app, plan_id, planner_targets, plan_options, arm_id=arm_id, rig_mismatch=rig_mismatch)
    can_execute = bool(app["execute"] and plan_payload.get("execute", True))
    if not execute:
        return 200, {
            "ok": True,
            "plan": plan_payload,
            "plan_id": plan_id,
            "executed": False,
            "can_execute": can_execute and not rig_mismatch,
        }
    if not app["execute"]:
        return 403, {
            "ok": False, "stage": "execute", "plan_id": plan_id, "executed": False,
            "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)",
        }
    if not is_shadow and get_stop_epoch(app) != expected_epoch:
        return 409, {
            "ok": False,
            "stage": "execute",
            "arm": arm_id,
            "plan_id": plan_id,
            "executed": False,
            "stopped": True,
            "error": "aborted replay: emergency /stop was triggered before launch",
        }

    workflow_url = app.get("workflow_url")
    store = app.get("pg_store")
    has_custom_grip = (
        body.get("gripper_force_profile") is not None
        or body.get("gripper_max_torque") is not None
        or bool(body.get("probe"))
    )
    if (
        arm_id == "b601"
        and store is not None
        and workflow_url
        and CAPTURE_ID.match(plan_id)
        and not has_custom_grip
        and not is_shadow
    ):
        pg_bridge.ensure_substrate_path()
        import execute_workflow
        episode = "exec-" + plan_id
        play_timeout_s = int(float(os.environ.get("REBOT_PLAY_TIMEOUT", "900")))
        receipt = await asyncio.to_thread(
            execute_workflow.start_execute_workflow,
            store, plan_id, plan_id, arm_id, episode,
            workflow_url, app.get("pg_workspace", "default"),
            timeout_s=60, play_timeout_s=play_timeout_s,
            poll_s=2, await_s=max(600, play_timeout_s + 120),
            label="execute_oracle",
        )
        out = receipt.get("receipt") or {}
        stopped_wf = bool(out.get("stopped"))
        executed_ok = bool(out.get("ok")) and bool(out.get("executed")) and not stopped_wf
        gv = (out.get("doc") or {}).get("grasp_verification")
        effect = oracle_vision.summarize_effect(gv)
        _remember_execution(app, plan_id, ok=executed_ok, executed=bool(out.get("executed")),
                            effect=effect, verdict=out.get("verdict"))
        return (200 if executed_ok else (409 if stopped_wf else 502)), {
            "ok": executed_ok,
            "plan": plan_payload,
            "plan_id": plan_id,
            "executed": bool(out.get("executed")),
            "stopped": stopped_wf,
            "grasp_missed": bool(out.get("grasp_missed")),
            "effect": effect,
            "error": None if executed_ok else (out.get("error") or ("execution stopped" if stopped_wf else "execution failed")),
        }

    exec_req = {"id": plan_id}
    if arm_id != "b601":
        exec_req["arm"] = arm_id
    if is_shadow:
        exec_req["shadow"] = True
    e_status, e_payload = await _hook("planner_call", planner_call)(app, "/execute", exec_req, timeout=360, sid=sid)
    if is_shadow:
        shadow_ok = bool(e_status == 200 and e_payload.get("ok"))
        return (200 if shadow_ok else (e_status if e_status >= 400 else 502)), {
            "ok": shadow_ok,
            "plan": plan_payload,
            "plan_id": plan_id,
            "executed": False,
            "shadow": True,
            "audit": e_payload.get("audit"),
            "error": None if shadow_ok else (e_payload.get("error") or "shadow audit failed"),
        }
    stopped_exec = bool(e_payload.get("stopped"))
    executed_ok = bool(e_status == 200 and e_payload.get("ok") and e_payload.get("executed")) and not stopped_exec
    effect = e_payload.get("effect") or oracle_vision.summarize_effect(None)
    _remember_execution(app, plan_id, ok=executed_ok, executed=executed_ok, effect=effect)
    fail_status = 409 if stopped_exec else (e_status if e_status >= 400 else 502)
    return (200 if executed_ok else fail_status), {
        "ok": executed_ok,
        "plan": plan_payload,
        "plan_id": plan_id,
        "executed": executed_ok,
        "stopped": stopped_exec,
        "grasp_missed": bool(e_payload.get("grasp_missed")),
        "effect": effect,
        "error": None if executed_ok else (e_payload.get("error") or ("execution stopped" if stopped_exec else "execution failed")),
    }


async def _replay_group_spec(
    app,
    arms_spec: dict[str, dict],
    *,
    sync_mode: str = "simultaneous",
    min_clearance_m: float = 0.015,
    execute: bool,
    sid: str = "",
    stop_epoch: int | None = None,
    rig_mismatch: bool = False,
    shadow: bool = False,
) -> tuple[int, dict]:
    """Re-plan a multi-arm group spec via `/plan_group` and optionally execute it."""
    expected_epoch = get_stop_epoch(app) if stop_epoch is None else int(stop_epoch)
    is_shadow = bool(shadow) or (os.environ.get("REBOT_SHADOW", "0") == "1")
    planner_arms = {}
    prepared_by_arm = {}
    for arm_id, arm_spec in arms_spec.items():
        prepared, err_422 = _prepare_arm_sequence_body(
            app,
            {
                "targets": list(arm_spec.get("targets") or []),
                "options": dict(arm_spec.get("options") or {}),
                "gripper": arm_spec.get("gripper") or "alternate",
                "arm": arm_id,
            },
            arm_id=str(arm_id),
            frame="world",
        )
        if err_422 is not None:
            return 422, err_422
        planner_arms[str(arm_id)] = prepared["plan_req"]
        prepared_by_arm[str(arm_id)] = prepared

    p_status, plan_payload = await _hook("planner_call", planner_call)(app, "/plan_group", {
        "arms": planner_arms,
        "sync": sync_mode,
        "frame": "world",
        "min_clearance_m": float(min_clearance_m),
    }, timeout=300, sid=sid)
    if p_status != 200 or not plan_payload.get("group_id"):
        out = {
            "ok": False, "stage": "plan_group",
            "error": plan_payload.get("error", "group replay plan failed"),
        }
        if isinstance(plan_payload.get("inter_arm"), dict):
            out["inter_arm"] = plan_payload["inter_arm"]
        return p_status, out

    group_id = str(plan_payload["group_id"])
    _remember_plan_group(app, group_id, sync_mode, "world", prepared_by_arm, plan_payload,
                         rig_mismatch=rig_mismatch)
    can_execute = bool(app["execute"] and plan_payload.get("execute", True))
    if not execute:
        return 200, {
            "ok": True,
            "group_id": group_id,
            "sync": plan_payload.get("sync", sync_mode),
            "plans": plan_payload.get("plans") or {},
            "summaries": plan_payload.get("summaries") or {},
            "inter_arm": plan_payload.get("inter_arm"),
            "executed": False,
            "can_execute": can_execute and not rig_mismatch,
        }
    if not can_execute:
        return 403, {
            "ok": False,
            "group_id": group_id,
            "executed": False,
            "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)",
        }
    if not is_shadow and get_stop_epoch(app) != expected_epoch:
        return 409, {
            "ok": False,
            "stage": "execute_group",
            "group_id": group_id,
            "executed": False,
            "stopped": True,
            "error": "aborted group replay: emergency /stop was triggered before launch",
        }

    exec_group_req = {"group_id": group_id}
    if is_shadow:
        exec_group_req["shadow"] = True
    e_status, e_payload = await _hook("planner_call", planner_call)(
        app, "/execute_group", exec_group_req, timeout=360, sid=sid
    )
    if is_shadow:
        shadow_ok = bool(e_status == 200 and e_payload.get("ok"))
        return (200 if shadow_ok else (e_status if e_status >= 400 else 502)), {
            "ok": shadow_ok,
            "group_id": group_id,
            "sync": e_payload.get("sync", sync_mode),
            "plans": plan_payload.get("plans") or {},
            "summaries": plan_payload.get("summaries") or {},
            "inter_arm": plan_payload.get("inter_arm"),
            "executed": False,
            "shadow": True,
            "audit": e_payload.get("audit"),
            "error": None if shadow_ok else (e_payload.get("error") or "shadow audit failed"),
        }
    stopped_grp = bool(e_payload.get("stopped"))
    executed_ok = bool(e_status == 200 and e_payload.get("ok") and e_payload.get("executed")) and not stopped_grp
    effect = e_payload.get("effect") or oracle_vision.summarize_effect(None)
    _remember_execution(app, group_id, ok=executed_ok, executed=executed_ok, effect=effect)
    fail_status = 409 if stopped_grp else (e_status if e_status >= 400 else 502)
    return (200 if executed_ok else fail_status), {
        "ok": executed_ok,
        "group_id": group_id,
        "sync": e_payload.get("sync", sync_mode),
        "plans": plan_payload.get("plans") or {},
        "summaries": plan_payload.get("summaries") or {},
        "inter_arm": plan_payload.get("inter_arm"),
        "arms": e_payload.get("arms"),
        "rendezvous_states": e_payload.get("rendezvous_states"),
        "executed": executed_ok,
        "stopped": stopped_grp,
        "effect": effect,
        "error": None if executed_ok else (e_payload.get("error") or ("group execution stopped" if stopped_grp else "group execution failed")),
    }


async def handle_library_skills_list(request: web.Request) -> web.Response:
    app = request.app
    fp = _current_rig_fingerprint(app)
    skills = await asyncio.to_thread(app["library"].list_skills, current_rig_fingerprint=fp)
    return web.json_response({"ok": True, "skills": skills, "current_rig_fingerprint": fp})


async def handle_library_skill_create(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    name = str(body.get("name") or "").strip()
    description = str(body.get("description") or "").strip()
    tags = body.get("tags") or []
    exec_id = str(body.get("exec_id") or "").strip() or None
    force = bool(body.get("force", False))
    fp = _current_rig_fingerprint(app)
    warnings: list[str] = []
    thumb_bytes = None
    thumb_sha = None
    arm_id = app.get("arm_id", "b601")

    if body.get("spec") is not None:
        spec = body["spec"]
        if exec_id:
            src = await asyncio.to_thread(_load_execution_source, app, exec_id)
            if src is not None:
                thumb_bytes = src.get("thumbnail_bytes")
                thumb_sha = src.get("thumbnail_sha")
                if isinstance(src.get("effect"), dict) and src["effect"].get("status") == "contradicted":
                    warnings.append("source execution visual check was contradicted")
    elif exec_id:
        src = await asyncio.to_thread(_load_execution_source, app, exec_id)
        if src is None:
            return web.json_response(
                {"ok": False, "error": "execution %r not found; execute a plan first" % exec_id},
                status=404,
            )
        if not src.get("executed") and not force:
            return web.json_response(
                {"ok": False, "error": "execution %r did not complete successfully (pass force=true to override)" % exec_id},
                status=422,
            )
        if not src.get("targets"):
            return web.json_response(
                {"ok": False, "error": "execution %r has no base-frame targets to save" % exec_id},
                status=422,
            )
        if isinstance(src.get("effect"), dict) and src["effect"].get("status") == "contradicted":
            warnings.append("source execution visual check was contradicted")
        arm_id = src.get("arm_id", arm_id)
        thumb_bytes = src.get("thumbnail_bytes")
        thumb_sha = src.get("thumbnail_sha")
        spec = library_mod.extract_skill_spec_from_record(
            exec_id=exec_id,
            targets=src["targets"],
            options=src.get("options"),
            rig_fingerprint=src.get("rig_fingerprint") or fp,
            arm_id=arm_id,
            effect=src.get("effect"),
            oracle_verdict=src.get("verdict"),
        )
    else:
        return web.json_response(
            {"ok": False, "error": "provide 'exec_id' of a completed execution or explicit 'spec'"},
            status=400,
        )

    if body.get("thumbnail_b64") and not thumb_bytes:
        try:
            raw_b64 = str(body["thumbnail_b64"])
            if "," in raw_b64 and raw_b64.startswith("data:image/"):
                raw_b64 = raw_b64.split(",", 1)[1]
            decoded = base64.b64decode(raw_b64, validate=True)
            vlm_boundary.sniff_image_mime(decoded)
            thumb_bytes = decoded
        except (ValueError, vlm_boundary.VlmBoundaryError) as exc:
            return web.json_response({"ok": False, "error": "invalid thumbnail: %s" % exc}, status=400)

    try:
        skill = await asyncio.to_thread(
            app["library"].create_skill,
            name=name or (f"Skill {exec_id}" if exec_id else ""),
            spec=spec,
            description=description,
            tags=tags if isinstance(tags, list) else [],
            source_exec_id=exec_id,
            arm_id=arm_id,
            thumbnail_bytes=thumb_bytes,
            thumbnail_sha=thumb_sha,
            current_rig_fingerprint=fp,
        )
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "skill": skill, "warnings": warnings}, status=201)


async def handle_library_skill_get(request: web.Request) -> web.Response:
    app = request.app
    fp = _current_rig_fingerprint(app)
    try:
        skill = await asyncio.to_thread(
            app["library"].get_skill, request.match_info["id"], current_rig_fingerprint=fp
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "skill": skill})


async def handle_library_skill_update(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    fp = _current_rig_fingerprint(app)
    try:
        skill = await asyncio.to_thread(
            app["library"].update_skill, request.match_info["id"], body, current_rig_fingerprint=fp
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "skill": skill})


async def handle_library_skill_delete(request: web.Request) -> web.Response:
    app = request.app
    try:
        await asyncio.to_thread(app["library"].delete_skill, request.match_info["id"])
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "deleted": request.match_info["id"]})


async def handle_library_skill_thumb(request: web.Request) -> web.Response:
    app = request.app
    try:
        data = await asyncio.to_thread(app["library"].read_skill_thumbnail, request.match_info["id"])
    except (library_mod.LibraryNotFound, library_mod.LibraryError):
        raise web.HTTPNotFound()
    if not data:
        raise web.HTTPNotFound()
    ctype, headers, _forced = safe_media_response_meta("thumb.jpg", content_type="image/jpeg")
    return web.Response(body=data, content_type=ctype, headers=headers)


async def handle_library_skill_replay(request: web.Request) -> web.Response:
    app = request.app
    start_epoch = get_stop_epoch(app)
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    execute = parse_strict_bool(body, "execute", default=False)
    allow_rig_mismatch = parse_strict_bool(body, "allow_rig_mismatch", default=False)
    req_shadow = parse_strict_bool(body, "shadow", default=False)
    is_shadow = req_shadow or (os.environ.get("REBOT_SHADOW", "0") == "1")
    override = body.get("override_options") if isinstance(body.get("override_options"), dict) else {}
    sid = request.headers.get("X-Rebot-Session", "")
    fp = _current_rig_fingerprint(app)
    try:
        skill = await asyncio.to_thread(
            app["library"].resolve_by_id_or_name, "skill", request.match_info["id"],
            current_rig_fingerprint=fp,
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

    is_rig_mismatch = _skill_rig_mismatch(skill) and not allow_rig_mismatch
    if execute and not is_shadow and is_rig_mismatch:
        return web.json_response(
            {
                "ok": False,
                "executed": False,
                "skill_id": skill["skill_id"],
                "skill_name": skill["name"],
                "rig_match": False,
                "error": (
                    "refusing live execution: skill %r was saved under a different rig calibration "
                    "(pass allow_rig_mismatch=true to override)" % skill["name"]
                ),
            },
            status=409,
        )

    spec = skill.get("spec") or {}
    opts = dict(spec.get("options") or {})
    opts.update(override)
    skill_arm = str(skill.get("arm_id") or (spec.get("provenance") or {}).get("arm_id") or "b601")
    status, res = await _replay_sequence_spec(
        app,
        list(spec.get("targets") or []),
        opts,
        execute=execute,
        sid=sid,
        arm_id=skill_arm,
        stop_epoch=start_epoch,
        rig_mismatch=is_rig_mismatch,
        shadow=req_shadow,
    )
    if execute and not is_shadow and not res.get("stopped"):
        eff = res.get("effect") or {}
        run_ok = bool(res.get("ok") and res.get("executed")
                      and not res.get("grasp_missed")
                      and eff.get("status") != "contradicted")
        await asyncio.to_thread(app["library"].record_skill_run, skill["skill_id"], ok=run_ok)
    res["skill_id"] = skill["skill_id"]
    res["skill_name"] = skill["name"]
    res["arm_id"] = skill_arm
    res["rig_match"] = skill["rig_match"]
    return web.json_response(res, status=status)


async def handle_library_tasks_list(request: web.Request) -> web.Response:
    app = request.app
    tasks = await asyncio.to_thread(app["library"].list_tasks)
    return web.json_response({"ok": True, "tasks": tasks})


async def handle_library_task_create(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    try:
        task = await asyncio.to_thread(
            app["library"].create_task,
            name=str(body.get("name") or ""),
            steps=body.get("steps") or [],
            description=str(body.get("description") or ""),
            mode=str(body.get("mode") or "sequential"),
            stop_on_error=bool(body.get("stop_on_error", True)),
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "task": task}, status=201)


async def handle_library_task_get(request: web.Request) -> web.Response:
    app = request.app
    try:
        task = await asyncio.to_thread(app["library"].get_task, request.match_info["id"])
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "task": task})


async def handle_library_task_update(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    try:
        task = await asyncio.to_thread(app["library"].update_task, request.match_info["id"], body)
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "task": task})


async def handle_library_task_delete(request: web.Request) -> web.Response:
    app = request.app
    try:
        await asyncio.to_thread(app["library"].delete_task, request.match_info["id"])
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "deleted": request.match_info["id"]})


async def handle_library_task_run(request: web.Request) -> web.StreamResponse:
    """Execute or dry-run a composed task in either `sequential` or `chained` mode."""
    app = request.app
    start_epoch = get_stop_epoch(app)
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    execute = parse_strict_bool(body, "execute", default=False)
    allow_rig_mismatch = parse_strict_bool(body, "allow_rig_mismatch", default=False)
    req_shadow = parse_strict_bool(body, "shadow", default=False)
    is_shadow = req_shadow or (os.environ.get("REBOT_SHADOW", "0") == "1")
    stream = bool(body.get("stream", False))
    sid = request.headers.get("X-Rebot-Session", "")
    fp = _current_rig_fingerprint(app)

    try:
        task = await asyncio.to_thread(
            app["library"].resolve_by_id_or_name, "task", request.match_info["id"]
        )
        skills_map = {}
        for st in task["steps"]:
            sk_id = str(st["skill_id"])
            if sk_id not in skills_map:
                skills_map[sk_id] = await asyncio.to_thread(
                    app["library"].get_skill, sk_id, current_rig_fingerprint=fp
                )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

    mismatched = [
        str(sk.get("name") or sk.get("skill_id"))
        for sk in skills_map.values()
        if _skill_rig_mismatch(sk)
    ]
    is_rig_mismatch = bool(mismatched) and not allow_rig_mismatch
    if execute and not is_shadow and is_rig_mismatch:
        return web.json_response(
            {
                "ok": False,
                "executed": False,
                "task_id": task["task_id"],
                "task_name": task["name"],
                "rig_match": False,
                "mismatched_skills": mismatched,
                "error": (
                    "refusing live execution: skill(s) %s were saved under a different rig calibration "
                    "(pass allow_rig_mismatch=true to override)" % ", ".join(mismatched)
                ),
            },
            status=409,
        )

    # Multi-arm group mode (`simultaneous` or `rendezvous`): group step skills by arm_id
    # and run through `/plan_group` + `/execute_group` with parry3d inter-arm checking.
    if task["mode"] in ("simultaneous", "rendezvous"):
        import math as _math
        raw_clr = body.get("min_clearance_m", 0.015)
        if isinstance(raw_clr, bool) or not isinstance(raw_clr, (int, float)):
            raise web.HTTPBadRequest(text="'min_clearance_m' must be a non-negative finite number")
        min_clr = float(raw_clr)
        if not _math.isfinite(min_clr) or min_clr < 0.0:
            raise web.HTTPBadRequest(text="'min_clearance_m' must be a non-negative finite number")
        try:
            grouped = library_mod.group_task_skills_by_arm(skills_map, task["steps"])
        except (library_mod.LibraryError, library_mod.LibraryNotFound) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=422)
        status, res = await _replay_group_spec(
            app,
            grouped["arms"],
            sync_mode=task["mode"],
            min_clearance_m=min_clr,
            execute=execute,
            sid=sid,
            stop_epoch=start_epoch,
            rig_mismatch=is_rig_mismatch,
            shadow=req_shadow,
        )
        overall_ok = bool(res.get("ok"))
        if execute and not is_shadow and not res.get("stopped"):
            overall_ok = bool(overall_ok and res.get("executed"))
            await asyncio.to_thread(app["library"].record_task_run, task["task_id"], ok=overall_ok)
        payload = {
            "ok": overall_ok,
            "task_id": task["task_id"],
            "task_name": task["name"],
            "mode": task["mode"],
            "rig_match": not bool(mismatched),
            "executed": bool(res.get("executed")),
            "stopped": bool(res.get("stopped")),
            "group_id": res.get("group_id"),
            "plans": res.get("plans"),
            "summaries": res.get("summaries"),
            "inter_arm": res.get("inter_arm"),
            "rendezvous_states": res.get("rendezvous_states"),
            "arms": list(grouped["arms"].keys()),
            "effect": res.get("effect"),
            "error": res.get("error"),
        }
        if is_shadow:
            payload["shadow"] = True
            payload["audit"] = res.get("audit")
        return web.json_response(payload, status=status)

    # Chained mode: fuse all step targets into one continuous /sequence plan.
    if task["mode"] == "chained":
        try:
            fused = library_mod.fuse_task_skills(skills_map, task["steps"])
        except (library_mod.LibraryError, library_mod.LibraryNotFound) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=422)
        fused_arm = str(fused.get("arm_id") or "b601").strip().lower() or "b601"
        status, res = await _replay_sequence_spec(
            app,
            fused["targets"],
            fused["options"],
            execute=execute,
            sid=sid,
            arm_id=fused_arm,
            stop_epoch=start_epoch,
            rig_mismatch=is_rig_mismatch,
            shadow=req_shadow,
        )
        overall_ok = bool(res.get("ok"))
        if execute and not is_shadow and not res.get("stopped"):
            eff = res.get("effect") or {}
            overall_ok = bool(overall_ok and res.get("executed")
                              and not res.get("grasp_missed")
                              and eff.get("status") != "contradicted")
            await asyncio.to_thread(app["library"].record_task_run, task["task_id"], ok=overall_ok)
        payload = {
            "ok": overall_ok,
            "task_id": task["task_id"],
            "task_name": task["name"],
            "mode": "chained",
            "rig_match": not bool(mismatched),
            "arm_id": fused_arm,
            "executed": bool(res.get("executed")),
            "stopped": bool(res.get("stopped")),
            "plan": res.get("plan"),
            "plan_id": res.get("plan_id"),
            "effect": res.get("effect"),
            "fused_target_count": len(fused["targets"]),
            "error": res.get("error"),
        }
        if is_shadow:
            payload["shadow"] = True
            payload["audit"] = res.get("audit")
        return web.json_response(payload, status=status)

    # Sequential mode: expand steps (with per-step repeat) and run one by one.
    expanded = []
    for s_idx, step in enumerate(task["steps"], start=1):
        rep = int(step.get("repeat") or 1)
        for r_idx in range(1, rep + 1):
            expanded.append((s_idx, r_idx, rep, step))

    sse_resp = None
    if stream:
        sse_resp = web.StreamResponse(status=200, headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        })
        await sse_resp.prepare(request)

    async def emit(ev_name: str, data: dict) -> None:
        if sse_resp is not None:
            await sse_resp.write(_sse(ev_name, data))

    run_stop_ev = asyncio.Event()
    register_stop_waiter(app, run_stop_ev)

    def _is_stopped() -> bool:
        return get_stop_epoch(app) != start_epoch or run_stop_ev.is_set()

    step_results: list[dict] = []
    overall_ok = True
    any_executed = False
    stopped = False
    total = len(expanded)

    try:
        for run_idx, (s_idx, r_idx, rep, step) in enumerate(expanded, start=1):
            if _is_stopped():
                stopped = True
                overall_ok = False
                await emit("stopped", {"at_step": run_idx, "total": total})
                break
            skill = skills_map[str(step["skill_id"])]
            spec = skill.get("spec") or {}
            skill_arm = str(skill.get("arm_id") or (spec.get("provenance") or {}).get("arm_id") or "b601")
            opts = dict(spec.get("options") or {})
            if isinstance(step.get("override_options"), dict):
                opts.update(step["override_options"])
            label = step.get("label") or skill["name"]
            if rep > 1:
                label = f"{label} ({r_idx}/{rep})"
            await emit("step_start", {
                "index": run_idx, "total": total, "skill_id": skill["skill_id"],
                "arm_id": skill_arm, "label": label, "execute": execute,
            })

            on_fail = str(step.get("on_fail") or ("stop" if task.get("stop_on_error", True) else "skip"))
            attempts = 2 if on_fail == "retry_once" else 1
            last_status = 500
            last_res: dict = {}
            step_ok = False
            for _attempt in range(attempts):
                if _is_stopped():
                    stopped = True
                    break
                last_status, last_res = await _replay_sequence_spec(
                    app,
                    list(spec.get("targets") or []),
                    opts,
                    execute=execute,
                    sid=sid,
                    arm_id=skill_arm,
                    stop_epoch=start_epoch,
                    rig_mismatch=is_rig_mismatch,
                    shadow=req_shadow,
                )
                if bool(last_res.get("stopped")) or _is_stopped():
                    stopped = True
                eff = last_res.get("effect") or {}
                step_ok = bool(
                    not stopped
                    and last_status == 200 and last_res.get("ok")
                    and (not execute or is_shadow or (
                        last_res.get("executed")
                        and not last_res.get("grasp_missed")
                        and eff.get("status") != "contradicted"
                    ))
                )
                if last_res.get("executed"):
                    any_executed = True
                if step_ok or stopped:
                    break

            if execute and not is_shadow and not stopped:
                await asyncio.to_thread(app["library"].record_skill_run, skill["skill_id"], ok=step_ok)

            entry = {
                "index": run_idx,
                "total": total,
                "skill_id": skill["skill_id"],
                "label": label,
                "ok": step_ok,
                "executed": bool(last_res.get("executed")),
                "stopped": bool(stopped or last_res.get("stopped")),
                "plan_id": last_res.get("plan_id"),
                "effect": last_res.get("effect"),
                "error": last_res.get("error"),
            }
            step_results.append(entry)
            await emit("step_done", entry)

            if stopped:
                overall_ok = False
                await emit("stopped", {"at_step": run_idx, "total": total})
                break
            if not step_ok:
                if on_fail == "skip":
                    continue
                overall_ok = False
                if task.get("stop_on_error", True) or on_fail == "stop":
                    break

            delay_s = float(step.get("delay_s") or 0.0)
            if delay_s > 0.0 and run_idx < total and not _is_stopped():
                try:
                    await asyncio.wait_for(run_stop_ev.wait(), timeout=delay_s)
                    stopped = True
                    overall_ok = False
                    await emit("stopped", {"at_step": run_idx + 1, "total": total})
                    break
                except asyncio.TimeoutError:
                    pass
    finally:
        unregister_stop_waiter(app, run_stop_ev)

    if execute and not stopped:
        await asyncio.to_thread(app["library"].record_task_run, task["task_id"], ok=overall_ok)

    summary_payload = {
        "ok": overall_ok,
        "task_id": task["task_id"],
        "task_name": task["name"],
        "mode": "sequential",
        "rig_match": not bool(mismatched),
        "executed": any_executed,
        "stopped": stopped,
        "completed_steps": sum(1 for r in step_results if r["ok"]),
        "total_steps": total,
        "steps": step_results,
    }
    if sse_resp is not None:
        await emit("done", summary_payload)
        await sse_resp.write_eof()
        return sse_resp
    return web.json_response(summary_payload, status=(409 if stopped else (200 if overall_ok else 502)))
