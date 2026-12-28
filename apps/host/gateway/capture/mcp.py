"""Streamable HTTP MCP server, runtime tool catalog, and object prior proxy routes."""
from __future__ import annotations

import json
import math
import os
import urllib.parse

from aiohttp import web

import runtime_tools
import vlm_boundary

from .common import (
    _hook,
    _remember_execution,
    bump_stop_epoch,
    get_stop_epoch,
    planner_call,
    trace_event,
)


async def handle_runtime_tools(request: web.Request) -> web.Response:
    """`GET /runtime/tools` -- single-source runtime tool schemas & probe protocol rules."""
    return web.json_response(runtime_tools.runtime_tools_manifest())


async def handle_priors_get(request: web.Request) -> web.Response:
    """`GET /priors` -- query calibrated physical object priors from planner/substrate."""
    app = request.app
    qs = request.query_string
    path = "/priors" + (("?" + qs) if qs else "")
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await _hook("planner_call", planner_call)(app, path, None, timeout=30, method="GET", sid=sid)
    return web.json_response(payload, status=status)


async def handle_priors_post(request: web.Request) -> web.Response:
    """`POST /priors` -- persist calibrated physical object prior."""
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await _hook("planner_call", planner_call)(app, "/priors", body, timeout=30, sid=sid)
    return web.json_response(payload, status=status)


_MCP_ALLOWED_OPTIONS = frozenset({
    "tool_axis", "entry", "min_z", "yaw", "approach",
    "hold_s", "close_width_mm", "unpark_j2", "unpark_j3", "unpark_s", "no_return",
})


def _resolve_mcp_tip_offset(app: web.Application, raw_tip_off, *, arm: str = "b601") -> float:
    host_tip = 0.0 if arm == "so101" else float(app["tip_m"])
    if raw_tip_off is None:
        return host_tip
    if isinstance(raw_tip_off, bool) or not isinstance(raw_tip_off, (int, float)):
        raise ValueError("'tip_offset_m' must be a finite number in metres")
    tip_off = float(raw_tip_off)
    if not math.isfinite(tip_off) or tip_off < host_tip - 1e-9 or tip_off > 0.50:
        raise ValueError(
            f"'tip_offset_m' must be in [{host_tip:.4f}, 0.5000] m (cannot shorten calibrated host tip_m)"
        )
    return tip_off


async def _dispatch_mcp_tool(app: web.Application, sid: str, name: str, args: dict) -> tuple[bool, dict]:
    """Execute one runtime MCP tool against the planner while enforcing host execute gates."""
    start_epoch = get_stop_epoch(app)

    if name == "bench_health":
        status, payload = await _hook("planner_call", planner_call)(app, "/health", None, timeout=15, method="GET", sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "get_arm_pose":
        arm = str(args.get("arm") or "b601").strip().lower()
        if arm not in ("b601", "so101"):
            return False, {"ok": False, "error": f"'arm' must be 'b601' or 'so101' (got {arm!r})"}
        path = "/pose?" + urllib.parse.urlencode({"arm": arm})
        status, payload = await _hook("planner_call", planner_call)(app, path, None, timeout=20, method="GET", sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "lookup_object_prior":
        params = {}
        if args.get("object_key"):
            params["object_key"] = str(args["object_key"])
        if args.get("cap_diameter_mm") is not None:
            params["cap_diameter_mm"] = str(args["cap_diameter_mm"])
        if args.get("tolerance_mm") is not None:
            params["tolerance_mm"] = str(args["tolerance_mm"])
        qs = urllib.parse.urlencode(params)
        path = "/priors" + (("?" + qs) if qs else "")
        status, payload = await _hook("planner_call", planner_call)(app, path, None, timeout=20, method="GET", sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "save_object_prior":
        status, payload = await _hook("planner_call", planner_call)(app, "/priors", args, timeout=20, sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "plan_and_execute_twist":
        if not isinstance(args.get("execute"), bool):
            return False, {"ok": False, "error": "'execute' must be a boolean (true or false)"}
        execute = args["execute"] is True
        if execute and not app["execute"]:
            return False, {"ok": False, "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)"}
        if execute and args.get("pose") is not None:
            return False, {"ok": False, "error": "'pose' override is only allowed for dry-run planning (execute=false)"}
        try:
            tip_off = _resolve_mcp_tip_offset(app, args.get("tip_offset_m"), arm="b601")
        except ValueError as exc:
            return False, {"ok": False, "error": str(exc)}
        target = {
            "tip": args.get("tip"),
            "action": "twist",
            "twist_deg": args.get("twist_deg"),
            "twist_open_width_mm": args.get("twist_open_width_mm", 55.0),
            "twist_rewind_lift_mm": args.get("twist_rewind_lift_mm", 30.0),
        }
        for opt_k in ("twist_step_deg", "twist_lift_mm", "twist_probe_lift_mm", "twist_release", "close_width_mm", "yaw_deg"):
            if args.get(opt_k) is not None:
                target[opt_k] = args[opt_k]
        plan_req = {
            "targets": [target],
            "tip_offset_m": tip_off,
            "gripper": "alternate",
            "options": {"tool_axis": "x+", "approach": 0.06, "min_z": float(app["vertical_min_z"])},
        }
        if args.get("partner_static_q") is not None:
            plan_req["partner_static_q"] = args["partner_static_q"]
        if args.get("pose") is not None:
            plan_req["pose"] = args["pose"]
        p_status, p_pay = await _hook("planner_call", planner_call)(app, "/plan", plan_req, timeout=120, sid=sid)
        if p_status != 200 or not p_pay.get("ok"):
            return False, p_pay
        if not execute:
            return True, {"ok": True, "executed": False, "plan": p_pay}
        raw_shadow = args.get("shadow")
        if raw_shadow is not None and not isinstance(raw_shadow, bool):
            return False, {"ok": False, "error": "'shadow' must be a boolean (true or false)"}
        is_shadow = bool(raw_shadow is True or os.environ.get("REBOT_SHADOW", "0") == "1")
        if not is_shadow and get_stop_epoch(app) != start_epoch:
            return False, {
                "ok": False,
                "status": 409,
                "plan_id": p_pay["id"],
                "executed": False,
                "stopped": True,
                "error": "aborted by E-Stop before /execute dispatch",
            }
        exec_req = {"id": p_pay["id"]}
        if is_shadow:
            exec_req["shadow"] = True
        if args.get("gripper_force_profile") is not None:
            exec_req["gripper_force_profile"] = args["gripper_force_profile"]
        if args.get("gripper_max_torque") is not None:
            exec_req["gripper_max_torque"] = args["gripper_max_torque"]
        e_status, e_pay = await _hook("planner_call", planner_call)(app, "/execute", exec_req, timeout=360, sid=sid)
        ok_exec = bool(e_status == 200 and e_pay.get("ok"))
        await trace_event(
            app, sid, "mcp_execute", tool=name, plan_id=p_pay["id"], status=e_status,
            ok=ok_exec, executed=bool(e_pay.get("executed")),
            probe_result=e_pay.get("probe_result"),
            error=e_pay.get("error"),
        )
        _remember_execution(app, p_pay["id"], ok=ok_exec, executed=bool(ok_exec and e_pay.get("executed")), effect=None)
        return (ok_exec, {"plan_id": p_pay["id"], **e_pay})

    if name == "plan_and_execute_grasp":
        if not isinstance(args.get("execute"), bool):
            return False, {"ok": False, "error": "'execute' must be a boolean (true or false)"}
        execute = args["execute"] is True
        if execute and not app["execute"]:
            return False, {"ok": False, "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)"}
        raw_shadow = args.get("shadow")
        if raw_shadow is not None and not isinstance(raw_shadow, bool):
            return False, {"ok": False, "error": "'shadow' must be a boolean (true or false)"}
        is_shadow = bool(raw_shadow is True or os.environ.get("REBOT_SHADOW", "0") == "1")
        arm_name = str(args.get("arm") or "b601").strip().lower()
        if arm_name not in ("b601", "so101"):
            return False, {"ok": False, "error": f"'arm' must be 'b601' or 'so101' (got {arm_name!r})"}
        try:
            tip_off = _resolve_mcp_tip_offset(app, args.get("tip_offset_m"), arm=arm_name)
        except ValueError as exc:
            return False, {"ok": False, "error": str(exc)}
        raw_opts = args.get("options")
        if raw_opts is not None and not isinstance(raw_opts, dict):
            return False, {"ok": False, "error": "'options' must be an object"}
        opts = {}
        for k, v in (raw_opts or {}).items():
            if k not in _MCP_ALLOWED_OPTIONS:
                return False, {"ok": False, "error": f"option {k!r} is not allowed via MCP"}
            if isinstance(v, float) and not math.isfinite(v):
                return False, {"ok": False, "error": f"option {k!r} must be finite"}
            opts[k] = v
        axis = str(opts.get("tool_axis") or app.get("tool_axis") or "z-").strip()
        entry_val = opts.get("entry")
        entry_str = str(entry_val).strip().lower() if entry_val is not None else "auto"
        effective_vertical = (axis == "x+") and (entry_str in ("", "auto", "vertical"))
        floor_min_z = float(app["vertical_min_z"]) if effective_vertical else float(app["min_z"])
        raw_min_z = opts.get("min_z")
        if raw_min_z is None:
            opts["min_z"] = floor_min_z
        else:
            if isinstance(raw_min_z, bool) or not isinstance(raw_min_z, (int, float)):
                return False, {"ok": False, "error": "option 'min_z' must be a finite number"}
            min_z_f = float(raw_min_z)
            if not math.isfinite(min_z_f):
                return False, {"ok": False, "error": "option 'min_z' must be a finite number"}
            opts["min_z"] = max(min_z_f, floor_min_z)
        plan_req = {
            "targets": args.get("targets") or [],
            "tip_offset_m": tip_off,
            "gripper": args.get("gripper", "alternate"),
            "options": opts,
        }
        if args.get("arm"):
            plan_req["arm"] = arm_name
        if args.get("partner_static_q") is not None:
            plan_req["partner_static_q"] = args["partner_static_q"]
        p_status, p_pay = await _hook("planner_call", planner_call)(app, "/plan", plan_req, timeout=120, sid=sid)
        if p_status != 200 or not p_pay.get("ok"):
            return False, p_pay
        if not execute:
            return True, {"ok": True, "executed": False, "plan": p_pay}
        if not is_shadow and get_stop_epoch(app) != start_epoch:
            return False, {
                "ok": False,
                "status": 409,
                "plan_id": p_pay["id"],
                "executed": False,
                "stopped": True,
                "error": "aborted by E-Stop before /execute dispatch",
            }
        exec_req = {"id": p_pay["id"]}
        if is_shadow:
            exec_req["shadow"] = True
        if args.get("arm"):
            exec_req["arm"] = arm_name
        if args.get("gripper_force_profile") is not None:
            exec_req["gripper_force_profile"] = args["gripper_force_profile"]
        if args.get("gripper_max_torque") is not None:
            exec_req["gripper_max_torque"] = args["gripper_max_torque"]
        e_status, e_pay = await _hook("planner_call", planner_call)(app, "/execute", exec_req, timeout=360, sid=sid)
        ok_exec = bool(e_status == 200 and e_pay.get("ok"))
        await trace_event(
            app, sid, "mcp_execute", tool=name, plan_id=p_pay["id"], status=e_status,
            ok=ok_exec, executed=bool(e_pay.get("executed")),
            probe_result=e_pay.get("probe_result"),
            error=e_pay.get("error"),
        )
        _remember_execution(app, p_pay["id"], ok=ok_exec, executed=bool(ok_exec and e_pay.get("executed")), effect=None)
        return (ok_exec, {"plan_id": p_pay["id"], **e_pay})

    if name == "home_arm":
        if not isinstance(args.get("execute"), bool):
            return False, {"ok": False, "error": "'execute' must be a boolean (true or false)"}
        execute = args["execute"] is True
        if execute and not app["execute"]:
            return False, {"ok": False, "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)"}
        raw_shadow = args.get("shadow")
        if raw_shadow is not None and not isinstance(raw_shadow, bool):
            return False, {"ok": False, "error": "'shadow' must be a boolean (true or false)"}
        is_shadow = bool(raw_shadow is True or os.environ.get("REBOT_SHADOW", "0") == "1")
        home_arm = str(args.get("arm") or "so101").strip().lower()
        if home_arm != "so101":
            return False, {"ok": False, "error": f"home_arm only supports 'so101' (got {home_arm!r})"}
        if execute and not is_shadow and get_stop_epoch(app) != start_epoch:
            return False, {
                "ok": False,
                "status": 409,
                "executed": False,
                "stopped": True,
                "error": "aborted by E-Stop before /home dispatch",
            }
        req_body = {"arm": home_arm, "dry_run": not execute}
        if is_shadow:
            req_body["shadow"] = True
        if args.get("partner_static_q") is not None:
            req_body["partner_static_q"] = args["partner_static_q"]
        status, payload = await _hook("planner_call", planner_call)(app, "/home", req_body, timeout=120, sid=sid)
        ok_exec = bool(status == 200 and payload.get("ok"))
        if execute:
            await trace_event(
                app, sid, "mcp_execute", tool=name, plan_id=payload.get("id"), status=status,
                ok=ok_exec, executed=bool(payload.get("executed")),
                error=payload.get("error"),
            )
        return (ok_exec, payload)

    if name == "stop_arms":
        bump_stop_epoch(app)
        req_body = {"arm": str(args.get("arm") or "all")}
        status, payload = await _hook("planner_call", planner_call)(app, "/stop", req_body, timeout=20, sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    return False, {"ok": False, "error": f"unknown tool: {name}"}


async def handle_mcp(request: web.Request) -> web.Response:
    """`POST /mcp` -- JSON-RPC 2.0 Streamable HTTP MCP server for external agent harnesses."""
    app = request.app
    try:
        raw_text = await request.text()
        body = vlm_boundary.strict_json_loads(raw_text)
    except (json.JSONDecodeError, vlm_boundary.VlmBoundaryError, UnicodeDecodeError) as exc:
        return web.json_response(
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
            status=400,
        )
    sid = request.headers.get("X-Rebot-Session", "")
    resp = await runtime_tools.handle_mcp_rpc(
        body,
        call_tool_fn=lambda tool_name, tool_args: _dispatch_mcp_tool(app, sid, tool_name, tool_args),
    )
    if resp is None:
        return web.Response(status=202)
    return web.json_response(resp)
