#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-source runtime tool registry, protocol instructions, and MCP handler.

Serves BOTH:
  1. The `/live` browser chat sidebar (`GET /runtime/tools` -> OpenAI tool schemas +
     concise runtime probe rules), and
  2. External agent harnesses such as Antigravity, Claude Code, or Codex (`POST /mcp`
     JSON-RPC 2.0 Streamable HTTP MCP server returning the exact same tool semantics
     and `InitializeResult.instructions`).

Keeping runtime manipulation protocols here (in the host control plane) keeps repo
`skills/` cleanly scoped to engineering/development workflows while guaranteeing
that `/live` chat and external harnesses follow the same probe-before-commit rules.
"""
from __future__ import annotations

import json
from typing import Awaitable, Callable

MCP_PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "openarm-bench", "version": "1.0.0"}

FORCE_PROFILES = {
    "gentle": {"max_torque_nm": 1.5, "use_for": "hollow caps, paper cups, fragile or soft objects"},
    "standard": {"max_torque_nm": 2.2, "use_for": "plastic bottles, boxes, everyday bench objects"},
    "firm": {"max_torque_nm": 3.5, "use_for": "heavy or dense rigid tools and full containers"},
}

RUNTIME_PROTOCOL_LINES = [
    "Experimental probing & adaptive grasping protocol (probe before committing):",
    "- Before uncapping/unscrewing or grasping an unfamiliar container, call lookup_object_prior(object_key?, cap_diameter_mm?) first.",
    "- If no prior exists (found: false / calibrated: false):",
    "  * For screw caps with unknown turn count, ALWAYS use probe_uncap(execute=false) to dry-run IK and inter-arm clearance, then probe_uncap(execute=true) to discover the turn count experimentally via bounded incremental twists + closed-jaw lift probe. Do NOT guess a multi-turn twist_deg blindly.",
    "  * For unfamiliar or thin/hollow objects, start with gripper_force_profile='gentle' (1.5 Nm) or 'standard' (2.2 Nm); never start with 'firm' unless rigidity is known.",
    "- If a calibrated prior exists (found: true), reuse its recommended_force_profile and uncap_turns (still keeping a small twist_probe_lift_mm for completion verification).",
    "- After every physical B601 move, inspect grasp_summary (latched_reason, stiffness_nm_per_rad, deformation_rad, slip_escalations, suggested_profile): if latched_reason='deformation_cap' or stiffness < 12 Nm/rad, switch to 'gentle'; if slip_escalations >= 2, step up one profile.",
    "- When twisting near a partner arm (SO-101), keep twist_open_width_mm compact (default 55 mm) and twist_rewind_lift_mm >= 25 mm so fin-ray tips clear the partner wrist camera.",
    "- Always dry-run (execute=false) before live hardware motion (execute=true), and never claim the arm moved unless the tool result reports executed=true or cycles_completed >= 1.",
]

RUNTIME_PROTOCOL_INSTRUCTIONS = "\n".join(RUNTIME_PROTOCOL_LINES)


# OpenAI function-calling declarations merged into `/live` chat sidebar.
LIVE_CHAT_EXTRA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_object_prior",
            "description": (
                "Check Postgres/host calibrated physical priors (uncap_turns, breakaway torque, "
                "stiffness, recommended_force_profile) before uncapping or grasping an unfamiliar "
                "object. Pass object_key and/or cap_diameter_mm; omit both to list known priors. "
                "When found=false, run probe_uncap or start with gripper_force_profile='gentle'|'standard'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_key": {
                        "type": "string",
                        "description": "Optional normalized object identifier (e.g. 'amber-vial-29mm').",
                    },
                    "cap_diameter_mm": {
                        "type": "number",
                        "description": "Optional measured cap/object diameter in mm for nearest-size lookup.",
                    },
                    "tolerance_mm": {
                        "type": "number",
                        "description": "Diameter match tolerance in mm (default 4.0).",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "probe_uncap",
            "description": (
                "Default experimental protocol for uncapping/unscrewing a container whose required "
                "turns or breakaway torque are unknown (or when lookup_object_prior returns found=false). "
                "Runs bounded single-stroke twists (+step_deg) with axial climb lead, compact jaw opening "
                "(55 mm), and a gentle 12 mm closed-jaw lift probe checking B601 lift torque/following error, "
                "SO-101 holding load delta, and motor-7 jaw retention. Call execute=false first to dry-run "
                "IK, probe windows, and inter-arm clearance; then call execute=true. Auto-saves calibrated "
                "priors when object_key or cap_diameter_mm is provided."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "execute": {
                        "type": "boolean",
                        "description": "false to dry-run cycle 1 plan + collision check without moving; true to run the live probe loop.",
                    },
                    "u": {"type": "number", "description": "Cap center pixel column in Cam 1 (optional if tip_m is passed or a B601 marker is queued)."},
                    "v": {"type": "number", "description": "Cap center pixel row in Cam 1."},
                    "u2": {"type": "number", "description": "Optional cap center pixel column in Cam 2 for dual-view triangulation."},
                    "v2": {"type": "number", "description": "Optional cap center pixel row in Cam 2."},
                    "height_m": {"type": "number", "description": "Optional cap top height above worktop in metres (ignored when u2/v2 triangulate)."},
                    "tip": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional explicit [x, y, z] cap tip in B601 base frame (metres).",
                    },
                    "step_deg": {"type": "number", "description": "Twist increment per cycle in degrees (+CCW unscrew, default 90)."},
                    "max_turns": {"type": "number", "description": "Hard safety turn ceiling in [0.25, 5.0] (default 3.0)."},
                    "pitch_mm_per_rev": {"type": "number", "description": "Axial climb lead in mm/rev (default 2.5)."},
                    "probe_lift_mm": {"type": "number", "description": "Gentle closed-jaw lift probe height in [5, 35] mm (default 12)."},
                    "close_width_mm": {"type": "number", "description": "Optional jaw close target width in mm."},
                    "twist_open_width_mm": {"type": "number", "description": "Compact jaw open span in mm (default 55)."},
                    "yaw_deg": {"type": "number", "description": "Optional wrist yaw alignment in degrees."},
                    "gripper_force_profile": {
                        "type": "string",
                        "enum": ["gentle", "standard", "firm"],
                        "description": "Motor-7 torque ceiling profile: gentle (1.5 Nm), standard (2.2 Nm, default), firm (3.5 Nm).",
                    },
                    "gripper_max_torque": {
                        "type": "number",
                        "description": "Optional explicit motor-7 torque ceiling in [0.5, 6.0] Nm (overrides profile).",
                    },
                    "object_key": {"type": "string", "description": "Optional key under which to save calibrated uncap_turns on success."},
                    "cap_diameter_mm": {"type": "number", "description": "Optional cap diameter in mm for prior lookup & persistence."},
                },
                "required": ["execute"],
                "additionalProperties": False,
            },
        },
    },
]


# Self-describing MCP tool catalog for external harnesses (Antigravity, Claude Code, etc.).
MCP_TOOLS = [
    {
        "name": "bench_health",
        "description": "Inspect bench readiness: configured arms (b601, so101), CAN/serial status, execute gate, and gripper_max_torque_nm ceiling.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_arm_pose",
        "description": "Read current joint angles and (on SO-101) motor load_pct from the edge controller.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": ["b601", "so101"], "description": "Target arm (default b601)."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "lookup_object_prior",
        "description": LIVE_CHAT_EXTRA_TOOLS[0]["function"]["description"],
        "inputSchema": LIVE_CHAT_EXTRA_TOOLS[0]["function"]["parameters"],
    },
    {
        "name": "save_object_prior",
        "description": "Persist calibrated physical parameters (uncap_turns, stiffness, recommended_force_profile, breakaway_tq6_nm) to world.object_priors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "object_key": {"type": "string"},
                "label": {"type": "string"},
                "cap_diameter_mm": {"type": "number"},
                "stiffness_nm_per_rad": {"type": "number"},
                "recommended_force_profile": {"type": "string", "enum": ["gentle", "standard", "firm"]},
                "recommended_max_torque_nm": {"type": "number"},
                "uncap_turns": {"type": "number"},
                "uncap_step_deg": {"type": "number"},
                "breakaway_tq6_nm": {"type": "number"},
                "pitch_mm_per_rev": {"type": "number"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "probe_uncap",
        "description": LIVE_CHAT_EXTRA_TOOLS[1]["function"]["description"],
        "inputSchema": {
            "type": "object",
            "properties": {
                "execute": {"type": "boolean", "description": "false to dry-run plan/clearance check; true to run live probe loop."},
                "tip": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Cap center [x, y, z] in B601 base frame (metres).",
                },
                "tip_offset_m": {"type": "number", "description": "Flange-to-tip offset in metres (default 0.165)."},
                "step_deg": {"type": "number", "description": "Twist step per cycle in deg (+CCW, default 90)."},
                "max_turns": {"type": "number", "description": "Hard turn ceiling in [0.25, 5.0] (default 3.0)."},
                "pitch_mm_per_rev": {"type": "number", "description": "Axial climb lead in mm/rev (default 2.5)."},
                "probe_lift_mm": {"type": "number", "description": "Closed-jaw lift probe height in [5, 35] mm (default 12)."},
                "close_width_mm": {"type": "number"},
                "twist_open_width_mm": {"type": "number", "description": "Compact jaw open width in mm (default 55)."},
                "yaw_deg": {"type": "number"},
                "gripper_force_profile": {"type": "string", "enum": ["gentle", "standard", "firm"]},
                "gripper_max_torque": {"type": "number"},
                "object_key": {"type": "string"},
                "cap_diameter_mm": {"type": "number"},
                "partner_static_q": {"type": "object", "description": "Optional stationary partner arm pose {arm, q, min_clearance_m?} for parry3d clearance."},
                "pose": {"type": "object", "description": "Optional explicit start pose {ids, q} for offline dry-run verification."},
                "monitor_partner": {"type": "boolean", "description": "Poll SO-101 load_pct during probe lift (default true)."},
            },
            "required": ["execute", "tip"],
            "additionalProperties": False,
        },
    },
    {
        "name": "plan_and_execute_twist",
        "description": (
            "Plan (and optionally execute) a calibrated screw-cap twist on B601 with lifted multi-turn "
            "rewind clearance. Use ONLY when twist_deg is already calibrated via lookup_object_prior "
            "or probe_uncap; otherwise call probe_uncap first."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "execute": {"type": "boolean", "description": "false to plan only; true to execute after planning."},
                "tip": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "tip_offset_m": {"type": "number"},
                "twist_deg": {"type": "number", "description": "Calibrated total twist in deg (+CCW)."},
                "twist_step_deg": {"type": "number", "description": "Per-stroke angle in [15, 180] deg (default 150)."},
                "twist_lift_mm": {"type": "number", "description": "Total axial climb in [-20, 40] mm."},
                "twist_open_width_mm": {"type": "number", "description": "Compact open span in [10, 120] mm (default 55)."},
                "twist_rewind_lift_mm": {"type": "number", "description": "Vertical clearance lift before rewinding j6 (default 30 mm)."},
                "twist_probe_lift_mm": {"type": "number", "description": "Optional final closed-jaw lift probe in [0, 35] mm."},
                "twist_release": {"type": "boolean"},
                "close_width_mm": {"type": "number"},
                "yaw_deg": {"type": "number"},
                "gripper_force_profile": {"type": "string", "enum": ["gentle", "standard", "firm"]},
                "gripper_max_torque": {"type": "number"},
                "partner_static_q": {"type": "object"},
            },
            "required": ["execute", "tip", "twist_deg"],
            "additionalProperties": False,
        },
    },
    {
        "name": "plan_and_execute_grasp",
        "description": (
            "Plan (and optionally execute) a B601 or SO-101 target sequence with typed gripper_force_profile "
            "('gentle'|'standard'|'firm'). Returns grasp_summary (stiffness, deformation, slip escalations) on B601 execution."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "execute": {"type": "boolean", "description": "false to plan only; true to execute."},
                "arm": {"type": "string", "enum": ["b601", "so101"]},
                "targets": {"type": "array", "items": {"type": "object"}},
                "tip_offset_m": {"type": "number"},
                "gripper": {"type": "string"},
                "options": {"type": "object"},
                "gripper_force_profile": {"type": "string", "enum": ["gentle", "standard", "firm"]},
                "gripper_max_torque": {"type": "number"},
                "partner_static_q": {"type": "object"},
            },
            "required": ["execute", "targets"],
            "additionalProperties": False,
        },
    },
    {
        "name": "home_arm",
        "description": "Safely lift and fold SO-101 back to its resting home pose (execute=false to dry-run first).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "execute": {"type": "boolean"},
                "arm": {"type": "string", "enum": ["so101"]},
                "partner_static_q": {"type": "object"},
            },
            "required": ["execute"],
            "additionalProperties": False,
        },
    },
    {
        "name": "stop_arms",
        "description": "Immediately interrupt active playback on one arm or all configured arms.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": ["all", "b601", "so101"]},
            },
            "additionalProperties": False,
        },
    },
]


def runtime_tools_manifest() -> dict:
    """HTTP payload for `GET /runtime/tools` shared by `/live` chat and diagnostics."""
    return {
        "ok": True,
        "protocol_version": MCP_PROTOCOL_VERSION,
        "server_info": SERVER_INFO,
        "force_profiles": FORCE_PROFILES,
        "protocol_lines": list(RUNTIME_PROTOCOL_LINES),
        "protocol_instructions": RUNTIME_PROTOCOL_INSTRUCTIONS,
        "live_tools": LIVE_CHAT_EXTRA_TOOLS,
        "mcp_tools": MCP_TOOLS,
    }


def _rpc_result(req_id, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id, code: int, message: str, data=None) -> dict:
    err = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


async def handle_mcp_rpc(
    body,
    *,
    call_tool_fn: Callable[[str, dict], Awaitable[tuple[bool, dict]]],
) -> dict | None:
    """Process one MCP JSON-RPC 2.0 request. Returns None for notifications."""
    if not isinstance(body, dict) or body.get("jsonrpc") != "2.0" or not isinstance(body.get("method"), str):
        return _rpc_error(None, -32600, "Invalid JSON-RPC 2.0 request")

    req_id = body.get("id")
    method = body["method"]
    params = body.get("params") if isinstance(body.get("params"), dict) else {}

    if method == "notifications/initialized" or method.startswith("notifications/"):
        return None
    if method == "ping":
        return _rpc_result(req_id, {})
    if method == "initialize":
        return _rpc_result(req_id, {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
            "instructions": RUNTIME_PROTOCOL_INSTRUCTIONS,
        })
    if method == "tools/list":
        return _rpc_result(req_id, {"tools": MCP_TOOLS})
    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        arguments = params.get("arguments")
        if not tool_name:
            return _rpc_error(req_id, -32602, "tools/call requires 'name'")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _rpc_error(req_id, -32602, "tools/call 'arguments' must be an object")
        known = {t["name"] for t in MCP_TOOLS}
        if tool_name not in known:
            return _rpc_error(req_id, -32602, f"unknown tool: {tool_name}")
        try:
            ok, payload = await call_tool_fn(tool_name, arguments)
        except Exception as exc:  # noqa: BLE001
            ok, payload = False, {"ok": False, "error": str(exc)}
        return _rpc_result(req_id, {
            "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
            "structuredContent": payload,
            "isError": not bool(ok),
        })
    return _rpc_error(req_id, -32601, f"Method not found: {method}")
