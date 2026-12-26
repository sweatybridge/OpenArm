#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-source runtime tool registry, protocol instructions, and MCP handler.

Serves BOTH:
  1. The `/live` browser chat sidebar (`GET /runtime/tools` -> OpenAI tool schemas +
     concise runtime probe rules), and
  2. External agent harnesses such as Antigravity, Claude Code, or Codex (`POST /mcp`
     JSON-RPC 2.0 Streamable HTTP MCP server returning the exact same tool semantics
     and `InitializeResult.instructions`).

Experimental probing is composed from atomic single-stroke primitives rather than
a monolithic multi-cycle server loop:
  - `lookup_object_prior` checks `world.object_priors` for known calibrations,
  - `action="twist"` with `twist_deg=90`, `twist_open_width_mm=55`, and
    `twist_probe_lift_mm=12` plays one bounded stroke through `/plan` -> `/execute`
    (`move_arm` / `plan_and_execute_twist`), which automatically returns
    `probe_result` (`detached`, `verdict`, `lift_arm_tau_err_nm`, `so101_load_delta_pct`,
    `cap_held_in_lift`) + `grasp_summary`,
  - `save_object_prior` persists the calibrated turn count and force profile once verified.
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

PROBE_ROUTING_TABLE = [
    {
        "task_pattern": "unfamiliar_or_fragile_grasp",
        "probe_kind": "grasp_lift",
        "action": "grasp",
        "force_profile": "gentle",
        "signals": ["grasp_summary.latched_reason", "grasp_summary.stiffness_nm_per_rad", "probe_result.estimated_payload_class"],
    },
    {
        "task_pattern": "heavy_or_stuck_payload",
        "probe_kind": "grasp_lift",
        "action": "grasp",
        "force_profile": "standard",
        "signals": ["probe_result.verdict", "probe_result.lift_arm_tau_err_nm", "probe_result.object_held_in_lift"],
    },
    {
        "task_pattern": "screw_cap_uncap",
        "probe_kind": "twist_detachment",
        "action": "twist",
        "params": {"twist_deg": 90, "twist_step_deg": 90, "twist_lift_mm": 0.6, "twist_open_width_mm": 55, "twist_probe_lift_mm": 12, "twist_release": True},
        "force_profile": "standard",
        "signals": ["probe_result.detached", "probe_result.verdict", "probe_result.twist_tq6_peak_nm"],
    },
    {
        "task_pattern": "unknown_container_closure",
        "probe_kind": "twist_detachment",
        "action": "twist",
        "params": {"twist_deg": 20, "twist_step_deg": 20, "twist_open_width_mm": 55, "twist_probe_lift_mm": 12, "twist_release": True},
        "force_profile": "gentle",
        "signals": ["probe_result.detached", "probe_result.free_spin_tq6", "probe_result.closure_hint"],
    },
    {
        "task_pattern": "rotary_knob_dial_valve",
        "probe_kind": "twist_resistance",
        "action": "twist",
        "params": {"twist_probe_lift_mm": 0},
        "force_profile": "standard",
        "signals": ["probe_result.verdict", "probe_result.twist_tq6_peak_nm", "probe_result.j6_follow_err_rad"],
    },
    {
        "task_pattern": "press_button_switch_bell",
        "probe_kind": "press_contact",
        "action": "press",
        "signals": ["probe_result.verdict", "probe_result.contact_detected", "probe_result.click_drop_nm"],
    },
    {
        "task_pattern": "slide_wipe_push_drawer",
        "probe_kind": "slide_friction",
        "action": "slide_to",
        "signals": ["probe_result.verdict", "probe_result.slide_peak_tau_err_nm", "probe_result.slide_follow_err_rad"],
    },
]

RUNTIME_PROTOCOL_LINES = [
    "Experimental probing & adaptive grasping protocol (atomic probe-before-commit):",
    "- Before uncapping/opening or grasping an unfamiliar object, call lookup_object_prior(object_key?, cap_diameter_mm?) first.",
    "- Select the probe matching the task description (when no calibrated prior exists):",
    "  * Unfamiliar, hollow, or fragile grasp (paper cup, sponge, soft box): action='grasp' with gripper_force_profile='gentle' (1.5 Nm); inspect grasp_summary (stiffness_nm_per_rad, deformation_rad, latched_reason) and probe_result (probe_kind='grasp_lift').",
    "  * Unknown weight / stuck / magnetic object: action='grasp' with gripper_force_profile='standard' (2.2 Nm); inspect probe_result (probe_kind='grasp_lift': lifted_clean | heavy_payload | resisted_or_stuck | slip_or_empty).",
    "  * Explicit screw cap with unknown turn count: do NOT guess a large multi-turn twist_deg blindly. Run one atomic stroke at a time: action='twist', twist_deg=90, twist_step_deg=90, twist_lift_mm=0.6, twist_open_width_mm=55, twist_probe_lift_mm=12, twist_release=true with gripper_force_profile='standard'. Read probe_result (detached, verdict); advance height_m by ~0.0006 m per 90 deg and repeat up to 5 turns, stopping as soon as detached=true, then call save_object_prior(closure_type='screw', uncap_turns=...).",
    "  * Ambiguous 'open container / remove lid' (unknown whether snap-on or screw cap): do NOT assume multi-turn screw blindly. Run one gentle exploratory probe: action='twist', twist_deg=20, twist_step_deg=20, twist_open_width_mm=55, twist_probe_lift_mm=12, twist_release=true with gripper_force_profile='gentle' (or 'standard'). Read probe_result.closure_hint: 'snap_or_loose' (detached=true & free_spin_tq6=true) -> save closure_type='snap'; 'screw' (still_threaded_resistance) -> switch to 90 deg screw-cap strokes; 'keyed_or_jammed' -> stop twisting immediately.",
    "  * Rotary knob, dial, or valve (no lift-off): action='twist' with desired twist_deg and twist_probe_lift_mm=0 (omit lift probe); inspect probe_result (probe_kind='twist_resistance': turning_normal | free_spinning | high_torque_or_endstop | jaw_slip).",
    "  * Press button, bell, switch, or dispenser: action='press'; inspect probe_result (probe_kind='press_contact': actuated_click | contact_firm | no_contact | excessive_resistance). On no_contact, lower height_m by 3-5 mm once; on excessive_resistance, stop and do not force.",
    "  * Slide, wipe, push, or pull laterally: action='slide_to'; inspect probe_result (probe_kind='slide_friction': smooth_slide | high_friction | snagged_or_blocked). On snagged_or_blocked, stop and call capture_view().",
    "- If a calibrated prior exists (found: true), reuse its recommended_force_profile, closure_type, and uncap_turns (for screw caps, set twist_deg=uncap_turns*360 while keeping twist_probe_lift_mm=12 for completion verification).",
    "- After every physical B601 move, inspect grasp_summary: if latched_reason='deformation_cap' or stiffness < 12 Nm/rad, switch to 'gentle'; if slip_escalations >= 2, step up one profile.",
    "- When twisting near a partner arm (SO-101), keep twist_open_width_mm compact (55 mm) and twist_rewind_lift_mm >= 25 mm so fin-ray tips clear the partner wrist camera.",
    "- Always dry-run (execute=false) before live hardware motion (execute=true), and never claim the arm moved unless the tool result reports executed=true.",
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
                "When found=false, probe one 90 deg stroke at a time with twist_probe_lift_mm=12 "
                "or start with gripper_force_profile='gentle'|'standard'."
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
            "name": "save_object_prior",
            "description": (
                "Persist calibrated physical parameters (uncap_turns, breakaway_tq6_nm, "
                "stiffness_nm_per_rad, recommended_force_profile, cap_diameter_mm) after "
                "probe_result.detached=true or an adaptive grasp so future runs reuse them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_key": {"type": "string", "description": "Normalized object key (e.g. 'amber-vial-29mm')."},
                    "label": {"type": "string", "description": "Human-readable object label."},
                    "cap_diameter_mm": {"type": "number", "description": "Measured cap/object diameter in [5, 120] mm."},
                    "stiffness_nm_per_rad": {"type": "number", "description": "Measured stiffness from grasp_summary."},
                    "recommended_force_profile": {
                        "type": "string",
                        "enum": ["gentle", "standard", "firm"],
                        "description": "Recommended B601 torque ceiling profile.",
                    },
                    "recommended_max_torque_nm": {"type": "number", "description": "Optional explicit motor-7 torque limit in [0.5, 6.0] Nm."},
                    "uncap_turns": {"type": "number", "description": "Calibrated turns to detach (e.g. 1.25)."},
                    "uncap_step_deg": {"type": "number", "description": "Step angle used during probing (e.g. 90)."},
                    "breakaway_tq6_nm": {"type": "number", "description": "Peak breakaway wrist torque from probe_result."},
                    "pitch_mm_per_rev": {"type": "number", "description": "Estimated thread pitch in mm/rev."},
                    "closure_type": {
                        "type": "string",
                        "enum": ["screw", "snap", "flip", "cork", "none", "unknown"],
                        "description": "Discovered lid/closure mechanism.",
                    },
                    "payload_class": {
                        "type": "string",
                        "enum": ["light", "moderate", "heavy_or_stuck"],
                        "description": "Apparent lifted payload class from grasp_lift probe_result.",
                    },
                },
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
        "description": LIVE_CHAT_EXTRA_TOOLS[1]["function"]["description"],
        "inputSchema": LIVE_CHAT_EXTRA_TOOLS[1]["function"]["parameters"],
    },
    {
        "name": "plan_and_execute_twist",
        "description": (
            "Plan (execute=false) or execute (execute=true) one B601 twist stroke or calibrated "
            "multi-turn twist with lifted rewind clearance. When required turns are unknown "
            "(lookup_object_prior found=false), call one 90 deg stroke at a time with "
            "twist_probe_lift_mm=12 and twist_open_width_mm=55: execution automatically returns "
            "probe_result (detached, verdict, lift_arm_tau_err_nm, so101_load_delta_pct, "
            "cap_held_in_lift) and grasp_summary. Repeat until detached=true, then call save_object_prior."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "execute": {"type": "boolean", "description": "false to plan only; true to execute after planning."},
                "tip": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "tip_offset_m": {"type": "number", "description": "Gripper tip offset below URDF gripper_end in metres (defaults to host rig tip_m, e.g. 0.035)."},
                "twist_deg": {"type": "number", "description": "Twist angle in deg (+CCW unscrew). Use 90 for incremental probing."},
                "twist_step_deg": {"type": "number", "description": "Per-stroke angle in [15, 180] deg (default 150; use 90 for single-stroke probe)."},
                "twist_lift_mm": {"type": "number", "description": "Axial climb in [-20, 40] mm (e.g. 0.6 mm per 90 deg)."},
                "twist_open_width_mm": {"type": "number", "description": "Compact open span in [10, 120] mm (default 55)."},
                "twist_rewind_lift_mm": {"type": "number", "description": "Vertical clearance lift before rewinding j6 (default 30 mm)."},
                "twist_probe_lift_mm": {"type": "number", "description": "Bounded closed-jaw upward lift probe in [0, 35] mm (use 12 to get probe_result.detached)."},
                "twist_release": {"type": "boolean", "description": "Open jaws after lift probe (default true)."},
                "close_width_mm": {"type": "number"},
                "yaw_deg": {"type": "number"},
                "gripper_force_profile": {"type": "string", "enum": ["gentle", "standard", "firm"]},
                "gripper_max_torque": {"type": "number"},
                "partner_static_q": {"type": "object", "description": "Stationary partner arm pose {arm, q, min_clearance_m?} for parry3d clearance."},
                "pose": {"type": "object", "description": "Optional explicit start pose {ids, q} for offline dry-run verification."},
            },
            "required": ["execute", "tip", "twist_deg"],
            "additionalProperties": False,
        },
    },
    {
        "name": "plan_and_execute_grasp",
        "description": (
            "Plan (and optionally execute) a B601 or SO-101 target sequence with typed gripper_force_profile "
            "('gentle'|'standard'|'firm'). Returns grasp_summary (stiffness, deformation, slip escalations) "
            "and probe_result (when twist_probe_lift_mm > 0) on B601 execution."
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
        "probe_routing_table": PROBE_ROUTING_TABLE,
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
