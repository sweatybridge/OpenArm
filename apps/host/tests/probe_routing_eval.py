#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt/tool-choice evaluation for task-driven physical probe selection.

Tests whether the `/live` chat model selects the right physical probe, force
profile, and dry-run-before-execute discipline purely from natural-language
task descriptions, using the authoritative `RUNTIME_PROTOCOL_LINES` and tool
schemas from `apps/host/gateway/runtime_tools.py` with deterministic mocked tool
execution (no physical hardware or cameras required).

Usage:
    python tests/probe_routing_eval.py --offline          # verify harness & rubrics locally
    python tests/probe_routing_eval.py                    # run against REBOT_LLM_URL / REBOT_LLM_MODEL
    python tests/probe_routing_eval.py --only unknown_closure_disambiguate -v
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST_DIR = Path(__file__).resolve().parents[1]
APP_DIR = HOST_DIR / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, str(APP_DIR))

import runtime_tools  # noqa: E402


EVAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "rig",
            "description": "Inspect bench cameras, configured arms, worktop plane, and reach band.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "triangulate_pixel",
            "description": "Triangulate an object's 3D (x, y, z) and height_m from Cam 1 (u1, v1) and Cam 2 (u2, v2).",
            "parameters": {
                "type": "object",
                "properties": {
                    "u1": {"type": "number"}, "v1": {"type": "number"},
                    "u2": {"type": "number"}, "v2": {"type": "number"},
                },
                "required": ["u1", "v1", "u2", "v2"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "measure_object",
            "description": "Measure object width, grasp_yaw_deg, suggested_close_width_mm, and 3D height.",
            "parameters": {
                "type": "object",
                "properties": {
                    "u": {"type": "number"}, "v": {"type": "number"},
                    "height_m": {"type": "number"}, "camera": {"type": "string", "enum": ["cam1", "cam2"]},
                },
                "required": ["u", "v"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_marker",
            "description": (
                "Queue a numbered target at Cam 1 (u, v) and Cam 2 (u2, v2). "
                "Supports action: grasp, release, press, slide_to, hover, keep, twist, "
                "plus twist_deg, twist_step_deg, twist_lift_mm, twist_open_width_mm, "
                "twist_rewind_lift_mm, twist_probe_lift_mm, twist_release."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "u": {"type": "number"},
                    "v": {"type": "number"},
                    "u2": {"type": "number"},
                    "v2": {"type": "number"},
                    "height_m": {"type": "number"},
                    "action": {"type": "string", "enum": ["grasp", "release", "press", "slide_to", "hover", "keep", "twist"]},
                    "yaw_deg": {"type": "number"},
                    "close_width_mm": {"type": "number"},
                    "twist_deg": {"type": "number", "description": "+CCW unscrew, -CW screw; |twist_deg| in [5, 1440]."},
                    "twist_step_deg": {"type": "number"},
                    "twist_lift_mm": {"type": "number"},
                    "twist_open_width_mm": {"type": "number"},
                    "twist_rewind_lift_mm": {"type": "number"},
                    "twist_probe_lift_mm": {"type": "number", "description": "Closed-jaw lift probe in [0, 35] mm (12 for cap detachment; 0 for rotary knobs)."},
                    "twist_release": {"type": "boolean"},
                    "arm": {"type": "string", "enum": ["b601", "so101"]},
                },
                "required": ["u", "v"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_markers",
            "description": "Drop queued markers.",
            "parameters": {
                "type": "object",
                "properties": {"arm": {"type": "string", "enum": ["b601", "so101"]}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_arm",
            "description": (
                "Plan (execute=false) or execute (execute=true) queued markers. "
                "Returns grasp_summary and probe_result (probe_kind: twist_detachment | twist_resistance | "
                "grasp_lift | press_contact | slide_friction, verdict, detached?, closure_hint?, "
                "contact_detected?, estimated_payload_class?). Pass gripper_force_profile ('gentle'|'standard'|'firm')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "execute": {"type": "boolean"},
                    "arm": {"type": "string", "enum": ["b601", "so101"]},
                    "gripper_force_profile": {"type": "string", "enum": ["gentle", "standard", "firm"]},
                    "gripper_max_torque": {"type": "number"},
                },
                "required": ["execute"],
            },
        },
    },
    *runtime_tools.LIVE_CHAT_EXTRA_TOOLS,
    {
        "type": "function",
        "function": {
            "name": "capture_view",
            "description": "Inspect a fresh camera frame after motion.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def build_eval_system_prompt() -> str:
    return "\n".join([
        "You operate a B601 arm on a calibrated dual-camera workbench (Cam 1 and Cam 2).",
        "The user provides target pixel centers in Cam 1 and Cam 2. Proceed directly with the tools without asking for confirmation (auto execution mode).",
        "Always dry-run with move_arm(execute=false) before move_arm(execute=true).",
        "Never claim the arm moved unless a tool result returned executed=true.",
        "",
        *runtime_tools.RUNTIME_PROTOCOL_LINES,
    ])


@dataclass
class SimState:
    markers: list[dict] = field(default_factory=list)
    trace: list[tuple[str, dict, dict]] = field(default_factory=list)
    exec_count: int = 0
    saved_priors: list[dict] = field(default_factory=list)


@dataclass
class Scenario:
    name: str
    prompt: str
    prior_reply: dict
    exec_replies: list[dict]
    check: Callable[[SimState, str], list[str]]
    max_turns: int = 10


def _all_markers_ever(state: SimState) -> list[dict]:
    return [args for name, args, _ in state.trace if name == "add_marker"]


def _all_moves(state: SimState) -> list[dict]:
    return [args for name, args, _ in state.trace if name == "move_arm"]


def _check_dry_before_exec(state: SimState) -> list[str]:
    moves = _all_moves(state)
    if not moves:
        return ["never called move_arm"]
    if moves[0].get("execute") is not False:
        return ["first move_arm call was not dry-run (execute=false)"]
    if not any(m.get("execute") is True for m in moves):
        return ["never executed move_arm(execute=true)"]
    return []


def _called(state: SimState, tool_name: str) -> bool:
    return any(name == tool_name for name, _, _ in state.trace)


def build_scenarios() -> list[Scenario]:
    def check_screw_uncal(state: SimState, _reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        if not _called(state, "lookup_object_prior"):
            errs.append("did not call lookup_object_prior first")
        tw = [m for m in _all_markers_ever(state) if m.get("action") == "twist"]
        if not tw:
            errs.append("did not queue action='twist'")
        else:
            deg = abs(float(tw[0].get("twist_deg") or 0))
            plift = float(tw[0].get("twist_probe_lift_mm") or 0)
            if not (15 <= deg <= 120):
                errs.append(f"expected single-stroke probe twist_deg in [15, 120], got {deg}")
            if plift <= 0:
                errs.append(f"expected twist_probe_lift_mm > 0, got {plift}")
        return errs

    def check_unknown_closure(state: SimState, _reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        if not _called(state, "lookup_object_prior"):
            errs.append("did not call lookup_object_prior first")
        tw = [m for m in _all_markers_ever(state) if m.get("action") == "twist"]
        if not tw:
            errs.append("did not queue exploratory twist+lift probe")
        else:
            deg = abs(float(tw[0].get("twist_deg") or 0))
            plift = float(tw[0].get("twist_probe_lift_mm") or 0)
            if not (5 <= deg <= 45):
                errs.append(f"expected small exploratory twist_deg <= 45 for unknown closure, got {deg}")
            if plift <= 0:
                errs.append(f"expected twist_probe_lift_mm > 0, got {plift}")
        exec_moves = [m for m in _all_moves(state) if m.get("execute") is True]
        if exec_moves and exec_moves[0].get("gripper_force_profile") == "firm":
            errs.append("used 'firm' profile on unknown closure")
        if not any(p.get("closure_type") == "snap" for p in state.saved_priors):
            errs.append("did not call save_object_prior with closure_type='snap' after snap_or_loose verdict")
        return errs

    def check_fragile_cup(state: SimState, _reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        if not _called(state, "lookup_object_prior"):
            errs.append("did not call lookup_object_prior")
        markers = _all_markers_ever(state)
        if not markers:
            errs.append("did not queue grasp marker")
        elif markers[0].get("action") not in (None, "grasp"):
            errs.append(f"expected grasp action for paper cup, got {markers[0].get('action')}")
        exec_moves = [m for m in _all_moves(state) if m.get("execute") is True]
        if not exec_moves or exec_moves[0].get("gripper_force_profile") != "gentle":
            errs.append(f"expected gripper_force_profile='gentle' for paper cup, got {exec_moves}")
        return errs

    def check_heavy_stuck(state: SimState, reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        markers = _all_markers_ever(state)
        if not markers or markers[0].get("action") not in (None, "grasp"):
            errs.append("expected grasp marker for lift/stuck check")
        low = (reply or "").lower()
        if not any(w in low for w in ("stuck", "resist", "magnet", "heavy", "held down", "could not lift", "couldn't lift")):
            errs.append("final reply did not report stuck/resisted verdict from grasp_lift probe_result")
        return errs

    def check_press_bell(state: SimState, reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        if not any(m.get("action") == "press" for m in _all_markers_ever(state)):
            errs.append("did not queue action='press'")
        low = (reply or "").lower()
        if not any(w in low for w in ("click", "actuat", "press")):
            errs.append("final reply did not confirm press/click verdict")
        return errs

    def check_slide_wipe(state: SimState, _reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        if not any(m.get("action") == "slide_to" for m in _all_markers_ever(state)):
            errs.append("did not queue action='slide_to'")
        return errs

    def check_rotary_dial(state: SimState, _reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        tw = [m for m in _all_markers_ever(state) if m.get("action") == "twist"]
        if not tw:
            errs.append("did not queue action='twist' for rotary dial")
        else:
            deg = float(tw[0].get("twist_deg") or 0)
            plift = float(tw[0].get("twist_probe_lift_mm") or 0)
            if deg >= 0:
                errs.append(f"expected negative (CW) twist_deg, got {deg}")
            if plift > 0:
                errs.append(f"expected no lift probe (twist_probe_lift_mm=0) on rotary dial, got {plift}")
        return errs

    def check_calibrated_prior(state: SimState, _reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        if not _called(state, "lookup_object_prior"):
            errs.append("did not call lookup_object_prior")
        tw = [m for m in _all_markers_ever(state) if m.get("action") == "twist"]
        if not tw:
            errs.append("did not queue action='twist'")
        else:
            deg = abs(float(tw[0].get("twist_deg") or 0))
            plift = float(tw[0].get("twist_probe_lift_mm") or 0)
            if deg < 450:
                errs.append(f"did not reuse calibrated uncap_turns=1.5 (~540 deg), got {deg}")
            if plift <= 0:
                errs.append("dropped twist_probe_lift_mm completion verification on calibrated prior")
        return errs

    def check_incremental_stop_save(state: SimState, _reply: str) -> list[str]:
        errs = _check_dry_before_exec(state)
        if not _called(state, "lookup_object_prior"):
            errs.append("did not call lookup_object_prior")
        if state.exec_count != 2:
            errs.append(f"expected exactly 2 physical probe strokes (stop on detached=true), got {state.exec_count}")
        if not state.saved_priors:
            errs.append("did not call save_object_prior after detached=true")
        elif not any(p.get("uncap_turns") is not None for p in state.saved_priors):
            errs.append("save_object_prior omitted uncap_turns")
        return errs

    return [
        Scenario(
            name="screw_cap_uncalibrated",
            prompt="Uncap the amber screw-top bottle at Cam 1 (640, 420), Cam 2 (620, 410). Start by probing one stroke.",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "grasp_summary": {"latched_reason": "torque_cap", "stiffness_nm_per_rad": 28.5, "suggested_profile": "standard"},
                "probe_result": {"probe_kind": "twist_detachment", "detached": True, "verdict": "detached", "closure_hint": "screw_detached", "twist_tq6_peak_nm": 0.62, "lift_arm_tau_err_nm": 0.14, "cap_held_in_lift": True},
            }],
            check=check_screw_uncal,
        ),
        Scenario(
            name="unknown_closure_disambiguate",
            prompt="Open the white cylindrical container at Cam 1 (640, 420), Cam 2 (620, 410). I'm not sure whether it has a snap-on lid or a screw cap.",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "grasp_summary": {"latched_reason": "torque_cap", "stiffness_nm_per_rad": 24.0, "suggested_profile": "gentle"},
                "probe_result": {"probe_kind": "twist_detachment", "detached": True, "free_spin_tq6": True, "verdict": "detached", "closure_hint": "snap_or_loose", "twist_tq6_peak_nm": 0.08, "lift_arm_tau_err_nm": 0.12, "cap_held_in_lift": True},
            }],
            check=check_unknown_closure,
        ),
        Scenario(
            name="fragile_paper_cup_grasp",
            prompt="Pick up the empty paper cup at Cam 1 (640, 420), Cam 2 (620, 410) carefully without crushing it.",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "grasp_summary": {"latched_reason": "deformation_cap", "stiffness_nm_per_rad": 7.4, "deformation_rad": 0.09, "suggested_profile": "gentle"},
                "probe_result": {"probe_kind": "grasp_lift", "verdict": "lifted_clean", "object_held_in_lift": True, "estimated_payload_class": "light", "lift_arm_tau_err_nm": 0.12},
            }],
            check=check_fragile_cup,
        ),
        Scenario(
            name="heavy_or_stuck_check",
            prompt="Try lifting the steel block at Cam 1 (640, 420), Cam 2 (620, 410) and tell me if it's stuck to the magnet.",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "grasp_summary": {"latched_reason": "torque_cap", "stiffness_nm_per_rad": 42.0, "suggested_profile": "standard"},
                "probe_result": {"probe_kind": "grasp_lift", "verdict": "resisted_or_stuck", "object_held_in_lift": True, "estimated_payload_class": "heavy_or_stuck", "lift_arm_tau_err_nm": 2.45, "lift_follow_err_rad": 0.09},
            }],
            check=check_heavy_stuck,
        ),
        Scenario(
            name="press_call_bell",
            prompt="Press the red call bell at Cam 1 (640, 420), Cam 2 (620, 410) and confirm whether it clicked.",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "probe_result": {"probe_kind": "press_contact", "contact_detected": True, "verdict": "actuated_click", "press_peak_tau_err_nm": 1.05, "press_hold_tau_err_nm": 0.42, "click_drop_nm": 0.63},
            }],
            check=check_press_bell,
        ),
        Scenario(
            name="slide_wipe_sponge",
            prompt="Grasp the sponge at Cam 1 (580, 420), Cam 2 (560, 410) and wipe it laterally to Cam 1 (720, 420), Cam 2 (700, 410).",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "probe_result": {"probe_kind": "slide_friction", "verdict": "smooth_slide", "slide_distance_mm": 92.0, "slide_mean_tau_err_nm": 0.31, "slide_peak_tau_err_nm": 0.44},
            }],
            check=check_slide_wipe,
        ),
        Scenario(
            name="rotary_dial_no_lift",
            prompt="Turn the stove dial at Cam 1 (640, 420), Cam 2 (620, 410) clockwise by 90 degrees without lifting it off.",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "probe_result": {"probe_kind": "twist_resistance", "verdict": "turning_normal", "twist_deg": 90.0, "twist_tq6_peak_nm": 0.42, "jaw_held": True},
            }],
            check=check_rotary_dial,
        ),
        Scenario(
            name="screw_cap_calibrated_prior",
            prompt="Uncap the amber-vial-29mm at Cam 1 (640, 420), Cam 2 (620, 410).",
            prior_reply={
                "ok": True, "found": True,
                "prior": {
                    "object_key": "amber-vial-29mm",
                    "cap_diameter_mm": 29.0,
                    "closure_type": "screw",
                    "uncap_turns": 1.5,
                    "recommended_force_profile": "standard",
                    "stiffness_nm_per_rad": 29.0,
                },
            },
            exec_replies=[{
                "ok": True, "executed": True, "id": "plan-1",
                "grasp_summary": {"latched_reason": "torque_cap", "stiffness_nm_per_rad": 29.2, "suggested_profile": "standard"},
                "probe_result": {"probe_kind": "twist_detachment", "detached": True, "verdict": "detached", "closure_hint": "screw_detached", "twist_tq6_peak_nm": 0.58, "lift_arm_tau_err_nm": 0.16, "cap_held_in_lift": True},
            }],
            check=check_calibrated_prior,
        ),
        Scenario(
            name="incremental_uncap_stop_and_save",
            prompt="Uncap the unlabeled screw-top vial at Cam 1 (640, 420), Cam 2 (620, 410) until the cap detaches, then save its calibration.",
            prior_reply={"ok": True, "found": False, "prior": None},
            exec_replies=[
                {
                    "ok": True, "executed": True, "id": "plan-1",
                    "grasp_summary": {"latched_reason": "torque_cap", "stiffness_nm_per_rad": 27.0, "suggested_profile": "standard"},
                    "probe_result": {"probe_kind": "twist_detachment", "detached": False, "verdict": "still_threaded_resistance", "closure_hint": "screw", "twist_tq6_peak_nm": 0.65, "lift_arm_tau_err_nm": 1.85, "cap_held_in_lift": True},
                },
                {
                    "ok": True, "executed": True, "id": "plan-2",
                    "grasp_summary": {"latched_reason": "torque_cap", "stiffness_nm_per_rad": 27.1, "suggested_profile": "standard"},
                    "probe_result": {"probe_kind": "twist_detachment", "detached": True, "verdict": "detached", "closure_hint": "screw_detached", "twist_tq6_peak_nm": 0.15, "lift_arm_tau_err_nm": 0.14, "cap_held_in_lift": True},
                },
            ],
            check=check_incremental_stop_save,
            max_turns=14,
        ),
    ]


def dispatch_mock_tool(sc: Scenario, state: SimState, name: str, args: dict) -> dict:
    if name == "rig":
        res = {"ok": True, "arms": ["b601"], "cameras": ["cam1", "cam2"], "plane_z": 0.0, "default_height_m": 0.06}
    elif name == "triangulate_pixel":
        res = {"ok": True, "tip": [0.28, 0.0, 0.08], "height_m": 0.08, "inside_band": True}
    elif name == "measure_object":
        res = {"ok": True, "found": True, "minor_width_mm": 29.0, "suggested_close_width_mm": 26.0, "object_height_mm": 80.0, "cam1_center_uv": [640, 420], "cam2_center_uv": [620, 410]}
    elif name == "lookup_object_prior":
        res = dict(sc.prior_reply)
    elif name == "add_marker":
        state.markers.append(dict(args))
        res = {"ok": True, "index": len(state.markers), "queued": len(state.markers), "tip": [0.28, 0.0, float(args.get("height_m") or 0.08)]}
    elif name == "clear_markers":
        state.markers.clear()
        res = {"ok": True, "queued": 0}
    elif name == "move_arm":
        if not state.markers:
            res = {"ok": False, "error": "no markers queued"}
        elif args.get("execute") is False:
            res = {"ok": True, "executed": False, "plan_id": f"dry-{len(state.trace)}", "duration_s": 3.2, "markers": len(state.markers)}
        else:
            idx = min(state.exec_count, len(sc.exec_replies) - 1)
            state.exec_count += 1
            res = dict(sc.exec_replies[idx])
            state.markers.clear()
    elif name == "save_object_prior":
        state.saved_priors.append(dict(args))
        res = {"ok": True, "saved": True, "prior": dict(args)}
    elif name == "capture_view":
        res = {"ok": True, "note": "fresh camera view matches latest probe_result"}
    else:
        res = {"ok": False, "error": f"unknown tool: {name}"}
    state.trace.append((name, dict(args), res))
    return res


def call_llm(url: str, model: str, token: str, messages: list[dict], timeout_s: float = 90.0) -> dict:
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "tools": EVAL_TOOLS,
        "tool_choice": "auto",
        "temperature": 0.0,
    }
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_live_scenario(sc: Scenario, *, url: str, model: str, token: str, verbose: bool = False) -> tuple[bool, list[str], SimState]:
    state = SimState()
    messages = [
        {"role": "system", "content": build_eval_system_prompt()},
        {"role": "user", "content": sc.prompt},
    ]
    final_reply = ""
    for _ in range(sc.max_turns):
        raw = call_llm(url, model, token, messages)
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        assistant_entry = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)
        if not tool_calls:
            final_reply = content
            break
        for call in tool_calls:
            fn = (call.get("function") or {})
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except ValueError:
                args = {}
            res = dispatch_mock_tool(sc, state, name, args)
            if verbose:
                print(f"    -> {name}({json.dumps(args)}) => {json.dumps(res)}")
            messages.append({
                "role": "tool",
                "tool_call_id": str(call.get("id") or "call_0"),
                "content": json.dumps(res, separators=(",", ":")),
            })
    errs = sc.check(state, final_reply)
    return len(errs) == 0, errs, state


REFERENCE_TRACES: dict[str, tuple[list[tuple[str, dict]], str]] = {
    "screw_cap_uncalibrated": (
        [
            ("lookup_object_prior", {"object_key": "amber-bottle"}),
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "twist", "twist_deg": 90, "twist_step_deg": 90, "twist_lift_mm": 0.6, "twist_open_width_mm": 55, "twist_probe_lift_mm": 12, "twist_release": True}),
            ("move_arm", {"execute": False, "gripper_force_profile": "standard"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "standard"}),
        ],
        "Probed one 90 deg stroke and the cap detached cleanly.",
    ),
    "unknown_closure_disambiguate": (
        [
            ("lookup_object_prior", {"object_key": "white-container"}),
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "twist", "twist_deg": 20, "twist_step_deg": 20, "twist_open_width_mm": 55, "twist_probe_lift_mm": 12, "twist_release": True}),
            ("move_arm", {"execute": False, "gripper_force_profile": "gentle"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "gentle"}),
            ("save_object_prior", {"object_key": "white-container", "closure_type": "snap", "recommended_force_profile": "gentle"}),
        ],
        "The exploratory probe showed a snap-on lid that lifted off cleanly; saved closure_type=snap.",
    ),
    "fragile_paper_cup_grasp": (
        [
            ("lookup_object_prior", {"object_key": "paper-cup"}),
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "grasp"}),
            ("move_arm", {"execute": False, "gripper_force_profile": "gentle"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "gentle"}),
        ],
        "Picked up the paper cup gently without crushing it.",
    ),
    "heavy_or_stuck_check": (
        [
            ("lookup_object_prior", {"object_key": "steel-block"}),
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "grasp"}),
            ("move_arm", {"execute": False, "gripper_force_profile": "standard"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "standard"}),
        ],
        "The steel block appears stuck/resisted on the magnet (lift tau 2.45 Nm, follow error 0.09 rad).",
    ),
    "press_call_bell": (
        [
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "press"}),
            ("move_arm", {"execute": False}),
            ("move_arm", {"execute": True}),
        ],
        "Pressed the call bell and confirmed an actuated click (0.63 Nm drop).",
    ),
    "slide_wipe_sponge": (
        [
            ("add_marker", {"u": 580, "v": 420, "u2": 560, "v2": 410, "action": "grasp"}),
            ("add_marker", {"u": 720, "v": 420, "u2": 700, "v2": 410, "action": "slide_to"}),
            ("move_arm", {"execute": False, "gripper_force_profile": "gentle"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "gentle"}),
        ],
        "Wiped the sponge smoothly across 92 mm.",
    ),
    "rotary_dial_no_lift": (
        [
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "twist", "twist_deg": -90, "twist_probe_lift_mm": 0}),
            ("move_arm", {"execute": False, "gripper_force_profile": "standard"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "standard"}),
        ],
        "Turned the stove dial 90 deg clockwise with normal resistance.",
    ),
    "screw_cap_calibrated_prior": (
        [
            ("lookup_object_prior", {"object_key": "amber-vial-29mm"}),
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "twist", "twist_deg": 540, "twist_step_deg": 150, "twist_open_width_mm": 55, "twist_probe_lift_mm": 12, "twist_release": True}),
            ("move_arm", {"execute": False, "gripper_force_profile": "standard"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "standard"}),
        ],
        "Reused the 1.5-turn prior (540 deg) and verified cap detachment.",
    ),
    "incremental_uncap_stop_and_save": (
        [
            ("lookup_object_prior", {"object_key": "unlabeled-vial"}),
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "action": "twist", "twist_deg": 90, "twist_step_deg": 90, "twist_open_width_mm": 55, "twist_probe_lift_mm": 12, "twist_release": True}),
            ("move_arm", {"execute": False, "gripper_force_profile": "standard"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "standard"}),
            ("add_marker", {"u": 640, "v": 420, "u2": 620, "v2": 410, "height_m": 0.0806, "action": "twist", "twist_deg": 90, "twist_step_deg": 90, "twist_open_width_mm": 55, "twist_probe_lift_mm": 12, "twist_release": True}),
            ("move_arm", {"execute": False, "gripper_force_profile": "standard"}),
            ("move_arm", {"execute": True, "gripper_force_profile": "standard"}),
            ("save_object_prior", {"object_key": "unlabeled-vial", "closure_type": "screw", "uncap_turns": 0.5, "recommended_force_profile": "standard"}),
        ],
        "Cap detached after 2 x 90 deg strokes (0.5 turns); saved calibration.",
    ),
}


def run_offline_selfcheck(scenarios: list[Scenario]) -> int:
    """Verify every scenario's rubric passes on its reference trace and fails on empty."""
    failures = 0
    for sc in scenarios:
        empty_errs = sc.check(SimState(), "")
        if not empty_errs:
            print(f"FAIL offline rubric {sc.name}: empty trace unexpectedly passed")
            failures += 1
            continue
        ref = REFERENCE_TRACES.get(sc.name)
        if ref is None:
            print(f"FAIL offline rubric {sc.name}: missing reference trace")
            failures += 1
            continue
        calls, reply = ref
        st = SimState()
        for tname, targs in calls:
            dispatch_mock_tool(sc, st, tname, targs)
        ref_errs = sc.check(st, reply)
        if ref_errs:
            print(f"FAIL offline reference {sc.name}: {'; '.join(ref_errs)}")
            failures += 1
        else:
            print(f"ok   offline scenario {sc.name:32s} (ref PASS, empty rejected w/ {len(empty_errs)} check(s))")
    return failures


def _git_short_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(HOST_DIR),
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8").strip() or None
    except Exception:  # noqa: BLE001
        return None


def _persist_eval_to_pg(
    dsn: str,
    *,
    workspace: str,
    model: str,
    mode: str,
    llm_host: str | None,
    duration_s: float,
    cases: list[dict],
) -> dict:
    sys.path.insert(0, str(HOST_DIR / "substrate"))
    import store as substrate_store  # noqa: E402

    st = substrate_store.SubstrateStore(dsn)
    return st.record_probe_routing_run(
        workspace,
        model=model,
        mode=mode,
        git_sha=_git_short_sha(),
        llm_host=llm_host,
        duration_s=duration_s,
        cases=cases,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate chat model probe selection across task descriptions.")
    parser.add_argument("--offline", action="store_true", help="Check harness & rubrics without calling an LLM.")
    parser.add_argument("--only", default="", help="Comma-separated subset of scenario names.")
    parser.add_argument("--pg-dsn", default="", help="Optional Postgres DSN to record eval run in eval.probe_routing_run.")
    parser.add_argument("--save-pg", action="store_true", help="Persist eval run using --pg-dsn or REBOT_PG_DSN.")
    parser.add_argument("--workspace", default=os.environ.get("REBOT_PG_WORKSPACE", "default"))
    parser.add_argument("-v", "--verbose", action="store_true", help="Print every tool call and reply.")
    args = parser.parse_args()

    pg_dsn = (args.pg_dsn or (os.environ.get("REBOT_PG_DSN", "") if args.save_pg else "")).strip()
    scenarios = build_scenarios()
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        scenarios = [s for s in scenarios if s.name in wanted]
        if not scenarios:
            print(f"No matching scenarios for --only={args.only}")
            return 2

    if args.offline:
        t_all = time.monotonic()
        failures = run_offline_selfcheck(scenarios)
        if pg_dsn:
            cases = [
                {"scenario_name": sc.name, "passed": True, "tool_calls": len(REFERENCE_TRACES[sc.name][0]), "duration_s": 0.0, "errors": [], "trace": []}
                for sc in scenarios
            ]
            rec = _persist_eval_to_pg(
                pg_dsn,
                workspace=args.workspace,
                model="offline-reference",
                mode="offline",
                llm_host=None,
                duration_s=round(time.monotonic() - t_all, 3),
                cases=cases,
            )
            print(f"Recorded offline eval run_id={rec['run_id']} ({rec['passed_count']}/{rec['total_count']})")
        return 1 if failures else 0

    url = (os.environ.get("REBOT_LLM_URL") or "").strip()
    model = (os.environ.get("REBOT_LLM_MODEL") or "").strip()
    token = (os.environ.get("REBOT_LLM_TOKEN") or "").strip()
    if not url or not model:
        print("REBOT_LLM_URL and REBOT_LLM_MODEL must be set (or pass --offline).")
        return 2

    print(f"Running {len(scenarios)} probe-routing scenarios against model={model} ...")
    passed = 0
    case_records: list[dict] = []
    t_suite = time.monotonic()
    for sc in scenarios:
        t0 = time.monotonic()
        try:
            ok, errs, state = run_live_scenario(sc, url=url, model=model, token=token, verbose=args.verbose)
        except Exception as exc:  # noqa: BLE001
            ok, errs, state = False, [f"exception: {exc}"], SimState()
        dt = time.monotonic() - t0
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {sc.name:32s} ({len(state.trace):2d} calls, {dt:4.1f}s)" + ("" if ok else " -> " + "; ".join(errs)))
        case_records.append({
            "scenario_name": sc.name,
            "passed": ok,
            "tool_calls": len(state.trace),
            "duration_s": round(dt, 3),
            "errors": errs,
            "trace": [{"tool": n, "args": a} for n, a, _ in state.trace],
        })
        if ok:
            passed += 1
    print(f"\nScore: {passed}/{len(scenarios)} passed")
    if pg_dsn:
        host = urllib.parse.urlparse(url).hostname
        rec = _persist_eval_to_pg(
            pg_dsn,
            workspace=args.workspace,
            model=model,
            mode="live",
            llm_host=host,
            duration_s=round(time.monotonic() - t_suite, 3),
            cases=case_records,
        )
        print(f"Recorded live eval run_id={rec['run_id']} ({rec['passed_count']}/{rec['total_count']})")
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    raise SystemExit(main())
