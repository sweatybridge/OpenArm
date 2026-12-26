"""Decomposed T1 arm gateway package for `planner_server.py`.

Modules:
  - `state`     — gateway config defaults, options schema, PG/file plan & telemetry store, error formatting
  - `edge`      — arm registry, edge HTTP client (`rebot-edge` / `so101-edge`), CAN gate, `/pose`, `/stop`
  - `planning`  — `/fk`, `/plan`, `/move`, `/home` request validation and planning orchestration
  - `execution` — `/execute`, shadow audit, grasp/probe telemetry summarization, B601 `/play` query builder
  - `groups`    — `/check_inter_arm`, `/plan_group`, `/execute_group`, static partner clearance checks
  - `priors`    — `/priors` GET/POST handlers
"""
from __future__ import annotations

from .edge import (
    _check_edge_can_up,
    dump_pose,
    edge_request,
    get_arm_registry,
    get_arm_spec,
    stop_playback,
)
from .execution import (
    GRIPPER_FORCE_PROFILES,
    _audit_plan_for_shadow,
    _b601_play_query,
    execute_one,
    summarize_grasp_telemetry,
)
from .groups import (
    _check_partner_static_clearance,
    _persist_group_record,
    check_inter_arm_request,
    execute_group_request,
    plan_group_request,
)
from .planning import (
    compact_targets,
    fk_one,
    home_arm_request,
    move_one,
    plan_targets,
    request_options,
    request_tip_offset,
)
from .priors import priors_get_request, priors_upsert_request
from .state import (
    GatewayError,
    PLAN_ID,
    _GatewayOptions,
    _PLAN_PARTNER_ARM,
    _PLAN_PARTNER_LOCK,
    _clean_plan_error,
    _file_planner,
    _get_plan_partner,
    _is_db_outage,
    _load_plan_payload,
    _options_json,
    _prior_store,
    _remember_plan_partner,
    _save_plan_payload,
    new_id,
    parse_ik_advice,
    pg_mirror,
    read_telemetry,
    save_telemetry,
)

__all__ = [
    "GRIPPER_FORCE_PROFILES",
    "GatewayError",
    "PLAN_ID",
    "_GatewayOptions",
    "_PLAN_PARTNER_ARM",
    "_PLAN_PARTNER_LOCK",
    "_audit_plan_for_shadow",
    "_b601_play_query",
    "_check_edge_can_up",
    "_check_partner_static_clearance",
    "_clean_plan_error",
    "_file_planner",
    "_get_plan_partner",
    "_is_db_outage",
    "_load_plan_payload",
    "_options_json",
    "_persist_group_record",
    "_prior_store",
    "_remember_plan_partner",
    "_save_plan_payload",
    "check_inter_arm_request",
    "compact_targets",
    "dump_pose",
    "edge_request",
    "execute_group_request",
    "execute_one",
    "fk_one",
    "get_arm_registry",
    "get_arm_spec",
    "home_arm_request",
    "move_one",
    "new_id",
    "parse_ik_advice",
    "pg_mirror",
    "plan_group_request",
    "plan_targets",
    "priors_get_request",
    "priors_upsert_request",
    "read_telemetry",
    "request_options",
    "request_tip_offset",
    "save_telemetry",
    "stop_playback",
    "summarize_grasp_telemetry",
]
