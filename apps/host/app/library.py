"""Saved execution skills & composed multi-step tasks (Library).

Stores re-plannable base-frame target specs (never frozen joint-space tapes) so
replays always re-plan through `/sequence` against the live arm pose, current
`learning.sag_map`, rig calibration, and worktop safety gates.

Works seamlessly in both Postgres mode (tables `library.skill`, `library.task`)
and offline file mode (`work/library/{skills,tasks}.json` + `thumbs/*.jpg`,
atomically staged via `media_safety.atomic_write_bytes`).
"""
from __future__ import annotations

import json
import math
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from field_guards import (
    require_bool,
    require_finite_float,
    require_int_in_range,
    require_non_empty_str,
)
from media_safety import atomic_write_bytes


ITEM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VALID_ACTIONS = frozenset({"grasp", "release", "press", "slide_to", "hover", "keep"})
VALID_TASK_MODES = frozenset({"sequential", "chained", "simultaneous", "rendezvous"})
VALID_ON_FAIL = frozenset({"stop", "retry_once", "skip"})
MAX_SKILL_TARGETS = 20
MAX_TASK_STEPS = 20
MAX_STEP_REPEAT = 20


class LibraryError(ValueError):
    """Domain validation error (HTTP 400 / 422)."""


class LibraryNotFound(KeyError):
    """Missing skill or task ID (HTTP 404)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slugify_id(name: str, *, prefix: str = "item") -> str:
    """Turn a display name into a URL-safe slug with a short unique suffix."""
    base = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower()).strip("-")
    base = base[:44] or prefix
    return f"{base}-{uuid.uuid4().hex[:6]}"


def validate_item_id(item_id: str, label: str = "id") -> str:
    if not isinstance(item_id, str) or not ITEM_ID_RE.match(item_id):
        raise LibraryError(f"invalid {label}: {item_id!r}")
    return item_id


def _finite(val: Any, label: str) -> float:
    try:
        return require_finite_float(val, label)
    except (ValueError, TypeError) as exc:
        raise LibraryError(str(exc)) from exc


def _int_range(val: Any, label: str, *, minimum: int, maximum: int) -> int:
    try:
        return require_int_in_range(val, label, minimum=minimum, maximum=maximum)
    except (ValueError, TypeError) as exc:
        raise LibraryError(str(exc)) from exc


def _clean_point3(raw: Any, label: str) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise LibraryError(f"{label} must be a 3-element [x, y, z] list")
    return [
        round(_finite(raw[0], f"{label}[0]"), 5),
        round(_finite(raw[1], f"{label}[1]"), 5),
        round(_finite(raw[2], f"{label}[2]"), 5),
    ]


def normalize_skill_spec(raw_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a re-plannable base-frame skill specification."""
    if not isinstance(raw_spec, Mapping):
        raise LibraryError("skill spec must be an object")
    raw_targets = raw_spec.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise LibraryError("skill spec requires a non-empty 'targets' list")
    if len(raw_targets) > MAX_SKILL_TARGETS:
        raise LibraryError(f"skill cannot have more than {MAX_SKILL_TARGETS} targets")

    targets: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_targets, start=1):
        if not isinstance(t, Mapping):
            raise LibraryError(f"target {idx} must be an object")
        raw_pt = t.get("tip") if t.get("tip") is not None else t.get("point")
        tip = _clean_point3(raw_pt, f"target[{idx}].tip")
        entry: dict[str, Any] = {"tip": tip}
        action = t.get("action")
        if action is not None and str(action).strip():
            act = str(action).strip().lower()
            if act not in VALID_ACTIONS:
                raise LibraryError(f"target {idx}: unsupported action {act!r}")
            entry["action"] = act
        if t.get("yaw_deg") is not None:
            entry["yaw_deg"] = round(_finite(t["yaw_deg"], f"target[{idx}].yaw_deg"), 3)
        if t.get("close_width_mm") is not None:
            cw = _finite(t["close_width_mm"], f"target[{idx}].close_width_mm")
            if cw < 0.0 or cw > 150.0:
                raise LibraryError(f"target {idx}: close_width_mm out of range ({cw})")
            entry["close_width_mm"] = round(cw, 2)
        raw_via = t.get("via")
        if raw_via is not None:
            if not isinstance(raw_via, list) or len(raw_via) > 5:
                raise LibraryError(f"target {idx}: via must be a list of at most 5 [x, y, z] points")
            entry["via"] = [_clean_point3(vp, f"target[{idx}].via[{vi}]") for vi, vp in enumerate(raw_via, start=1)]
        if isinstance(t.get("pixel"), (list, tuple)) and len(t["pixel"]) == 2:
            try:
                entry["pixel"] = [
                    round(require_finite_float(t["pixel"][0], "pixel[0]"), 2),
                    round(require_finite_float(t["pixel"][1], "pixel[1]"), 2),
                ]
            except ValueError:
                pass
        if t.get("camera"):
            entry["camera"] = str(t["camera"])
        targets.append(entry)

    raw_opts = raw_spec.get("options") if isinstance(raw_spec.get("options"), Mapping) else {}
    options: dict[str, Any] = {}
    if raw_opts.get("tool_axis") is not None:
        options["tool_axis"] = str(raw_opts["tool_axis"])
    if raw_opts.get("entry") is not None:
        options["entry"] = str(raw_opts["entry"])
    for fkey in ("approach", "approach_m", "close_width_mm", "transit_lift_m", "yaw", "hold_s"):
        if raw_opts.get(fkey) is not None:
            options[fkey] = round(_finite(raw_opts[fkey], f"options.{fkey}"), 4)

    raw_prov = raw_spec.get("provenance") if isinstance(raw_spec.get("provenance"), Mapping) else {}
    provenance: dict[str, Any] = {}
    for pkey in ("source_exec_id", "rig_fingerprint", "arm_id", "arm_config_key", "effect_status", "oracle_layer"):
        if raw_prov.get(pkey) is not None:
            provenance[pkey] = str(raw_prov[pkey])

    return {
        "schema_version": 1,
        "targets": targets,
        "options": options,
        "provenance": provenance,
    }


def extract_skill_spec_from_record(
    *,
    exec_id: str,
    targets: Sequence[Mapping[str, Any]],
    options: Mapping[str, Any] | None = None,
    rig_fingerprint: str | None = None,
    arm_id: str = "b601",
    effect: Mapping[str, Any] | None = None,
    oracle_verdict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a normalized re-plannable skill spec from an executed plan record."""
    prov: dict[str, Any] = {
        "source_exec_id": str(exec_id),
        "arm_id": str(arm_id),
    }
    if rig_fingerprint:
        prov["rig_fingerprint"] = str(rig_fingerprint)
    if isinstance(effect, Mapping) and effect.get("status"):
        prov["effect_status"] = str(effect["status"])
    if isinstance(oracle_verdict, Mapping) and oracle_verdict.get("layer"):
        prov["oracle_layer"] = str(oracle_verdict["layer"])
    return normalize_skill_spec({
        "targets": list(targets or ()),
        "options": dict(options or {}),
        "provenance": prov,
    })


def normalize_task_steps(raw_steps: Any) -> list[dict[str, Any]]:
    """Validate and normalize composed task steps."""
    if not isinstance(raw_steps, list) or not raw_steps:
        raise LibraryError("task requires a non-empty 'steps' list")
    if len(raw_steps) > MAX_TASK_STEPS:
        raise LibraryError(f"task cannot have more than {MAX_TASK_STEPS} steps")
    steps: list[dict[str, Any]] = []
    for idx, step in enumerate(raw_steps, start=1):
        if not isinstance(step, Mapping):
            raise LibraryError(f"step {idx} must be an object")
        skill_id = validate_item_id(str(step.get("skill_id") or ""), f"step[{idx}].skill_id")
        repeat = (
            _int_range(step["repeat"], f"step[{idx}].repeat", minimum=1, maximum=MAX_STEP_REPEAT)
            if step.get("repeat") is not None else 1
        )
        delay_s = (
            _finite(step["delay_s"], f"step[{idx}].delay_s")
            if step.get("delay_s") is not None else 0.0
        )
        if delay_s < 0.0 or delay_s > 300.0:
            raise LibraryError(f"step {idx}: delay_s must be in [0, 300], got {delay_s}")
        on_fail = str(step.get("on_fail") or "stop").strip().lower()
        if on_fail not in VALID_ON_FAIL:
            raise LibraryError(f"step {idx}: invalid on_fail {on_fail!r}")
        entry: dict[str, Any] = {
            "skill_id": skill_id,
            "repeat": repeat,
            "delay_s": round(delay_s, 3),
            "on_fail": on_fail,
        }
        if step.get("label"):
            entry["label"] = str(step["label"]).strip()[:80]
        if isinstance(step.get("override_options"), Mapping) and step["override_options"]:
            entry["override_options"] = dict(step["override_options"])
        steps.append(entry)
    return steps


def fuse_task_skills(
    skills_by_id: Mapping[str, Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fuse multiple skills into one chained `/sequence` payload.

    Refuses incompatible `tool_axis` / `entry` combinations (those must run in
    `sequential` mode so the arm can re-orient cleanly between skills), expands
    per-step `repeat`, inserts a transit clearance arch between skills when
    moving low over the tabletop, and enforces the 20-target sequence cap.
    """
    fused_targets: list[dict[str, Any]] = []
    merged_options: dict[str, Any] = {}
    chosen_axis: str | None = None
    chosen_entry: str | None = None

    for idx, step in enumerate(steps, start=1):
        sid = str(step["skill_id"])
        skill = skills_by_id.get(sid)
        if skill is None:
            raise LibraryNotFound(f"unknown skill_id {sid!r} in step {idx}")
        spec = skill.get("spec") or {}
        s_opts = dict(spec.get("options") or {})
        if isinstance(step.get("override_options"), Mapping):
            s_opts.update(step["override_options"])
        axis = str(s_opts.get("tool_axis") or "z-")
        entry = str(s_opts.get("entry") or ("vertical" if axis == "x+" else "front"))
        if chosen_axis is None:
            chosen_axis = axis
            chosen_entry = entry
            merged_options.update(s_opts)
        elif axis != chosen_axis or entry != chosen_entry:
            raise LibraryError(
                f"chained mode cannot fuse step {idx} ({sid!r}: axis={axis}, entry={entry}) "
                f"with earlier steps (axis={chosen_axis}, entry={chosen_entry}); use mode='sequential'"
            )

        repeat = int(step.get("repeat") or 1)
        s_targets = spec.get("targets") or []
        for _rep in range(repeat):
            for t_idx, tgt in enumerate(s_targets):
                copied = dict(tgt)
                if "via" in tgt and isinstance(tgt["via"], list):
                    copied["via"] = [list(v) for v in tgt["via"]]
                # Ensure explicit action so odd/even parity never silently flips when chaining!
                if not copied.get("action"):
                    copied["action"] = "grasp" if (t_idx % 2 == 0) else "release"
                # Insert a safe elevated transit arch between consecutive skills when low over the table.
                if t_idx == 0 and fused_targets and "via" not in copied and chosen_entry != "vertical":
                    prev_tip = fused_targets[-1]["tip"]
                    curr_tip = copied["tip"]
                    top_z = max(float(prev_tip[2]), float(curr_tip[2]))
                    horiz = math.hypot(float(curr_tip[0]) - float(prev_tip[0]),
                                       float(curr_tip[1]) - float(prev_tip[1]))
                    if top_z < 0.14 and horiz > 0.03:
                        arch_z = round(min(0.22, max(0.16, top_z + 0.10)), 4)
                        copied["via"] = [
                            [float(prev_tip[0]), float(prev_tip[1]), arch_z],
                            [float(curr_tip[0]), float(curr_tip[1]), arch_z],
                        ]
                fused_targets.append(copied)

    if not fused_targets:
        raise LibraryError("task produced zero targets")
    if len(fused_targets) > MAX_SKILL_TARGETS:
        raise LibraryError(
            f"chained task has {len(fused_targets)} targets (max {MAX_SKILL_TARGETS}); use mode='sequential'"
        )
    return {
        "targets": fused_targets,
        "options": merged_options,
    }


def group_task_skills_by_arm(
    skills_by_id: Mapping[str, Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Group task steps by their skill's `arm_id` for `/sequence_group` replay.

    Used by `simultaneous` and `rendezvous` multi-arm tasks: requires at least
    two distinct arms across the task's steps, expands per-step `repeat`, and
    caps each arm at `MAX_SKILL_TARGETS`.
    """
    arms_out: dict[str, dict[str, Any]] = {}
    for idx, step in enumerate(steps, start=1):
        sid = str(step["skill_id"])
        skill = skills_by_id.get(sid)
        if skill is None:
            raise LibraryNotFound(f"unknown skill_id {sid!r} in step {idx}")
        spec = skill.get("spec") or {}
        prov = spec.get("provenance") if isinstance(spec.get("provenance"), Mapping) else {}
        arm_id = str(skill.get("arm_id") or prov.get("arm_id") or "b601").strip().lower() or "b601"
        s_opts = dict(spec.get("options") or {})
        if isinstance(step.get("override_options"), Mapping):
            s_opts.update(step["override_options"])
        s_targets = list(spec.get("targets") or [])
        if not s_targets:
            raise LibraryError(f"step {idx} ({sid!r}) has no targets")
        repeat = int(step.get("repeat") or 1)
        bucket = arms_out.setdefault(arm_id, {"targets": [], "options": dict(s_opts)})
        for _ in range(repeat):
            for t in s_targets:
                bucket["targets"].append(json.loads(json.dumps(t)))
        if len(bucket["targets"]) > MAX_SKILL_TARGETS:
            raise LibraryError(
                f"arm {arm_id!r} has {len(bucket['targets'])} targets (max {MAX_SKILL_TARGETS})"
            )

    if len(arms_out) < 2:
        raise LibraryError(
            "simultaneous/rendezvous tasks require skills across at least two distinct arms "
            f"(found: {', '.join(sorted(arms_out)) or 'none'})"
        )
    return {"arms": arms_out}


def enrich_skill(
    skill: Mapping[str, Any],
    *,
    current_rig_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Attach derived UI fields (`rig_match`, `thumbnail_url`, `target_count`, `tool_axis`)."""
    out = dict(skill)
    spec = out.get("spec") if isinstance(out.get("spec"), Mapping) else {}
    prov = spec.get("provenance") if isinstance(spec.get("provenance"), Mapping) else {}
    opts = spec.get("options") if isinstance(spec.get("options"), Mapping) else {}
    saved_fp = prov.get("rig_fingerprint")
    out["rig_match"] = (
        True if (not saved_fp or not current_rig_fingerprint)
        else (str(saved_fp) == str(current_rig_fingerprint))
    )
    out["target_count"] = len(spec.get("targets") or [])
    out["tool_axis"] = str(opts.get("tool_axis") or "z-")
    out["entry"] = str(opts.get("entry") or ("vertical" if out["tool_axis"] == "x+" else "front"))
    out["thumbnail_url"] = (
        f"/library/skills/{out['skill_id']}/thumb.jpg" if out.get("thumbnail_sha") else None
    )
    return out


class LibraryStore:
    """Dual-backend store for saved skills & composed tasks (Postgres or atomic JSON files)."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        pg_store=None,
        workspace_id: str = "default",
    ) -> None:
        self.root = Path(root_dir).resolve()
        self.thumbs_dir = self.root / "thumbs"
        self.skills_path = self.root / "skills.json"
        self.tasks_path = self.root / "tasks.json"
        self.pg_store = pg_store
        self.workspace_id = str(workspace_id or "default")
        self._lock = threading.RLock()
        if self.pg_store is not None:
            self._ensure_pg_schema()
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            self.thumbs_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_pg_schema(self) -> None:
        migration = Path(__file__).resolve().parent.parent / "substrate" / "migrations" / "0008_library.sql"
        if migration.is_file():
            sql = migration.read_text(encoding="utf-8")
            with self.pg_store.conn() as c:
                c.execute(sql)

    # -- file-mode helpers ------------------------------------------------ #
    def _load_json_map(self, path: Path) -> dict[str, dict[str, Any]]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_json_map(self, path: Path, data: Mapping[str, Any]) -> None:
        payload = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        atomic_write_bytes(path, payload)

    @staticmethod
    def _row_to_skill(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "skill_id": str(row["skill_id"]),
            "workspace_id": str(row.get("workspace_id") or "default"),
            "arm_id": str(row.get("arm_id") or "b601"),
            "name": str(row["name"]),
            "description": str(row.get("description") or ""),
            "tags": list(row.get("tags") or []),
            "source_exec_id": row.get("source_exec_id"),
            "spec": dict(row.get("spec") or {}),
            "thumbnail_sha": row.get("thumbnail_sha"),
            "run_count": int(row.get("run_count") or 0),
            "success_count": int(row.get("success_count") or 0),
            "created_at": row["created_at"].isoformat() if hasattr(row.get("created_at"), "isoformat") else str(row.get("created_at") or ""),
            "updated_at": row["updated_at"].isoformat() if hasattr(row.get("updated_at"), "isoformat") else str(row.get("updated_at") or ""),
            "last_run_at": (
                row["last_run_at"].isoformat()
                if hasattr(row.get("last_run_at"), "isoformat")
                else row.get("last_run_at")
            ),
        }

    @staticmethod
    def _row_to_task(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "task_id": str(row["task_id"]),
            "workspace_id": str(row.get("workspace_id") or "default"),
            "name": str(row["name"]),
            "description": str(row.get("description") or ""),
            "mode": str(row.get("mode") or "sequential"),
            "stop_on_error": bool(row.get("stop_on_error", True)),
            "steps": list(row.get("steps") or []),
            "run_count": int(row.get("run_count") or 0),
            "success_count": int(row.get("success_count") or 0),
            "created_at": row["created_at"].isoformat() if hasattr(row.get("created_at"), "isoformat") else str(row.get("created_at") or ""),
            "updated_at": row["updated_at"].isoformat() if hasattr(row.get("updated_at"), "isoformat") else str(row.get("updated_at") or ""),
            "last_run_at": (
                row["last_run_at"].isoformat()
                if hasattr(row.get("last_run_at"), "isoformat")
                else row.get("last_run_at")
            ),
        }

    # -- skills CRUD ------------------------------------------------------ #
    def list_skills(self, *, current_rig_fingerprint: str | None = None) -> list[dict[str, Any]]:
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                rows = c.execute(
                    "SELECT * FROM library.skill WHERE workspace_id=%s ORDER BY updated_at DESC",
                    (self.workspace_id,),
                ).fetchall()
            skills = [self._row_to_skill(r) for r in rows]
        else:
            with self._lock:
                data = self._load_json_map(self.skills_path)
            skills = sorted(data.values(), key=lambda s: str(s.get("updated_at") or ""), reverse=True)
        return [enrich_skill(s, current_rig_fingerprint=current_rig_fingerprint) for s in skills]

    def get_skill(self, skill_id: str, *, current_rig_fingerprint: str | None = None) -> dict[str, Any]:
        sid = validate_item_id(skill_id, "skill_id")
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "SELECT * FROM library.skill WHERE skill_id=%s AND workspace_id=%s",
                    (sid, self.workspace_id),
                ).fetchone()
            if row is None:
                raise LibraryNotFound(f"skill {sid!r} not found")
            skill = self._row_to_skill(row)
        else:
            with self._lock:
                data = self._load_json_map(self.skills_path)
                if sid not in data:
                    raise LibraryNotFound(f"skill {sid!r} not found")
                skill = dict(data[sid])
        return enrich_skill(skill, current_rig_fingerprint=current_rig_fingerprint)

    def create_skill(
        self,
        *,
        name: str,
        spec: Mapping[str, Any],
        description: str = "",
        tags: Sequence[str] = (),
        source_exec_id: str | None = None,
        arm_id: str = "b601",
        thumbnail_bytes: bytes | None = None,
        thumbnail_sha: str | None = None,
        skill_id: str | None = None,
        current_rig_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        clean_name = require_non_empty_str(name, "name").strip()[:80]
        clean_desc = str(description or "").strip()[:400]
        clean_tags = [str(t).strip()[:32] for t in (tags or ()) if str(t).strip()][:12]
        norm_spec = normalize_skill_spec(spec)
        sid = validate_item_id(skill_id, "skill_id") if skill_id else slugify_id(clean_name, prefix="skill")
        now = utc_now()

        thumb_sha = thumbnail_sha
        if thumbnail_bytes:
            if self.pg_store is not None:
                thumb_sha = self.pg_store.put_blob(thumbnail_bytes, kind="still")
            else:
                import hashlib
                thumb_sha = hashlib.sha256(thumbnail_bytes).hexdigest()
                atomic_write_bytes(self.thumbs_dir / f"{sid}.jpg", thumbnail_bytes)

        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "INSERT INTO library.skill(skill_id, workspace_id, arm_id, name, description, tags, "
                    "source_exec_id, spec, thumbnail_sha) "
                    "VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s) RETURNING *",
                    (
                        sid, self.workspace_id, str(arm_id or "b601"), clean_name, clean_desc,
                        json.dumps(clean_tags), source_exec_id, json.dumps(norm_spec), thumb_sha,
                    ),
                ).fetchone()
            skill = self._row_to_skill(row)
        else:
            skill = {
                "skill_id": sid,
                "workspace_id": self.workspace_id,
                "arm_id": str(arm_id or "b601"),
                "name": clean_name,
                "description": clean_desc,
                "tags": clean_tags,
                "source_exec_id": source_exec_id,
                "spec": norm_spec,
                "thumbnail_sha": thumb_sha,
                "run_count": 0,
                "success_count": 0,
                "created_at": now,
                "updated_at": now,
                "last_run_at": None,
            }
            with self._lock:
                data = self._load_json_map(self.skills_path)
                if sid in data:
                    raise LibraryError(f"skill {sid!r} already exists")
                data[sid] = skill
                self._save_json_map(self.skills_path, data)
        return enrich_skill(skill, current_rig_fingerprint=current_rig_fingerprint)

    def update_skill(
        self,
        skill_id: str,
        patch: Mapping[str, Any],
        *,
        current_rig_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        sid = validate_item_id(skill_id, "skill_id")
        existing = self.get_skill(sid)
        name = require_non_empty_str(patch["name"], "name").strip()[:80] if "name" in patch else existing["name"]
        desc = str(patch["description"] or "").strip()[:400] if "description" in patch else existing["description"]
        tags = (
            [str(t).strip()[:32] for t in (patch["tags"] or ()) if str(t).strip()][:12]
            if "tags" in patch else existing["tags"]
        )
        spec = normalize_skill_spec(patch["spec"]) if "spec" in patch else existing["spec"]
        now = utc_now()

        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "UPDATE library.skill SET name=%s, description=%s, tags=%s::jsonb, "
                    "spec=%s::jsonb, updated_at=now() WHERE skill_id=%s AND workspace_id=%s RETURNING *",
                    (name, desc, json.dumps(tags), json.dumps(spec), sid, self.workspace_id),
                ).fetchone()
            if row is None:
                raise LibraryNotFound(f"skill {sid!r} not found")
            skill = self._row_to_skill(row)
        else:
            with self._lock:
                data = self._load_json_map(self.skills_path)
                if sid not in data:
                    raise LibraryNotFound(f"skill {sid!r} not found")
                skill = dict(data[sid])
                skill.update({"name": name, "description": desc, "tags": tags, "spec": spec, "updated_at": now})
                data[sid] = skill
                self._save_json_map(self.skills_path, data)
        return enrich_skill(skill, current_rig_fingerprint=current_rig_fingerprint)

    def delete_skill(self, skill_id: str) -> None:
        sid = validate_item_id(skill_id, "skill_id")
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "DELETE FROM library.skill WHERE skill_id=%s AND workspace_id=%s RETURNING skill_id",
                    (sid, self.workspace_id),
                ).fetchone()
            if row is None:
                raise LibraryNotFound(f"skill {sid!r} not found")
        else:
            with self._lock:
                data = self._load_json_map(self.skills_path)
                if sid not in data:
                    raise LibraryNotFound(f"skill {sid!r} not found")
                del data[sid]
                self._save_json_map(self.skills_path, data)
            thumb = self.thumbs_dir / f"{sid}.jpg"
            if thumb.is_file():
                try:
                    thumb.unlink()
                except OSError:
                    pass

    def read_skill_thumbnail(self, skill_id: str) -> bytes | None:
        skill = self.get_skill(skill_id)
        sha = skill.get("thumbnail_sha")
        if not sha:
            return None
        if self.pg_store is not None:
            try:
                return self.pg_store.get_blob(sha)
            except KeyError:
                return None
        thumb = self.thumbs_dir / f"{skill['skill_id']}.jpg"
        return thumb.read_bytes() if thumb.is_file() else None

    def record_skill_run(self, skill_id: str, *, ok: bool) -> None:
        sid = validate_item_id(skill_id, "skill_id")
        inc_ok = 1 if ok else 0
        now = utc_now()
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                c.execute(
                    "UPDATE library.skill SET run_count = run_count + 1, "
                    "success_count = success_count + %s, last_run_at = now(), updated_at = now() "
                    "WHERE skill_id=%s AND workspace_id=%s",
                    (inc_ok, sid, self.workspace_id),
                )
        else:
            with self._lock:
                data = self._load_json_map(self.skills_path)
                if sid in data:
                    data[sid]["run_count"] = int(data[sid].get("run_count") or 0) + 1
                    data[sid]["success_count"] = int(data[sid].get("success_count") or 0) + inc_ok
                    data[sid]["last_run_at"] = now
                    data[sid]["updated_at"] = now
                    self._save_json_map(self.skills_path, data)

    # -- tasks CRUD ------------------------------------------------------- #
    def list_tasks(self) -> list[dict[str, Any]]:
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                rows = c.execute(
                    "SELECT * FROM library.task WHERE workspace_id=%s ORDER BY updated_at DESC",
                    (self.workspace_id,),
                ).fetchall()
            return [self._row_to_task(r) for r in rows]
        with self._lock:
            data = self._load_json_map(self.tasks_path)
        return sorted(data.values(), key=lambda t: str(t.get("updated_at") or ""), reverse=True)

    def get_task(self, task_id: str) -> dict[str, Any]:
        tid = validate_item_id(task_id, "task_id")
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "SELECT * FROM library.task WHERE task_id=%s AND workspace_id=%s",
                    (tid, self.workspace_id),
                ).fetchone()
            if row is None:
                raise LibraryNotFound(f"task {tid!r} not found")
            return self._row_to_task(row)
        with self._lock:
            data = self._load_json_map(self.tasks_path)
            if tid not in data:
                raise LibraryNotFound(f"task {tid!r} not found")
            return dict(data[tid])

    def _validate_task_skill_refs(self, steps: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        resolved: dict[str, dict[str, Any]] = {}
        for step in steps:
            sid = str(step["skill_id"])
            if sid not in resolved:
                resolved[sid] = self.get_skill(sid)
        return resolved

    def create_task(
        self,
        *,
        name: str,
        steps: Sequence[Mapping[str, Any]],
        description: str = "",
        mode: str = "sequential",
        stop_on_error: bool = True,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = require_non_empty_str(name, "name").strip()[:80]
        clean_desc = str(description or "").strip()[:400]
        clean_mode = str(mode or "sequential").strip().lower()
        if clean_mode not in VALID_TASK_MODES:
            raise LibraryError(f"mode must be one of {sorted(VALID_TASK_MODES)}, got {clean_mode!r}")
        stop_err = require_bool(stop_on_error, "stop_on_error")
        norm_steps = normalize_task_steps(steps)
        skills_map = self._validate_task_skill_refs(norm_steps)
        if clean_mode == "chained":
            # Validate upfront that chained mode can actually fuse these skills!
            fuse_task_skills(skills_map, norm_steps)
        tid = validate_item_id(task_id, "task_id") if task_id else slugify_id(clean_name, prefix="task")
        now = utc_now()

        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "INSERT INTO library.task(task_id, workspace_id, name, description, mode, stop_on_error, steps) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb) RETURNING *",
                    (tid, self.workspace_id, clean_name, clean_desc, clean_mode, stop_err, json.dumps(norm_steps)),
                ).fetchone()
            return self._row_to_task(row)
        task = {
            "task_id": tid,
            "workspace_id": self.workspace_id,
            "name": clean_name,
            "description": clean_desc,
            "mode": clean_mode,
            "stop_on_error": stop_err,
            "steps": norm_steps,
            "run_count": 0,
            "success_count": 0,
            "created_at": now,
            "updated_at": now,
            "last_run_at": None,
        }
        with self._lock:
            data = self._load_json_map(self.tasks_path)
            if tid in data:
                raise LibraryError(f"task {tid!r} already exists")
            data[tid] = task
            self._save_json_map(self.tasks_path, data)
        return task

    def update_task(self, task_id: str, patch: Mapping[str, Any]) -> dict[str, Any]:
        tid = validate_item_id(task_id, "task_id")
        existing = self.get_task(tid)
        name = require_non_empty_str(patch["name"], "name").strip()[:80] if "name" in patch else existing["name"]
        desc = str(patch["description"] or "").strip()[:400] if "description" in patch else existing["description"]
        mode = str(patch.get("mode", existing["mode"])).strip().lower()
        if mode not in VALID_TASK_MODES:
            raise LibraryError(f"mode must be one of {sorted(VALID_TASK_MODES)}, got {mode!r}")
        stop_err = (
            require_bool(patch["stop_on_error"], "stop_on_error")
            if "stop_on_error" in patch else existing["stop_on_error"]
        )
        steps = normalize_task_steps(patch["steps"]) if "steps" in patch else existing["steps"]
        skills_map = self._validate_task_skill_refs(steps)
        if mode == "chained":
            fuse_task_skills(skills_map, steps)
        now = utc_now()

        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "UPDATE library.task SET name=%s, description=%s, mode=%s, stop_on_error=%s, "
                    "steps=%s::jsonb, updated_at=now() WHERE task_id=%s AND workspace_id=%s RETURNING *",
                    (name, desc, mode, stop_err, json.dumps(steps), tid, self.workspace_id),
                ).fetchone()
            if row is None:
                raise LibraryNotFound(f"task {tid!r} not found")
            return self._row_to_task(row)
        with self._lock:
            data = self._load_json_map(self.tasks_path)
            if tid not in data:
                raise LibraryNotFound(f"task {tid!r} not found")
            task = dict(data[tid])
            task.update({
                "name": name, "description": desc, "mode": mode,
                "stop_on_error": stop_err, "steps": steps, "updated_at": now,
            })
            data[tid] = task
            self._save_json_map(self.tasks_path, data)
            return task

    def delete_task(self, task_id: str) -> None:
        tid = validate_item_id(task_id, "task_id")
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                row = c.execute(
                    "DELETE FROM library.task WHERE task_id=%s AND workspace_id=%s RETURNING task_id",
                    (tid, self.workspace_id),
                ).fetchone()
            if row is None:
                raise LibraryNotFound(f"task {tid!r} not found")
        else:
            with self._lock:
                data = self._load_json_map(self.tasks_path)
                if tid not in data:
                    raise LibraryNotFound(f"task {tid!r} not found")
                del data[tid]
                self._save_json_map(self.tasks_path, data)

    def record_task_run(self, task_id: str, *, ok: bool) -> None:
        tid = validate_item_id(task_id, "task_id")
        inc_ok = 1 if ok else 0
        now = utc_now()
        if self.pg_store is not None:
            with self.pg_store.conn() as c:
                c.execute(
                    "UPDATE library.task SET run_count = run_count + 1, "
                    "success_count = success_count + %s, last_run_at = now(), updated_at = now() "
                    "WHERE task_id=%s AND workspace_id=%s",
                    (inc_ok, tid, self.workspace_id),
                )
        else:
            with self._lock:
                data = self._load_json_map(self.tasks_path)
                if tid in data:
                    data[tid]["run_count"] = int(data[tid].get("run_count") or 0) + 1
                    data[tid]["success_count"] = int(data[tid].get("success_count") or 0) + inc_ok
                    data[tid]["last_run_at"] = now
                    data[tid]["updated_at"] = now
                    self._save_json_map(self.tasks_path, data)

    def resolve_by_id_or_name(self, kind: str, id_or_name: str, *, current_rig_fingerprint: str | None = None) -> dict[str, Any]:
        """Find a skill or task by exact id or case-insensitive name (for agent tools)."""
        needle = require_non_empty_str(id_or_name, "id_or_name").strip()
        if kind == "skill":
            try:
                return self.get_skill(needle, current_rig_fingerprint=current_rig_fingerprint)
            except (LibraryError, LibraryNotFound):
                pass
            low = needle.lower()
            for item in self.list_skills(current_rig_fingerprint=current_rig_fingerprint):
                if item["name"].strip().lower() == low:
                    return item
            raise LibraryNotFound(f"no saved skill matches {needle!r}")
        if kind == "task":
            try:
                return self.get_task(needle)
            except (LibraryError, LibraryNotFound):
                pass
            low = needle.lower()
            for item in self.list_tasks():
                if item["name"].strip().lower() == low:
                    return item
            raise LibraryNotFound(f"no saved task matches {needle!r}")
        raise LibraryError(f"kind must be 'skill' or 'task', got {kind!r}")
