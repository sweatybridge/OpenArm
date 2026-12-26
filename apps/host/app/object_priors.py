#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable physical object priors discovered by experimental probes.

Stores calibrated manipulation parameters (uncap turns, breakaway torque,
apparent stiffness, recommended gripper force profile, cap diameter) in
Postgres (`world.object_priors`) when configured, with a clean JSON file
fallback for offline/selftest mode.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path

VALID_FORCE_PROFILES = ("gentle", "standard", "firm")
VALID_CLOSURE_TYPES = ("screw", "snap", "flip", "cork", "none", "unknown")
VALID_PAYLOAD_CLASSES = ("light", "moderate", "heavy_or_stuck")
_KEY_RE = re.compile(r"[^a-z0-9._-]+")


def normalize_object_key(raw: str) -> str:
    slug = _KEY_RE.sub("-", str(raw or "").strip().lower()).strip("-")
    if not slug:
        raise ValueError("object_key must contain at least one alphanumeric character")
    return slug[:80]


def _opt_finite(val, name: str, lo: float, hi: float) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"'{name}' must be a finite number")
    f = float(val)
    if not math.isfinite(f) or not (lo <= f <= hi):
        raise ValueError(f"'{name}' must be in [{lo}, {hi}] (got {val!r})")
    return f


def validate_prior_fields(body: dict) -> dict:
    """Validate and normalize prior fields fail-closed."""
    if not isinstance(body, dict):
        raise ValueError("prior body must be a JSON object")
    raw_key = body.get("object_key")
    diam = _opt_finite(body.get("cap_diameter_mm"), "cap_diameter_mm", 5.0, 120.0)
    if raw_key:
        key = normalize_object_key(str(raw_key))
    elif diam is not None:
        key = normalize_object_key(f"cap-{int(round(diam))}mm")
    else:
        raise ValueError("either 'object_key' or 'cap_diameter_mm' is required")

    prof = body.get("recommended_force_profile")
    if prof is not None:
        prof = str(prof).strip().lower()
        if prof not in VALID_FORCE_PROFILES:
            raise ValueError(
                f"'recommended_force_profile' must be one of {', '.join(VALID_FORCE_PROFILES)}"
            )

    closure = body.get("closure_type")
    if closure is not None:
        closure = str(closure).strip().lower()
        if closure not in VALID_CLOSURE_TYPES:
            raise ValueError(
                f"'closure_type' must be one of {', '.join(VALID_CLOSURE_TYPES)}"
            )

    payload_class = body.get("payload_class")
    if payload_class is not None:
        payload_class = str(payload_class).strip().lower()
        if payload_class not in VALID_PAYLOAD_CLASSES:
            raise ValueError(
                f"'payload_class' must be one of {', '.join(VALID_PAYLOAD_CLASSES)}"
            )

    meta = dict(body.get("meta")) if isinstance(body.get("meta"), dict) else {}
    if closure is not None:
        meta["closure_type"] = closure
    if payload_class is not None:
        meta["payload_class"] = payload_class

    out = {
        "object_key": key,
        "label": str(body.get("label") or key)[:120],
        "cap_diameter_mm": diam,
        "stiffness_nm_per_rad": _opt_finite(body.get("stiffness_nm_per_rad"), "stiffness_nm_per_rad", 0.0, 500.0),
        "recommended_force_profile": prof,
        "recommended_max_torque_nm": _opt_finite(body.get("recommended_max_torque_nm"), "recommended_max_torque_nm", 0.5, 6.0),
        "uncap_turns": _opt_finite(body.get("uncap_turns"), "uncap_turns", 0.05, 10.0),
        "uncap_step_deg": _opt_finite(body.get("uncap_step_deg"), "uncap_step_deg", 15.0, 180.0),
        "breakaway_tq6_nm": _opt_finite(body.get("breakaway_tq6_nm"), "breakaway_tq6_nm", 0.0, 20.0),
        "pitch_mm_per_rev": _opt_finite(body.get("pitch_mm_per_rev"), "pitch_mm_per_rev", 0.0, 10.0),
        "last_plan_id": str(body.get("last_plan_id") or "")[:64] or None,
        "meta": meta,
    }
    return out


class ObjectPriorStore:
    """Postgres-backed (`world.object_priors`) or JSON-file-backed object prior store."""

    def __init__(self, fallback_path: Path, *, pg_store=None, workspace_id: str = "default"):
        self.fallback_path = Path(fallback_path)
        self.pg_store = pg_store
        self.workspace_id = str(workspace_id or "default")

    def _pg_conn(self):
        fn = getattr(self.pg_store, "conn", None) or getattr(self.pg_store, "connect", None)
        if fn is None:
            raise AttributeError("pg_store has neither .conn() nor .connect()")
        return fn()

    def _read_file(self) -> dict[str, dict]:
        if not self.fallback_path.is_file():
            return {}
        try:
            doc = json.loads(self.fallback_path.read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_file(self, data: dict[str, dict]) -> None:
        self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.fallback_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.fallback_path)

    @staticmethod
    def _row_to_dict(row) -> dict:
        if isinstance(row, dict):
            d = dict(row)
        else:
            cols = (
                "object_key", "label", "cap_diameter_mm", "stiffness_nm_per_rad",
                "recommended_force_profile", "recommended_max_torque_nm",
                "uncap_turns", "uncap_step_deg", "breakaway_tq6_nm",
                "pitch_mm_per_rev", "sample_count", "last_plan_id", "meta", "updated_at",
            )
            d = dict(zip(cols, row))
        if d.get("updated_at") is not None and not isinstance(d["updated_at"], str):
            d["updated_at"] = d["updated_at"].isoformat()
        meta = d.get("meta") if isinstance(d.get("meta"), dict) else {}
        if meta.get("closure_type") is not None:
            d["closure_type"] = meta["closure_type"]
        if meta.get("payload_class") is not None:
            d["payload_class"] = meta["payload_class"]
        return d

    def list_priors(self, limit: int = 50) -> list[dict]:
        lim = max(1, min(200, int(limit)))
        if self.pg_store is not None:
            try:
                with self._pg_conn() as conn:
                    rows = conn.execute(
                        "SELECT object_key, label, cap_diameter_mm, stiffness_nm_per_rad, "
                        "recommended_force_profile, recommended_max_torque_nm, "
                        "uncap_turns, uncap_step_deg, breakaway_tq6_nm, pitch_mm_per_rev, "
                        "sample_count, last_plan_id, meta, updated_at "
                        "FROM world.object_priors WHERE workspace_id = %s "
                        "ORDER BY updated_at DESC LIMIT %s",
                        (self.workspace_id, lim),
                    ).fetchall()
                return [self._row_to_dict(r) for r in rows]
            except Exception as exc:  # noqa: BLE001
                logging.warning("PG object_priors list failed, falling back to file: %s", exc)
        items = [self._row_to_dict(v) for v in self._read_file().values()]
        items.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
        return items[:lim]

    def lookup(
        self,
        *,
        object_key: str | None = None,
        cap_diameter_mm: float | None = None,
        tolerance_mm: float = 4.0,
    ) -> dict | None:
        key = normalize_object_key(object_key) if object_key else None
        diam = _opt_finite(cap_diameter_mm, "cap_diameter_mm", 5.0, 120.0) if cap_diameter_mm is not None else None
        tol = max(0.5, min(25.0, float(tolerance_mm)))

        if self.pg_store is not None:
            try:
                with self._pg_conn() as conn:
                    if key:
                        row = conn.execute(
                            "SELECT object_key, label, cap_diameter_mm, stiffness_nm_per_rad, "
                            "recommended_force_profile, recommended_max_torque_nm, "
                            "uncap_turns, uncap_step_deg, breakaway_tq6_nm, pitch_mm_per_rev, "
                            "sample_count, last_plan_id, meta, updated_at "
                            "FROM world.object_priors WHERE workspace_id = %s AND object_key = %s",
                            (self.workspace_id, key),
                        ).fetchone()
                        if row is not None:
                            out = self._row_to_dict(row)
                            out["match_kind"] = "exact_key"
                            return out
                    if diam is not None:
                        row = conn.execute(
                            "SELECT object_key, label, cap_diameter_mm, stiffness_nm_per_rad, "
                            "recommended_force_profile, recommended_max_torque_nm, "
                            "uncap_turns, uncap_step_deg, breakaway_tq6_nm, pitch_mm_per_rev, "
                            "sample_count, last_plan_id, meta, updated_at "
                            "FROM world.object_priors "
                            "WHERE workspace_id = %s AND cap_diameter_mm IS NOT NULL "
                            "  AND abs(cap_diameter_mm - %s) <= %s "
                            "ORDER BY abs(cap_diameter_mm - %s) ASC, updated_at DESC LIMIT 1",
                            (self.workspace_id, diam, tol, diam),
                        ).fetchone()
                        if row is not None:
                            out = self._row_to_dict(row)
                            out["match_kind"] = "diameter_mm"
                            return out
                return None
            except Exception as exc:  # noqa: BLE001
                logging.warning("PG object_priors lookup failed, falling back to file: %s", exc)

        data = self._read_file()
        if key and key in data:
            out = self._row_to_dict(data[key])
            out["match_kind"] = "exact_key"
            return out
        if diam is not None:
            best = None
            best_diff = tol + 1.0
            for item in data.values():
                d = item.get("cap_diameter_mm")
                if d is None:
                    continue
                diff = abs(float(d) - diam)
                if diff <= tol and diff < best_diff:
                    best = item
                    best_diff = diff
            if best is not None:
                out = self._row_to_dict(best)
                out["match_kind"] = "diameter_mm"
                return out
        return None

    def upsert(self, body: dict) -> dict:
        fields = validate_prior_fields(body)
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if self.pg_store is not None:
            try:
                with self._pg_conn() as conn:
                    row = conn.execute(
                        "INSERT INTO world.object_priors ("
                        "  workspace_id, object_key, label, cap_diameter_mm, stiffness_nm_per_rad, "
                        "  recommended_force_profile, recommended_max_torque_nm, "
                        "  uncap_turns, uncap_step_deg, breakaway_tq6_nm, pitch_mm_per_rev, "
                        "  sample_count, last_plan_id, meta, updated_at"
                        ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 1, %s, %s::jsonb, now()) "
                        "ON CONFLICT (workspace_id, object_key) DO UPDATE SET "
                        "  label = COALESCE(NULLIF(EXCLUDED.label, ''), world.object_priors.label), "
                        "  cap_diameter_mm = COALESCE(EXCLUDED.cap_diameter_mm, world.object_priors.cap_diameter_mm), "
                        "  stiffness_nm_per_rad = COALESCE(EXCLUDED.stiffness_nm_per_rad, world.object_priors.stiffness_nm_per_rad), "
                        "  recommended_force_profile = COALESCE(EXCLUDED.recommended_force_profile, world.object_priors.recommended_force_profile), "
                        "  recommended_max_torque_nm = COALESCE(EXCLUDED.recommended_max_torque_nm, world.object_priors.recommended_max_torque_nm), "
                        "  uncap_turns = COALESCE(EXCLUDED.uncap_turns, world.object_priors.uncap_turns), "
                        "  uncap_step_deg = COALESCE(EXCLUDED.uncap_step_deg, world.object_priors.uncap_step_deg), "
                        "  breakaway_tq6_nm = COALESCE(EXCLUDED.breakaway_tq6_nm, world.object_priors.breakaway_tq6_nm), "
                        "  pitch_mm_per_rev = COALESCE(EXCLUDED.pitch_mm_per_rev, world.object_priors.pitch_mm_per_rev), "
                        "  sample_count = world.object_priors.sample_count + 1, "
                        "  last_plan_id = COALESCE(EXCLUDED.last_plan_id, world.object_priors.last_plan_id), "
                        "  meta = world.object_priors.meta || EXCLUDED.meta, "
                        "  updated_at = now() "
                        "RETURNING object_key, label, cap_diameter_mm, stiffness_nm_per_rad, "
                        "  recommended_force_profile, recommended_max_torque_nm, "
                        "  uncap_turns, uncap_step_deg, breakaway_tq6_nm, pitch_mm_per_rev, "
                        "  sample_count, last_plan_id, meta, updated_at",
                        (
                            self.workspace_id,
                            fields["object_key"],
                            fields["label"],
                            fields["cap_diameter_mm"],
                            fields["stiffness_nm_per_rad"],
                            fields["recommended_force_profile"],
                            fields["recommended_max_torque_nm"],
                            fields["uncap_turns"],
                            fields["uncap_step_deg"],
                            fields["breakaway_tq6_nm"],
                            fields["pitch_mm_per_rev"],
                            fields["last_plan_id"],
                            json.dumps(fields["meta"]),
                        ),
                    ).fetchone()
                if row is not None:
                    return self._row_to_dict(row)
            except Exception as exc:  # noqa: BLE001
                logging.warning("PG object_priors upsert failed, falling back to file: %s", exc)

        data = self._read_file()
        existing = data.get(fields["object_key"]) or {}
        merged = dict(existing)
        for k, v in fields.items():
            if k == "meta":
                m = dict(existing.get("meta") or {})
                m.update(v or {})
                merged["meta"] = m
            elif v is not None and (k != "label" or v):
                merged[k] = v
            else:
                merged.setdefault(k, None)
        merged["sample_count"] = int(existing.get("sample_count") or 0) + 1
        merged["updated_at"] = now_iso
        data[fields["object_key"]] = merged
        self._write_file(data)
        return self._row_to_dict(merged)
