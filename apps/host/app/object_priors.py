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

    raw_emb = body.get("embedding")
    embedding: list[float] | None = None
    if raw_emb is not None:
        if not isinstance(raw_emb, list) or len(raw_emb) != 768:
            raise ValueError("'embedding' must be a list of 768 finite numbers")
        embedding = []
        for x in raw_emb:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise ValueError("'embedding' must contain only finite numbers")
            embedding.append(float(x))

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
        "closure_type": closure,
        "payload_class": payload_class,
        "last_verdict": str(body.get("last_verdict") or "")[:80] or None,
        "last_plan_id": str(body.get("last_plan_id") or "")[:64] or None,
        "meta": meta,
    }
    if embedding is not None:
        out["embedding"] = embedding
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
                        "sample_count, last_plan_id, meta, updated_at, closure_type, payload_class "
                        "FROM world.object_priors WHERE workspace_id = %s "
                        "ORDER BY updated_at DESC LIMIT %s",
                        (self.workspace_id, lim),
                    ).fetchall()
                out = []
                for r in rows:
                    if isinstance(r, dict):
                        out.append(self._row_to_dict(r))
                    else:
                        d = self._row_to_dict(r[:14])
                        if len(r) > 14 and r[14] is not None:
                            d["closure_type"] = r[14]
                        if len(r) > 15 and r[15] is not None:
                            d["payload_class"] = r[15]
                        out.append(d)
                return out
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
        embedding: list[float] | None = None,
        max_cosine_dist: float = 0.25,
    ) -> dict | None:
        key = normalize_object_key(object_key) if object_key else None
        diam = _opt_finite(cap_diameter_mm, "cap_diameter_mm", 5.0, 120.0) if cap_diameter_mm is not None else None
        tol = max(0.5, min(25.0, float(tolerance_mm)))
        emb_lit = None
        if embedding is not None:
            if not isinstance(embedding, list) or len(embedding) != 768:
                raise ValueError("'embedding' must be a list of 768 finite numbers")
            emb_lit = "[" + ",".join(f"{float(v):.6f}" for v in embedding) + "]"

        if self.pg_store is not None:
            try:
                if hasattr(self.pg_store, "lookup_object_prior"):
                    found = self.pg_store.lookup_object_prior(
                        self.workspace_id,
                        object_key=key,
                        cap_diameter_mm=diam,
                        tolerance_mm=tol,
                        embedding=embedding,
                        max_cosine_dist=max_cosine_dist,
                    )
                    if found is not None:
                        return self._row_to_dict(found)
                    return None
                with self._pg_conn() as conn:
                    row = conn.execute(
                        "SELECT world.lookup_object_prior(%s, %s, %s, %s, %s::vector, %s) AS res",
                        (self.workspace_id, key, diam, tol, emb_lit, float(max_cosine_dist)),
                    ).fetchone()
                val = row["res"] if isinstance(row, dict) else (row[0] if row else None)
                return self._row_to_dict(val) if isinstance(val, dict) else None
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
                if hasattr(self.pg_store, "upsert_object_prior"):
                    res = self.pg_store.upsert_object_prior(self.workspace_id, fields)
                    if isinstance(res, dict):
                        return self._row_to_dict(res)
                with self._pg_conn() as conn:
                    row = conn.execute(
                        "SELECT world.upsert_object_prior(%s, %s::jsonb) AS res",
                        (self.workspace_id, json.dumps(fields)),
                    ).fetchone()
                val = row["res"] if isinstance(row, dict) else (row[0] if row else None)
                if isinstance(val, dict):
                    return self._row_to_dict(val)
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
