"""Learning, telemetry, oracle, sag map, probe eval, and pgvector similarity repository."""
from __future__ import annotations

import json
import math


class LearningRepo:
    # -- telemetry & probe evaluation ----------------------------------- #
    def record_telemetry(self, exec_id: str, plan_id: str, arm_id: str, data: bytes,
                         kp_key: str, summary=None) -> str:
        """Item 5: atomic blob + telemetry row in 1 SQL call."""
        return self.scalar(
            "SELECT telemetry_record(%s, %s, %s, %s, %s, %s::jsonb)",
            (exec_id, plan_id, arm_id, data, kp_key, json.dumps(summary or {})),
        )

    def read_telemetry_doc(self, exec_id: str):
        with self.conn() as c:
            row = c.execute(
                "SELECT t.blob_sha, b.bytes FROM evidence.telemetry t JOIN evidence.blob b ON b.sha256=t.blob_sha "
                "WHERE t.exec_id=%s", (exec_id,)).fetchone()
        if not row:
            return None
        return json.loads(self._verify_blob(row["blob_sha"], bytes(row["bytes"])))

    def record_probe_telemetry(
        self,
        workspace_id: str,
        exec_id: str,
        plan_id: str,
        arm_id: str,
        data: bytes,
        kp_key: str,
        *,
        aborted: bool = False,
        so101_baseline: list[float] | None = None,
        so101_samples: list[dict] | None = None,
        thresholds: dict | None = None,
    ) -> dict:
        """Atomic telemetry persist + Rust pgrx grasp/probe eval + probe_observation insert."""
        return self.scalar(
            "SELECT evidence.record_probe_telemetry("
            "%s, %s, %s, %s, %s, %s, %s, %s::float8[], %s::jsonb, %s::jsonb)",
            (
                workspace_id,
                exec_id,
                plan_id,
                arm_id,
                data,
                kp_key,
                bool(aborted),
                so101_baseline,
                json.dumps(so101_samples) if so101_samples is not None else None,
                json.dumps(thresholds) if thresholds is not None else None,
            ),
        )

    def regrade_probe_observations(
        self,
        workspace_id: str = "default",
        *,
        probe_kind: str | None = None,
        thresholds: dict | None = None,
        limit: int = 200,
    ) -> list[dict]:
        """Retroactively re-evaluate historical B601 telemetry rows with custom thresholds."""
        with self.conn() as c:
            rows = c.execute(
                "SELECT plan_id, exec_id, probe_kind, verdict, probe_result "
                "FROM evidence.regrade_probe_observations(%s, %s, %s::jsonb, %s)",
                (
                    workspace_id,
                    probe_kind,
                    json.dumps(thresholds) if thresholds is not None else None,
                    int(limit),
                ),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_probe_routing_run(
        self,
        workspace_id: str,
        *,
        model: str,
        mode: str,
        git_sha: str | None,
        llm_host: str | None,
        duration_s: float,
        cases: list[dict],
        meta: dict | None = None,
    ) -> dict:
        """Persist one probe-routing eval run and all per-scenario case results."""
        return self.scalar(
            "SELECT eval.record_probe_routing_run(%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)",
            (
                workspace_id,
                model,
                mode,
                git_sha,
                llm_host,
                float(duration_s),
                json.dumps(cases),
                json.dumps(meta or {}),
            ),
        )

    # -- sag maps ------------------------------------------------------- #
    def upsert_sag_map(self, arm_id: str, map_doc: dict) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO learning.sag_map(arm_id, rig_fingerprint, kp_key, zeros_key, "
                "with_tau, dynamics_key, per_motor, samples, rms_mrad, validated_mm, envelope, status) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'active') "
                "ON CONFLICT (arm_id, rig_fingerprint, kp_key, zeros_key, with_tau, dynamics_key) WHERE status = 'active' "
                "DO UPDATE SET per_motor=EXCLUDED.per_motor, samples=EXCLUDED.samples, "
                "rms_mrad=EXCLUDED.rms_mrad, validated_mm=EXCLUDED.validated_mm, "
                "envelope=EXCLUDED.envelope, created_at=now()",
                (arm_id, map_doc.get("rig_fingerprint", ""), map_doc.get("kp_key", "default"),
                 map_doc.get("zeros_key", "none"), bool(map_doc.get("with_tau", False)),
                 str(map_doc.get("dynamics_key") or "legacy"),
                 json.dumps(map_doc.get("per_motor", {})),
                 map_doc.get("samples", 0), map_doc.get("rms_mrad"), map_doc.get("validated_mm"),
                 json.dumps(map_doc.get("envelope", {}))),
            )

    def fit_sag_map_from_corpus(self, arm_id: str, rig_fingerprint: str,
                                kp_spec: str = "50,2:150,3:150",
                                zeros_key: str = "none", min_holds: int | None = None) -> dict:
        """Item 3: aggregate holds + Rust fit + upsert sag_map in 1 SQL round trip."""
        return self.scalar(
            "SELECT sag_fit_and_save(%s, %s, %s, %s, %s)",
            (arm_id, rig_fingerprint, kp_spec, zeros_key, min_holds),
        )

    def read_sag_map_doc(self, arm_id: str, rig_fingerprint: str | None = None):
        with self.conn() as c:
            row = c.execute(
                "SELECT rig_fingerprint, kp_key, zeros_key, with_tau, dynamics_key, per_motor, samples, "
                "rms_mrad, validated_mm, envelope FROM learning.sag_map "
                "WHERE arm_id=%s AND status='active' "
                "ORDER BY (rig_fingerprint = COALESCE(%s, '')) DESC, created_at DESC LIMIT 1",
                (arm_id, rig_fingerprint)).fetchone()
        if row is None:
            return None
        return {"rig_fingerprint": row["rig_fingerprint"], "kp_key": row["kp_key"],
                "zeros_key": row["zeros_key"], "with_tau": bool(row["with_tau"]),
                "dynamics_key": row["dynamics_key"], "per_motor": row["per_motor"],
                "samples": row["samples"], "rms_mrad": row["rms_mrad"],
                "validated_mm": row["validated_mm"], "envelope": row["envelope"]}

    # -- oracle, accuracy & monitor state ------------------------------- #
    def oracle_compute(self, urdf: str, waypoints, samples, targets, detections,
                       K_flat: list[float], dist_flat: list[float], T_flat: list[float],
                       tip_flat: list[float], kp_spec: str, doc_extra: dict,
                       arm_id: str = "b601") -> dict:
        return self.scalar(
            "SELECT oracle_compute(%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,"
            "%s,%s,%s,%s,%s,%s::jsonb,%s)",
            (urdf, json.dumps(waypoints), json.dumps(samples),
             json.dumps(targets), json.dumps(detections),
             K_flat, dist_flat, T_flat, tip_flat, kp_spec, json.dumps(doc_extra), arm_id),
        )

    def record_oracle(self, plan_id: str, arm_id: str, doc: dict,
                      rig_fingerprint=None, exec_id=None) -> int:
        """Item 6: atomic oracle verdict + accuracy fold + monitor_observe in 1 SQL call."""
        return int(self.scalar(
            "SELECT oracle_record(%s, %s, %s::jsonb, %s, %s)",
            (plan_id, arm_id, json.dumps(doc), rig_fingerprint, exec_id),
        ))

    def read_accuracy_map(self, arm_id: str, rig_fingerprint: str) -> dict:
        with self.conn() as c:
            rows = c.execute(
                "SELECT cell_key, predicted_mm, measured_mm, n, n_good, validated_at "
                "FROM learning.accuracy_cell WHERE arm_id=%s AND rig_fingerprint=%s",
                (arm_id, rig_fingerprint)).fetchall()
        cells = {}
        for r in rows:
            cells[r["cell_key"]] = {
                "predicted_mm": r["predicted_mm"], "measured_mm": r["measured_mm"],
                "n": r["n"], "n_good": r["n_good"],
                "validated_at": r["validated_at"].isoformat() if r["validated_at"] else None,
            }
        return {"version": 1, "cells": cells}

    def set_monitor_state(self, arm_id: str, ewma_pixel_error_mm=None, ewma_tag_rms_px=None, last_doc=None) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO learning.monitor_state(arm_id, ewma_pixel_error_mm, ewma_tag_rms_px, last_doc, updated_at) "
                "VALUES (%s,%s,%s,%s,now()) ON CONFLICT (arm_id) DO UPDATE SET "
                "ewma_pixel_error_mm=EXCLUDED.ewma_pixel_error_mm, ewma_tag_rms_px=EXCLUDED.ewma_tag_rms_px, "
                "last_doc=EXCLUDED.last_doc, updated_at=now()",
                (arm_id, ewma_pixel_error_mm, ewma_tag_rms_px,
                 json.dumps(last_doc) if last_doc is not None else None),
            )

    # -- similarity (pgvector) ------------------------------------------ #
    def register_embedding_model(self, model_id: str, name: str, version: str, dim: int, kind: str = "frame") -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO search.embedding_model(model_id, name, version, dim, kind) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (model_id) DO NOTHING",
                (model_id, name, version, dim, kind),
            )

    def _validate_vector(self, embedding) -> str:
        vals = [float(x) for x in embedding]
        if len(vals) != 768:
            raise ValueError("embedding must have 768 dimensions, got %d" % len(vals))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("embedding values must be finite")
        if sum(v * v for v in vals) <= 1e-24:
            raise ValueError("embedding must be non-zero for cosine distance")
        return "[" + ",".join(repr(v) for v in vals) + "]"

    def put_frame_embedding(self, still_sha: str, model_id: str, embedding) -> None:
        vec = self._validate_vector(embedding)
        with self.conn() as c:
            c.execute(
                "INSERT INTO search.frame_embedding(still_sha, model_id, embedding) "
                "VALUES (%s, %s, %s::vector) ON CONFLICT (still_sha, model_id) DO NOTHING",
                (still_sha, model_id, vec),
            )

    def search_similar(self, query_embedding, model_id: str, k: int = 5):
        vec = self._validate_vector(query_embedding)
        with self.conn() as c:
            return c.execute(
                "SELECT still_sha, embedding <=> %s::vector AS distance "
                "FROM search.frame_embedding WHERE model_id=%s "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (vec, model_id, vec, k),
            ).fetchall()
