"""World state repository: workspaces, arms, configs, calibrations, rigs, tags, object priors."""
from __future__ import annotations

import json


class WorldRepo:
    def ensure_workspace(self, workspace_id: str) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO world.workspace(workspace_id, name, plane_z, min_z, hover_m) "
                "VALUES (%s, %s, 0, 0.04, 0.05) ON CONFLICT (workspace_id) DO NOTHING",
                (workspace_id, workspace_id),
            )

    def ensure_arm(self, arm_id: str) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO world.arm(arm_id, name, urdf_fingerprint, zeros_key, kp_key) "
                "VALUES (%s, %s, 'unknown', 'none', 'default') ON CONFLICT (arm_id) DO NOTHING",
                (arm_id, arm_id),
            )

    def read_arm_config(self, arm_id: str = "b601") -> dict | None:
        doc = self.scalar("SELECT config_doc FROM world.arm_config WHERE arm_id=%s", (arm_id,))
        if isinstance(doc, str):
            return json.loads(doc)
        return doc

    def ensure_calibration(self, calib_fingerprint: str, K=None, dist=None,
                           image_size=None, calib_doc=None) -> None:
        """Upsert calibration; real K/dist/image_size replace identity/zero placeholders."""
        with self.conn() as c:
            c.execute(
                "INSERT INTO world.calibration(calib_fingerprint, K, dist, image_size, calib_doc) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (calib_fingerprint) DO UPDATE SET "
                "K = CASE WHEN %s THEN EXCLUDED.K ELSE world.calibration.K END, "
                "dist = CASE WHEN %s THEN EXCLUDED.dist ELSE world.calibration.dist END, "
                "image_size = CASE WHEN %s THEN EXCLUDED.image_size ELSE world.calibration.image_size END, "
                "calib_doc = COALESCE(EXCLUDED.calib_doc, world.calibration.calib_doc)",
                (calib_fingerprint,
                 json.dumps(K if K is not None else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                 json.dumps(dist if dist is not None else [0, 0, 0, 0, 0]),
                 json.dumps(image_size if image_size is not None else [0, 0]),
                 json.dumps(calib_doc) if calib_doc is not None else None,
                 K is not None, dist is not None, image_size is not None),
            )

    def calibration_device_for(self, calib_fingerprint: str) -> str | None:
        return self.scalar(
            "SELECT calib_doc->>'device' FROM world.calibration WHERE calib_fingerprint=%s",
            (calib_fingerprint,),
        )

    def calibrate_fit_one(self, observations: list, K: list, dist: list, options: dict,
                          arm_id: str = "b601") -> dict:
        """Item 5: single-call hand-eye calibration fit."""
        return self.scalar(
            "SELECT calibrate_fit_one(%s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s)",
            (json.dumps(observations), json.dumps(K), json.dumps(dist), json.dumps(options), arm_id),
        )

    def upsert_rig(self, rig_fingerprint: str, workspace_id: str, calib_fingerprint: str,
                   T_base_cam, image_size, tip_offset, method="base-marker",
                   rms_px=None, rms_mm=None, witness=None, provenance=None, rig_doc=None,
                   witness_sha=None, calib_K=None, calib_dist=None,
                   calib_image_size=None, calib_doc=None) -> None:
        """Item 6: atomic rig activation + prior-rig invalidation in 1 SQL call."""
        with self.conn() as c:
            c.execute(
                "SELECT rig_activate(%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s,%s,"
                "%s::jsonb,%s::jsonb,%s::jsonb,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb)",
                (rig_fingerprint, workspace_id, calib_fingerprint,
                 json.dumps(T_base_cam), json.dumps(image_size), json.dumps(tip_offset),
                 method, rms_px, rms_mm,
                 json.dumps(witness or {}), json.dumps(provenance or {}),
                 json.dumps(rig_doc) if rig_doc is not None else None, witness_sha,
                 json.dumps(calib_K) if calib_K is not None else None,
                 json.dumps(calib_dist) if calib_dist is not None else None,
                 json.dumps(calib_image_size) if calib_image_size is not None else None,
                 json.dumps(calib_doc) if calib_doc is not None else None),
            )

    def save_rig(self, workspace_id: str, rig, witness_sha=None, calib=None) -> None:
        """Persist an extrinsics.Rig as the active shared rig (atomic + scoped invalidation)."""
        lst = lambda x: x.tolist() if hasattr(x, "tolist") else x  # noqa: E731
        self.upsert_rig(
            rig.fingerprint, workspace_id, rig.calib_fingerprint,
            lst(rig.T_base_cam), lst(rig.image_size), lst(rig.tip_offset),
            method=getattr(rig, "method", "base-marker"),
            rms_px=getattr(rig, "rms_px", None), rms_mm=getattr(rig, "rms_mm", None),
            witness=getattr(rig, "witness", None),
            provenance=rig.provenance() if hasattr(rig, "provenance") else None,
            rig_doc=rig.to_dict() if hasattr(rig, "to_dict") else None,
            witness_sha=witness_sha,
            calib_K=lst(calib.K) if calib is not None and hasattr(calib, "K") else None,
            calib_dist=lst(calib.dist) if calib is not None and hasattr(calib, "dist") else None,
            calib_image_size=list(calib.image_size) if calib is not None and hasattr(calib, "image_size") else None,
        )

    def read_active_rig_camera(self, workspace_id: str) -> dict | None:
        """Fetch active rig extrinsics joined with its camera intrinsics."""
        with self.conn() as c:
            row = c.execute(
                "SELECT r.T_base_cam, c.K, c.dist, c.image_size "
                "FROM world.shared_rig r JOIN world.calibration c ON c.calib_fingerprint = r.calib_fingerprint "
                "WHERE r.workspace_id = %s AND r.status = 'active' "
                "ORDER BY r.fitted DESC NULLS LAST LIMIT 1",
                (workspace_id,),
            ).fetchone()
        return dict(row) if row else None

    def upsert_tag(self, tag_id: str, workspace_id: str, kind: str, side_mm: float, pose_world=None) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO world.tag(tag_id, workspace_id, kind, side_mm, pose_world) "
                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT (tag_id) DO UPDATE SET "
                "kind=EXCLUDED.kind, side_mm=EXCLUDED.side_mm, pose_world=EXCLUDED.pose_world",
                (tag_id, workspace_id, kind, side_mm,
                 json.dumps(pose_world) if pose_world is not None else None),
            )

    def app_bootstrap(self, workspace_id: str, arm_id: str = "b601") -> dict:
        """Item 6: single-query capture_server startup state load."""
        return self.scalar("SELECT app_bootstrap(%s, %s)", (workspace_id, arm_id)) or {}

    def health_summary(self, workspace_id: str, arm_id: str = "b601") -> dict:
        """Item 6: single-query /health summary."""
        return self.scalar("SELECT health_summary(%s, %s)", (workspace_id, arm_id)) or {}

    def set_kv(self, key: str, value) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO substrate_kv(key, value, updated_at) VALUES (%s, %s, now()) "
                "ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value, updated_at=now()",
                (key, json.dumps(value)),
            )

    # -- calibrated physical object priors ------------------------------ #
    def list_object_priors(self, workspace_id: str, limit: int = 50) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT object_key, label, cap_diameter_mm, stiffness_nm_per_rad, "
                "recommended_force_profile, recommended_max_torque_nm, "
                "uncap_turns, uncap_step_deg, breakaway_tq6_nm, pitch_mm_per_rev, "
                "sample_count, last_plan_id, meta, updated_at, closure_type, payload_class "
                "FROM world.object_priors WHERE workspace_id = %s "
                "ORDER BY updated_at DESC LIMIT %s",
                (workspace_id, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_object_prior(self, workspace_id: str, doc: dict) -> dict:
        """Rolling EWMA object prior upsert (with optional 768-d pgvector embedding)."""
        return self.scalar(
            "SELECT world.upsert_object_prior(%s, %s::jsonb)",
            (workspace_id, json.dumps(doc)),
        )

    def lookup_object_prior(
        self,
        workspace_id: str,
        *,
        object_key: str | None = None,
        cap_diameter_mm: float | None = None,
        tolerance_mm: float = 4.0,
        embedding: list[float] | None = None,
        max_cosine_dist: float = 0.25,
    ) -> dict | None:
        """Lookup object prior by exact key -> pgvector visual similarity -> diameter."""
        emb_lit = (
            "[" + ",".join(f"{float(v):.6f}" for v in embedding) + "]"
            if embedding is not None else None
        )
        return self.scalar(
            "SELECT world.lookup_object_prior(%s, %s, %s, %s, %s::vector, %s)",
            (
                workspace_id,
                object_key,
                cap_diameter_mm,
                float(tolerance_mm),
                emb_lit,
                float(max_cosine_dist),
            ),
        )
