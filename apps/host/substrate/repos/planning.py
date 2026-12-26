"""Planning, kinematics, multi-arm groups, and rendezvous repository."""
from __future__ import annotations

import json


class PlanningRepo:
    def register_plan(self, plan_id: str, episode_id: str, arm_id: str, blob_sha: str,
                      metadata=None, snapshot=None, group_id=None) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO evidence.plan(plan_id, episode_id, group_id, arm_id, blob_sha, metadata, snapshot) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (plan_id) DO NOTHING",
                (plan_id, episode_id, group_id, arm_id, blob_sha,
                 json.dumps(metadata or {}), json.dumps(snapshot or {})),
            )

    def save_plan_bytes(self, plan_id: str, episode_id: str, arm_id: str, trajectory_bytes: bytes,
                        metadata=None, snapshot=None, group_id=None) -> str:
        sha = self.put_blob(trajectory_bytes, "trajectory")
        self.register_plan(plan_id, episode_id, arm_id, sha,
                           metadata=metadata, snapshot=snapshot, group_id=group_id)
        return sha

    def read_plan_blob(self, plan_id: str):
        with self.conn() as c:
            row = c.execute(
                "SELECT p.blob_sha, b.bytes FROM evidence.plan p JOIN evidence.blob b ON b.sha256=p.blob_sha "
                "WHERE p.plan_id=%s", (plan_id,)).fetchone()
        return self._verify_blob(row["blob_sha"], bytes(row["bytes"])) if row else None

    def count_plans(self) -> int:
        return int(self.scalar("SELECT count(*) FROM evidence.plan") or 0)

    def read_robot_urdf(self, arm_id: str = "b601") -> str | None:
        if (arm_id or "").lower().startswith("so101"):
            return self.scalar(
                "SELECT urdf FROM world.robot_model "
                "WHERE lower(model_id) LIKE %s ORDER BY created_at DESC LIMIT 1",
                ("so101%",),
            )
        return self.scalar(
            "SELECT urdf FROM world.robot_model "
            "WHERE lower(model_id) NOT LIKE %s ORDER BY created_at DESC LIMIT 1",
            ("so101%",),
        )

    def plan_one(self, workspace_id: str, pose: dict, target, options: dict, arm_id: str = "b601") -> dict:
        return self.scalar(
            "SELECT plan_one(%s, %s::jsonb, %s::jsonb, %s::jsonb, %s)",
            (workspace_id, json.dumps(pose), json.dumps(target), json.dumps(options), arm_id),
        )

    def move_one(self, workspace_id: str, pose: dict, targets: list, options: dict,
                 arm_id: str = "b601", plan_id: str | None = None) -> dict:
        """Item 5: returns {plan_id, summary, payload} in 1 SQL round trip."""
        return self.scalar(
            "SELECT move_one(%s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s)",
            (workspace_id, json.dumps(pose), json.dumps(targets), json.dumps(options),
             arm_id, plan_id or None),
        )

    def fk_one(self, q, arm_id: str = "b601") -> dict:
        """Item 5: single-call FK (tip_m + joint_points)."""
        return self.scalar("SELECT fk_one(%s::float8[], %s)", ([float(v) for v in q], arm_id))

    def plan_fetch(self, plan_id: str, max_age_s: float | None = None):
        """Item 5: single-call plan blob + created_at + age/expiry check."""
        with self.conn() as c:
            row = c.execute(
                "SELECT p.blob_sha, f.bytes, f.created_at, f.age_s, f.expired "
                "FROM plan_fetch(%s, %s) f "
                "JOIN evidence.plan p ON p.plan_id = %s",
                (plan_id, max_age_s, plan_id),
            ).fetchone()
        if row is None:
            return None
        row["bytes"] = self._verify_blob(row["blob_sha"], bytes(row["bytes"]))
        return row

    def plan_so101_one(
        self,
        workspace_id: str,
        pose: dict | list,
        targets: list[dict],
        options: dict | None = None,
        gripper_mode: str = "none",
        arm_id: str = "so101",
    ) -> dict:
        """Single-round-trip SO-101 trajectory plan + persistence via rebot_plan_so101."""
        return self.scalar(
            "SELECT plan_so101_one(%s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s)",
            (
                workspace_id,
                json.dumps(pose),
                json.dumps(targets),
                json.dumps(options or {}),
                str(gripper_mode or "none"),
                arm_id,
            ),
        )

    def plan_so101_home_one(
        self,
        workspace_id: str,
        pose: dict | list,
        options: dict | None = None,
        arm_id: str = "so101",
    ) -> dict:
        """Single-round-trip SO-101 safe lift-then-fold return-home plan + persistence."""
        return self.scalar(
            "SELECT plan_so101_home_one(%s, %s::jsonb, %s::jsonb, %s)",
            (workspace_id, json.dumps(pose), json.dumps(options or {}), arm_id),
        )

    def check_inter_arm_pose_one(
        self,
        b601_q: list[float],
        b601_jaw_m: float,
        b601_base_pose: list[float],
        so101_q: list[float],
        so101_jaw_rad: float,
        so101_base_pose: list[float],
    ) -> dict:
        """Zero-URDF-over-the-wire parry3d pose clearance using seeded world.robot_model URDFs."""
        return self.scalar(
            "SELECT check_inter_arm_pose_one("
            "%s::float8[], %s::float8, %s::float8[], %s::float8[], %s::float8, %s::float8[])",
            (
                [float(v) for v in b601_q],
                float(b601_jaw_m),
                [float(v) for v in b601_base_pose],
                [float(v) for v in so101_q],
                float(so101_jaw_rad),
                [float(v) for v in so101_base_pose],
            ),
        )

    def check_inter_arm_path_one(
        self,
        b601_traj: dict,
        b601_base_pose: list[float],
        so101_traj: dict,
        so101_base_pose: list[float],
        *,
        min_clearance_m: float = 0.015,
        samples: int = 60,
    ) -> dict:
        """Zero-URDF-over-the-wire parry3d trajectory sweep using seeded world.robot_model URDFs."""
        return self.scalar(
            "SELECT check_inter_arm_path_one("
            "%s::jsonb, %s::float8[], %s::jsonb, %s::float8[], %s::float8, %s::int)",
            (
                json.dumps(b601_traj),
                [float(v) for v in b601_base_pose],
                json.dumps(so101_traj),
                [float(v) for v in so101_base_pose],
                float(min_clearance_m),
                int(samples),
            ),
        )

    def triangulate_pixel(
        self,
        k1: list[float], dist1: list[float], t_base_cam1: list[float], u1: float, v1: float,
        k2: list[float], dist2: list[float], t_base_cam2: list[float], u2: float, v2: float,
    ) -> dict:
        """Dual-camera stereo ray triangulation in Rust pgrx."""
        return self.scalar(
            "SELECT rebot_triangulate_pixel("
            "%s::float8[], %s::float8[], %s::float8[], %s::float8, %s::float8, "
            "%s::float8[], %s::float8[], %s::float8[], %s::float8, %s::float8)",
            (
                [float(x) for x in k1], [float(x) for x in dist1], [float(x) for x in t_base_cam1], float(u1), float(v1),
                [float(x) for x in k2], [float(x) for x in dist2], [float(x) for x in t_base_cam2], float(u2), float(v2),
            ),
        )

    def plan_set_partner(self, plan_id: str, partner_arm: str) -> bool:
        return bool(self.scalar("SELECT plan_set_partner(%s, %s)", (plan_id, partner_arm)))

    def plan_get_partner(self, plan_id: str) -> str | None:
        return self.scalar("SELECT plan_get_partner(%s)", (plan_id,))

    def plan_group_save(
        self,
        workspace_id: str,
        group_id: str,
        *,
        sync: str,
        align: str,
        frame: str,
        base_poses: dict,
        plans: dict,
        summaries: dict,
        inter_arm: dict | None = None,
        ttl_s: float = 600.0,
    ) -> dict:
        """Atomic multi-arm plan_group + member plans + optional rendezvous persistence."""
        return self.scalar(
            "SELECT plan_group_save("
            "%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s::float8)",
            (
                workspace_id,
                group_id,
                sync,
                align,
                frame,
                json.dumps(base_poses),
                json.dumps(plans),
                json.dumps(summaries),
                json.dumps(inter_arm) if inter_arm is not None else None,
                float(ttl_s),
            ),
        )

    def group_fetch(self, group_id: str, max_age_s: float | None = None) -> dict | None:
        """Fetch durable multi-arm plan_group metadata and expiry status."""
        return self.scalar("SELECT group_fetch(%s, %s::float8)", (group_id, max_age_s))

    def rendezvous_transition(self, rv_id: int, event: str) -> str | None:
        return self.scalar("SELECT rendezvous_transition(%s, %s)", (int(rv_id), str(event)))
