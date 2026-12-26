"""Workspace-bound facade over `SubstrateStore` for evidence writes (spec §8)."""
from __future__ import annotations


class PgEvidenceMirror:
    """Binds a `workspace_id` once and delegates all evidence writes to `SubstrateStore`."""

    def __init__(self, store, workspace_id: str = "default"):
        self.store = store
        self.workspace_id = workspace_id
        store.ensure_workspace(workspace_id)

    def mirror_capture(self, capture_id: str, meta: dict, frame_bytes: bytes,
                       arm_id=None, kind: str = "calibration", image_size=None) -> str:
        return self.store.record_capture(
            capture_id, self.workspace_id, meta, frame_bytes,
            arm_id=arm_id, kind=kind, image_size=image_size)

    def mirror_plan(self, plan_id: str, episode_id: str, arm_id: str, trajectory_bytes: bytes,
                    metadata=None, snapshot=None, group_id=None) -> str:
        return self.store.save_plan_bytes(
            plan_id, episode_id, arm_id, trajectory_bytes,
            metadata=metadata, snapshot=snapshot, group_id=group_id)

    def mirror_oracle(self, plan_id: str, arm_id: str, doc: dict,
                      rig_fingerprint=None, exec_id=None) -> None:
        self.store.record_oracle(
            plan_id, arm_id, doc, rig_fingerprint=rig_fingerprint, exec_id=exec_id)

    def mirror_telemetry(self, exec_id: str, plan_id: str, arm_id: str, samples_bytes: bytes,
                         kp_key: str, summary=None) -> str:
        return self.store.record_telemetry(
            exec_id, plan_id, arm_id, samples_bytes, kp_key, summary=summary)

    def mirror_rig(self, rig, witness_sha=None, calib=None) -> None:
        self.store.save_rig(self.workspace_id, rig, witness_sha=witness_sha, calib=calib)

    def mirror_sag(self, arm_id: str, map_doc: dict) -> None:
        self.store.ensure_arm(arm_id)
        self.store.upsert_sag_map(arm_id, map_doc)

    def mirror_still(self, episode_id: str, frame_bytes: bytes, purpose: str = "hold",
                     arm_id=None, t=None, image_size=None) -> str:
        return self.store.save_still_bytes(
            episode_id, frame_bytes, purpose=purpose, arm_id=arm_id, t=t, image_size=image_size)

    def mirror_monitor(self, arm_id: str, ewma_pixel_error_mm=None, ewma_tag_rms_px=None, last_doc=None) -> None:
        self.store.set_monitor_state(arm_id, ewma_pixel_error_mm, ewma_tag_rms_px, last_doc)

    def mirror_tag(self, tag_id: str, kind: str, side_mm: float, pose_world=None) -> None:
        self.store.upsert_tag(tag_id, self.workspace_id, kind, side_mm, pose_world)

    def mirror_recording(self, episode_id: str, path, arm_id=None, seq: int = 0) -> str:
        return self.store.ingest_recording_file(episode_id, self.workspace_id, path, arm_id=arm_id)
