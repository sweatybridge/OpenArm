"""Evidence plane repository: blobs, episodes, events, manifests, captures, stills."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class EvidenceRepo:
    def _verify_blob(self, sha: str, data: bytes) -> bytes:
        if hashlib.sha256(data).hexdigest() != sha:
            try:
                with self.conn() as c:
                    c.execute("UPDATE evidence.blob SET status='missing' WHERE sha256=%s", (sha,))
            except Exception:  # noqa: BLE001
                pass
            raise ValueError("blob hash mismatch for %s" % sha)
        return data

    # -- blobs ---------------------------------------------------------- #
    def put_blob(self, data: bytes, kind: str = "still") -> str:
        """Store bytes once under their sha256; refreshes created_at on conflict."""
        sha = hashlib.sha256(data).hexdigest()
        with self.conn() as c:
            c.execute(
                "INSERT INTO evidence.blob(sha256, kind, bytes, size_bytes, status) "
                "VALUES (%s, %s, %s, %s, 'verified') "
                "ON CONFLICT (sha256) DO UPDATE SET created_at = now()",
                (sha, kind, data, len(data)),
            )
        return sha

    def get_blob(self, sha: str) -> bytes:
        with self.conn() as c:
            row = c.execute("SELECT bytes FROM evidence.blob WHERE sha256=%s", (sha,)).fetchone()
        if row is None:
            raise KeyError(sha)
        return self._verify_blob(sha, bytes(row["bytes"]))

    def blob_exists(self, sha: str) -> bool:
        with self.conn() as c:
            return c.execute("SELECT 1 FROM evidence.blob WHERE sha256=%s", (sha,)).fetchone() is not None

    # -- episodes / events / traces ------------------------------------- #
    def create_episode(self, episode_id: str, workspace_id: str, arm_ids, kind: str = "execution") -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO evidence.episode(episode_id, workspace_id, arm_ids, kind) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (episode_id) DO NOTHING",
                (episode_id, workspace_id, json.dumps(list(arm_ids)), kind),
            )

    def episode_exists(self, episode_id: str) -> bool:
        with self.conn() as c:
            return c.execute("SELECT 1 FROM evidence.episode WHERE episode_id=%s",
                             (episode_id,)).fetchone() is not None

    def list_episodes(self):
        with self.conn() as c:
            return [r["episode_id"] for r in c.execute(
                "SELECT episode_id FROM evidence.episode ORDER BY episode_id").fetchall()]

    def record_event(self, episode_id: str, src: str, type: str, payload=None,
                     arm_id=None, blob_sha=None) -> int:
        """Append one redacted event inline in a single transaction."""
        with self.conn() as c:
            c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (episode_id,))
            seq = c.execute(
                "SELECT coalesce(max(seq), 0) + 1 AS s FROM evidence.event WHERE episode_id=%s",
                (episode_id,),
            ).fetchone()["s"]
            c.execute(
                "INSERT INTO evidence.event(episode_id, seq, t, src, type, arm_id, payload, blob_sha) "
                "VALUES (%s, %s, now(), %s, %s, %s, trace_redact(%s::jsonb), %s)",
                (episode_id, seq, src, type, arm_id, json.dumps(payload or {}), blob_sha),
            )
        return seq

    def record_trace_batch(self, episode_id: str, workspace_id: str, snapshot,
                           blobs: list[dict], events: list[dict]) -> list[int]:
        """Item 1: atomic episode + manifest + blobs + events in 1 SQL round trip."""
        res = self.scalar(
            "SELECT trace_record_batch(%s, %s, %s::jsonb, %s::jsonb, %s::jsonb)",
            (episode_id, workspace_id,
             json.dumps(snapshot) if snapshot is not None else None,
             json.dumps(blobs), json.dumps(events)),
        )
        return list(res or [])

    def get_events(self, episode_id: str):
        with self.conn() as c:
            return c.execute(
                "SELECT seq, src, type, arm_id, payload, blob_sha FROM evidence.event "
                "WHERE episode_id=%s ORDER BY seq", (episode_id,),
            ).fetchall()

    # -- manifests / captures ------------------------------------------- #
    def write_manifest(self, episode_id: str, snapshot: dict) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO evidence.manifest(episode_id, snapshot) VALUES (%s, trace_redact(%s::jsonb)) "
                "ON CONFLICT (episode_id) DO NOTHING",
                (episode_id, json.dumps(snapshot)),
            )

    def read_manifest(self, episode_id: str):
        with self.conn() as c:
            row = c.execute("SELECT snapshot FROM evidence.manifest WHERE episode_id=%s",
                            (episode_id,)).fetchone()
        return row["snapshot"] if row else None

    def record_capture(self, capture_id: str, workspace_id: str, meta: dict, frame_bytes: bytes,
                       arm_id=None, kind: str = "calibration", image_size=None) -> str:
        """Item 6: atomic episode + blob + still + manifest in 1 SQL round trip."""
        w, h = (image_size or [None, None])[:2]
        return self.scalar(
            "SELECT capture_record(%s, %s, %s::jsonb, %s, %s, %s, %s, %s)",
            (capture_id, workspace_id, json.dumps(meta or {}), frame_bytes, arm_id, kind, w, h),
        )

    def list_captures(self, limit: int = 20):
        with self.conn() as c:
            return c.execute(
                "SELECT e.episode_id, e.kind, e.started_at, m.snapshot, "
                "s.sha256, s.width, s.height, b.size_bytes "
                "FROM evidence.episode e "
                "LEFT JOIN evidence.manifest m ON m.episode_id=e.episode_id "
                "LEFT JOIN LATERAL (SELECT sha256, width, height FROM evidence.still "
                "  WHERE episode_id=e.episode_id AND purpose='witness' ORDER BY id DESC LIMIT 1) s ON true "
                "LEFT JOIN evidence.blob b ON b.sha256=s.sha256 "
                "WHERE e.kind IN ('calibration','execution') "
                "ORDER BY e.started_at DESC LIMIT %s", (limit,)).fetchall()

    def read_capture_meta(self, capture_id: str):
        return self.read_manifest(capture_id)

    def read_capture_frame(self, capture_id: str):
        with self.conn() as c:
            row = c.execute(
                "SELECT s.sha256, b.bytes FROM evidence.still s JOIN evidence.blob b ON b.sha256=s.sha256 "
                "WHERE s.episode_id=%s AND s.purpose='witness' ORDER BY s.id DESC LIMIT 1",
                (capture_id,)).fetchone()
        return self._verify_blob(row["sha256"], bytes(row["bytes"])) if row else None

    # -- stills & recordings -------------------------------------------- #
    def add_still(self, episode_id: str, sha: str, purpose: str = "hold", arm_id=None,
                  t=None, width=None, height=None) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO evidence.still(episode_id, sha256, arm_id, purpose, t, width, height) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (episode_id, sha, arm_id, purpose, t, width, height),
            )

    def save_still_bytes(self, episode_id: str, frame_bytes: bytes, purpose: str = "hold",
                         arm_id=None, t=None, image_size=None) -> str:
        sha = self.put_blob(frame_bytes, "still")
        w, h = (image_size or [None, None])[:2]
        self.add_still(episode_id, sha, purpose=purpose, arm_id=arm_id, t=t, width=w, height=h)
        return sha

    def record_post_exec_still(self, episode_id: str, frame_bytes: bytes, *,
                               arm_id=None, t: float | None = None,
                               width: int | None = None, height: int | None = None) -> str:
        """Idempotently store a post-park/post-exec still blob and catalog row."""
        sha = self.put_blob(frame_bytes, kind="still")
        with self.conn() as c:
            exists = c.execute(
                "SELECT 1 FROM evidence.still WHERE episode_id=%s AND purpose='post_exec' AND sha256=%s",
                (episode_id, sha),
            ).fetchone()
            if not exists:
                c.execute(
                    "INSERT INTO evidence.still(episode_id, sha256, arm_id, purpose, t, width, height) "
                    "VALUES (%s, %s, %s, 'post_exec', %s, %s, %s)",
                    (episode_id, sha, arm_id, round(float(t), 6) if t is not None else None,
                     int(width) if width is not None else None,
                     int(height) if height is not None else None),
                )
        return sha

    @staticmethod
    def _probe_video_duration(path: Path, default: float = 10.0) -> float:
        try:
            import cv2
            cap = cv2.VideoCapture(str(path))
            try:
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
                    if fps > 0 and frames > 0:
                        return float(frames) / float(fps)
            finally:
                cap.release()
        except Exception:  # noqa: BLE001
            pass
        return default

    def ingest_recording_file(self, episode_id: str, workspace_id: str, path, arm_id=None) -> str:
        p = Path(path)
        data = p.read_bytes()
        dur = self._probe_video_duration(p, default=10.0)
        self.ingest_episode_segments(episode_id, workspace_id, arm_id, [data], [dur], codec="mp4")
        return hashlib.sha256(data).hexdigest()

    def read_execution_summary(self, exec_id: str) -> dict | None:
        """Single-connection fetch of execution row, plan row, plan JSON, and thumbnail SHA."""
        with self.conn() as c:
            ex_row = c.execute(
                "SELECT * FROM evidence.execution WHERE exec_id=%s", (exec_id,),
            ).fetchone()
            plan_row = c.execute(
                "SELECT * FROM evidence.plan WHERE plan_id=%s", (exec_id,),
            ).fetchone()
            if plan_row is None:
                return None
            still_row = c.execute(
                "SELECT sha256 FROM evidence.still WHERE episode_id=%s "
                "ORDER BY CASE purpose WHEN 'post' THEN 0 WHEN 'pre' THEN 1 ELSE 2 END, id DESC LIMIT 1",
                ("exec-" + exec_id,),
            ).fetchone()
            blob_row = c.execute(
                "SELECT bytes FROM evidence.blob WHERE sha256=%s", (plan_row["blob_sha"],),
            ).fetchone()
        plan_doc = (
            json.loads(self._verify_blob(plan_row["blob_sha"], bytes(blob_row["bytes"])))
            if blob_row else {}
        )
        return {
            "execution": dict(ex_row) if ex_row else None,
            "plan": dict(plan_row),
            "plan_doc": plan_doc,
            "thumbnail_sha": still_row["sha256"] if still_row else None,
        }
