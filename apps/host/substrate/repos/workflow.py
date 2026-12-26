"""Durable execution workflow & media-fragment ingest repository."""
from __future__ import annotations

import json


class WorkflowRepo:
    # -- execution ledger RPCs ------------------------------------------ #
    def execution_claim_play(self, exec_id: str) -> bool:
        return bool(self.scalar("SELECT execution_claim_play(%s)", (exec_id,)))

    def execution_get(self, exec_id: str) -> dict | None:
        return self.scalar("SELECT execution_get(%s)", (exec_id,))

    def execution_fail(self, exec_id: str, error: str) -> dict | None:
        return self.scalar("SELECT execution_fail(%s, %s)", (exec_id, error))

    def execution_dry_telemetry(self, plan_id: str, kp_spec: str) -> dict:
        return self.scalar("SELECT execution_dry_telemetry(%s, %s)", (plan_id, kp_spec))

    def start_execute_workflow(
        self, exec_id: str, plan_id: str, arm_id: str, episode_id: str,
        activity_url: str, workspace: str = "default", timeout_s: int = 120,
        play_timeout_s: int = 900, poll_s: int = 2, label: str = "execute_oracle",
    ) -> str:
        return self.scalar(
            "SELECT execute_workflow_start(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (exec_id, plan_id, arm_id, episode_id, activity_url, workspace,
             int(timeout_s), int(play_timeout_s), int(poll_s), label),
        )

    def start_coverage_workflow(
        self, exec_id: str, plan_id: str, arm_id: str, episode_id: str,
        t_offset: float, activity_url: str, workspace: str = "default",
        label: str | None = None,
    ) -> str:
        return self.scalar(
            "SELECT coverage_workflow_start(%s,%s,%s,%s,%s,%s,%s,%s)",
            (exec_id, plan_id, arm_id, episode_id, float(t_offset), activity_url,
             workspace, label),
        )

    def await_execution_receipt(self, iid: str, exec_id: str, wait_s: int) -> dict:
        """Item 5: await durable instance + fetch receipt in 1 SQL call."""
        return self.scalar(
            "SELECT execution_await_receipt(%s, %s, %s)", (iid, exec_id, int(wait_s))
        )

    def execution_health(self, exec_id: str) -> dict:
        with self.conn() as c:
            receipt = c.execute("SELECT execution_receipt(%s) AS r", (exec_id,)).fetchone()["r"]
            stills = c.execute(
                "SELECT hold_index, still_sha, t, score FROM evidence.execution_hold "
                "WHERE exec_id=%s ORDER BY hold_index", (exec_id,),
            ).fetchall()
        return {
            "execution": (receipt or {}).get("ledger"),
            "stills": stills,
            "verdict": (receipt or {}).get("verdict"),
            "receipt": receipt,
        }

    def run_durable_graph(self, graph_sql: str, label: str, timeout_s: int = 60) -> str:
        """Start a pg_durable DSL graph, await completion, and return instance id."""
        with self.conn() as c:
            iid = c.execute(f"SELECT df.start({graph_sql}, %s) AS iid", (label,)).fetchone()["iid"]
        with self.conn() as c:
            c.execute("SELECT df.await_instance(%s, %s)", (iid, int(timeout_s)))
            status = c.execute("SELECT df.status(%s) AS s", (iid,)).fetchone()["s"]
            result = c.execute("SELECT df.result(%s) AS r", (iid,)).fetchone()["r"]
        if status != "completed":
            raise RuntimeError("%s workflow %s ended %s: %s" % (label, iid, status, result))
        return iid

    # -- media segments & extraction / detection ------------------------ #
    def ingest_execution_segments(self, exec_id: str, blobs: list[bytes], durations: list[float],
                                  t_offset: float, codec: str = "mp4") -> dict:
        """Item 6: atomic multi-segment recording ingest + t_offset in 1 SQL call."""
        return self.scalar(
            "SELECT execution_ingest_segments(%s, %s::bytea[], %s::float8[], %s, %s)",
            (exec_id, blobs, [float(d) for d in durations], float(t_offset), codec),
        )

    def ingest_episode_segments(self, episode_id: str, workspace_id: str, arm_id: str | None,
                                blobs: list[bytes], durations: list[float], codec: str = "mp4") -> dict:
        """Item 6: atomic multi-segment episode ingest in 1 SQL call."""
        return self.scalar(
            "SELECT episode_ingest_segments(%s, %s, %s, %s::bytea[], %s::float8[], %s)",
            (episode_id, workspace_id, arm_id, blobs, [float(d) for d in durations], codec),
        )

    def extraction_plan_with_fragments(self, exec_id: str) -> tuple[dict, dict[int, dict]]:
        """Item 2: single connection fetch of extraction_plan + only needed fragment bytes."""
        with self.conn() as c:
            plan = c.execute("SELECT extraction_plan(%s) AS p", (exec_id,)).fetchone()["p"] or {}
            ep = plan.get("episode_id")
            needed = plan.get("needed_seqs") or []
            by_seq: dict[int, dict] = {}
            if ep and needed:
                rows = c.execute(
                    "SELECT f.seq, f.t_start, f.t_end, f.codec, b.bytes "
                    "FROM evidence.media_fragment f JOIN evidence.blob b ON b.sha256 = f.sha256 "
                    "WHERE f.episode_id = %s AND f.seq = ANY(%s::int[]) ORDER BY f.seq",
                    (ep, [int(s) for s in needed]),
                ).fetchall()
                for r in rows:
                    by_seq[int(r["seq"])] = {
                        "seq": int(r["seq"]), "t_start": float(r["t_start"]),
                        "t_end": float(r["t_end"]), "codec": r["codec"],
                        "data": bytes(r["bytes"]),
                    }
        return plan, by_seq

    def store_execution_stills(self, exec_id: str, holds_meta: list[dict],
                               blobs: list[bytes]) -> dict:
        """Store extracted hold JPEGs directly as binary bytea[] (no base64 in HTTP/df.history)."""
        return self.scalar(
            "SELECT execution_store_stills_bin(%s, %s::jsonb, %s::bytea[])",
            (exec_id, json.dumps(holds_meta), blobs),
        ) or {"stored": 0, "holds": []}

    def detect_request_with_stills(self, exec_id: str) -> tuple[dict, dict[str, bytes]]:
        """Single-connection fetch of detect metadata + binary still bytes (no base64)."""
        with self.conn() as c:
            req = c.execute("SELECT execution_detect_request(%s) AS r", (exec_id,)).fetchone()["r"] or {}
            shas = list({h["frame"] for h in (req.get("holds") or []) if h.get("frame")})
            if req.get("post_park_frame") and req["post_park_frame"] not in shas:
                shas.append(req["post_park_frame"])
            by_sha: dict[str, bytes] = {}
            if shas:
                rows = c.execute(
                    "SELECT sha256, bytes FROM evidence.blob WHERE sha256 = ANY(%s::text[])",
                    (shas,),
                ).fetchall()
                for r in rows:
                    by_sha[r["sha256"]] = bytes(r["bytes"])
        return req, by_sha
