"""Saved skill & task library repository (`library.skill`, `library.task`)."""
from __future__ import annotations

import json


class LibraryRepo:
    # -- skills --------------------------------------------------------- #
    def library_list_skills(self, workspace_id: str) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT * FROM library.skill WHERE workspace_id=%s ORDER BY updated_at DESC",
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def library_get_skill(self, workspace_id: str, skill_id: str) -> dict | None:
        with self.conn() as c:
            row = c.execute(
                "SELECT * FROM library.skill WHERE skill_id=%s AND workspace_id=%s",
                (skill_id, workspace_id),
            ).fetchone()
        return dict(row) if row else None

    def library_create_skill(
        self, workspace_id: str, *, skill_id: str, arm_id: str, name: str,
        description: str, tags: list[str], source_exec_id: str | None,
        spec: dict, thumbnail_sha: str | None,
    ) -> dict:
        with self.conn() as c:
            row = c.execute(
                "INSERT INTO library.skill(skill_id, workspace_id, arm_id, name, description, tags, "
                "source_exec_id, spec, thumbnail_sha) "
                "VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s) RETURNING *",
                (skill_id, workspace_id, arm_id, name, description,
                 json.dumps(tags), source_exec_id, json.dumps(spec), thumbnail_sha),
            ).fetchone()
        return dict(row)

    def library_update_skill(
        self, workspace_id: str, skill_id: str, *, name: str,
        description: str, tags: list[str], spec: dict,
    ) -> dict | None:
        with self.conn() as c:
            row = c.execute(
                "UPDATE library.skill SET name=%s, description=%s, tags=%s::jsonb, "
                "spec=%s::jsonb, updated_at=now() WHERE skill_id=%s AND workspace_id=%s RETURNING *",
                (name, description, json.dumps(tags), json.dumps(spec), skill_id, workspace_id),
            ).fetchone()
        return dict(row) if row else None

    def library_delete_skill(self, workspace_id: str, skill_id: str) -> bool:
        with self.conn() as c:
            row = c.execute(
                "DELETE FROM library.skill WHERE skill_id=%s AND workspace_id=%s RETURNING skill_id",
                (skill_id, workspace_id),
            ).fetchone()
        return row is not None

    def library_record_skill_run(self, workspace_id: str, skill_id: str, *, ok: bool) -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE library.skill SET run_count = run_count + 1, "
                "success_count = success_count + %s, last_run_at = now(), updated_at = now() "
                "WHERE skill_id=%s AND workspace_id=%s",
                (1 if ok else 0, skill_id, workspace_id),
            )

    # -- tasks ---------------------------------------------------------- #
    def library_list_tasks(self, workspace_id: str) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT * FROM library.task WHERE workspace_id=%s ORDER BY updated_at DESC",
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def library_get_task(self, workspace_id: str, task_id: str) -> dict | None:
        with self.conn() as c:
            row = c.execute(
                "SELECT * FROM library.task WHERE task_id=%s AND workspace_id=%s",
                (task_id, workspace_id),
            ).fetchone()
        return dict(row) if row else None

    def library_create_task(
        self, workspace_id: str, *, task_id: str, name: str, description: str,
        mode: str, stop_on_error: bool, steps: list[dict],
    ) -> dict:
        with self.conn() as c:
            row = c.execute(
                "INSERT INTO library.task(task_id, workspace_id, name, description, mode, stop_on_error, steps) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb) RETURNING *",
                (task_id, workspace_id, name, description, mode, bool(stop_on_error), json.dumps(steps)),
            ).fetchone()
        return dict(row)

    def library_update_task(
        self, workspace_id: str, task_id: str, *, name: str, description: str,
        mode: str, stop_on_error: bool, steps: list[dict],
    ) -> dict | None:
        with self.conn() as c:
            row = c.execute(
                "UPDATE library.task SET name=%s, description=%s, mode=%s, stop_on_error=%s, "
                "steps=%s::jsonb, updated_at=now() WHERE task_id=%s AND workspace_id=%s RETURNING *",
                (name, description, mode, bool(stop_on_error), json.dumps(steps), task_id, workspace_id),
            ).fetchone()
        return dict(row) if row else None

    def library_delete_task(self, workspace_id: str, task_id: str) -> bool:
        with self.conn() as c:
            row = c.execute(
                "DELETE FROM library.task WHERE task_id=%s AND workspace_id=%s RETURNING task_id",
                (task_id, workspace_id),
            ).fetchone()
        return row is not None

    def library_record_task_run(self, workspace_id: str, task_id: str, *, ok: bool) -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE library.task SET run_count = run_count + 1, "
                "success_count = success_count + %s, last_run_at = now(), updated_at = now() "
                "WHERE task_id=%s AND workspace_id=%s",
                (1 if ok else 0, task_id, workspace_id),
            )
