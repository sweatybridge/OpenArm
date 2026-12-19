-- Saved execution skills and composed multi-step tasks (Library).
-- Stores re-plannable base-frame target intent (never frozen joint tapes)
-- linked to the verified source execution in evidence.execution.

CREATE SCHEMA IF NOT EXISTS library;

CREATE TABLE IF NOT EXISTS library.skill (
    skill_id        TEXT PRIMARY KEY,
    workspace_id    TEXT NOT NULL DEFAULT 'default',
    arm_id          TEXT NOT NULL DEFAULT 'b601',
    name            TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    tags            JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_exec_id  TEXT,
    spec            JSONB NOT NULL,
    thumbnail_sha   TEXT,
    run_count       INTEGER NOT NULL DEFAULT 0,
    success_count   INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_run_at     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_library_skill_workspace
    ON library.skill (workspace_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS library.task (
    task_id         TEXT PRIMARY KEY,
    workspace_id    TEXT NOT NULL DEFAULT 'default',
    name            TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    mode            TEXT NOT NULL DEFAULT 'sequential'
                    CHECK (mode IN ('sequential', 'chained')),
    stop_on_error   BOOLEAN NOT NULL DEFAULT TRUE,
    steps           JSONB NOT NULL DEFAULT '[]'::jsonb,
    run_count       INTEGER NOT NULL DEFAULT 0,
    success_count   INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_run_at     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_library_task_workspace
    ON library.task (workspace_id, updated_at DESC);
