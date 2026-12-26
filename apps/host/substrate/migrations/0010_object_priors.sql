-- Calibrated physical object priors discovered via experimental probes
-- (e.g. POST /uncap_probe and adaptive motor-7 stiffness/torque grasping).
-- Lets both the /live chat sidebar and external MCP harnesses distinguish
-- calibrated objects (cache hit -> reuse known turns/profile) from novel
-- objects (cache miss -> run probe before committing).

CREATE TABLE IF NOT EXISTS world.object_priors (
    workspace_id               TEXT NOT NULL DEFAULT 'default',
    object_key                 TEXT NOT NULL,
    label                      TEXT NOT NULL DEFAULT '',
    cap_diameter_mm            DOUBLE PRECISION,
    stiffness_nm_per_rad       DOUBLE PRECISION,
    recommended_force_profile  TEXT CHECK (
        recommended_force_profile IS NULL
        OR recommended_force_profile IN ('gentle', 'standard', 'firm')
    ),
    recommended_max_torque_nm  DOUBLE PRECISION,
    uncap_turns                DOUBLE PRECISION,
    uncap_step_deg             DOUBLE PRECISION,
    breakaway_tq6_nm           DOUBLE PRECISION,
    pitch_mm_per_rev           DOUBLE PRECISION,
    sample_count               INTEGER NOT NULL DEFAULT 1,
    last_plan_id               TEXT,
    meta                       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (workspace_id, object_key)
);

CREATE INDEX IF NOT EXISTS idx_world_object_priors_diam
    ON world.object_priors (workspace_id, cap_diameter_mm)
    WHERE cap_diameter_mm IS NOT NULL;
