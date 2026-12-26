-- 0011_probes_so101_and_eval.sql — durable probe observations, rolling EWMA
-- object priors with pgvector visual lookup, 1-round-trip Postgres probe
-- telemetry evaluation & retroactive regrading, 1-round-trip SO-101 planning,
-- and LLM probe-routing eval run tracking.
SET client_min_messages = warning;

CREATE SCHEMA IF NOT EXISTS eval;

-- ---------------------------------------------------------------------------
-- 1. Upgrade world.object_priors: promoted columns, rolling bounds & pgvector
-- ---------------------------------------------------------------------------
ALTER TABLE world.object_priors
  ADD COLUMN IF NOT EXISTS closure_type text CHECK (
    closure_type IS NULL OR closure_type IN ('screw', 'snap', 'flip', 'cork', 'none', 'unknown')
  ),
  ADD COLUMN IF NOT EXISTS payload_class text CHECK (
    payload_class IS NULL OR payload_class IN ('light', 'moderate', 'heavy_or_stuck')
  ),
  ADD COLUMN IF NOT EXISTS uncap_turns_min double precision,
  ADD COLUMN IF NOT EXISTS uncap_turns_max double precision,
  ADD COLUMN IF NOT EXISTS last_verdict text,
  ADD COLUMN IF NOT EXISTS embedding vector(768);

UPDATE world.object_priors
   SET closure_type = COALESCE(closure_type, NULLIF(meta->>'closure_type', '')),
       payload_class = COALESCE(payload_class, NULLIF(meta->>'payload_class', ''))
 WHERE (closure_type IS NULL AND meta ? 'closure_type')
    OR (payload_class IS NULL AND meta ? 'payload_class');

CREATE INDEX IF NOT EXISTS idx_world_object_priors_closure
  ON world.object_priors (workspace_id, closure_type)
  WHERE closure_type IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_world_object_priors_embedding
  ON world.object_priors USING hnsw (embedding vector_cosine_ops)
  WHERE embedding IS NOT NULL;

-- ---------------------------------------------------------------------------
-- 2. Durable probe observations table (FK to evidence.plan)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evidence.probe_observation (
  obs_id            bigserial PRIMARY KEY,
  workspace_id      text NOT NULL DEFAULT 'default',
  plan_id           text NOT NULL REFERENCES evidence.plan(plan_id) ON DELETE CASCADE,
  exec_id           text,
  arm_id            text NOT NULL DEFAULT 'b601',
  probe_kind        text,
  verdict           text,
  detached          boolean,
  closure_hint      text,
  contact_detected  boolean,
  payload_class     text,
  grasp_summary     jsonb,
  probe_result      jsonb,
  so101_load_delta  double precision,
  created_at        timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_probe_observation_plan
  ON evidence.probe_observation (plan_id);
CREATE INDEX IF NOT EXISTS idx_probe_observation_kind_time
  ON evidence.probe_observation (workspace_id, probe_kind, created_at DESC);

-- ---------------------------------------------------------------------------
-- 3. Rolling statistical object prior upsert + pgvector visual lookup RPCs
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION world.upsert_object_prior(
  p_workspace text,
  p_doc jsonb
) RETURNS jsonb AS $$
DECLARE
  v_key text;
  v_label text;
  v_diam double precision;
  v_stiff double precision;
  v_prof text;
  v_max_tq double precision;
  v_turns double precision;
  v_step double precision;
  v_brk double precision;
  v_pitch double precision;
  v_closure text;
  v_payload text;
  v_plan_id text;
  v_verdict text;
  v_meta jsonb;
  v_emb vector(768);
  v_alpha constant double precision := 0.35;
  v_row world.object_priors%ROWTYPE;
BEGIN
  IF p_doc IS NULL OR jsonb_typeof(p_doc) <> 'object' THEN
    RAISE EXCEPTION 'prior doc must be a jsonb object';
  END IF;

  v_diam := NULLIF(p_doc->>'cap_diameter_mm', '')::double precision;
  v_key := NULLIF(trim(COALESCE(p_doc->>'object_key', '')), '');
  IF v_key IS NULL AND v_diam IS NOT NULL THEN
    v_key := 'cap-' || round(v_diam)::int::text || 'mm';
  END IF;
  IF v_key IS NULL THEN
    RAISE EXCEPTION 'either object_key or cap_diameter_mm is required';
  END IF;
  v_key := left(trim(both '-' from regexp_replace(lower(v_key), '[^a-z0-9._-]+', '-', 'g')), 80);
  IF v_key = '' THEN
    RAISE EXCEPTION 'object_key must contain at least one alphanumeric character';
  END IF;

  v_label := left(COALESCE(NULLIF(p_doc->>'label', ''), v_key), 120);
  v_stiff := NULLIF(p_doc->>'stiffness_nm_per_rad', '')::double precision;
  v_prof := NULLIF(lower(trim(COALESCE(p_doc->>'recommended_force_profile', ''))), '');
  v_max_tq := NULLIF(p_doc->>'recommended_max_torque_nm', '')::double precision;
  v_turns := NULLIF(p_doc->>'uncap_turns', '')::double precision;
  v_step := NULLIF(p_doc->>'uncap_step_deg', '')::double precision;
  v_brk := NULLIF(p_doc->>'breakaway_tq6_nm', '')::double precision;
  v_pitch := NULLIF(p_doc->>'pitch_mm_per_rev', '')::double precision;
  v_closure := NULLIF(lower(trim(COALESCE(p_doc->>'closure_type', ''))), '');
  v_payload := NULLIF(lower(trim(COALESCE(p_doc->>'payload_class', ''))), '');
  v_plan_id := left(NULLIF(COALESCE(p_doc->>'last_plan_id', ''), ''), 64);
  v_verdict := NULLIF(COALESCE(p_doc->>'last_verdict', ''), '');
  v_meta := CASE WHEN jsonb_typeof(p_doc->'meta') = 'object' THEN p_doc->'meta' ELSE '{}'::jsonb END;
  IF v_closure IS NOT NULL THEN
    v_meta := v_meta || jsonb_build_object('closure_type', v_closure);
  END IF;
  IF v_payload IS NOT NULL THEN
    v_meta := v_meta || jsonb_build_object('payload_class', v_payload);
  END IF;
  IF p_doc ? 'embedding' AND jsonb_typeof(p_doc->'embedding') = 'array' THEN
    v_emb := (p_doc->>'embedding')::vector(768);
  END IF;

  INSERT INTO world.object_priors (
    workspace_id, object_key, label, cap_diameter_mm, stiffness_nm_per_rad,
    recommended_force_profile, recommended_max_torque_nm,
    uncap_turns, uncap_turns_min, uncap_turns_max,
    uncap_step_deg, breakaway_tq6_nm, pitch_mm_per_rev,
    closure_type, payload_class, last_verdict, embedding,
    sample_count, last_plan_id, meta, updated_at
  ) VALUES (
    COALESCE(NULLIF(p_workspace, ''), 'default'),
    v_key, v_label, v_diam, v_stiff,
    v_prof, v_max_tq,
    v_turns, v_turns, v_turns,
    v_step, v_brk, v_pitch,
    v_closure, v_payload, v_verdict, v_emb,
    1, v_plan_id, v_meta, now()
  )
  ON CONFLICT (workspace_id, object_key) DO UPDATE SET
    label = COALESCE(NULLIF(EXCLUDED.label, ''), world.object_priors.label),
    cap_diameter_mm = CASE
      WHEN EXCLUDED.cap_diameter_mm IS NULL THEN world.object_priors.cap_diameter_mm
      WHEN world.object_priors.cap_diameter_mm IS NULL THEN EXCLUDED.cap_diameter_mm
      ELSE round(((1.0 - v_alpha) * world.object_priors.cap_diameter_mm + v_alpha * EXCLUDED.cap_diameter_mm)::numeric, 2)::double precision
    END,
    stiffness_nm_per_rad = CASE
      WHEN EXCLUDED.stiffness_nm_per_rad IS NULL THEN world.object_priors.stiffness_nm_per_rad
      WHEN world.object_priors.stiffness_nm_per_rad IS NULL THEN EXCLUDED.stiffness_nm_per_rad
      ELSE round(((1.0 - v_alpha) * world.object_priors.stiffness_nm_per_rad + v_alpha * EXCLUDED.stiffness_nm_per_rad)::numeric, 2)::double precision
    END,
    recommended_force_profile = COALESCE(EXCLUDED.recommended_force_profile, world.object_priors.recommended_force_profile),
    recommended_max_torque_nm = COALESCE(EXCLUDED.recommended_max_torque_nm, world.object_priors.recommended_max_torque_nm),
    uncap_turns = CASE
      WHEN EXCLUDED.uncap_turns IS NULL THEN world.object_priors.uncap_turns
      WHEN world.object_priors.uncap_turns IS NULL THEN EXCLUDED.uncap_turns
      ELSE round(((1.0 - v_alpha) * world.object_priors.uncap_turns + v_alpha * EXCLUDED.uncap_turns)::numeric, 3)::double precision
    END,
    uncap_turns_min = CASE
      WHEN EXCLUDED.uncap_turns IS NULL THEN world.object_priors.uncap_turns_min
      ELSE least(COALESCE(world.object_priors.uncap_turns_min, EXCLUDED.uncap_turns), EXCLUDED.uncap_turns)
    END,
    uncap_turns_max = CASE
      WHEN EXCLUDED.uncap_turns IS NULL THEN world.object_priors.uncap_turns_max
      ELSE greatest(COALESCE(world.object_priors.uncap_turns_max, EXCLUDED.uncap_turns), EXCLUDED.uncap_turns)
    END,
    uncap_step_deg = COALESCE(EXCLUDED.uncap_step_deg, world.object_priors.uncap_step_deg),
    breakaway_tq6_nm = CASE
      WHEN EXCLUDED.breakaway_tq6_nm IS NULL THEN world.object_priors.breakaway_tq6_nm
      WHEN world.object_priors.breakaway_tq6_nm IS NULL THEN EXCLUDED.breakaway_tq6_nm
      ELSE round(((1.0 - v_alpha) * world.object_priors.breakaway_tq6_nm + v_alpha * EXCLUDED.breakaway_tq6_nm)::numeric, 3)::double precision
    END,
    pitch_mm_per_rev = CASE
      WHEN EXCLUDED.pitch_mm_per_rev IS NULL THEN world.object_priors.pitch_mm_per_rev
      WHEN world.object_priors.pitch_mm_per_rev IS NULL THEN EXCLUDED.pitch_mm_per_rev
      ELSE round(((1.0 - v_alpha) * world.object_priors.pitch_mm_per_rev + v_alpha * EXCLUDED.pitch_mm_per_rev)::numeric, 3)::double precision
    END,
    closure_type = COALESCE(EXCLUDED.closure_type, world.object_priors.closure_type),
    payload_class = COALESCE(EXCLUDED.payload_class, world.object_priors.payload_class),
    last_verdict = COALESCE(EXCLUDED.last_verdict, world.object_priors.last_verdict),
    embedding = COALESCE(EXCLUDED.embedding, world.object_priors.embedding),
    sample_count = world.object_priors.sample_count + 1,
    last_plan_id = COALESCE(EXCLUDED.last_plan_id, world.object_priors.last_plan_id),
    meta = world.object_priors.meta || EXCLUDED.meta,
    updated_at = now()
  RETURNING * INTO v_row;

  RETURN jsonb_build_object(
    'object_key', v_row.object_key,
    'label', v_row.label,
    'cap_diameter_mm', v_row.cap_diameter_mm,
    'stiffness_nm_per_rad', v_row.stiffness_nm_per_rad,
    'recommended_force_profile', v_row.recommended_force_profile,
    'recommended_max_torque_nm', v_row.recommended_max_torque_nm,
    'uncap_turns', v_row.uncap_turns,
    'uncap_turns_min', v_row.uncap_turns_min,
    'uncap_turns_max', v_row.uncap_turns_max,
    'uncap_step_deg', v_row.uncap_step_deg,
    'breakaway_tq6_nm', v_row.breakaway_tq6_nm,
    'pitch_mm_per_rev', v_row.pitch_mm_per_rev,
    'closure_type', v_row.closure_type,
    'payload_class', v_row.payload_class,
    'last_verdict', v_row.last_verdict,
    'has_embedding', (v_row.embedding IS NOT NULL),
    'sample_count', v_row.sample_count,
    'last_plan_id', v_row.last_plan_id,
    'meta', v_row.meta,
    'updated_at', to_char(v_row.updated_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"')
  );
END $$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION world.lookup_object_prior(
  p_workspace text,
  p_object_key text DEFAULT NULL,
  p_cap_diameter_mm double precision DEFAULT NULL,
  p_tolerance_mm double precision DEFAULT 4.0,
  p_embedding vector(768) DEFAULT NULL,
  p_max_cosine_dist double precision DEFAULT 0.25
) RETURNS jsonb AS $$
DECLARE
  v_ws text := COALESCE(NULLIF(p_workspace, ''), 'default');
  v_key text;
  v_tol double precision := greatest(0.5, least(25.0, COALESCE(p_tolerance_mm, 4.0)));
  v_max_dist double precision := greatest(0.01, least(2.0, COALESCE(p_max_cosine_dist, 0.25)));
  v_row world.object_priors%ROWTYPE;
  v_match text := NULL;
  v_dist double precision := NULL;
BEGIN
  IF p_object_key IS NOT NULL AND trim(p_object_key) <> '' THEN
    v_key := left(trim(both '-' from regexp_replace(lower(trim(p_object_key)), '[^a-z0-9._-]+', '-', 'g')), 80);
    SELECT * INTO v_row
      FROM world.object_priors
     WHERE workspace_id = v_ws AND object_key = v_key;
    IF FOUND THEN
      v_match := 'exact_key';
    END IF;
  END IF;

  IF v_match IS NULL AND p_embedding IS NOT NULL THEN
    SELECT p.*
      INTO v_row
      FROM world.object_priors p
     WHERE p.workspace_id = v_ws
       AND p.embedding IS NOT NULL
       AND (p.embedding <=> p_embedding) <= v_max_dist
       AND (p_cap_diameter_mm IS NULL OR p.cap_diameter_mm IS NULL
            OR abs(p.cap_diameter_mm - p_cap_diameter_mm) <= v_tol)
     ORDER BY (p.embedding <=> p_embedding) ASC, p.updated_at DESC
     LIMIT 1;
    IF FOUND THEN
      v_dist := (v_row.embedding <=> p_embedding);
      v_match := 'visual_embedding';
    END IF;
  END IF;

  IF v_match IS NULL AND p_cap_diameter_mm IS NOT NULL THEN
    SELECT * INTO v_row
      FROM world.object_priors
     WHERE workspace_id = v_ws
       AND cap_diameter_mm IS NOT NULL
       AND abs(cap_diameter_mm - p_cap_diameter_mm) <= v_tol
     ORDER BY abs(cap_diameter_mm - p_cap_diameter_mm) ASC, updated_at DESC
     LIMIT 1;
    IF FOUND THEN
      v_match := 'diameter_mm';
    END IF;
  END IF;

  IF v_match IS NULL THEN
    RETURN NULL;
  END IF;

  RETURN jsonb_build_object(
    'object_key', v_row.object_key,
    'label', v_row.label,
    'cap_diameter_mm', v_row.cap_diameter_mm,
    'stiffness_nm_per_rad', v_row.stiffness_nm_per_rad,
    'recommended_force_profile', v_row.recommended_force_profile,
    'recommended_max_torque_nm', v_row.recommended_max_torque_nm,
    'uncap_turns', v_row.uncap_turns,
    'uncap_turns_min', v_row.uncap_turns_min,
    'uncap_turns_max', v_row.uncap_turns_max,
    'uncap_step_deg', v_row.uncap_step_deg,
    'breakaway_tq6_nm', v_row.breakaway_tq6_nm,
    'pitch_mm_per_rev', v_row.pitch_mm_per_rev,
    'closure_type', v_row.closure_type,
    'payload_class', v_row.payload_class,
    'last_verdict', v_row.last_verdict,
    'has_embedding', (v_row.embedding IS NOT NULL),
    'sample_count', v_row.sample_count,
    'last_plan_id', v_row.last_plan_id,
    'meta', v_row.meta,
    'updated_at', to_char(v_row.updated_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"'),
    'match_kind', v_match,
    'cosine_distance', CASE WHEN v_dist IS NOT NULL THEN round(v_dist::numeric, 4)::double precision ELSE NULL END
  );
END $$ LANGUAGE plpgsql STABLE;

-- ---------------------------------------------------------------------------
-- 4. Single-round-trip telemetry persistence + probe evaluation + regrading
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION evidence.record_probe_telemetry(
  p_workspace text,
  p_exec_id text,
  p_plan_id text,
  p_arm_id text,
  p_bytes bytea,
  p_kp_key text,
  p_aborted boolean DEFAULT false,
  p_so101_baseline float8[] DEFAULT NULL,
  p_so101_samples jsonb DEFAULT NULL,
  p_thresholds jsonb DEFAULT NULL
) RETURNS jsonb AS $$
DECLARE
  v_sha text;
  v_tel jsonb;
  v_traj_bytes bytea;
  v_traj jsonb;
  v_urdf text;
  v_gs jsonb := NULL;
  v_pr jsonb := NULL;
  v_obs_id bigint := NULL;
  v_summary jsonb := '{}'::jsonb;
BEGIN
  v_tel := convert_from(p_bytes, 'UTF8')::jsonb;
  v_gs := rebot_summarize_grasp_telemetry(v_tel);
  IF v_gs = 'null'::jsonb THEN
    v_gs := NULL;
  END IF;

  IF NOT COALESCE(p_aborted, false) THEN
    SELECT b.bytes INTO v_traj_bytes
      FROM evidence.plan p
      JOIN evidence.blob b ON b.sha256 = p.blob_sha
     WHERE p.plan_id = p_plan_id;
    SELECT urdf INTO v_urdf FROM world.robot_model ORDER BY created_at LIMIT 1;
    IF v_traj_bytes IS NOT NULL AND v_urdf IS NOT NULL THEN
      v_traj := convert_from(v_traj_bytes, 'UTF8')::jsonb;
      v_pr := rebot_evaluate_probe(v_urdf, v_traj, v_tel, p_so101_baseline, p_so101_samples, p_thresholds);
      IF v_pr = 'null'::jsonb THEN
        v_pr := NULL;
      END IF;
    END IF;
  END IF;

  IF v_gs IS NOT NULL THEN
    v_summary := v_summary || jsonb_build_object('grasp_summary', v_gs);
  END IF;
  IF v_pr IS NOT NULL THEN
    v_summary := v_summary || jsonb_build_object('probe_result', v_pr);
  END IF;

  v_sha := telemetry_record(p_exec_id, p_plan_id, p_arm_id, p_bytes, p_kp_key, v_summary);

  IF v_gs IS NOT NULL OR v_pr IS NOT NULL THEN
    INSERT INTO evidence.probe_observation (
      workspace_id, plan_id, exec_id, arm_id,
      probe_kind, verdict, detached, closure_hint, contact_detected, payload_class,
      grasp_summary, probe_result, so101_load_delta
    ) VALUES (
      COALESCE(NULLIF(p_workspace, ''), 'default'),
      p_plan_id, p_exec_id, p_arm_id,
      v_pr->>'probe_kind',
      v_pr->>'verdict',
      CASE WHEN v_pr ? 'detached' THEN (v_pr->>'detached')::boolean ELSE NULL END,
      v_pr->>'closure_hint',
      CASE WHEN v_pr ? 'contact_detected' THEN (v_pr->>'contact_detected')::boolean ELSE NULL END,
      v_pr->>'estimated_payload_class',
      v_gs,
      v_pr,
      CASE WHEN v_pr ? 'so101_load_delta_pct' AND jsonb_typeof(v_pr->'so101_load_delta_pct') = 'number'
           THEN (v_pr->>'so101_load_delta_pct')::double precision ELSE NULL END
    )
    RETURNING obs_id INTO v_obs_id;
  END IF;

  RETURN jsonb_build_object(
    'blob_sha', v_sha,
    'obs_id', v_obs_id,
    'grasp_summary', v_gs,
    'probe_result', v_pr
  );
END $$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION evidence.regrade_probe_observations(
  p_workspace text DEFAULT 'default',
  p_probe_kind text DEFAULT NULL,
  p_thresholds jsonb DEFAULT NULL,
  p_limit int DEFAULT 200
) RETURNS TABLE(
  plan_id text,
  exec_id text,
  probe_kind text,
  verdict text,
  probe_result jsonb
) AS $$
DECLARE
  v_urdf text;
BEGIN
  SELECT urdf INTO v_urdf FROM world.robot_model ORDER BY created_at LIMIT 1;
  IF v_urdf IS NULL THEN
    RAISE EXCEPTION 'no robot model seeded (world.robot_model)';
  END IF;

  RETURN QUERY
  WITH scored AS (
    SELECT t.plan_id,
           t.exec_id,
           rebot_evaluate_probe(
             v_urdf,
             convert_from(pb.bytes, 'UTF8')::jsonb,
             convert_from(tb.bytes, 'UTF8')::jsonb,
             NULL,
             NULL,
             p_thresholds
           ) AS pr,
           t.created_at
      FROM evidence.telemetry t
      JOIN evidence.blob tb ON tb.sha256 = t.blob_sha
      JOIN evidence.plan p ON p.plan_id = t.plan_id
      JOIN evidence.blob pb ON pb.sha256 = p.blob_sha
      JOIN evidence.episode e ON e.episode_id = p.episode_id
     WHERE e.workspace_id = COALESCE(NULLIF(p_workspace, ''), 'default')
       AND t.arm_id = 'b601'
     ORDER BY t.created_at DESC
     LIMIT greatest(1, least(1000, COALESCE(p_limit, 200)))
  )
  SELECT s.plan_id,
         s.exec_id,
         s.pr->>'probe_kind' AS probe_kind,
         s.pr->>'verdict' AS verdict,
         s.pr AS probe_result
    FROM scored s
   WHERE s.pr IS NOT NULL
     AND s.pr <> 'null'::jsonb
     AND (p_probe_kind IS NULL OR s.pr->>'probe_kind' = p_probe_kind);
END $$ LANGUAGE plpgsql STABLE;

-- ---------------------------------------------------------------------------
-- 5. Single-round-trip SO-101 planning & return-home RPCs
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION plan_so101_one(
  p_workspace text,
  p_pose jsonb,
  p_targets jsonb,
  p_options jsonb DEFAULT '{}'::jsonb,
  p_gripper_mode text DEFAULT 'none',
  p_arm_id text DEFAULT 'so101'
) RETURNS jsonb AS $$
DECLARE
  v_q float8[];
  v_opts jsonb := COALESCE(p_options, '{}'::jsonb);
  v_result jsonb;
  v_payload jsonb;
  v_summary jsonb;
  v_pid text;
BEGIN
  IF jsonb_typeof(p_pose) = 'object' AND p_pose ? 'q' THEN
    v_q := jsonb_numbers(p_pose->'q');
  ELSIF jsonb_typeof(p_pose) = 'array' THEN
    v_q := jsonb_numbers(p_pose);
  ELSE
    RAISE EXCEPTION 'p_pose must be a pose object with q or a joint angle array';
  END IF;

  v_opts := v_opts || jsonb_build_object('arm_id', p_arm_id);
  v_result := rebot_plan_so101(v_q, p_targets, v_opts, COALESCE(NULLIF(p_gripper_mode, ''), 'none'));
  v_payload := v_result->'payload';
  v_summary := v_result->'summary';
  v_pid := _plan_persist(
    COALESCE(NULLIF(p_workspace, ''), 'default'),
    p_arm_id,
    v_payload,
    v_summary,
    jsonb_build_object('q', to_jsonb(v_q), 'arm_kind', 'so101')
  );
  RETURN jsonb_build_object('plan_id', v_pid, 'summary', v_summary, 'payload', v_payload);
END $$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION plan_so101_home_one(
  p_workspace text,
  p_pose jsonb,
  p_options jsonb DEFAULT '{}'::jsonb,
  p_arm_id text DEFAULT 'so101'
) RETURNS jsonb AS $$
DECLARE
  v_q float8[];
  v_opts jsonb := COALESCE(p_options, '{}'::jsonb);
  v_result jsonb;
  v_payload jsonb;
  v_summary jsonb;
  v_pid text;
BEGIN
  IF jsonb_typeof(p_pose) = 'object' AND p_pose ? 'q' THEN
    v_q := jsonb_numbers(p_pose->'q');
  ELSIF jsonb_typeof(p_pose) = 'array' THEN
    v_q := jsonb_numbers(p_pose);
  ELSE
    RAISE EXCEPTION 'p_pose must be a pose object with q or a joint angle array';
  END IF;

  v_opts := v_opts || jsonb_build_object('arm_id', p_arm_id);
  v_result := rebot_plan_so101_home(v_q, v_opts);
  v_payload := v_result->'payload';
  v_summary := v_result->'summary';
  v_pid := _plan_persist(
    COALESCE(NULLIF(p_workspace, ''), 'default'),
    p_arm_id,
    v_payload,
    v_summary,
    jsonb_build_object('q', to_jsonb(v_q), 'arm_kind', 'so101', 'kind', 'home')
  );
  RETURN jsonb_build_object('plan_id', v_pid, 'summary', v_summary, 'payload', v_payload);
END $$ LANGUAGE plpgsql;

-- ---------------------------------------------------------------------------
-- 6. LLM probe-routing eval run tracking (eval.probe_routing_run / _case)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS eval.probe_routing_run (
  run_id       bigserial PRIMARY KEY,
  workspace_id text NOT NULL DEFAULT 'default',
  model        text NOT NULL,
  llm_host     text,
  git_sha      text,
  mode         text NOT NULL DEFAULT 'live' CHECK (mode IN ('live', 'offline')),
  passed_count integer NOT NULL,
  total_count  integer NOT NULL,
  duration_s   double precision,
  meta         jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval.probe_routing_case (
  case_id       bigserial PRIMARY KEY,
  run_id        bigint NOT NULL REFERENCES eval.probe_routing_run(run_id) ON DELETE CASCADE,
  scenario_name text NOT NULL,
  passed        boolean NOT NULL,
  tool_calls    integer NOT NULL DEFAULT 0,
  duration_s    double precision,
  errors        jsonb NOT NULL DEFAULT '[]'::jsonb,
  trace         jsonb NOT NULL DEFAULT '[]'::jsonb,
  created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_probe_routing_case_run
  ON eval.probe_routing_case (run_id);

CREATE OR REPLACE FUNCTION eval.record_probe_routing_run(
  p_workspace text,
  p_model text,
  p_mode text,
  p_git_sha text,
  p_llm_host text,
  p_duration_s double precision,
  p_cases jsonb,
  p_meta jsonb DEFAULT '{}'::jsonb
) RETURNS jsonb AS $$
DECLARE
  v_run_id bigint;
  v_total int := 0;
  v_passed int := 0;
  v_item jsonb;
BEGIN
  IF p_cases IS NULL OR jsonb_typeof(p_cases) <> 'array' THEN
    RAISE EXCEPTION 'p_cases must be a jsonb array';
  END IF;

  SELECT count(*)::int,
         count(*) FILTER (WHERE COALESCE((c->>'passed')::boolean, false))::int
    INTO v_total, v_passed
    FROM jsonb_array_elements(p_cases) c;

  INSERT INTO eval.probe_routing_run (
    workspace_id, model, llm_host, git_sha, mode,
    passed_count, total_count, duration_s, meta
  ) VALUES (
    COALESCE(NULLIF(p_workspace, ''), 'default'),
    COALESCE(NULLIF(p_model, ''), 'unknown'),
    NULLIF(p_llm_host, ''),
    NULLIF(p_git_sha, ''),
    CASE WHEN lower(COALESCE(p_mode, 'live')) = 'offline' THEN 'offline' ELSE 'live' END,
    v_passed,
    v_total,
    p_duration_s,
    COALESCE(p_meta, '{}'::jsonb)
  )
  RETURNING run_id INTO v_run_id;

  FOR v_item IN SELECT value FROM jsonb_array_elements(p_cases) LOOP
    INSERT INTO eval.probe_routing_case (
      run_id, scenario_name, passed, tool_calls, duration_s, errors, trace
    ) VALUES (
      v_run_id,
      COALESCE(v_item->>'scenario_name', 'unknown'),
      COALESCE((v_item->>'passed')::boolean, false),
      COALESCE((v_item->>'tool_calls')::int, 0),
      NULLIF(v_item->>'duration_s', '')::double precision,
      COALESCE(v_item->'errors', '[]'::jsonb),
      COALESCE(v_item->'trace', '[]'::jsonb)
    );
  END LOOP;

  RETURN jsonb_build_object(
    'run_id', v_run_id,
    'passed_count', v_passed,
    'total_count', v_total
  );
END $$ LANGUAGE plpgsql;
