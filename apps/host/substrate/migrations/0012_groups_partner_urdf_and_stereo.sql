-- 0012_groups_partner_urdf_and_stereo.sql — durable multi-arm plan groups
-- (eliminating local .group.json files), durable partner_arm provenance in
-- evidence.plan.snapshot (eliminating in-memory _PLAN_PARTNER_ARM cache),
-- and zero-XML-over-the-wire inter-arm collision RPCs using seeded URDFs in
-- world.robot_model.
SET client_min_messages = warning;

-- ---------------------------------------------------------------------------
-- 1. Durable plan_group metadata + atomic save / fetch RPCs
-- ---------------------------------------------------------------------------
ALTER TABLE evidence.plan_group
  ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
  ADD COLUMN IF NOT EXISTS expires_at timestamptz;

CREATE OR REPLACE FUNCTION plan_group_save(
  p_workspace text,
  p_group_id text,
  p_sync text,
  p_align text,
  p_frame text,
  p_base_poses jsonb,
  p_plans jsonb,
  p_summaries jsonb,
  p_inter_arm jsonb DEFAULT NULL,
  p_ttl_s double precision DEFAULT 600.0
) RETURNS jsonb AS $$
DECLARE
  v_ws text := COALESCE(NULLIF(p_workspace, ''), 'default');
  v_arm_ids text[];
  v_arm_id text;
  v_plan_ids jsonb := '{}'::jsonb;
  v_pid text;
  v_tdoc jsonb;
  v_sum jsonb;
  v_raw bytea;
  v_sha text;
  v_rv_id bigint := NULL;
  v_meta jsonb;
  v_exp timestamptz := now() + make_interval(secs => greatest(30.0, COALESCE(p_ttl_s, 600.0)));
BEGIN
  IF p_group_id IS NULL OR trim(p_group_id) = '' THEN
    RAISE EXCEPTION 'p_group_id is required';
  END IF;
  IF p_plans IS NULL OR jsonb_typeof(p_plans) <> 'object' THEN
    RAISE EXCEPTION 'p_plans must be a jsonb object of {arm_id: {plan_id?, payload}}';
  END IF;

  SELECT array_agg(k ORDER BY k) INTO v_arm_ids
    FROM jsonb_object_keys(p_plans) AS k;
  IF v_arm_ids IS NULL OR array_length(v_arm_ids, 1) < 2 THEN
    RAISE EXCEPTION 'plan_group_save requires at least two arms';
  END IF;

  FOREACH v_arm_id IN ARRAY v_arm_ids LOOP
    PERFORM _ensure_workspace_arm(v_ws, v_arm_id);
  END LOOP;

  INSERT INTO evidence.episode (episode_id, workspace_id, arm_ids, kind)
  VALUES (p_group_id, v_ws, to_jsonb(v_arm_ids), 'execution')
  ON CONFLICT (episode_id) DO NOTHING;

  INSERT INTO evidence.plan_group (group_id, episode_id, workspace_id, arm_ids, metadata, expires_at)
  VALUES (p_group_id, p_group_id, v_ws, to_jsonb(v_arm_ids), '{}'::jsonb, v_exp)
  ON CONFLICT (group_id) DO UPDATE
    SET arm_ids = EXCLUDED.arm_ids,
        expires_at = EXCLUDED.expires_at;

  FOREACH v_arm_id IN ARRAY v_arm_ids LOOP
    v_tdoc := COALESCE(p_plans->v_arm_id->'payload', p_plans->v_arm_id);
    v_pid := COALESCE(
      NULLIF(p_plans->v_arm_id->>'plan_id', ''),
      p_group_id || '-' || v_arm_id
    );
    v_sum := COALESCE(p_summaries->v_arm_id, '{}'::jsonb);
    v_raw := convert_to(v_tdoc::text, 'UTF8');
    v_sha := encode(digest(v_raw, 'sha256'), 'hex');

    INSERT INTO evidence.blob (sha256, kind, bytes, size_bytes, status)
    VALUES (v_sha, 'trajectory', v_raw, octet_length(v_raw), 'verified')
    ON CONFLICT (sha256) DO UPDATE SET created_at = now();

    INSERT INTO evidence.plan (plan_id, episode_id, group_id, arm_id, blob_sha, metadata, snapshot, expires_at)
    VALUES (
      v_pid,
      p_group_id,
      p_group_id,
      v_arm_id,
      v_sha,
      v_sum,
      jsonb_build_object(
        'group_id', p_group_id,
        'sync', p_sync,
        'partner_arm', (SELECT a FROM unnest(v_arm_ids) a WHERE a <> v_arm_id LIMIT 1)
      ),
      v_exp
    )
    ON CONFLICT (plan_id) DO UPDATE
      SET group_id = EXCLUDED.group_id,
          blob_sha = EXCLUDED.blob_sha,
          metadata = EXCLUDED.metadata,
          snapshot = EXCLUDED.snapshot,
          expires_at = EXCLUDED.expires_at;

    v_plan_ids := v_plan_ids || jsonb_build_object(v_arm_id, v_pid);
  END LOOP;

  IF lower(COALESCE(p_sync, 'simultaneous')) = 'rendezvous' THEN
    INSERT INTO coord.rendezvous (group_id, arm_a, arm_b)
    VALUES (p_group_id, v_arm_ids[1], v_arm_ids[2])
    RETURNING id INTO v_rv_id;
  END IF;

  v_meta := jsonb_build_object(
    'group_id', p_group_id,
    'sync', COALESCE(p_sync, 'simultaneous'),
    'align', COALESCE(p_align, 'retime'),
    'frame', COALESCE(p_frame, 'world'),
    'base_poses', COALESCE(p_base_poses, '{}'::jsonb),
    'plans', v_plan_ids,
    'summaries', COALESCE(p_summaries, '{}'::jsonb),
    'inter_arm', p_inter_arm,
    'rendezvous_id', v_rv_id
  );

  UPDATE evidence.plan_group
     SET metadata = v_meta,
         expires_at = v_exp
   WHERE group_id = p_group_id;

  RETURN jsonb_build_object(
    'group_id', p_group_id,
    'plans', v_plan_ids,
    'rendezvous_id', v_rv_id,
    'metadata', v_meta
  );
END $$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION group_fetch(
  p_group_id text,
  p_max_age_s double precision DEFAULT NULL
) RETURNS jsonb AS $$
DECLARE
  v_row evidence.plan_group%ROWTYPE;
  v_age double precision;
  v_expired boolean;
  v_out jsonb;
BEGIN
  SELECT * INTO v_row FROM evidence.plan_group WHERE group_id = p_group_id;
  IF NOT FOUND THEN
    RETURN NULL;
  END IF;
  v_age := extract(epoch FROM (now() - v_row.created_at))::double precision;
  v_expired := CASE
    WHEN p_max_age_s IS NOT NULL THEN v_age > p_max_age_s
    WHEN v_row.expires_at IS NOT NULL THEN now() > v_row.expires_at
    ELSE false
  END;
  v_out := COALESCE(v_row.metadata, '{}'::jsonb) || jsonb_build_object(
    'group_id', v_row.group_id,
    'arm_ids', v_row.arm_ids,
    'created_at', extract(epoch FROM v_row.created_at)::double precision,
    'age_s', v_age,
    'expired', v_expired
  );
  RETURN v_out;
END $$ LANGUAGE plpgsql STABLE;

-- ---------------------------------------------------------------------------
-- 2. Durable partner_arm provenance in evidence.plan.snapshot
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION plan_set_partner(
  p_plan_id text,
  p_partner_arm text
) RETURNS boolean AS $$
DECLARE
  v_arm text := NULLIF(lower(trim(COALESCE(p_partner_arm, ''))), '');
  v_cnt int;
BEGIN
  IF p_plan_id IS NULL OR v_arm IS NULL THEN
    RETURN false;
  END IF;
  UPDATE evidence.plan
     SET snapshot = COALESCE(snapshot, '{}'::jsonb) || jsonb_build_object('partner_arm', v_arm)
   WHERE plan_id = p_plan_id;
  GET DIAGNOSTICS v_cnt = ROW_COUNT;
  RETURN v_cnt > 0;
END $$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION plan_get_partner(
  p_plan_id text
) RETURNS text AS $$
  SELECT NULLIF(lower(trim(COALESCE(snapshot->>'partner_arm', ''))), '')
    FROM evidence.plan
   WHERE plan_id = p_plan_id;
$$ LANGUAGE sql STABLE;

-- ---------------------------------------------------------------------------
-- 3. Zero-XML-over-the-wire inter-arm collision RPCs using world.robot_model
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION _robot_urdf_for(p_kind text) RETURNS text AS $$
DECLARE
  v_urdf text;
BEGIN
  IF lower(COALESCE(p_kind, 'b601')) = 'so101' THEN
    SELECT urdf INTO v_urdf
      FROM world.robot_model
     WHERE lower(model_id) LIKE 'so101%'
     ORDER BY created_at DESC
     LIMIT 1;
  ELSE
    SELECT urdf INTO v_urdf
      FROM world.robot_model
     WHERE lower(model_id) NOT LIKE 'so101%'
     ORDER BY created_at ASC
     LIMIT 1;
  END IF;
  IF v_urdf IS NULL THEN
    RAISE EXCEPTION 'robot model URDF for % not seeded in world.robot_model', p_kind;
  END IF;
  RETURN v_urdf;
END $$ LANGUAGE plpgsql STABLE;

CREATE OR REPLACE FUNCTION check_inter_arm_pose_one(
  p_b601_q float8[],
  p_b601_jaw_m double precision,
  p_b601_base_pose float8[],
  p_so101_q float8[],
  p_so101_jaw_rad double precision,
  p_so101_base_pose float8[]
) RETURNS jsonb AS $$
  SELECT rebot_inter_arm_clearance(
    _robot_urdf_for('b601'), p_b601_q, p_b601_jaw_m, p_b601_base_pose,
    _robot_urdf_for('so101'), p_so101_q, p_so101_jaw_rad, p_so101_base_pose
  );
$$ LANGUAGE sql STABLE;

CREATE OR REPLACE FUNCTION check_inter_arm_path_one(
  p_b601_traj jsonb,
  p_b601_base_pose float8[],
  p_so101_traj jsonb,
  p_so101_base_pose float8[],
  p_min_clearance_m double precision DEFAULT 0.015,
  p_samples integer DEFAULT 60
) RETURNS jsonb AS $$
  SELECT rebot_inter_arm_path_safe(
    _robot_urdf_for('b601'), p_b601_traj, p_b601_base_pose,
    _robot_urdf_for('so101'), p_so101_traj, p_so101_base_pose,
    p_min_clearance_m, p_samples
  );
$$ LANGUAGE sql STABLE;
