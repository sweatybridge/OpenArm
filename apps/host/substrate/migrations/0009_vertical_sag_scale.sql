-- 0009_vertical_sag_scale.sql — raise default B601 vertical_sag_scale from 0.20 to 0.50 (Issue #17 P1).
-- Bench validation showed scale=0.20 under-compensated vertical top-down holds by -9.1 to -11.3 mm
-- (commanding +7.8-7.9 mm against 17.0-19.1 mm physical sag); 0.50 brings net Z error within
-- +0.4 to +2.8 mm, matching horizontal holds. Preserves any custom operator override != 0.20.

UPDATE world.arm_config
SET config_doc = jsonb_set(
      config_doc,
      '{motion,vertical_sag_scale}',
      '0.50'::jsonb
    ),
    updated_at = now()
WHERE arm_id = 'b601'
  AND (config_doc->'motion'->>'vertical_sag_scale')::double precision = 0.20;
