-- 0002_seeds.sql — idempotent arm config (B601 + SO-101) and bench intrinsics seeds.

SET client_min_messages = warning;

-- 0004_seed_b601_config.sql — complete required-config seed for arm 'b601'.
-- Combines physical model, motion/via/rate tuning, calibration gates, oracle
-- attribution thresholds, and learning gates in one idempotent statement.
-- Preserves any operator-tuned keys already present in world.arm_config.

WITH seed(doc) AS (
  VALUES ('{
    "gravity": 9.80665,
    "limits": [[-2.80,2.80],[0.0,3.14],[0.0,3.14],[-1.57,1.57],[-1.57,1.57],[-3.14,3.14]],
    "link_inertials": [
      ["link1",0.4655,[0.00817652,0.00122584,0.03314197]],
      ["link2",1.5520,[-0.11786481,-0.00342226,-0.02715519]],
      ["link3",1.2520,[0.10342715,-0.06641379,-0.02710687]],
      ["link4",0.4600,[0.04755445,-0.04411135,-0.03141119]],
      ["link5",0.2012,[0.01144006,0.00000479,0.03804875]],
      ["link6",0.1000,[0.00001802,0.00000002,0.00434806]],
      ["gripper_end",0.6500,[-0.11275169,0.00012844,-0.00000573]]
    ],
    "link_radii": [0.055,0.055,0.050,0.045,0.035,0.030,0.020],
    "tool": {"xyz":[0.0,0.0,0.16621],"rpy":[3.1416,-1.5708,0.0]},
    "gripper": {"motor7_open":4.90,"motor7_closed":-0.015,"rad_per_mm":0.0412},
    "collision": {"clearance":0.012,"link_radius_max":0.85},
    "motion": {
      "default_min_z":0.04,"sag_limit_rad":0.15,"tau_sag_scale":0.45,"vertical_sag_scale":0.50,"limit_tol":0.002,"max_joint_step":0.5,
      "ramp_s":0.25,"min_cruise_speed":0.25,"min_seconds":0.3,"max_seconds":25.0,
      "peak_speed":0.5,"gripper_peak_speed":3.0,
      "default_hz":50.0,"corner_radius_rad":0.05,"chain_line_samples":40.0,"chain_fillet_samples":16.0
    },
    "calibration": {
      "min_poses":6,"max_camera_m":5.0,"max_tip_m":0.20
    },
    "oracle": {
      "pixel_error_mm":10.0,"tip_error_mm":8.0,"hold_error_rad":0.030,
      "witness_drift_px":2.0,"witness_scale_tol":0.05,"sag_correlation":0.8,
      "tip_vector_coherence":0.8,"zero_bias_spread_rad":0.005,"reach_fraction":0.9,
      "placement_xy_mm":10.0,"placement_z_tol_mm":5.0,"ik_residual_mm":10.0
    },
    "learning": {
      "rig_max_age_days":30.0,"tag_growth_px":2.0,"ewma_alpha":0.3,
      "marker_min_usable":3,"marker_spread_max_mm":6.0,"holdout_max_px":3.0,
      "tag_prior_depth":0.01,"sag_min_holds":30,"sag_huber_rad":0.010,
      "sag_validate_max_mrad":15.0,"sag_validate_ratio":2.0,
      "sag_span_radius_m":0.10,"sag_span_height_m":0.05,"accuracy_min_n":3,
      "accuracy_radius_edges":[0.10,0.20,0.30,0.40,0.50,0.60],
      "accuracy_height_edges":[0.00,0.10,0.20,0.30,0.40],"accuracy_sectors":8,
      "coverage_max_poses":12,"coverage_hold_s":2.0,"coverage_perturbations":24,
      "coverage_max_reach_m":0.75
    }
  }'::jsonb)
)
INSERT INTO world.arm_config (arm_id, config_doc)
SELECT 'b601', doc FROM seed
ON CONFLICT (arm_id) DO UPDATE
  SET config_doc = jsonb_set(
        (SELECT doc FROM seed) || world.arm_config.config_doc,
        '{motion}',
        ((SELECT doc->'motion' FROM seed) || COALESCE(world.arm_config.config_doc->'motion', '{}'::jsonb))
      ),
      updated_at = now();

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

-- 0005_seed_bench_intrinsics.sql — seed the bench-default 1080x1920 portrait
-- intrinsics idempotently without clobbering any operator-chosen default.

DO $$
DECLARE
  has_other_default boolean;
  d jsonb := $calib$
{
  "format": "rebot-camera-calib",
  "version": 1,
  "created": "2026-11-13T16:32:21",
  "device": "4f68b7f34a702b1c043f44fcf805ac9a63e2a3d9",
  "image_size": [1080, 1920],
  "K": [
    [1375.1456325989602, 0.0, 521.8416180690382],
    [0.0, 1373.745953857104, 961.060237213127],
    [0.0, 0.0, 1.0]
  ],
  "dist": [
    0.11764551449199466,
    -0.3186013174363159,
    -0.0013080819267459573,
    -0.002634550024215069,
    0.3085010023144166
  ],
  "rms": 0.2633247485845523,
  "board": {"cols": 9, "rows": 7, "square_m": 0.02},
  "views": 20,
  "source_captures": [
    "20261113T082921Z-cf0c41", "20261113T082925Z-53ddb6", "20261113T082930Z-423792",
    "20261113T082940Z-2e1701", "20261113T082943Z-2ee0e2", "20261113T082956Z-a7a818",
    "20261113T083003Z-4f88e2", "20261113T083006Z-bbcf1e", "20261113T083010Z-23bc27",
    "20261113T083019Z-061366", "20261113T083023Z-9d1bf5", "20261113T083029Z-9fa5f1",
    "20261113T083033Z-53f05e", "20261113T083037Z-02ba41", "20261113T083039Z-3ec757",
    "20261113T083043Z-643cec", "20261113T083047Z-2c71d3", "20261113T083049Z-044947",
    "20261113T083057Z-0f787d", "20261113T083129Z-5d68a4"
  ],
  "notes": "pinhole + radial/tangential; rescale with calib.scale_K for other sizes",
  "orientation_deg": 0
}
$calib$::jsonb;
BEGIN
  SELECT EXISTS (
    SELECT 1 FROM world.calibration
     WHERE is_default AND calib_fingerprint <> '9acd8707e4ad'
  ) INTO has_other_default;

  INSERT INTO world.calibration(calib_fingerprint, K, dist, image_size, calib_doc, is_default)
  VALUES ('9acd8707e4ad', d->'K', d->'dist', d->'image_size', d, NOT has_other_default)
  ON CONFLICT (calib_fingerprint) DO UPDATE
    SET K          = EXCLUDED.K,
        dist       = EXCLUDED.dist,
        image_size = EXCLUDED.image_size,
        calib_doc  = EXCLUDED.calib_doc,
        is_default = CASE WHEN has_other_default THEN world.calibration.is_default ELSE true END;
END $$;

-- 0007_seed_so101_config.sql — idempotent registration & physical-model seed
-- for a cooperating SO-101 follower arm (`arm_id = 'so101'`).
-- Preserves any operator-tuned keys already present in world.arm_config.

INSERT INTO world.arm (arm_id, name, urdf_fingerprint, zeros_key, kp_key, joint_ids)
VALUES (
  'so101',
  'SO-101 Follower',
  'so101-stock-08510214',
  'lerobot-calib',
  'sts3215-default',
  '[1,2,3,4,5,6]'::jsonb
)
ON CONFLICT (arm_id) DO NOTHING;

WITH seed(doc) AS (
  VALUES ('{
    "arm_kind": "so101",
    "base_pose": [0.55, 0.0, 0.0, 0.0, 0.0, 3.14159265],
    "limits": [[-1.91986,1.91986],[-1.74533,1.74533],[-1.69,1.69],[-1.65806,1.65806],[-2.74385,2.84121]],
    "gripper": {"motor6_open": 1.5, "motor6_closed": 0.0, "lower": -0.174533, "upper": 1.74533},
    "collision": {"clearance": 0.015, "min_inter_arm_clearance_m": 0.02},
    "motion": {
      "default_min_z": 0.01,
      "default_hz": 50.0,
      "peak_speed": 2.0,
      "max_joint_step": 0.6,
      "min_seconds": 0.3,
      "max_seconds": 25.0
    }
  }'::jsonb)
)
INSERT INTO world.arm_config (arm_id, config_doc)
SELECT 'so101', doc FROM seed
ON CONFLICT (arm_id) DO UPDATE
  SET config_doc = (SELECT doc FROM seed) || world.arm_config.config_doc,
      updated_at = now();
