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
