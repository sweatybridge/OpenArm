-- 0007_sag_provenance.sql — key learning.sag_map on MIT gravity feedforward
-- (`with_tau`) and dynamics model provenance (`dynamics_key`, Issue #16 P0) so
-- legacy pre-tau_ff / pre-dynamics-URDF maps cannot double-compensate active
-- trajectories. Safe and idempotent on both fresh and existing databases.

ALTER TABLE learning.sag_map
  ADD COLUMN IF NOT EXISTS with_tau boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS dynamics_key text NOT NULL DEFAULT 'legacy';

DROP INDEX IF EXISTS learning.sag_map_active_idx;
CREATE UNIQUE INDEX IF NOT EXISTS sag_map_active_idx
  ON learning.sag_map(arm_id, rig_fingerprint, kp_key, zeros_key, with_tau, dynamics_key)
  WHERE status = 'active';
