#!/usr/bin/env python3
"""Postgres `rebot_kinematics` tests for SO-101 FK, self-collision, and B601 <-> SO-101
exact `parry3d-f64` inter-arm collision checks + `0007_seed_so101_config.sql`."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import psycopg

HOST_DIR = Path(__file__).resolve().parents[2]
CAD_DIR = HOST_DIR / "lib" / "cad"
for _p in (str(HOST_DIR / "lib"), str(HOST_DIR / "gateway")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import so101_ik  # noqa: E402

DSN = os.environ.get("REBOT_PG_DSN", "postgresql://postgres:rebot@127.0.0.1:5433/postgres")


def main() -> None:
    b601_urdf = (CAD_DIR / "ReBot_Arm_RS.urdf").read_text(encoding="utf-8")
    so101_urdf = (CAD_DIR / "SO101_Arm.urdf").read_text(encoding="utf-8")

    with psycopg.connect(DSN) as conn:
        # 1. Verify SO-101 seed row exists in world.arm and world.arm_config
        arm_row = conn.execute("SELECT arm_id, joint_ids FROM world.arm WHERE arm_id='so101'").fetchone()
        assert arm_row is not None, "so101 missing from world.arm (apply 0007_seed_so101_config.sql)"
        assert arm_row[1] == [1, 2, 3, 4, 5, 6]

        # 2. Verify Rust `rebot_so101_fk` matches Python `so101_ik.forward` to <0.1 mm
        q5 = [0.3, -0.4, 0.6, 0.4, -0.5]
        fk_rust = conn.execute(
            "SELECT rebot_so101_fk(%s, %s::float8[], 0.0::float8)",
            (so101_urdf, q5),
        ).fetchone()[0]
        fk_py = so101_ik.forward(q5)[:3, 3]
        dist_mm = math.dist(fk_rust[:3], fk_py) * 1000.0
        assert dist_mm < 0.1, f"SO-101 FK parity mismatch: {dist_mm:.3f} mm"

        # 3. Verify SO-101 self-collision check returns structured JSON
        sc = conn.execute(
            "SELECT rebot_so101_self_collision(%s, %s::float8[], 0.5::float8)",
            (so101_urdf, q5),
        ).fetchone()[0]
        assert isinstance(sc, dict) and "min_clearance_m" in sc and not sc["collision"], sc

        # 4. Verify exact parry3d inter-arm clearance: separated vs overlapping
        far = conn.execute(
            "SELECT rebot_inter_arm_clearance(%s, %s::float8[], 0.02::float8, %s::float8[], "
            "%s, %s::float8[], 0.5::float8, %s::float8[])",
            (
                b601_urdf, [0.0, 0.3, 0.4, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                so101_urdf, q5, [1.0, 0.0, 0.0, 0.0, 0.0, math.pi],
            ),
        ).fetchone()[0]
        assert not far["collision"] and far["min_clearance_m"] > 0.25, far

        near = conn.execute(
            "SELECT rebot_inter_arm_clearance(%s, %s::float8[], 0.02::float8, %s::float8[], "
            "%s, %s::float8[], 0.5::float8, %s::float8[])",
            (
                b601_urdf, [0.0, 0.3, 0.4, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                so101_urdf, q5, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
        ).fetchone()[0]
        assert near["collision"] and near["min_clearance_m"] <= 0.0, near

        # 5. Verify time-synchronized inter-arm trajectory sweep
        b_traj = {
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.3, 0.4, 0.0, 0.0, 0.0, 4.9]},
                {"t": 1.0, "q": [0.1, 0.4, 0.4, 0.0, 0.0, 0.0, 4.9]},
            ]
        }
        s_traj = {
            "waypoints": [
                {"t": 0.0, "q": [0.0, -0.3, 0.5, 0.4, 0.0, 1.5]},
                {"t": 1.0, "q": [0.2, -0.3, 0.5, 0.4, 0.0, 0.5]},
            ]
        }
        sweep_ok = conn.execute(
            "SELECT rebot_inter_arm_path_safe(%s, %s::jsonb, %s::float8[], "
            "%s, %s::jsonb, %s::float8[], 0.02::float8, 20::int)",
            (
                b601_urdf, json.dumps(b_traj), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                so101_urdf, json.dumps(s_traj), [1.0, 0.0, 0.0, 0.0, 0.0, math.pi],
            ),
        ).fetchone()[0]
        assert sweep_ok["safe"] is True, sweep_ok

        sweep_bad = conn.execute(
            "SELECT rebot_inter_arm_path_safe(%s, %s::jsonb, %s::float8[], "
            "%s, %s::jsonb, %s::float8[], 0.02::float8, 20::int)",
            (
                b601_urdf, json.dumps(b_traj), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                so101_urdf, json.dumps(s_traj), [0.05, 0.0, 0.0, 0.0, 0.0, math.pi],
            ),
        ).fetchone()[0]
        assert sweep_bad["safe"] is False, sweep_bad

    print("PASS: SO-101 FK parity, self-collision, and parry3d inter-arm sweep verified in Postgres")


if __name__ == "__main__":
    main()
