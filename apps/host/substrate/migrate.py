"""Idempotent substrate migrator & URDF seeder.

Creates `rebot_kinematics` extension (refreshing it cleanly when `--refresh-ext`
is passed), applies `migrations/00*.sql` in lexical order, records applied
checksums in `substrate_migrations`, and seeds/updates `world.robot_model`
by content hash for both B601-RS and SO-101 URDFs.

Safe to re-run at any time (fresh database OR existing cluster).
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import psycopg

HERE = Path(__file__).resolve().parent
MIGRATIONS_DIR = HERE / "migrations"
DEFAULT_URDF = HERE.parent / "lib" / "cad" / "ReBot_Arm_RS.urdf"
DEFAULT_SO101_URDF = HERE.parent / "lib" / "cad" / "SO101_Arm.urdf"


def _seed_urdf(conn, path: Path | None, prefix: str) -> None:
    if not path or not path.is_file():
        return
    urdf_text = path.read_text(encoding="utf-8")
    model_id = f"{prefix}-{hashlib.sha256(urdf_text.encode('utf-8')).hexdigest()[:12]}"
    with conn.transaction():
        conn.execute(
            "INSERT INTO world.robot_model(model_id, urdf) VALUES (%s, %s) "
            "ON CONFLICT (model_id) DO NOTHING",
            (model_id, urdf_text),
        )


def migrate(
    dsn: str,
    urdf_path: Path | None = DEFAULT_URDF,
    force: bool = False,
    refresh_ext: bool = False,
) -> list[str]:
    applied: list[str] = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        if refresh_ext:
            conn.execute("DROP EXTENSION IF EXISTS rebot_kinematics CASCADE")
            force = True
        conn.execute("CREATE EXTENSION IF NOT EXISTS rebot_kinematics")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS substrate_migrations ("
            "  name       text PRIMARY KEY,"
            "  sha256     text NOT NULL,"
            "  applied_at timestamptz NOT NULL DEFAULT now()"
            ")"
        )
        known = dict(conn.execute("SELECT name, sha256 FROM substrate_migrations").fetchall())

        files = sorted(MIGRATIONS_DIR.glob("00*.sql"))
        for path in files:
            sql = path.read_text(encoding="utf-8")
            sha = hashlib.sha256(sql.encode("utf-8")).hexdigest()
            if not force and known.get(path.name) == sha:
                continue
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO substrate_migrations(name, sha256, applied_at) "
                    "VALUES (%s, %s, now()) "
                    "ON CONFLICT (name) DO UPDATE SET sha256 = EXCLUDED.sha256, applied_at = now()",
                    (path.name, sha),
                )
            applied.append(path.name)

        # Prune stale ledger rows after squashing migrations.
        active_names = [p.name for p in files]
        if active_names:
            with conn.transaction():
                conn.execute(
                    "DELETE FROM substrate_migrations WHERE NOT (name = ANY(%s))",
                    (active_names,),
                )

        # Content-hashed seeding: a URDF edit inserts a newer row picked up via created_at DESC.
        _seed_urdf(conn, urdf_path, "rebot-arm-rs")
        _seed_urdf(conn, DEFAULT_SO101_URDF, "so101-arm")
    return applied


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", default=os.environ.get("REBOT_PG_DSN", ""))
    ap.add_argument("--urdf", default=str(DEFAULT_URDF))
    ap.add_argument("--force", action="store_true", help="Re-apply all migrations even if unchanged")
    ap.add_argument("--refresh-ext", action="store_true",
                    help="Drop/recreate rebot_kinematics extension (picks up new Rust #[pg_extern] bindings) and re-apply migrations")
    args = ap.parse_args()
    if not args.dsn:
        raise SystemExit("REBOT_PG_DSN or --dsn is required")
    urdf = Path(args.urdf) if args.urdf else None
    applied = migrate(args.dsn, urdf_path=urdf, force=args.force, refresh_ext=args.refresh_ext)
    print("substrate migrate OK (%d applied: %s)" % (len(applied), ", ".join(applied) or "up-to-date"))


if __name__ == "__main__":
    main()
