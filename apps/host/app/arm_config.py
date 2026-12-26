"""Loader for `world.arm_config` — the canonical per-arm physical-model config.

In PG mode (`REBOT_PG_DSN` set) the table is the system of record: `load_config()`
reads it via `SubstrateStore.read_arm_config()` and applies it to `b601_ik`.
In file mode it returns `b601_ik.default_config()` unchanged.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import b601_ik


def _open_store(dsn: str):
    sub_dir = str(Path(__file__).resolve().parent.parent / "substrate")
    if sub_dir not in sys.path:
        sys.path.insert(0, sub_dir)
    from store import SubstrateStore
    return SubstrateStore(dsn, pool_size=1)


def load_config(dsn=None, arm_id=None, apply=True, store=None):
    """Return the arm config doc; in PG mode read it from world.arm_config and
    (by default) apply it to b601_ik. Falls back to the defaults if no row exists."""
    arm_id = arm_id or os.environ.get("REBOT_PG_ARM", "b601")
    cfg = b601_ik.default_config()
    if store is not None:
        doc = store.read_arm_config(arm_id)
        if doc is not None:
            cfg = doc
    else:
        dsn = dsn if dsn is not None else os.environ.get("REBOT_PG_DSN", "")
        if dsn:
            tmp = _open_store(dsn)
            try:
                doc = tmp.read_arm_config(arm_id)
                if doc is not None:
                    cfg = doc
            finally:
                tmp.close()
    if apply:
        b601_ik.apply_config(cfg)
    return cfg
