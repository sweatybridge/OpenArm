"""Shared bridge from `apps/host/lib/` (and `gateway/`, `cli/`) to `substrate/`.

Centralizes the `sys.path` hook and lazy `SubstrateStore` / `pg_cli` imports so
individual host modules don't duplicate path wiring.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
APP_DIR = LIB_DIR  # backward-compat alias
HOST_ROOT = LIB_DIR.parent
SUBSTRATE_DIR = HOST_ROOT / "substrate"


def ensure_substrate_path() -> Path:
    """Ensure `apps/host/substrate` is on `sys.path` and return its Path."""
    sub = str(SUBSTRATE_DIR)
    if sub not in sys.path:
        sys.path.insert(0, sub)
    return SUBSTRATE_DIR


def open_store(dsn: str, *, pool_size: int = 8):
    """Open a pooled `SubstrateStore` for `dsn`."""
    ensure_substrate_path()
    from store import SubstrateStore  # noqa: PLC0415

    return SubstrateStore(dsn, pool_size=pool_size)


@contextlib.contextmanager
def store_session(dsn: str, *, pool_size: int = 1):
    """Context manager opening a short-lived `SubstrateStore` and closing on exit."""
    store = open_store(dsn, pool_size=pool_size)
    try:
        yield store
    finally:
        store.close()


def mirror_cli_session(name: str, *, meta=None, files=None) -> None:
    """Invoke `substrate/pg_cli.mirror_session(...)` lazily."""
    ensure_substrate_path()
    import pg_cli  # noqa: PLC0415

    kwargs = {}
    if meta is not None:
        kwargs["meta"] = meta
    if files is not None:
        kwargs["files"] = files
    pg_cli.mirror_session(name, **kwargs)
