"""PG-backed store seam (spec §3.2 / §5) — pooled connections + cohesive domain repos.

`SubstrateStore` owns connection pooling (`psycopg_pool.ConnectionPool` when
installed, falling back to a bounded thread-safe `_SimplePool`) and composes
the domain repository mixins under `substrate/repos/`:
  - `EvidenceRepo`  — blobs, episodes, events, manifests, captures, stills
  - `PlanningRepo`  — plans, FK/IK/SO-101/inter-arm RPCs, stereo, plan groups, rendezvous
  - `WorldRepo`     — workspaces, arms, configs, calibrations, rigs, tags, object priors
  - `LearningRepo`  — telemetry, probe evals, sag maps, oracle, accuracy, embeddings
  - `WorkflowRepo`  — durable execution ledger, segment ingest, extraction/detection
  - `LibraryRepo`   — saved skills and composed tasks
"""
from __future__ import annotations

import contextlib
import queue

import psycopg
from psycopg.rows import dict_row

try:
    from .repos import (
        EvidenceRepo,
        LearningRepo,
        LibraryRepo,
        PlanningRepo,
        WorkflowRepo,
        WorldRepo,
    )
except ImportError:
    from repos import (
        EvidenceRepo,
        LearningRepo,
        LibraryRepo,
        PlanningRepo,
        WorkflowRepo,
        WorldRepo,
    )

try:
    from psycopg_pool import ConnectionPool as _PsycopgPool
except ImportError:  # pragma: no cover - fallback when psycopg-pool is absent
    _PsycopgPool = None


def _connect_kwargs(dsn: str) -> dict:
    return {
        "conninfo": dsn,
        "row_factory": dict_row,
        "connect_timeout": 10,
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 5,
    }


class _SimplePool:
    """Tiny thread-safe bounded psycopg connection pool with liveness checks."""

    def __init__(self, dsn: str, max_size: int = 8):
        self.dsn = dsn
        self._q: queue.LifoQueue = queue.LifoQueue(maxsize=max_size)

    def _open(self):
        return psycopg.connect(**_connect_kwargs(self.dsn))

    def _acquire(self):
        while True:
            try:
                conn = self._q.get_nowait()
            except queue.Empty:
                return self._open()
            if conn.closed or conn.broken:
                continue
            try:
                if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                    conn.rollback()
                return conn
            except Exception:  # noqa: BLE001
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass

    def _release(self, conn) -> None:
        if conn.closed or conn.broken:
            return
        try:
            if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                conn.rollback()
            self._q.put_nowait(conn)
        except queue.Full:
            conn.close()
        except Exception:  # noqa: BLE001
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    @contextlib.contextmanager
    def connection(self):
        conn = self._acquire()
        try:
            yield conn
            if not conn.closed and conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS:
                conn.commit()
        except BaseException:
            if not conn.closed:
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    conn.close()
            raise
        finally:
            self._release(conn)

    def close(self) -> None:
        while True:
            try:
                conn = self._q.get_nowait()
                conn.close()
            except queue.Empty:
                break
            except Exception:  # noqa: BLE001
                pass


class SubstrateStore(
    EvidenceRepo,
    PlanningRepo,
    WorldRepo,
    LearningRepo,
    WorkflowRepo,
    LibraryRepo,
):
    def __init__(self, dsn: str, pool_size: int = 8):
        self.dsn = dsn
        if _PsycopgPool is not None:
            self._pool = _PsycopgPool(
                dsn, min_size=1, max_size=pool_size,
                kwargs={k: v for k, v in _connect_kwargs(dsn).items() if k != "conninfo"},
                open=True,
            )
            self._native_pool = True
        else:
            self._pool = _SimplePool(dsn, max_size=pool_size)
            self._native_pool = False

    def close(self) -> None:
        self._pool.close()

    @contextlib.contextmanager
    def conn(self):
        """Borrow a pooled connection; commits on clean exit, rolls back on error."""
        if self._native_pool:
            with self._pool.connection() as c:
                with c.transaction():
                    yield c
        else:
            with self._pool.connection() as c:
                yield c

    # Backwards-compatible alias kept for legacy tests.
    _conn = conn

    def scalar(self, sql: str, args=()):
        """Execute a single-row, single-column query and return its value."""
        with self.conn() as c:
            row = c.execute(sql, args).fetchone()
        return next(iter(row.values())) if row else None

    def ping(self) -> bool:
        return self.scalar("SELECT 1") == 1
