"""Database connections: pooled app DB, and customer-scoped read-only billing sessions."""

from __future__ import annotations

import atexit
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings


def _close_pools() -> None:
    """Close open pools at interpreter exit (avoids psycopg_pool's __del__ join error)."""
    for f in (app_pool, billing_ro_pool):
        if f.cache_info().currsize:
            f().close()


atexit.register(_close_pools)


@lru_cache
def app_pool() -> ConnectionPool:
    return ConnectionPool(
        get_settings().app_database_url,
        min_size=1,
        max_size=10,
        kwargs={"autocommit": True, "row_factory": dict_row},
        open=True,
    )


@lru_cache
def billing_ro_pool() -> ConnectionPool:
    return ConnectionPool(
        get_settings().agent_ro_url,
        min_size=1,
        max_size=10,
        kwargs={"row_factory": dict_row},
        open=True,
    )


@contextmanager
def app_conn() -> Iterator[psycopg.Connection]:
    with app_pool().connection() as conn:
        yield conn


def customer_sig(customer_id: str) -> str:
    import hashlib

    secret = get_settings().scope_secret
    return hashlib.sha256(f"{secret}:{customer_id}:{secret}".encode()).hexdigest()


def scope_to_customer(conn: psycopg.Connection, customer_id: str, local: bool = True) -> None:
    conn.execute(
        "SELECT set_config('app.customer_id', %s, %s), set_config('app.customer_sig', %s, %s)",
        (customer_id, local, customer_sig(customer_id), local),
    )


@contextmanager
def customer_session(customer_id: str, timeout_ms: int = 3000) -> Iterator[psycopg.Connection]:
    """A read-only transaction as `agent_ro` scoped to one customer.

    customer_id is set server-side via set_config(..., is_local=true); the LLM never fills it.
    """
    with billing_ro_pool().connection() as conn, conn.transaction():
        conn.execute("SET TRANSACTION READ ONLY")
        scope_to_customer(conn, customer_id)
        conn.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout_ms),))
        yield conn
