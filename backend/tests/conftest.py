"""Test setup. Tests never write to the real app database: when Postgres is up, the
whole session runs against a fresh `app_pytest` database (migrated, knowledge base
ingested, SQL examples loaded). The billing database is read-only for tests except the
reproducible-seed test, which reloads identical data."""

import asyncio
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest

from app.config import get_settings

REPO = Path(__file__).resolve().parents[2]


def _db_available() -> bool:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=2):
            return True
    except Exception:
        return False


DB_UP = _db_available()


def fresh_app_db(name: str) -> str:
    """Drop/create a database and run the app migrations; returns its URL."""
    s = get_settings()
    url = urlunsplit(urlsplit(s.app_database_url)._replace(path=f"/{name}"))
    with psycopg.connect(s.database_url, autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {name}")
    env = {**os.environ, "APP_DATABASE_URL": url, "PYTHONPATH": str(REPO / "backend")}
    subprocess.run(
        ["alembic", "-c", "backend/app/db/alembic.ini", "-n", "app", "upgrade", "head"],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
    )
    return url


if DB_UP:
    _url = fresh_app_db("app_pytest")
    os.environ["APP_DATABASE_URL"] = _url
    get_settings.cache_clear()

    from app.ingestion.run import ingest_dir
    from app.tools import sql_examples

    asyncio.run(ingest_dir(REPO / "data" / "docs", conninfo=_url))
    asyncio.run(sql_examples.load(_url))


def pytest_collection_modifyitems(config, items):
    skip_db = pytest.mark.skip(reason="local Postgres not running (make up)")
    for item in items:
        if "db" in item.keywords and not DB_UP:
            item.add_marker(skip_db)


@pytest.fixture
def app_test_db():
    """A separate empty, migrated app database, recreated for every test that uses it."""
    if not DB_UP:
        pytest.skip("local Postgres not running")
    return fresh_app_db("app_test")
