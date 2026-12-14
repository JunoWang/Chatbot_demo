import psycopg
import pytest

from app.config import get_settings


def _db_available() -> bool:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=2):
            return True
    except Exception:
        return False


DB_UP = _db_available()


def pytest_collection_modifyitems(config, items):
    skip_db = pytest.mark.skip(reason="local Postgres not running (make up)")
    for item in items:
        if "db" in item.keywords and not DB_UP:
            item.add_marker(skip_db)


REPO = __import__("pathlib").Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def app_test_db():
    """A fresh, migrated copy of the app database for tests that write to it."""
    import os
    import subprocess
    from urllib.parse import urlsplit, urlunsplit

    if not DB_UP:
        pytest.skip("local Postgres not running")
    s = get_settings()
    u = urlsplit(s.app_database_url)
    url = urlunsplit(u._replace(path="/app_test"))
    with psycopg.connect(s.database_url, autocommit=True) as c:
        c.execute("DROP DATABASE IF EXISTS app_test WITH (FORCE)")
        c.execute("CREATE DATABASE app_test")
    env = {**os.environ, "APP_DATABASE_URL": url, "PYTHONPATH": str(REPO / "backend")}
    subprocess.run(
        ["alembic", "-c", "backend/app/db/alembic.ini", "-n", "app", "upgrade", "head"],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
    )
    return url
