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
