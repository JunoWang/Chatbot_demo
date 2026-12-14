"""Backend for the browser tests: the real API on its own port and its own database,
with a deterministic stand-in for the model provider. Only the provider call is
replaced, so retries, the backup model, fault injection, validation and streaming
all run for real.

    uv run python frontend/e2e/backend.py 8091 [--db app_e2e] [--keep-db]
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
os.environ["MODEL_EMBEDDING"] = "local/hash"  # offline and deterministic

from app.config import get_settings  # noqa: E402
from app.llm import client as llm  # noqa: E402


def fresh_db(name: str) -> str:
    import psycopg

    s = get_settings()
    url = urlunsplit(urlsplit(s.app_database_url)._replace(path=f"/{name}"))
    with psycopg.connect(s.database_url, autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {name}")
    env = {**os.environ, "APP_DATABASE_URL": url, "PYTHONPATH": str(REPO / "backend")}
    subprocess.run(
        [
            "uv",
            "run",
            "alembic",
            "-c",
            "backend/app/db/alembic.ini",
            "-n",
            "app",
            "upgrade",
            "head",
        ],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
    )
    return url


def fake_provider():
    from app.agent import planner
    from app.agent.prompts import PLANNER_SYSTEM, SUMMARY_SYSTEM
    from app.tools.sql_tool import SYSTEM_PROMPT as SQL_SYSTEM

    sys.path.insert(0, str(REPO / "backend" / "tests"))
    from fake_llm import completion

    async def acompletion(*, model, messages, **kw):
        await asyncio.sleep(0.05)
        system, last = messages[0]["content"], messages[-1]["content"]
        if system == PLANNER_SYSTEM:
            p = planner.heuristic_plan(last.split("Latest customer turn:")[-1].strip())
            keys = ("need_suggestion", "route", "sql_tool", "query_rewrite", "intent", "risk")
            return completion({k: getattr(p, k) for k in keys}, model=model)
        if system == SUMMARY_SYSTEM:
            return completion(
                {
                    "summary": "Customer called about the account; the rep explained "
                    "the relevant policy and billing details.",
                    "reason_code": "billing_inquiry",
                    "follow_ups": ["Check the next bill with the customer"],
                },
                model=model,
            )
        if system == SQL_SYSTEM:
            return completion(
                {
                    "sql": "SELECT issue_date, total FROM v_invoices "
                    "ORDER BY issue_date DESC LIMIT 2",
                    "explanation": "last two bills",
                },
                model=model,
            )
        marks = re.findall(r"^\[(D\d+|S1)\]", messages[1]["content"], re.M)
        return completion(
            {
                "answer": "Walk the customer through what the sources below say about this, "
                "and offer to review the account details together "
                + " ".join(f"[{m}]" for m in marks[:2])
                + ".",
                "citations": marks[:2],
                "confidence": "high",
            },
            model=model,
        )

    return acompletion


def main(port: int, db: str, keep: bool) -> None:
    import uvicorn

    if keep:  # restart on the same data (the backend-down test)
        url = urlunsplit(urlsplit(get_settings().app_database_url)._replace(path=f"/{db}"))
    else:
        url = fresh_db(db)
    os.environ["APP_DATABASE_URL"] = url
    get_settings.cache_clear()
    from app.ingestion.run import ingest_dir
    from app.tools import sql_examples

    if not keep:
        asyncio.run(ingest_dir(REPO / "data" / "docs", conninfo=url))
        asyncio.run(sql_examples.load(url))
    llm._acompletion = fake_provider()
    llm.has_credentials = lambda m: True
    from app.main import app

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--db", default="app_e2e")
    ap.add_argument("--keep-db", action="store_true")
    a = ap.parse_args()
    main(a.port, a.db, a.keep_db)
