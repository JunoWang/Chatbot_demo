"""Start a project-local Postgres 16 + pgvector without Docker (via pgserver).

Data lives in .pgdata/ (git-ignored). Connects over a unix socket in that dir.
    uv run python infra/localdb.py          # start (idempotent) and print URLs
    uv run python infra/localdb.py --stop
"""

import sys
from pathlib import Path

import pgserver

DATA = Path(__file__).resolve().parents[1] / ".pgdata"


def main() -> None:
    if "--stop" in sys.argv:
        if DATA.exists():
            import subprocess

            subprocess.run(
                [
                    str(Path(pgserver.__file__).parent / "pginstall/bin/pg_ctl"),
                    "-D",
                    str(DATA),
                    "stop",
                    "-m",
                    "fast",
                ],
                check=False,
            )
        return
    srv = pgserver.get_server(DATA, cleanup_mode=None)
    for db in ("billing", "app"):
        exists = srv.psql(f"SELECT 1 FROM pg_database WHERE datname='{db}'")
        if "(1 row)" not in exists:
            srv.psql(f"CREATE DATABASE {db}")
    for db in ("billing", "app"):
        srv.psql(f"\\connect {db}\nCREATE EXTENSION IF NOT EXISTS vector;")
    base = f"postgresql://postgres@/{{db}}?host={DATA}"
    print("DATABASE_URL=" + base.format(db="postgres"))
    print("BILLING_DATABASE_URL=" + base.format(db="billing"))
    print("APP_DATABASE_URL=" + base.format(db="app"))


if __name__ == "__main__":
    main()
