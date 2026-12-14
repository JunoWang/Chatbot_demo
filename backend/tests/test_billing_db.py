"""Component 1 acceptance: reproducible seed, agent_ro permissions, customer isolation."""

import hashlib
import os
import subprocess
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest

from app.config import get_settings
from app.db import seed
from app.db.conn import scope_to_customer

pytestmark = pytest.mark.db


def _fingerprint(url: str) -> str:
    h = hashlib.sha256()
    with psycopg.connect(url) as conn:
        for t in seed.TABLE_ORDER:
            for row in conn.execute(f"SELECT t::text FROM {t} t ORDER BY 1"):
                h.update(row[0].encode())
    return h.hexdigest()


def test_generator_is_deterministic():
    a, b = seed.generate(), seed.generate()
    assert a == b
    assert len(a.customers) == 2000
    brands = [c[1] for c in a.customers]
    assert abs(brands.count("boost") - brands.count("dish")) <= 2
    per_customer = Counter(i[1] for i in a.invoices)
    assert set(per_customer.values()) == {12} and len(per_customer) == 2000


def test_seed_reload_is_identical():
    url = get_settings().billing_database_url
    seed.load(url)
    first = _fingerprint(url)
    seed.load(url)
    assert _fingerprint(url) == first


@pytest.fixture
def ro():
    with psycopg.connect(get_settings().agent_ro_url, autocommit=True) as conn:
        yield conn


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO invoices VALUES ('x','C001','2026-01-01','2026-01-31','2026-01-01','2026-01-21',1,'paid')",
        "UPDATE invoices SET total = 0",
        "DELETE FROM payments",
        "SELECT * FROM customers",
        "SELECT ssn FROM customers",
        "SELECT * FROM payments",
        "CREATE TABLE evil (x int)",
    ],
)
def test_agent_ro_rejected(ro, sql):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        ro.execute(sql)


def test_agent_ro_cannot_write_through_view(ro):
    scope_to_customer(ro, "C001", local=False)
    with pytest.raises(psycopg.Error):
        ro.execute("UPDATE v_invoices SET total = 0")


def test_customer_isolation(ro):
    scope_to_customer(ro, "C001", local=False)
    ids = {r[0] for r in ro.execute("SELECT DISTINCT customer_id FROM v_invoices")}
    assert ids == {"C001"}
    assert (
        ro.execute("SELECT count(*) FROM v_invoices WHERE customer_id = 'C002'").fetchone()[0] == 0
    )
    assert (
        ro.execute("SELECT count(*) FROM v_payments WHERE customer_id = 'C002'").fetchone()[0] == 0
    )


def test_unset_customer_sees_nothing(ro):
    for v in ["v_customer_overview", "v_invoices", "v_invoice_lines", "v_payments"]:
        assert ro.execute(f"SELECT count(*) FROM {v}").fetchone()[0] == 0


def test_card_only_last_four(ro):
    scope_to_customer(ro, "C002", local=False)
    rows = ro.execute("SELECT card_last4 FROM v_payments").fetchall()
    assert rows and all(len(r[0]) == 4 for r in rows)
    cols = [d.name for d in ro.execute("SELECT * FROM v_customer_overview").description]
    assert not {"ssn", "account_pin", "date_of_birth"} & set(cols)


def test_promo_expiry_scenario(ro):
    """Hand-written query: C001's last two invoices differ by $15, from the promotion line."""
    scope_to_customer(ro, "C001", local=False)
    nov, dec = ro.execute(
        "SELECT total FROM v_invoices ORDER BY issue_date DESC LIMIT 2"
    ).fetchall()[::-1]
    assert dec[0] - nov[0] == Decimal("15.00")
    diff = ro.execute("""
        SELECT l.kind, sum(CASE WHEN l.issue_date = '2026-12-01' THEN l.amount ELSE -l.amount END)
        FROM v_invoice_lines l WHERE l.issue_date IN ('2026-11-01', '2026-12-01')
        GROUP BY l.kind HAVING sum(CASE WHEN l.issue_date = '2026-12-01'
                                   THEN l.amount ELSE -l.amount END) <> 0
    """).fetchall()
    assert diff == [("promotion", Decimal("15.00"))]


@pytest.mark.parametrize(
    "cid,check",
    [
        ("C002", "SELECT count(*) = 2 FROM v_payments WHERE invoice_id = 'INV-C002-202611'"),
        ("C003", "SELECT bool_or(kind = 'late_fee' AND amount = 5) FROM v_invoice_lines"),
        ("C004", "SELECT bool_or(kind = 'proration' AND amount = 12.50) FROM v_invoice_lines"),
        ("C005", "SELECT count(*) = 1 FROM v_recent_tickets WHERE status = 'open'"),
        ("C006", "SELECT count(DISTINCT total) = 1 FROM v_invoices"),
    ],
)
def test_planted_scenarios(ro, cid, check):
    scope_to_customer(ro, cid, local=False)
    assert ro.execute(check).fetchone()[0] is True


def test_unsigned_scope_sees_nothing(ro):
    ro.execute("SELECT set_config('app.customer_id', 'C002', false)")
    assert ro.execute("SELECT count(*) FROM v_invoices").fetchone()[0] == 0


def test_cannot_switch_customer_without_secret(ro):
    """Even with the validator bypassed, SET app.customer_id cannot reach customer B."""
    scope_to_customer(ro, "C001", local=False)
    assert ro.execute("SELECT count(*) FROM v_invoices").fetchone()[0] == 12
    ro.execute("SET app.customer_id = 'C002'")  # keeps C001's signature
    assert ro.execute("SELECT count(*) FROM v_invoices").fetchone()[0] == 0
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        ro.execute("SELECT secret FROM scope_secret")


# ------------------------------------------------------------------ rebuild from empty
REPO = Path(__file__).resolve().parents[2]


def test_seed_rebuilds_from_an_empty_database():
    """Migrate a brand-new database and seed it: same data as the dev billing DB."""
    s = get_settings()
    name = "billing_pytest_scratch"
    url = urlunsplit(urlsplit(s.billing_database_url)._replace(path=f"/{name}"))
    with psycopg.connect(s.database_url, autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {name}")
    try:
        env = {**os.environ, "BILLING_DATABASE_URL": url, "PYTHONPATH": str(REPO / "backend")}
        subprocess.run(
            ["alembic", "-c", "backend/app/db/alembic.ini", "-n", "billing", "upgrade", "head"],
            cwd=REPO,
            env=env,
            check=True,
            capture_output=True,
        )
        counts = seed.load(url)
        assert counts["customers"] == 2000 and counts["invoices"] == 24000
        seed.load(s.billing_database_url)
        assert _fingerprint(url) == _fingerprint(s.billing_database_url)
    finally:
        with psycopg.connect(s.database_url, autocommit=True) as c:
            c.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


# ------------------------------------------------------------------ data integrity
@pytest.fixture(scope="module")
def data():
    return seed.generate()


def test_invoice_totals_equal_their_line_items(data):
    lines = defaultdict(Decimal)
    for line in data.invoice_line_items:
        lines[line[1]] += line[5]
    bad = [i[0] for i in data.invoices if lines[i[0]] != i[6]]
    assert not bad, f"{len(bad)} invoices don't match their lines, e.g. {bad[:3]}"


def test_references_are_consistent(data):
    customers = {c[0] for c in data.customers}
    invoices = {i[0]: i[1] for i in data.invoices}
    plans = {p[0] for p in data.plans}
    assert all(sub[1] in customers and sub[2] in plans for sub in data.subscriptions)
    assert all(invoices[p[2]] == p[1] for p in data.payments)  # paid by the invoice's owner
    assert all(invoices[li[1]] == li[2] for li in data.invoice_line_items)
    assert all(t[1] in customers for t in data.tickets)
    assert all(pr[1] in customers for pr in data.promotions)


def test_every_customer_has_an_active_subscription(data):
    active = {sub[1] for sub in data.subscriptions if sub[3] == "active"}
    assert active == {c[0] for c in data.customers}


def test_brands_split_evenly_and_planted_customers_exist(data):
    by_id = {c[0]: c for c in data.customers}
    for cid, brand in [
        ("C001", "boost"),
        ("C002", "dish"),
        ("C003", "boost"),
        ("C004", "dish"),
        ("C005", "boost"),
        ("C006", "dish"),
    ]:
        assert by_id[cid][1] == brand


def test_c001_promotion_expired_end_of_november(data):
    promo = next(p for p in data.promotions if p[1] == "C001")
    assert promo[2] == "LOYAL15" and promo[4] == Decimal("15.00")
    assert str(promo[6]) == "2026-11-30"
    totals = {i[4].month: i[6] for i in data.invoices if i[1] == "C001"}
    assert totals[11] == Decimal("36.99") and totals[12] == Decimal("51.99")


# ------------------------------------------------------------------ database settings
@pytest.fixture
def owner():
    with psycopg.connect(get_settings().billing_database_url, autocommit=True) as conn:
        yield conn


def test_rls_enabled_on_customer_tables(owner):
    rows = dict(
        owner.execute(
            "SELECT relname, relrowsecurity FROM pg_class WHERE relname = ANY(%s)",
            (seed.TABLE_ORDER,),
        ).fetchall()
    )
    assert all(rows[t] for t in seed.TABLE_ORDER if t != "plans")


VIEWS = [
    "v_customer_overview",
    "v_invoices",
    "v_invoice_lines",
    "v_payments",
    "v_active_promotions",
    "v_recent_tickets",
]


def test_views_are_security_barrier(owner):
    opts = dict(
        owner.execute(
            "SELECT relname, coalesce(array_to_string(reloptions, ','), '') FROM pg_class "
            "WHERE relname = ANY(%s)",
            (VIEWS,),
        ).fetchall()
    )
    assert set(opts) == set(VIEWS)
    assert all("security_barrier=true" in o for o in opts.values())


def test_agent_ro_privileges_are_select_on_views_only(owner):
    grants = owner.execute(
        "SELECT table_name, privilege_type FROM information_schema.role_table_grants "
        "WHERE grantee = 'agent_ro'"
    ).fetchall()
    assert {g[0] for g in grants} == set(VIEWS)
    assert {g[1] for g in grants} == {"SELECT"}
    role = owner.execute(
        "SELECT rolsuper, rolcreatedb, rolcreaterole, rolconfig FROM pg_roles "
        "WHERE rolname = 'agent_ro'"
    ).fetchone()
    assert role[:3] == (False, False, False)
    assert "statement_timeout=3s" in role[3]


def test_agent_ro_cannot_read_files_or_change_role(ro):
    for sql in [
        "SELECT pg_read_file('postgresql.conf')",
        "SET ROLE postgres",
        "SELECT * FROM scope_secret",
    ]:
        with pytest.raises(psycopg.Error):
            ro.execute(sql)


@pytest.mark.parametrize("cid", ["C001", "C002", "C005", "C10001", "C11994"])
def test_every_view_returns_only_the_scoped_customer(ro, cid):
    scope_to_customer(ro, cid, local=False)
    for v in VIEWS:
        ids = {r[0] for r in ro.execute(f"SELECT DISTINCT customer_id FROM {v}")}
        assert ids <= {cid}, f"{v} leaked {ids - {cid}}"
    assert ro.execute("SELECT count(*) FROM v_invoices").fetchone()[0] == 12


def test_overview_has_no_sensitive_columns(ro):
    scope_to_customer(ro, "C001", local=False)
    for v in VIEWS:
        cols = {d.name for d in ro.execute(f"SELECT * FROM {v} LIMIT 0").description}
        assert not cols & {
            "ssn",
            "account_pin",
            "date_of_birth",
            "card_number",
            "email",
            "phone",
            "address",
        }, v


# ------------------------------------------------------------------ app database schema
def test_app_schema_tables_and_indexes():
    with psycopg.connect(get_settings().app_database_url) as c:
        tables = {
            r[0] for r in c.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        }
        assert {
            "documents",
            "chunks",
            "conversations",
            "messages",
            "suggestions",
            "feedback",
            "audits",
            "sql_examples",
            "golden_cases",
            "sse_events",
            "llm_calls",
            "spans",
        } <= tables
        dim = c.execute(
            "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass "
            "AND attname = 'embedding'"
        ).fetchone()[0]
        assert dim == get_settings().embedding_dim
        idx = " ".join(
            r[0] for r in c.execute("SELECT indexdef FROM pg_indexes WHERE tablename = 'chunks'")
        )
        assert "USING hnsw" in idx and "USING gin" in idx
