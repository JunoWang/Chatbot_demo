"""Component 1 acceptance: reproducible seed, agent_ro permissions, customer isolation."""

import hashlib
from decimal import Decimal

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
    assert all(len([i for i in a.invoices if i[1] == "C001"]) == 12 for _ in [0])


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
