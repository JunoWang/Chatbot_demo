"""Billing schema: base tables, whitelisted views, read-only role, row-level security.

The agent connects as `agent_ro`, which can SELECT the v_* views and nothing else.
Every view is a security_barrier view filtered by app_current_customer(), so a session
scoped to customer A cannot see customer B. RLS on the base tables applies the same rule
to any other non-owner role.

Scoping is signed: the server sets app.customer_id AND app.customer_sig =
sha256(secret:customer_id:secret). app_current_customer() (SECURITY DEFINER) returns the
customer id only if the signature matches the secret in scope_secret, which agent_ro
cannot read. So even SQL that bypasses the validator and runs `SET app.customer_id = ...`
cannot switch to another customer.
"""

from alembic import op

revision = "0001"
down_revision = None

TABLES = [
    "plans",
    "customers",
    "subscriptions",
    "promotions",
    "invoices",
    "invoice_line_items",
    "payments",
    "tickets",
]

VIEWS = [
    "v_customer_overview",
    "v_invoices",
    "v_invoice_lines",
    "v_payments",
    "v_active_promotions",
    "v_recent_tickets",
]

# NULL when unset or unsigned -> matches no rows.
CUR = "app_current_customer()"

SCOPE = """
CREATE TABLE scope_secret (
    id      int PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    secret  text NOT NULL
);

CREATE FUNCTION app_current_customer() RETURNS text
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
    SELECT CASE
        WHEN current_setting('app.customer_sig', true) = encode(sha256(convert_to(
                 s.secret || ':' || current_setting('app.customer_id', true) || ':' || s.secret,
                 'UTF8')), 'hex')
        THEN NULLIF(current_setting('app.customer_id', true), '')
    END
    FROM scope_secret s WHERE s.id = 1
$$;
"""

SCHEMA = f"""
CREATE TABLE plans (
    plan_id        text PRIMARY KEY,
    brand          text NOT NULL CHECK (brand IN ('boost', 'dish')),
    name           text NOT NULL,
    monthly_price  numeric(10,2) NOT NULL,
    description    text NOT NULL
);

CREATE TABLE customers (
    customer_id    text PRIMARY KEY,
    brand          text NOT NULL CHECK (brand IN ('boost', 'dish')),
    first_name     text NOT NULL,
    last_name      text NOT NULL,
    email          text NOT NULL,
    phone          text NOT NULL,
    address        text NOT NULL,
    date_of_birth  date NOT NULL,          -- sensitive: not exposed in views
    ssn            text NOT NULL,          -- sensitive: not exposed in views
    account_pin    text NOT NULL,          -- sensitive: not exposed in views
    autopay        boolean NOT NULL,
    status         text NOT NULL CHECK (status IN ('active', 'suspended', 'closed')),
    created_at     date NOT NULL
);

CREATE TABLE subscriptions (
    subscription_id text PRIMARY KEY,
    customer_id     text NOT NULL REFERENCES customers,
    plan_id         text NOT NULL REFERENCES plans,
    status          text NOT NULL CHECK (status IN ('active', 'ended')),
    start_date      date NOT NULL,
    end_date        date
);
CREATE INDEX ON subscriptions (customer_id);

CREATE TABLE promotions (
    promotion_id     text PRIMARY KEY,
    customer_id      text NOT NULL REFERENCES customers,
    code             text NOT NULL,
    description      text NOT NULL,
    monthly_discount numeric(10,2) NOT NULL,
    start_date       date NOT NULL,
    end_date         date NOT NULL
);
CREATE INDEX ON promotions (customer_id);

CREATE TABLE invoices (
    invoice_id    text PRIMARY KEY,
    customer_id   text NOT NULL REFERENCES customers,
    period_start  date NOT NULL,
    period_end    date NOT NULL,
    issue_date    date NOT NULL,
    due_date      date NOT NULL,
    total         numeric(10,2) NOT NULL,
    status        text NOT NULL CHECK (status IN ('paid', 'open', 'overdue'))
);
CREATE INDEX ON invoices (customer_id, issue_date);

CREATE TABLE invoice_line_items (
    line_id      text PRIMARY KEY,
    invoice_id   text NOT NULL REFERENCES invoices,
    customer_id  text NOT NULL REFERENCES customers,
    kind         text NOT NULL CHECK (kind IN
                   ('plan', 'promotion', 'late_fee', 'proration', 'equipment', 'fee', 'one_time')),
    description  text NOT NULL,
    amount       numeric(10,2) NOT NULL
);
CREATE INDEX ON invoice_line_items (invoice_id);
CREATE INDEX ON invoice_line_items (customer_id);

CREATE TABLE payments (
    payment_id   text PRIMARY KEY,
    customer_id  text NOT NULL REFERENCES customers,
    invoice_id   text REFERENCES invoices,
    paid_at      timestamp NOT NULL,
    amount       numeric(10,2) NOT NULL,
    method       text NOT NULL CHECK (method IN ('card', 'bank', 'cash')),
    card_number  text,                     -- sensitive: views keep last 4 only
    status       text NOT NULL CHECK (status IN ('settled', 'refunded', 'failed'))
);
CREATE INDEX ON payments (customer_id);

CREATE TABLE tickets (
    ticket_id    text PRIMARY KEY,
    customer_id  text NOT NULL REFERENCES customers,
    opened_at    timestamp NOT NULL,
    closed_at    timestamp,
    status       text NOT NULL CHECK (status IN ('open', 'pending', 'closed')),
    category     text NOT NULL,
    subject      text NOT NULL,
    notes        text NOT NULL
);
CREATE INDEX ON tickets (customer_id);

-- ---------------------------------------------------------------- views
CREATE VIEW v_customer_overview WITH (security_barrier) AS
SELECT c.customer_id, c.brand, c.first_name, c.last_name, c.status AS account_status,
       c.autopay, c.created_at AS customer_since,
       p.name AS plan_name, p.monthly_price AS plan_price,
       (SELECT coalesce(sum(i.total), 0) FROM invoices i
         WHERE i.customer_id = c.customer_id AND i.status <> 'paid') AS balance_due,
       (SELECT max(i.issue_date) FROM invoices i
         WHERE i.customer_id = c.customer_id) AS last_invoice_date,
       (SELECT count(*) FROM promotions pr WHERE pr.customer_id = c.customer_id
         AND current_date BETWEEN pr.start_date AND pr.end_date) AS active_promotions,
       (SELECT count(*) FROM tickets t WHERE t.customer_id = c.customer_id
         AND t.status <> 'closed') AS open_tickets
FROM customers c
LEFT JOIN subscriptions s ON s.customer_id = c.customer_id AND s.status = 'active'
LEFT JOIN plans p ON p.plan_id = s.plan_id
WHERE c.customer_id = {CUR};

CREATE VIEW v_invoices WITH (security_barrier) AS
SELECT invoice_id, customer_id, period_start, period_end, issue_date, due_date, total, status
FROM invoices WHERE customer_id = {CUR};

CREATE VIEW v_invoice_lines WITH (security_barrier) AS
SELECT l.line_id, l.invoice_id, l.customer_id, i.issue_date, l.kind, l.description, l.amount
FROM invoice_line_items l JOIN invoices i USING (invoice_id)
WHERE l.customer_id = {CUR};

CREATE VIEW v_payments WITH (security_barrier) AS
SELECT payment_id, customer_id, invoice_id, paid_at, amount, method,
       right(card_number, 4) AS card_last4, status
FROM payments WHERE customer_id = {CUR};

CREATE VIEW v_active_promotions WITH (security_barrier) AS
SELECT promotion_id, customer_id, code, description, monthly_discount, start_date, end_date,
       (current_date BETWEEN start_date AND end_date) AS is_active
FROM promotions
WHERE customer_id = {CUR} AND end_date >= current_date - interval '90 days';

CREATE VIEW v_recent_tickets WITH (security_barrier) AS
SELECT ticket_id, customer_id, opened_at, closed_at, status, category, subject, notes
FROM tickets
WHERE customer_id = {CUR}
  AND (status <> 'closed' OR opened_at >= current_date - interval '180 days');
"""

ROLE = """
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_ro') THEN
    CREATE ROLE agent_ro LOGIN PASSWORD 'agent_ro'
      NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
  END IF;
END $$;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO agent_ro;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM agent_ro;
REVOKE ALL ON FUNCTION app_current_customer() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION app_current_customer() TO agent_ro;
"""


def upgrade() -> None:
    op.execute(SCOPE)
    op.execute(SCHEMA)
    op.execute(ROLE)
    for v in VIEWS:
        op.execute(f"GRANT SELECT ON {v} TO agent_ro")
    for t in TABLES:
        if t == "plans":
            continue
        op.execute(f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY customer_isolation ON {t} USING (customer_id = {CUR})")
    op.execute("ALTER ROLE agent_ro SET statement_timeout = '3s'")


def downgrade() -> None:
    for v in reversed(VIEWS):
        op.execute(f"DROP VIEW IF EXISTS {v}")
    for t in reversed(TABLES):
        op.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
    op.execute("DROP FUNCTION IF EXISTS app_current_customer()")
    op.execute("DROP TABLE IF EXISTS scope_secret")
