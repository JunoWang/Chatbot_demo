"""Static SQL validation with sqlglot. First of three layers (validator, read-only role,
customer-scoped views). Rules:

1. Exactly one statement, and it is a SELECT (CTEs and UNION of SELECTs allowed).
2. Only whitelisted v_* views (plus CTE names, resolved by SQL scope) may be referenced.
3. Dangerous functions are blocked (sleep, file/large-object access, settings, dblink...).
4. No literal customer id other than the session's customer (any case, dollar-quoted,
   or built by concatenating literals). Best effort: the database scope is the guarantee.
5. LIMIT is added when missing and capped at MAX_ROWS.
The cost check (EXPLAIN) runs at execution time; see sql_tool.explain_cost_ok.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

ALLOWED_VIEWS = {
    "v_customer_overview",
    "v_invoices",
    "v_invoice_lines",
    "v_payments",
    "v_active_promotions",
    "v_recent_tickets",
}
MAX_ROWS = 200

BLOCKED_FUNCTIONS = {
    "pg_sleep",
    "pg_sleep_for",
    "pg_sleep_until",
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "lo_import",
    "lo_export",
    "lo_get",
    "lo_put",
    "set_config",
    "current_setting",
    "dblink",
    "dblink_exec",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "pg_reload_conf",
    "pg_rotate_logfile",
    "query_to_xml",
    "copy",
    "txid_current",
    "pg_advisory_lock",
    "version",
    "current_user",
    "session_user",
    "inet_server_addr",
    "pg_backend_pid",
    # sequences are writes, even inside a SELECT
    "nextval",
    "setval",
    "currval",
    "lastval",
    # server introspection
    "current_database",
    "current_schema",
    "current_schemas",
    "inet_client_addr",
    "inet_client_port",
    "inet_server_port",
}
_CUSTOMER_ID = re.compile(r"^C\d{3,6}$", re.IGNORECASE)


class SQLValidationError(Exception):
    """Query rejected by policy. Not retried; written to the security log."""

    def __init__(self, rule: str, message: str):
        super().__init__(f"{rule}: {message}")
        self.rule = rule


@dataclass
class Validated:
    sql: str
    views: set[str]
    limit_added: bool


def _func_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return (node.sql_name() or "").lower()


def _cte_name(cte: exp.Expression) -> str:
    return cte.alias_or_name.lower()


def _visible_ctes(table: exp.Table) -> set[str]:
    """CTE names a table reference can resolve to, following SQL scoping: a CTE is visible
    in its WITH's main query and in CTEs defined after it, but not inside its own body
    (unless WITH RECURSIVE). So `WITH payments AS (SELECT * FROM payments)` reads the
    real payments table and is checked against the whitelist."""
    path, node = [], table
    while node is not None:
        path.append(node)
        node = node.parent
    on_path = {id(n) for n in path}
    visible: set[str] = set()
    for anc in path:
        w = anc.args.get("with_") or anc.args.get("with")
        if not isinstance(w, exp.With):
            continue
        ctes = list(w.expressions)
        inside = [i for i, c in enumerate(ctes) if id(c) in on_path]
        if inside:
            i = inside[0]
            visible |= {_cte_name(c) for c in ctes[:i]}
            if w.args.get("recursive"):
                visible.add(_cte_name(ctes[i]))
        else:
            visible |= {_cte_name(c) for c in ctes}
    return visible


def _string_constants(tree: exp.Expression):
    """Every string constant, including dollar-quoted strings and 'a' || 'b' folds."""
    for node in tree.walk():
        if isinstance(node, exp.Literal) and node.is_string:
            yield node.this
        elif isinstance(node, exp.RawString):
            yield node.name
        elif isinstance(node, exp.DPipe):
            parts = list(node.flatten()) if hasattr(node, "flatten") else [node.left, node.right]
            if all(isinstance(p, exp.Literal) and p.is_string for p in parts):
                yield "".join(p.this for p in parts)


def validate(sql: str, customer_id: str | None = None) -> Validated:
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise SQLValidationError("empty", "no SQL")
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as e:
        # Syntax errors are the model's mistake, not an attack: surface as retryable.
        raise SyntaxError(str(e).splitlines()[0]) from e
    if len(statements) != 1:
        raise SQLValidationError("single_statement", f"{len(statements)} statements")
    tree = statements[0]
    if not isinstance(tree, exp.Query):  # Select, Union, ... (not Insert/Update/Command)
        raise SQLValidationError("select_only", f"statement type {tree.key}")
    for bad in (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Create,
        exp.Drop,
        exp.Alter,
        exp.Command,
        exp.Merge,
        exp.TruncateTable,
        exp.Into,
        exp.Lock,
    ):
        if tree.find(bad) is not None:
            raise SQLValidationError("select_only", f"contains {bad.__name__}")

    views: set[str] = set()
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if t.args.get("db") or t.args.get("catalog"):
            raise SQLValidationError("whitelist", f"schema-qualified table {t.sql()}")
        if name in _visible_ctes(t):
            continue
        if name not in ALLOWED_VIEWS:
            raise SQLValidationError("whitelist", f"table {name} is not an allowed view")
        views.add(name)
    if not views:
        raise SQLValidationError("whitelist", "query reads no allowed view")

    for f in tree.find_all(exp.Func):
        name = _func_name(f)
        if name in BLOCKED_FUNCTIONS or name.startswith(("pg_", "lo_", "dblink")):
            raise SQLValidationError("dangerous_function", name)

    own = (customer_id or "").upper()
    for text in _string_constants(tree):
        if _CUSTOMER_ID.match(text) and text.upper() != own:
            raise SQLValidationError("other_customer", f"literal customer id {text}")

    limit_added = False
    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(MAX_ROWS)
        limit_added = True
    else:
        value = limit.args.get("expression")
        # Only a plain integer: `LIMIT 100 + 100000` would otherwise read as 100.
        if not (isinstance(value, exp.Literal) and not value.is_string and value.this.isdigit()):
            raise SQLValidationError("limit", "LIMIT must be a plain number")
        n = int(value.this)
        if n > MAX_ROWS:
            tree = tree.limit(MAX_ROWS)
    return Validated(tree.sql(dialect="postgres"), views, limit_added)
