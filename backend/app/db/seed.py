"""Synthetic billing data generator (reproducible: fixed seeds, fixed anchor date).

~2,000 customers (half Boost Mobile, half DISH TV), 12 monthly invoices each for 2026,
plus six planted demo customers C001-C006, one per demo scenario:

  C001  promotion expired -> December bill is $15.00 higher than November
  C002  duplicate charge  -> November invoice paid twice
  C003  late fee          -> November paid late, December has a $5.00 late fee
  C004  prorated plan change mid-November -> December has a proration line
  C005  open ticket       -> disputes an international roaming charge
  C006  normal control customer

All names, numbers and policies are fictional.

    python -m app.db.seed          # truncate + reload billing tables
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal

from faker import Faker

SEED = 42
N_CUSTOMERS = 2000  # including the 6 planted ones
YEAR = 2026
MONTHS = list(range(1, 13))

D = Decimal

PLANS = [
    # plan_id, brand, name, price, description
    (
        "boost-starter",
        "boost",
        "Starter 5GB",
        D("25.00"),
        "5GB high-speed data, unlimited talk and text",
    ),
    (
        "boost-unlimited",
        "boost",
        "Unlimited",
        D("50.00"),
        "Unlimited talk, text and data; 30GB hotspot",
    ),
    (
        "boost-unlimited-plus",
        "boost",
        "Unlimited Plus",
        D("60.00"),
        "Unlimited everything, 50GB hotspot, 5 intl. countries",
    ),
    ("dish-starter", "dish", "Starter 60", D("50.00"), "60+ channels, 1 receiver"),
    (
        "dish-essentials-120",
        "dish",
        "Essentials 120",
        D("80.00"),
        "120+ channels including local channels",
    ),
    ("dish-plus-200", "dish", "Plus 200", D("105.00"), "200+ channels including regional sports"),
]
PLAN_PRICE = {p[0]: p[3] for p in PLANS}
PLAN_NAME = {p[0]: p[2] for p in PLANS}
BRAND_PLANS = {b: [p[0] for p in PLANS if p[1] == b] for b in ("boost", "dish")}

# Monthly fixed lines per brand, matching the knowledge base policies.
BRAND_FEE = {
    "boost": ("fee", "Regulatory and administrative fee", D("1.99")),
    "dish": ("equipment", "Receiver rental (1 receiver)", D("7.00")),
}
LATE_FEE = {"boost": D("5.00"), "dish": D("10.00")}


@dataclass
class Data:
    plans: list[tuple] = field(default_factory=list)
    customers: list[tuple] = field(default_factory=list)
    subscriptions: list[tuple] = field(default_factory=list)
    promotions: list[tuple] = field(default_factory=list)
    invoices: list[tuple] = field(default_factory=list)
    invoice_line_items: list[tuple] = field(default_factory=list)
    payments: list[tuple] = field(default_factory=list)
    tickets: list[tuple] = field(default_factory=list)


def _month_bounds(m: int) -> tuple[date, date]:
    start = date(YEAR, m, 1)
    end = (date(YEAR + 1, 1, 1) if m == 12 else date(YEAR, m + 1, 1)) - timedelta(days=1)
    return start, end


class _Builder:
    def __init__(self) -> None:
        self.rng = random.Random(SEED)
        self.fake = Faker("en_US")
        self.fake.seed_instance(SEED)
        self.d = Data(plans=list(PLANS))
        self._line = 0
        self._pay = 0

    # ------------------------------------------------------------ helpers
    def card(self) -> str:
        return "4" + "".join(str(self.rng.randint(0, 9)) for _ in range(15))

    def customer(
        self,
        cid: str,
        brand: str,
        first: str | None = None,
        last: str | None = None,
        autopay: bool | None = None,
    ) -> None:
        f = self.fake
        first = first or f.first_name()
        last = last or f.last_name()
        self.d.customers.append(
            (
                cid,
                brand,
                first,
                last,
                f"{first}.{last}.{cid}@example.com".lower(),
                f"555-{self.rng.randint(100, 999)}-{self.rng.randint(1000, 9999)}",
                f.street_address() + ", " + f.city() + ", " + f.state_abbr(),
                f.date_of_birth(minimum_age=19, maximum_age=85),
                f"900-{self.rng.randint(10, 99)}-{self.rng.randint(1000, 9999)}",
                f"{self.rng.randint(0, 9999):04d}",
                self.rng.random() < 0.6 if autopay is None else autopay,
                "active",
                date(YEAR - 1, 1, 1) + timedelta(days=self.rng.randint(0, 360)),
            )
        )

    def subscription(self, cid: str, plan: str, start: date, end: date | None = None) -> None:
        n = sum(1 for s in self.d.subscriptions if s[1] == cid) + 1
        self.d.subscriptions.append(
            (f"S-{cid}-{n}", cid, plan, "ended" if end else "active", start, end)
        )

    def invoice(
        self,
        cid: str,
        m: int,
        lines: list[tuple[str, str, Decimal]],
        status: str = "paid",
        paid_at: datetime | None = None,
        card: str | None = None,
        extra_payments: int = 0,
    ) -> str:
        start, end = _month_bounds(m)
        iid = f"INV-{cid}-{YEAR}{m:02d}"
        total = sum((a for _, _, a in lines), D("0.00"))
        self.d.invoices.append(
            (iid, cid, start, end, start, start + timedelta(days=20), total, status)
        )
        for kind, desc, amount in lines:
            self._line += 1
            self.d.invoice_line_items.append((f"L{self._line:07d}", iid, cid, kind, desc, amount))
        if status == "paid":
            paid_at = paid_at or datetime.combine(
                start + timedelta(days=self.rng.randint(1, 15)), datetime.min.time()
            ) + timedelta(hours=10)
            for k in range(1 + extra_payments):
                self._pay += 1
                self.d.payments.append(
                    (
                        f"P{self._pay:07d}",
                        cid,
                        iid,
                        paid_at + timedelta(minutes=2 * k),
                        total,
                        "card",
                        card or self.card(),
                        "settled",
                    )
                )
        return iid

    def standard_lines(self, brand: str, plan: str) -> list[tuple[str, str, Decimal]]:
        kind, desc, amt = BRAND_FEE[brand]
        return [("plan", f"{PLAN_NAME[plan]} monthly plan", PLAN_PRICE[plan]), (kind, desc, amt)]

    # ------------------------------------------------------------ planted
    def planted(self) -> None:
        # C001: $15 loyalty promotion ended 2026-11-30.
        self.customer("C001", "boost", "Jordan", "Reyes", autopay=True)
        self.subscription("C001", "boost-unlimited", date(2025, 6, 1))
        self.d.promotions.append(
            (
                "PR-C001-1",
                "C001",
                "LOYAL15",
                "Loyalty discount: $15.00 off per month for 12 months",
                D("15.00"),
                date(2025, 12, 1),
                date(2026, 11, 30),
            )
        )
        card = self.card()
        for m in MONTHS:
            lines = self.standard_lines("boost", "boost-unlimited")
            if m <= 11:
                lines.append(("promotion", "Loyalty discount (LOYAL15)", D("-15.00")))
            self.invoice("C001", m, lines, card=card)

        # C002: November invoice charged twice.
        self.customer("C002", "dish", "Priya", "Shah", autopay=True)
        self.subscription("C002", "dish-essentials-120", date(2024, 3, 1))
        card = self.card()
        for m in MONTHS:
            self.invoice(
                "C002",
                m,
                self.standard_lines("dish", "dish-essentials-120"),
                card=card,
                paid_at=datetime(YEAR, m, 5, 9, 30),
                extra_payments=1 if m == 11 else 0,
            )

        # C003: November paid 7 days late -> $5 late fee on December.
        self.customer("C003", "boost", "Marcus", "Bell", autopay=False)
        self.subscription("C003", "boost-unlimited-plus", date(2025, 2, 1))
        card = self.card()
        for m in MONTHS:
            lines = self.standard_lines("boost", "boost-unlimited-plus")
            if m == 12:
                lines.append(("late_fee", "Late payment fee (November invoice)", LATE_FEE["boost"]))
                self.invoice("C003", m, lines, status="open")
            elif m == 11:
                self.invoice("C003", m, lines, paid_at=datetime(YEAR, 11, 28, 14, 0), card=card)
            else:
                self.invoice("C003", m, lines, paid_at=datetime(YEAR, m, 18, 14, 0), card=card)

        # C004: upgraded Essentials 120 -> Plus 200 on 2026-11-16 (15 of 30 November days).
        self.customer("C004", "dish", "Elena", "Novak", autopay=True)
        self.subscription("C004", "dish-essentials-120", date(2024, 9, 1), date(2026, 11, 15))
        self.subscription("C004", "dish-plus-200", date(2026, 11, 16))
        card = self.card()
        for m in MONTHS:
            plan = "dish-plus-200" if m == 12 else "dish-essentials-120"
            lines = self.standard_lines("dish", plan)
            if m == 12:
                lines.append(
                    (
                        "proration",
                        "Plan change on 11/16: Plus 200 vs Essentials 120, 15 of 30 days",
                        D("12.50"),
                    )
                )
            self.invoice("C004", m, lines, card=card, paid_at=datetime(YEAR, m, 3, 8, 0))

        # C005: disputes a $10 international roaming pass on December; open ticket.
        self.customer("C005", "boost", "Sam", "Okafor", autopay=False)
        self.subscription("C005", "boost-unlimited", date(2025, 8, 1))
        card = self.card()
        for m in MONTHS:
            lines = self.standard_lines("boost", "boost-unlimited")
            if m == 12:
                lines.append(
                    ("one_time", "International roaming day pass (Mexico, 11/27)", D("10.00"))
                )
                self.invoice("C005", m, lines, status="open")
            else:
                self.invoice("C005", m, lines, card=card)
        self.d.tickets.append(
            (
                "T-C005-1",
                "C005",
                datetime(YEAR, 12, 5, 16, 12),
                None,
                "open",
                "billing",
                "Charged for international roaming I did not use",
                "Customer says phone stayed in airplane mode in Mexico. Awaiting usage review.",
            )
        )

        # C006: normal control customer.
        self.customer("C006", "dish", "Alex", "Kim", autopay=True)
        self.subscription("C006", "dish-starter", date(2023, 5, 1))
        card = self.card()
        for m in MONTHS:
            self.invoice("C006", m, self.standard_lines("dish", "dish-starter"), card=card)

    # ------------------------------------------------------------ bulk
    def bulk(self) -> None:
        rng = self.rng
        for i in range(N_CUSTOMERS - 6):
            cid = f"C{10001 + i}"
            brand = "boost" if i % 2 == 0 else "dish"
            self.customer(cid, brand)
            autopay = self.d.customers[-1][10]
            plan = rng.choice(BRAND_PLANS[brand])
            self.subscription(cid, plan, self.d.customers[-1][12])
            card = self.card()

            promo = None
            if rng.random() < 0.3:
                amt = D(rng.choice(["5.00", "10.00", "15.00"]))
                start = date(YEAR, rng.randint(1, 9), 1)
                end = _month_bounds(min(12, start.month + rng.choice([2, 5, 11])))[1]
                promo = (amt, start, end)
                self.d.promotions.append(
                    (
                        f"PR-{cid}-1",
                        cid,
                        f"SAVE{int(amt)}",
                        f"Promotional discount: ${amt} off per month",
                        amt,
                        start,
                        end,
                    )
                )
            late_month = rng.randint(2, 11) if (not autopay and rng.random() < 0.1) else None

            for m in MONTHS:
                start, _ = _month_bounds(m)
                lines = self.standard_lines(brand, plan)
                if promo and promo[1] <= start <= promo[2]:
                    lines.append(("promotion", "Promotional discount", -promo[0]))
                if late_month and m == late_month + 1:
                    lines.append(("late_fee", "Late payment fee", LATE_FEE[brand]))
                if m == 12 and not autopay:
                    self.invoice(cid, m, lines, status="open")
                elif late_month == m:
                    self.invoice(
                        cid,
                        m,
                        lines,
                        card=card,
                        paid_at=datetime(YEAR, m, 1, 12) + timedelta(days=rng.randint(22, 27)),
                    )
                else:
                    self.invoice(cid, m, lines, card=card)

            if rng.random() < 0.08:
                opened = datetime(YEAR, rng.randint(6, 12), rng.randint(1, 5), rng.randint(8, 18))
                closed = rng.random() < 0.6
                cat, subj = rng.choice(
                    [
                        ("billing", "Question about a charge on my bill"),
                        ("technical", "Service keeps dropping"),
                        ("account", "Update payment method"),
                        ("device", "Device activation problem"),
                    ]
                )
                self.d.tickets.append(
                    (
                        f"T-{cid}-1",
                        cid,
                        opened,
                        opened + timedelta(days=2) if closed else None,
                        "closed" if closed else "open",
                        cat,
                        subj,
                        "Synthetic ticket.",
                    )
                )


def generate() -> Data:
    b = _Builder()
    b.planted()
    b.bulk()
    return b.d


TABLE_ORDER = [
    "plans",
    "customers",
    "subscriptions",
    "promotions",
    "invoices",
    "invoice_line_items",
    "payments",
    "tickets",
]


def load(conninfo: str, data: Data | None = None) -> dict[str, int]:
    import psycopg

    data = data or generate()
    counts: dict[str, int] = {}
    with psycopg.connect(conninfo) as conn:
        from app.config import get_settings

        conn.execute(
            "INSERT INTO scope_secret (id, secret) VALUES (1, %s) "
            "ON CONFLICT (id) DO UPDATE SET secret = EXCLUDED.secret",
            (get_settings().scope_secret,),
        )
        conn.execute("TRUNCATE " + ", ".join(TABLE_ORDER) + " CASCADE")
        for t in TABLE_ORDER:
            rows = getattr(data, t)
            with conn.cursor().copy(f"COPY {t} FROM STDIN") as cp:
                for r in rows:
                    cp.write_row(r)
            counts[t] = len(rows)
        conn.execute("ANALYZE")
    return counts


def main() -> None:
    from app.config import get_settings

    counts = load(get_settings().billing_database_url)
    for t, n in counts.items():
        print(f"{t:20s} {n:>8,}")


if __name__ == "__main__":
    main()
