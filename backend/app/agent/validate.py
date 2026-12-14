"""Deterministic output validation (no LLM).

1. Every cited marker must exist in this request's material (D1..Dn retrieved, S1 SQL).
2. Every amount, date and percentage in the answer must appear in the SQL result or a
   cited passage.
3. Every cited passage's brand must equal the customer's brand.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        start=1,
    )
}
MON_ABBR = {k[:3]: v for k, v in MONTHS.items()}

AMOUNT = re.compile(r"(?<![\w.])-?\$\s?-?\d[\d,]*(?:\.\d{1,2})?")
# Amounts written without "$": "5.00 dollars", "USD 5.00", "5 USD".
AMOUNT_WORD = re.compile(
    r"\b(\d[\d,]*(?:\.\d{1,2})?)\s*(?:dollars?|usd|bucks)\b|\busd\s*(\d[\d,]*(?:\.\d{1,2})?)",
    re.I,
)
PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s?%")
PERCENT_WORD = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:percent|per cent|pct)\b", re.I)
# Spelled-out numbers before "dollars"/"percent" ("ten dollars", "twenty-five percent").
_UNITS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    w: 10 * i
    for i, w in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"], start=2
    )
}
_NUM_WORD = r"(?:{})(?:[\s-](?:{}))?|(?:{})".format(
    "|".join(_TENS),
    "|".join(k for k in _UNITS if k != "zero"),
    "|".join(_UNITS),
)
WORD_AMOUNT = re.compile(rf"\b({_NUM_WORD})\s+(dollars?|percent|per cent)\b", re.I)
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
LONG_DATE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
    r"(?:,?\s+(\d{4}))?\b",
    re.I,
)
# "1 December 2026", "the 1st of December"
DAY_MONTH = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
    r"may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?(?:,?\s+(\d{4}))?\b",
    re.I,
)
SLASH_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
MARKER = re.compile(r"\[([DS]\d+)\]")


@dataclass
class Facts:
    amounts: set[Decimal] = field(default_factory=set)
    dates: set[tuple[int | None, int, int]] = field(default_factory=set)  # (year, month, day)
    percents: set[Decimal] = field(default_factory=set)


def _dec(s: str) -> Decimal | None:
    try:
        return Decimal(s.replace("$", "").replace(",", "").replace(" ", "")).quantize(
            Decimal("0.01")
        )
    except (InvalidOperation, ValueError):
        return None


def _word_number(w: str) -> int:
    parts = re.split(r"[\s-]+", w.lower())
    return sum(_TENS.get(p, 0) + _UNITS.get(p, 0) for p in parts)


def extract(text: str, *, bare_numbers: bool = False) -> Facts:
    f = Facts()
    for m in AMOUNT.finditer(text):
        if (d := _dec(m.group(0))) is not None:
            f.amounts.add(abs(d))
    if bare_numbers:  # SQL values and table cells have no "$"
        for m in re.finditer(r"(?<![\w$])-?\d+(?:\.\d+)?(?![\w])", text):
            if (d := _dec(m.group(0))) is not None:
                f.amounts.add(abs(d))
    for m in AMOUNT_WORD.finditer(text):
        if (d := _dec(m.group(1) or m.group(2))) is not None:
            f.amounts.add(abs(d))
    for m in PERCENT.finditer(text):
        f.percents.add(Decimal(m.group(0).rstrip("% ").strip()))
    for m in PERCENT_WORD.finditer(text):
        f.percents.add(Decimal(m.group(1)))
    for m in WORD_AMOUNT.finditer(text):
        n = _word_number(m.group(1))
        if m.group(2).lower().startswith("dollar"):
            f.amounts.add(Decimal(n).quantize(Decimal("0.01")))
        else:
            f.percents.add(Decimal(n))
    for y, mo, d in ISO_DATE.findall(text):
        f.dates.add((int(y), int(mo), int(d)))
    for mon, d, y in LONG_DATE.findall(text):
        mo = MONTHS.get(mon.lower()) or MON_ABBR.get(mon.lower()[:3])
        f.dates.add((int(y) if y else None, mo, int(d)))
    for m in DAY_MONTH.finditer(text):
        d, mon, y = m.groups()
        # "5 may be waived" is not a date: bare "may" needs a year or "of"
        if mon.lower() == "may" and not y and " of " not in m.group(0).lower():
            continue
        mo = MONTHS.get(mon.lower()) or MON_ABBR.get(mon.lower()[:3])
        if 1 <= int(d) <= 31:
            f.dates.add((int(y) if y else None, mo, int(d)))
    for mo, d, y in SLASH_DATE.findall(text):
        if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            yy = int(y) + (2000 if len(y) == 2 else 0) if y else None
            f.dates.add((yy, int(mo), int(d)))
    return f


def facts_from_values(values: list) -> Facts:
    """Facts from SQL result cells (numbers, ISO dates, strings)."""
    f = Facts()
    for v in values:
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, int | float | Decimal):
            f.amounts.add(abs(Decimal(str(v)).quantize(Decimal("0.01"))))
        elif isinstance(v, date | datetime):
            f.dates.add((v.year, v.month, v.day))
        elif isinstance(v, str):
            g = extract(v, bare_numbers=True)
            f.amounts |= g.amounts
            f.dates |= g.dates
            f.percents |= g.percents
    return f


def _date_known(d: tuple, known: set) -> bool:
    y, m, day = d
    return any(
        m == km and day == kd and (y is None or ky is None or y == ky) for ky, km, kd in known
    )


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def validate_answer(
    answer: str, citations: list[str], passages: list, sql_values: list, brand: str
) -> ValidationResult:
    """passages: retrieval Passage objects in marker order (D1 = passages[0])."""
    errors: list[str] = []
    markers = set(MARKER.findall(answer)) | {c.strip("[]") for c in citations}
    doc_map = {f"D{i + 1}": p for i, p in enumerate(passages)}
    has_sql = bool(sql_values)
    for mk in sorted(markers):
        if mk.startswith("D") and mk not in doc_map:
            errors.append(f"citation {mk} is not in this request's retrieval results")
        if mk.startswith("S") and (mk != "S1" or not has_sql):
            errors.append(f"citation {mk} has no SQL result")
    cited_docs = [doc_map[m] for m in markers if m in doc_map]
    for p in cited_docs:
        if p.brand != brand:
            errors.append(f"citation from brand {p.brand} for a {brand} customer ({p.doc_id})")

    known = facts_from_values(sql_values) if has_sql else Facts()
    for p in cited_docs:
        g = extract(p.text)
        known.amounts |= g.amounts
        known.dates |= g.dates
        known.percents |= g.percents

    said = extract(answer)
    for a in sorted(said.amounts):
        if a not in known.amounts:
            errors.append(f"amount ${a} not found in SQL result or cited passages")
    for pc in sorted(said.percents):
        if pc not in known.percents:
            errors.append(f"percentage {pc}% not found in sources")
    for d in sorted(said.dates, key=lambda x: (x[0] or 0, x[1], x[2])):
        if not _date_known(d, known.dates):
            errors.append(f"date {d} not found in sources")
    if (said.amounts or said.dates or said.percents) and not markers:
        errors.append("answer states numbers but cites nothing")
    return ValidationResult(not errors, errors, sorted(markers))
