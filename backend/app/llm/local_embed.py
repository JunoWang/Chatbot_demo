"""Offline embedding model `local/hash`: feature-hashed lexical vectors.

Used when no embedding API credential is configured, so ingestion, retrieval and tests
run fully offline. It captures word overlap (unigrams, bigrams, light stemming,
a small synonym table), not deep semantics; swap MODEL_EMBEDDING to a real model
(e.g. gemini/gemini-embedding-001 or vertex_ai/...) for semantic quality.
"""

from __future__ import annotations

import hashlib
import math
import re

_WORD = re.compile(r"[a-z0-9$.]+")
STOP = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "this",
        "that",
        "with",
        "as",
        "at",
        "by",
        "from",
        "i",
        "my",
        "me",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "should",
        "may",
        "if",
        "not",
        "no",
        "so",
        "than",
        "then",
        "there",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "about",
        "into",
        "after",
        "before",
        "per",
        "each",
        "any",
        "all",
        "also",
        "just",
        "only",
    ]
)
SYN = {
    "cancel": "terminate",
    "cancellation": "terminate",
    "termination": "terminate",
    "quit": "terminate",
    "refund": "refund",
    "reimburse": "refund",
    "money": "refund",
    "charged": "charge",
    "billed": "charge",
    "fee": "charge",
    "fees": "charge",
    "twice": "duplicate",
    "double": "duplicate",
    "late": "late",
    "overdue": "late",
    "bill": "invoice",
    "statement": "invoice",
    "invoice": "invoice",
    "phone": "device",
    "handset": "device",
    "receiver": "equipment",
    "box": "equipment",
    "discount": "promotion",
    "promo": "promotion",
    "deal": "promotion",
    "offer": "promotion",
    "abroad": "international",
    "overseas": "international",
    "travel": "international",
    "roaming": "international",
    "outage": "outage",
    "down": "outage",
    "upgrade": "change",
    "downgrade": "change",
    "switch": "change",
    "pin": "pin",
    "password": "pin",
    "activate": "activation",
    "setup": "activation",
    "signal": "signal",
    "satellite": "signal",
    "channels": "package",
    "package": "plan",
}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokens(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        w = w.strip(".")
        if not w or w in STOP:
            continue
        out.append(SYN.get(w, _stem(w)))
    return out


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    h = hashlib.blake2b(feature.encode(), digest_size=8).digest()
    n = int.from_bytes(h, "little")
    return n % dim, 1.0 if (n >> 63) & 1 else -1.0


def embed_one(text: str, dim: int) -> list[float]:
    toks = tokens(text)
    feats: dict[str, float] = {}
    for t in toks:
        feats[t] = feats.get(t, 0) + 1.0
    for a, b in zip(toks, toks[1:], strict=False):
        k = f"{a}_{b}"
        feats[k] = feats.get(k, 0) + 0.5
    vec = [0.0] * dim
    for f, tf in feats.items():
        i, sign = _bucket(f, dim)
        vec[i] += sign * (1.0 + math.log(tf))
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]
