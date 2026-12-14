"""Doc-type-aware chunking.

- policy / plan: parent chunks (~800 tokens, by heading) with child chunks (~250 tokens)
  packed from whole blocks. Only children are embedded and searched; a hit expands to
  its parent for the answer context.
- faq: one chunk per question-and-answer.
- procedure: kept whole (split by H2 only if it exceeds the parent size).
Tables and lists are atomic blocks and are never split.
Every chunk's context_text starts with "brand · title · section path".
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from app.ingestion.parser import Block, Document

BRAND_NAME = {"boost": "Boost Mobile", "dish": "DISH TV", "all": "All brands"}
_TOKEN = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Cheap, model-agnostic token estimate (~1 token per word or punctuation mark)."""
    return len(_TOKEN.findall(text))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class Chunk:
    seq: int
    kind: str  # parent | child | whole
    section_path: str
    text: str
    context_text: str
    token_count: int
    parent_seq: int | None = None

    @property
    def content_hash(self) -> str:
        return sha(self.context_text)

    @property
    def searchable(self) -> bool:
        return self.kind != "parent"


@dataclass
class ChunkConfig:
    child_tokens: int = 250
    parent_tokens: int = 800


def _prefix(doc: Document, path: tuple[str, ...]) -> str:
    return f"{BRAND_NAME.get(doc.brand, doc.brand)} · {doc.title} · {' > '.join(path)}"


def _pack(blocks: list[Block], limit: int) -> list[list[Block]]:
    """Greedily pack whole blocks into groups of at most `limit` tokens."""
    groups: list[list[Block]] = []
    cur: list[Block] = []
    size = 0
    for b in blocks:
        n = count_tokens(b.text)
        if cur and size + n > limit:
            groups.append(cur)
            cur, size = [], 0
        cur.append(b)
        size += n
    if cur:
        groups.append(cur)
    return groups


def _join(blocks: list[Block]) -> str:
    return "\n\n".join(b.text for b in blocks)


class _Out:
    def __init__(self, doc: Document) -> None:
        self.doc = doc
        self.chunks: list[Chunk] = []

    def add(self, kind: str, path: tuple[str, ...], text: str, parent: int | None = None) -> int:
        seq = len(self.chunks)
        ctx = f"{_prefix(self.doc, path)}\n\n{text}"
        self.chunks.append(
            Chunk(seq, kind, " > ".join(path), text, ctx, count_tokens(text), parent)
        )
        return seq


def _policy(doc: Document, cfg: ChunkConfig, out: _Out) -> None:
    root = doc.root
    units: list[tuple[tuple[str, ...], list[Block]]] = []
    if root.blocks:
        units.append(((root.title,), root.blocks))
    for sec in root.children:
        units.append(((root.title, sec.title), sec.all_blocks()))
    for path, blocks in units:
        for pgroup in _pack(blocks, cfg.parent_tokens):
            p = out.add("parent", path, _join(pgroup))
            for cgroup in _pack(pgroup, cfg.child_tokens):
                out.add("child", path, _join(cgroup), parent=p)


def _faq(doc: Document, cfg: ChunkConfig, out: _Out) -> None:
    for path, sec in doc.root.walk():
        if sec.title.rstrip().endswith("?"):
            out.add("whole", path, f"Q: {sec.title}\nA: {_join(sec.all_blocks())}")


def _procedure(doc: Document, cfg: ChunkConfig, out: _Out) -> None:
    root = doc.root
    whole = root.all_blocks()
    if count_tokens(_join(whole)) <= cfg.parent_tokens:
        out.add("whole", (root.title,), _join(whole))
        return
    if root.blocks:
        out.add("whole", (root.title,), _join(root.blocks))
    for sec in root.children:
        out.add("whole", (root.title, sec.title), _join(sec.all_blocks()))


def chunk_document(doc: Document, cfg: ChunkConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkConfig()
    out = _Out(doc)
    {"faq": _faq, "procedure": _procedure}.get(doc.doc_type, _policy)(doc, cfg, out)
    return out.chunks
