"""Markdown -> front matter + section tree of atomic blocks (paragraph, list, table)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
DISCLAIMER = re.compile(r"^\*Fictional .*\*$")


@dataclass
class Block:
    kind: str  # paragraph | list | table
    text: str


@dataclass
class Section:
    title: str
    level: int
    blocks: list[Block] = field(default_factory=list)
    children: list[Section] = field(default_factory=list)

    def walk(self, path: tuple[str, ...] = ()):
        """Yield (path, section) depth-first; path includes this section's title."""
        here = (*path, self.title)
        yield here, self
        for c in self.children:
            yield from c.walk(here)

    def all_blocks(self) -> list[Block]:
        out = list(self.blocks)
        for c in self.children:
            out.append(Block("paragraph", "#" * c.level + " " + c.title))
            out.extend(c.all_blocks())
        return out


@dataclass
class Document:
    doc_id: str
    path: str
    brand: str
    doc_type: str
    title: str
    effective_from: date
    effective_to: date | None
    root: Section
    raw: str


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.index("\n---", 4)
    meta = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    return meta, text[end + 4 :].lstrip("\n")


def _blocks(lines: list[str]) -> list[Block]:
    blocks: list[Block] = []
    cur: list[str] = []
    kind = None

    def flush():
        nonlocal cur, kind
        if cur:
            text = "\n".join(cur).strip()
            if text and not DISCLAIMER.match(text):
                blocks.append(Block(kind or "paragraph", text))
        cur, kind = [], None

    for line in lines:
        if not line.strip():
            # blank line ends paragraphs; lists may continue after a blank line only
            # if the next line is another item, so flush and let the next line decide.
            flush()
            continue
        if line.lstrip().startswith("|"):
            k = "table"
        elif LIST_ITEM.match(line) or (kind == "list" and line.startswith("  ")):
            k = "list"
        else:
            k = "paragraph"
        if k != kind:
            # merge list items separated by blank lines into one list block
            if k == "list" and blocks and blocks[-1].kind == "list" and not cur:
                prev = blocks.pop()
                cur, kind = [prev.text], "list"
            else:
                flush()
                kind = k
        cur.append(line)
    flush()
    return blocks


def parse_markdown(body: str, title: str) -> Section:
    root = Section(title=title, level=1)
    stack = [root]
    buf: list[str] = []

    def flush_to(sec: Section):
        sec.blocks.extend(_blocks(buf))
        buf.clear()

    for line in body.splitlines():
        m = HEADING.match(line)
        if not m:
            buf.append(line)
            continue
        level, text = len(m.group(1)), m.group(2).strip()
        flush_to(stack[-1])
        if level == 1:
            root.title = text
            continue
        while len(stack) > 1 and stack[-1].level >= level:
            stack.pop()
        sec = Section(title=text, level=level)
        stack[-1].children.append(sec)
        stack.append(sec)
    flush_to(stack[-1])
    return root


def _date(v: str) -> date | None:
    return date.fromisoformat(v) if v else None


def load_document(path: Path, docs_root: Path) -> Document | None:
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)
    if not meta.get("brand"):
        return None  # README and other files without front matter are not ingested
    rel = path.relative_to(docs_root).with_suffix("")
    return Document(
        doc_id=str(rel).replace("\\", "/"),
        path=str(path),
        brand=meta["brand"],
        doc_type=meta.get("doc_type", "policy"),
        title=meta.get("title", rel.name),
        effective_from=_date(meta.get("effective_from", "")) or date(2000, 1, 1),
        effective_to=_date(meta.get("effective_to", "")),
        root=parse_markdown(body, meta.get("title", rel.name)),
        raw=raw,
    )
