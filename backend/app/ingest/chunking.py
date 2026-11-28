"""Turn the FastAPI markdown docs into retrieval chunks.

Pipeline per file:
  1. inline code includes   {* ../../docs_src/x.py hl[3] *}  ->  fenced code block
  2. tidy admonitions        /// tip ... ///                 ->  "Tip: ..."
  3. split on headings (h1-h4), never inside a code fence
  4. split oversized sections at block boundaries, merge tiny ones
  5. attach metadata (source path, URL, heading path, content hash)
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

DOC_BASE_URL = "https://fastapi.tiangolo.com"

# Tuning knobs. ~4 characters per token, so 2400 chars is roughly 600 tokens.
MAX_CHARS = 2400
MIN_CHARS = 250

EXCLUDED_FILES = {"release-notes.md"}  # ~half the corpus, mostly version noise

INCLUDE_RE = re.compile(r"^\s*\{\*\s*(\S+?)(?:\s+(.*?))?\s*\*\}\s*$")
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
ADMON_OPEN_RE = re.compile(r"^///\s*([A-Za-z]+)\s*(?:\|\s*(.*))?$")
ADMON_CLOSE_RE = re.compile(r"^///\s*$")
HEADING_ID_RE = re.compile(r"\s*\{\s*#([^}\s]+)\s*\}\s*$")
LANG_BY_SUFFIX = {".py": "python", ".json": "json", ".toml": "toml", ".yaml": "yaml",
                  ".yml": "yaml", ".sh": "bash", ".txt": "text", ".html": "html",
                  ".js": "javascript", ".ts": "typescript"}


@dataclass
class Chunk:
    id: str
    source: str  # path relative to docs/en/docs, e.g. tutorial/first-steps.md
    url: str
    heading_path: list[str]
    text: str
    content_hash: str
    has_code: bool
    n_chars: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IngestReport:
    files: int = 0
    includes_resolved: int = 0
    includes_missing: list[str] = field(default_factory=list)
    includes_with_line_range: int = 0


def _slug(heading: str) -> str:
    """Approximation of the MkDocs anchor slug (lowercase, hyphenated)."""
    s = re.sub(r"[`*_]", "", heading).lower()
    s = re.sub(r"[^\w\s-]", "", s)
    return re.sub(r"[\s]+", "-", s.strip())


def doc_url(rel_source: str) -> str:
    path = rel_source[:-3] if rel_source.endswith(".md") else rel_source
    if path.endswith("index"):
        path = path[: -len("index")]
    return f"{DOC_BASE_URL}/{path}".rstrip("/") + "/" if path else f"{DOC_BASE_URL}/"


def inline_includes(text: str, repo_root: Path, report: IngestReport) -> str:
    out: list[str] = []
    for line in text.splitlines():
        m = INCLUDE_RE.match(line)
        if not m:
            out.append(line)
            continue
        raw_path, options = m.group(1), m.group(2) or ""
        # Paths are written relative to docs/en; anchor on the docs_src segment instead.
        idx = raw_path.find("docs_src/")
        stripped = raw_path.lstrip("./") if idx == -1 else raw_path[idx:]
        target = repo_root / stripped
        if not target.is_file():
            report.includes_missing.append(raw_path)
            out.append(f"[code example: {raw_path}]")
            continue
        if "ln[" in options:
            report.includes_with_line_range += 1  # whole file is inlined; ranges not applied
        code = target.read_text(encoding="utf-8").rstrip("\n")
        lang = LANG_BY_SUFFIX.get(target.suffix, "")
        report.includes_resolved += 1
        out.append(f"```{lang}\n{code}\n```")
    return "\n".join(out)


def tidy_admonitions(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence:
            m = ADMON_OPEN_RE.match(line)
            if m:
                kind = m.group(1).capitalize()
                title = (m.group(2) or "").strip()
                out.append(f"{kind}: {title}".rstrip(": ").rstrip() + ("" if title else ":"))
                continue
            if ADMON_CLOSE_RE.match(line):
                continue
        out.append(line)
    return "\n".join(out)


ABBR_RE = re.compile(r"<abbr\s+title=\"([^\"]*)\"\s*>(.*?)</abbr>", re.S)
DFN_RE = re.compile(r"<dfn\b[^>]*>(.*?)</dfn>", re.S)
HTML_TAG_RE = re.compile(r"</?(?:div|span|p|br|abbr|a|img|small|sup|sub|details|summary|table|tr|td|th|center)\b[^>]*>", re.I)


def strip_html(text: str) -> str:
    """Remove HTML wrapper tags outside code fences (keep abbr meaning and link text)."""
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            line = ABBR_RE.sub(lambda m: f"{m.group(2)} ({m.group(1)})", line)
            line = DFN_RE.sub(r"\1", line)  # glossary tooltip: keep the word, drop the title
            line = HTML_TAG_RE.sub("", line)
        out.append(line)
    return "\n".join(out)


def strip_front_matter(text: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            return text[end + 4 :].lstrip("\n")
    return text


def split_sections(text: str) -> list[tuple[list[str], str, str]]:
    """Split on h1-h4 headings outside code fences. Returns (heading_path, anchor_id, body)."""
    sections: list[tuple[list[str], str, list[str]]] = [([], "", [])]
    stack: list[tuple[int, str]] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            raw = m.group(2)
            id_match = HEADING_ID_RE.search(raw)
            anchor_id = id_match.group(1) if id_match else _slug(raw)
            title = HEADING_ID_RE.sub("", raw).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            sections.append(([t for _, t in stack], anchor_id, []))
        else:
            sections[-1][2].append(line)
    return [(p, a, "\n".join(b).strip()) for p, a, b in sections if "".join(b).strip()]


def split_blocks(body: str) -> list[str]:
    """Paragraph-level blocks; a fenced code block is one atomic block."""
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False
    for line in body.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        cur.append(line)
        if not in_fence and not line.strip():
            blocks.append("\n".join(cur).strip())
            cur = []
    if cur:
        blocks.append("\n".join(cur).strip())
    return [b for b in blocks if b]


def pack_blocks(blocks: list[str], max_chars: int) -> list[str]:
    packs: list[str] = []
    cur = ""
    for block in blocks:
        if cur and len(cur) + len(block) + 2 > max_chars:
            packs.append(cur)
            cur = block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    if cur:
        packs.append(cur)
    return packs


def chunk_markdown(rel_source: str, text: str) -> list[Chunk]:
    doc_title = ""
    pieces: list[tuple[list[str], str, str]] = []
    for path, anchor_id, body in split_sections(text):
        if not doc_title and path:
            doc_title = path[0]
        for part in pack_blocks(split_blocks(body), MAX_CHARS):
            pieces.append((path, anchor_id, part))

    # Merge tiny pieces into the next piece of the same file (or the previous at the end).
    merged: list[tuple[list[str], str, str]] = []
    carry: tuple[list[str], str, str] | None = None
    for path, anchor_id, part in pieces:
        if carry:
            part = f"{carry[2]}\n\n{part}"
            if len(path) <= len(carry[0]):  # keep the shallower (more general) heading
                path, anchor_id = carry[0], carry[1]
            carry = None
        if len(part) < MIN_CHARS:
            carry = (path, anchor_id, part)
        else:
            merged.append((path, anchor_id, part))
    if carry:
        if merged:
            p, a, t = merged[-1]
            merged[-1] = (p, a, f"{t}\n\n{carry[2]}")
        else:
            merged.append(carry)

    url = doc_url(rel_source)
    chunks: list[Chunk] = []
    for i, (path, anchor_id, part) in enumerate(merged):
        heading = path or [doc_title or rel_source]
        # Prefix the heading trail so the chunk is self-describing when embedded.
        body = f"{' > '.join(heading)}\n\n{part}"
        anchor = f"#{anchor_id}" if path and len(path) > 1 and anchor_id else ""
        chunks.append(
            Chunk(
                id=hashlib.sha1(f"{rel_source}|{i}".encode()).hexdigest()[:16],
                source=rel_source,
                url=url + anchor,
                heading_path=heading,
                text=body,
                content_hash=hashlib.sha256(body.encode()).hexdigest()[:16],
                has_code="```" in part,
                n_chars=len(body),
            )
        )
    return chunks


def load_corpus(corpus_root: Path) -> tuple[list[Chunk], IngestReport]:
    """corpus_root is the cloned fastapi repo (needs docs/en/docs and docs_src)."""
    docs_dir = corpus_root / "docs" / "en" / "docs"
    report = IngestReport()
    chunks: list[Chunk] = []
    for md in sorted(docs_dir.rglob("*.md")):
        if md.name in EXCLUDED_FILES or md.name.startswith("_"):
            continue
        rel = md.relative_to(docs_dir).as_posix()
        text = md.read_text(encoding="utf-8")
        text = strip_front_matter(text)
        text = inline_includes(text, corpus_root, report)
        text = tidy_admonitions(text)
        text = strip_html(text)
        chunks.extend(chunk_markdown(rel, text))
        report.files += 1
    return chunks, report


