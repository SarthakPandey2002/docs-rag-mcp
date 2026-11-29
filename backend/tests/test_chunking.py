from pathlib import Path

from app.ingest.chunking import (
    IngestReport,
    chunk_markdown,
    doc_url,
    inline_includes,
    split_sections,
    strip_html,
    tidy_admonitions,
)


def test_doc_url_for_pages_and_index():
    assert doc_url("tutorial/cors.md") == "https://fastapi.tiangolo.com/tutorial/cors/"
    assert doc_url("index.md") == "https://fastapi.tiangolo.com/"
    assert doc_url("advanced/index.md") == "https://fastapi.tiangolo.com/advanced/"


def test_split_sections_ignores_headings_inside_code_fences():
    text = "# Title\n\nintro\n\n```python\n# not a heading\nx = 1\n```\n\n## Real\n\nbody"
    sections = split_sections(text)
    assert [path for path, _, _ in sections] == [["Title"], ["Title", "Real"]]
    assert "# not a heading" in sections[0][2]


def test_heading_ids_become_anchors_and_are_stripped_from_titles():
    text = "# Page { #page }\n\nintro\n\n## Run it { #run-it }\n\nbody"
    sections = split_sections(text)
    assert sections[1][0] == ["Page", "Run it"]
    assert sections[1][1] == "run-it"


def test_inline_includes_replaces_directive_with_code_block(tmp_path: Path):
    (tmp_path / "docs_src" / "demo").mkdir(parents=True)
    (tmp_path / "docs_src" / "demo" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    report = IngestReport()
    out = inline_includes("before\n{* ../../docs_src/demo/app.py hl[1] *}\nafter", tmp_path, report)
    assert "```python\nprint('hi')\n```" in out
    assert report.includes_resolved == 1 and not report.includes_missing


def test_missing_include_is_reported_not_fatal(tmp_path: Path):
    report = IngestReport()
    out = inline_includes("{* ../../docs_src/nope.py *}", tmp_path, report)
    assert report.includes_missing == ["../../docs_src/nope.py"]
    assert "code example" in out


def test_admonitions_are_flattened_and_code_fences_untouched():
    text = "/// tip\nuse this\n///\n\n```\n/// not an admonition\n```"
    out = tidy_admonitions(text)
    assert "Tip:" in out and "use this" in out
    assert "/// not an admonition" in out


def test_strip_html_keeps_abbr_meaning_and_skips_code():
    out = strip_html('<div class="x">hi <abbr title="Large Language Model">LLM</abbr></div>\n```\n<div>keep</div>\n```')
    assert "LLM (Large Language Model)" in out
    assert "<div>keep</div>" in out and '<div class="x">' not in out


def test_chunks_have_heading_prefix_stable_ids_and_anchor_urls():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(6))
    text = f"# Page\n\n{body}\n\n## Section { '{ #section }' }\n\n{body}"
    chunks = chunk_markdown("tutorial/demo.md", text)
    assert chunks and all(c.text.startswith(" > ".join(c.heading_path)) for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert any(c.url.endswith("#section") for c in chunks)
    again = chunk_markdown("tutorial/demo.md", text)  # deterministic: same input, same ids and hashes
    assert [c.id for c in chunks] == [c.id for c in again]
    assert [c.content_hash for c in chunks] == [c.content_hash for c in again]


def test_oversized_section_is_split_but_code_block_stays_whole():
    code = "```python\n" + "x = 1\n" * 600 + "```"
    text = "# Page\n\n" + "intro " * 50 + "\n\n" + code
    chunks = chunk_markdown("a.md", text)
    assert any("x = 1\n" * 600 in c.text for c in chunks)
