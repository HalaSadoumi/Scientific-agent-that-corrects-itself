"""Export a verified article as Markdown, HTML, Word (.docx) or PDF.

All formats are built from the article's structured data (sentences, reference
numbers, references), never by re-parsing model text, so every format carries the
same verified sentences and the same numbered references.
"""

from __future__ import annotations

import html
import io
import re
from datetime import datetime
from typing import Any

FORMATS = {
    "md": ("text/markdown; charset=utf-8", "md"),
    "html": ("text/html; charset=utf-8", "html"),
    "docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "docx",
    ),
    "pdf": ("application/pdf", "pdf"),
}


def filename(article: dict[str, Any], extension: str) -> str:
    slug = re.sub(r"[^\w\- ]+", "", str(article.get("title") or "article")).strip()
    slug = re.sub(r"\s+", "-", slug)[:60] or "article"
    return f"{slug}.{extension}"


def _sections(article: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    sections: list[tuple[str, list[dict[str, Any]]]] = []
    for sentence in article.get("sentences", []):
        heading = sentence.get("heading") or ""
        if not sections or sections[-1][0] != heading:
            sections.append((heading, []))
        sections[-1][1].append(sentence)
    return sections


def _provenance(article: dict[str, Any]) -> str:
    stats = article.get("stats", {})
    models = article.get("models", {})
    return (
        f"Built only from {stats.get('claims_supported', 0)} independently verified claims "
        f"(of {stats.get('claims_checked', 0)} checked). Every sentence was checked against "
        f"the claims it restates; {stats.get('sentences_removed', 0)} sentence(s) were removed. "
        f"Writer: {models.get('writer', '?')}. Checker: {models.get('checker', '?')}."
    )


def _sentence_text(sentence: dict[str, Any], marker: str) -> str:
    """Place reference markers before the final punctuation."""
    text = str(sentence.get("text", ""))
    refs = "".join(marker.format(n=n) for n in sentence.get("references", []))
    if not refs:
        return text
    match = re.match(r"^(.*?)([.!?]*)$", text, flags=re.S)
    body, end = (match.group(1), match.group(2)) if match else (text, "")
    return f"{body} {refs}{end or '.'}"


def to_html(article: dict[str, Any], created: str | None = None) -> str:
    esc = html.escape
    date = (created or datetime.now().isoformat())[:10]
    parts = [
        f"<h1>{esc(str(article.get('title', 'Article')))}</h1>",
        f'<p class="meta">{esc(date)} · {esc(str(article.get("length_label", "Article")))}</p>',
    ]
    if article.get("summary"):
        parts.append(f'<p class="summary">{esc(str(article["summary"]))}</p>')
    for heading, sentences in _sections(article):
        if heading:
            parts.append(f"<h2>{esc(heading)}</h2>")
        body = " ".join(
            esc(_sentence_text(s, "\x00{n}\x01"))
            .replace("\x00", "<sup>[")
            .replace("\x01", "]</sup>")
            for s in sentences
        )
        parts.append(f"<p>{body}</p>")
    parts.append("<h2>References</h2><ol>")
    for ref in article.get("references", []):
        url = str(ref.get("url") or "")
        link = f' <a href="{esc(url)}">{esc(url)}</a>' if re.match(r"^https?://", url) else ""
        parts.append(f"<li>{esc(str(ref.get('label', '')))}{link}</li>")
    parts.append(f'</ol><p class="provenance">{esc(_provenance(article))}</p>')
    return "\n".join(parts)


_CSS = """
body { font-family: sans-serif; font-size: 11pt; line-height: 1.5; color: #1f1a2b; }
h1 { font-size: 20pt; margin: 0 0 4pt; }
h2 { font-size: 14pt; margin: 14pt 0 4pt; }
p { margin: 0 0 8pt; text-align: justify; }
.meta, .provenance { color: #6b6280; font-size: 9pt; }
.summary { font-style: italic; }
sup { font-size: 7pt; color: #4b3d7a; }
li { margin-bottom: 4pt; font-size: 10pt; }
a { color: #4b3d7a; }
"""


def to_html_document(article: dict[str, Any], created: str | None = None) -> str:
    title = html.escape(str(article.get("title", "Article")))
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<style>{_CSS} body {{ max-width: 760px; margin: 40px auto; padding: 0 16px; }}"
        f"</style></head><body>{to_html(article, created)}</body></html>"
    )


def to_pdf(article: dict[str, Any], created: str | None = None) -> bytes:
    import pymupdf as _pymupdf

    pymupdf: Any = _pymupdf  # PyMuPDF ships without type hints
    story = pymupdf.Story(html=to_html(article, created), user_css=_CSS)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    page = pymupdf.paper_rect("a4")
    area = page + (56, 56, -56, -56)
    more = 1
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(area)
        story.draw(device)
        writer.end_page()
    writer.close()
    return buffer.getvalue()


def to_docx(article: dict[str, Any], created: str | None = None) -> bytes:
    from docx import Document
    from docx.shared import Pt, RGBColor

    document = Document()
    document.add_heading(str(article.get("title", "Article")), level=0)
    meta = document.add_paragraph()
    run = meta.add_run(
        f"{(created or datetime.now().isoformat())[:10]} · {article.get('length_label', 'Article')}"
    )
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x6B, 0x62, 0x80)
    if article.get("summary"):
        document.add_paragraph().add_run(str(article["summary"])).italic = True
    for heading, sentences in _sections(article):
        if heading:
            document.add_heading(heading, level=1)
        paragraph = document.add_paragraph()
        for index, sentence in enumerate(sentences):
            text = str(sentence.get("text", ""))
            refs = sentence.get("references", [])
            match = re.match(r"^(.*?)([.!?]*)$", text, flags=re.S)
            body, end = (match.group(1), match.group(2)) if match else (text, "")
            paragraph.add_run(("" if index == 0 else " ") + (body if refs else text))
            if refs:
                marker = paragraph.add_run("".join(f"[{n}]" for n in refs))
                marker.font.superscript = True
                paragraph.add_run(end or ".")
    document.add_heading("References", level=1)
    for ref in article.get("references", []):
        url = str(ref.get("url") or "")
        text = f"[{ref.get('number')}] {ref.get('label', '')}"
        document.add_paragraph(f"{text} {url}".strip())
    note = document.add_paragraph().add_run(_provenance(article))
    note.font.size = Pt(9)
    note.font.color.rgb = RGBColor(0x6B, 0x62, 0x80)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def export(article: dict[str, Any], fmt: str, created: str | None = None) -> bytes:
    if fmt == "md":
        return str(article.get("markdown", "")).encode("utf-8")
    if fmt == "html":
        return to_html_document(article, created).encode("utf-8")
    if fmt == "docx":
        return to_docx(article, created)
    if fmt == "pdf":
        return to_pdf(article, created)
    raise ValueError(f"Unsupported format: {fmt}")
