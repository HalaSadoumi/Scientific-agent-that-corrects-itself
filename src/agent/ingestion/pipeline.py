"""File parsing and chunking for user supplied evidence."""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExtractedPage:
    number: int
    text: str


@dataclass(frozen=True)
class ParsedFile:
    parser: str
    title: str
    pages: tuple[ExtractedPage, ...]
    ocr_status: str = "not_needed"


@dataclass(frozen=True)
class TextChunk:
    page: int
    text: str
    start_offset: int
    end_offset: int
    kind: str = "paragraph"


def clean_text(text: str) -> str:
    """Normalize extracted scientific text without removing scientific content."""
    text = unicodedata.normalize("NFKC", text).replace("\x00", "").replace("\ufeff", "")
    text = re.sub(r"[\u0001-\u0008\u000b\u000c\u000e-\u001f\u007f]", " ", text)
    text = re.sub(r"(?<=\w)-\s*\r?\n\s*(?=\w)", "", text)
    text = re.sub(r"(?im)^\s*page\s+\d+(?:\s+of\s+\d+)?\s*$", "", text)
    text = re.sub(r"(?im)^\s*\d+\s+of\s+\d+\s*$", "", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\r?\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _tesseract_command(configured: str | None = None) -> str | None:
    """Resolve configured, PATH, and common Windows installations."""
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.is_file():
            return str(configured_path)
    command = shutil.which(configured or "tesseract")
    if command:
        return command

    candidates = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        program_files = os.environ.get(variable)
        if program_files:
            candidates.append(Path(program_files) / "Tesseract-OCR" / "tesseract.exe")
    return next((str(path) for path in candidates if path.is_file()), None)


SUPPORTED_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _ocr(
    image: bytes, language: str, enabled: bool, tesseract_cmd: str | None = None
) -> tuple[str, str]:
    if not enabled:
        return "", "disabled"
    command = _tesseract_command(tesseract_cmd)
    if not command:
        return "", "unavailable"
    try:
        result = subprocess.run(
            [command, "stdin", "stdout", "-l", language],
            input=image,
            capture_output=True,
            check=True,
            timeout=90,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return "", "failed"
    text = result.stdout.decode("utf-8", errors="replace").strip()
    return text, "completed" if text else "no_text"


def parse_file(
    path: Path,
    filename: str,
    chunk_size: int,
    overlap: int,
    ocr_enabled: bool = True,
    ocr_language: str = "eng",
    tesseract_cmd: str | None = None,
) -> ParsedFile:
    """Extract text while retaining page boundaries when the format has them."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        text, status = _ocr(path.read_bytes(), ocr_language, ocr_enabled, tesseract_cmd)
        return ParsedFile(
            "tesseract" if status in {"completed", "no_text"} else "image-storage-only",
            filename,
            (ExtractedPage(1, clean_text(text)),) if text else (),
            status,
        )
    if suffix == ".pdf":
        import pymupdf as fitz

        with fitz.open(str(path)) as pdf:  # type: ignore[no-untyped-call]
            pages_list: list[ExtractedPage] = []
            ocr_states: list[str] = []
            used_ocr = False
            for i, page in enumerate(pdf):
                text = page.get_text("text").strip()
                if not text:
                    text, status = _ocr(
                        page.get_pixmap(dpi=250).tobytes("png"),
                        ocr_language,
                        ocr_enabled,
                        tesseract_cmd,
                    )
                    ocr_states.append(status)
                    used_ocr = used_ocr or status in {"completed", "no_text"}
                # OCR embedded figure regions when PyMuPDF exposes their image bytes.
                # This extracts labels only; it does not interpret chart geometry or data.
                if ocr_enabled:
                    try:
                        blocks = page.get_text("dict").get("blocks", [])
                        for block in blocks:
                            image_bytes = block.get("image") if block.get("type") == 1 else None
                            if image_bytes:
                                image_text, status = _ocr(
                                    image_bytes, ocr_language, True, tesseract_cmd
                                )
                                ocr_states.append(status)
                                if image_text:
                                    text += f"\n[FIGURE OCR TEXT]\n{image_text}"
                                    used_ocr = True
                    except (AttributeError, RuntimeError, ValueError):
                        pass
                # Keep detected tables searchable with their row/column structure. PyMuPDF
                # versions without find_tables still retain ordinary page text.
                try:
                    finder = getattr(page, "find_tables", None)
                    if finder is not None:
                        try:
                            # Layout gating may silently suppress clear vector-grid
                            # tables on current PyMuPDF builds; test the geometry itself.
                            tables = finder(use_layout=False).tables
                        except TypeError:
                            tables = finder().tables
                        rendered = []
                        for table in tables:
                            rows = table.extract()
                            if rows:
                                rendered.append(
                                    "\n[TABLE]\n"
                                    + "\n".join(
                                        " | ".join((cell or "").strip() for cell in row)
                                        for row in rows
                                    )
                                    + "\n[/TABLE]"
                                )
                        text = text + "\n" + "\n".join(rendered) if rendered else text
                except Exception:
                    pass
                pages_list.append(ExtractedPage(i + 1, clean_text(text)))
        state = (
            "completed"
            if "completed" in ocr_states
            else (ocr_states[0] if ocr_states else "not_needed")
        )
        return ParsedFile(
            "pymupdf+tesseract" if used_ocr else "pymupdf", filename, tuple(pages_list), state
        )
    if suffix == ".docx":
        from docx import Document as DocxDocument

        document = DocxDocument(str(path))
        text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        for table in document.tables:
            table_text = "\n".join(
                " | ".join(cell.text for cell in row.cells) for row in table.rows
            )
            text += "\n[TABLE]\n" + table_text + "\n[/TABLE]"
        return ParsedFile("python-docx", filename, (ExtractedPage(1, clean_text(text)),))
    raw = path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        from html.parser import HTMLParser

        class TextExtractor(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.parts: list[str] = []
                self.hidden_depth = 0

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                if tag in {"script", "style", "noscript"}:
                    self.hidden_depth += 1
                elif tag in {"p", "div", "br", "li", "tr", "h1", "h2", "h3"}:
                    self.parts.append("\n")

            def handle_endtag(self, tag: str) -> None:
                if tag in {"script", "style", "noscript"} and self.hidden_depth:
                    self.hidden_depth -= 1
                elif tag in {"p", "div", "li", "tr", "h1", "h2", "h3"}:
                    self.parts.append("\n")

            def handle_data(self, data: str) -> None:
                if not self.hidden_depth:
                    self.parts.append(data)

        extractor = TextExtractor()
        extractor.feed(raw)
        raw = html.unescape("".join(extractor.parts))
    clean = clean_text(raw)
    return ParsedFile(
        "html-parser" if suffix in {".html", ".htm"} else "utf8-text",
        filename,
        (ExtractedPage(1, clean),),
    )


def _make_chunk(page: int, piece: str, start: int) -> TextChunk:
    is_table = "[TABLE]" in piece or " | " in piece
    is_equation = bool(re.search(r"(?:[=<>≤≥±×÷∑∫√]|\\(?:frac|sum|int|sqrt))", piece))
    kind = "table" if is_table else "equation" if is_equation else "paragraph"
    return TextChunk(page, piece, start, start + len(piece), kind)


def _fixed_chunks(pages: tuple[ExtractedPage, ...], size: int, overlap: int) -> list[TextChunk]:
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be at least 100 and overlap must be smaller than size")
    chunks: list[TextChunk] = []
    for page in pages:
        text = re.sub(r"\s+", " ", page.text).strip()
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start, end + 1)
                if boundary > start:
                    end = boundary
            piece = text[start:end].strip()
            if piece:
                chunks.append(_make_chunk(page.number, piece, start))
            if end >= len(text):
                break
            next_start = max(start + 1, end - overlap)
            boundary = text.find(" ", next_start - 1, end + 1)
            start = boundary + 1 if boundary >= 0 else end
            if start < len(text) and text[start] == " ":
                start += 1
    return chunks


def chunk_pages_with_metadata(
    pages: tuple[ExtractedPage, ...], size: int, overlap: int
) -> list[TextChunk]:
    return chunk_pages_strategy(pages, size, overlap, "sentence")


def chunk_pages(pages: tuple[ExtractedPage, ...], size: int, overlap: int) -> list[tuple[int, str]]:
    """Compatibility helper returning page/text pairs."""
    return [(chunk.page, chunk.text) for chunk in chunk_pages_with_metadata(pages, size, overlap)]


def chunk_pages_strategy(
    pages: tuple[ExtractedPage, ...], size: int, overlap: int, strategy: str
) -> list[TextChunk]:
    """Chunk normalized pages by fixed windows, sentences, or paragraphs."""
    if strategy not in {"fixed_char", "sentence", "paragraph"}:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    if strategy == "fixed_char":
        return _fixed_chunks(pages, size, overlap)
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be at least 100 and overlap must be smaller than size")
    chunks: list[TextChunk] = []
    for page in pages:
        text = clean_text(page.text)
        if strategy == "sentence":
            text = " ".join(text.split())
            boundaries = re.finditer(r"""[.!?]["'”’)]*\s+""", text)
            starts = [0]
            for match in boundaries:
                prefix = text[max(0, match.start() - 6) : match.start()]
                if re.search(r"\b(?:e\.g|i\.e|et al|Fig|Eq|Dr)$", prefix):
                    continue
                starts.append(match.end())
        else:
            starts = [0, *(m.end() for m in re.finditer(r"\n\s*\n+", text))]

        # Keep whole trailing sentences for overlap only if the next unit still fits.
        index = 0
        while index < len(starts):
            start = starts[index]
            stop = index + 1
            end = starts[stop] if stop < len(starts) else len(text)
            while stop < len(starts):
                candidate = starts[stop + 1] if stop + 1 < len(starts) else len(text)
                if len(text[start:candidate].rstrip()) > size:
                    break
                end = candidate
                stop += 1
            piece = text[start:end].rstrip()
            if len(piece) > size:
                # A single oversized unit still needs bounded, word-aligned windows.
                for chunk in _fixed_chunks((ExtractedPage(page.number, piece),), size, overlap):
                    chunks.append(
                        TextChunk(
                            page.number,
                            chunk.text,
                            start + chunk.start_offset,
                            start + chunk.end_offset,
                            chunk.kind,
                        )
                    )
            elif piece:
                chunks.append(_make_chunk(page.number, piece, start))
            if stop == len(starts):
                break
            next_end = starts[stop + 1] if stop + 1 < len(starts) else len(text)
            next_index = stop
            while next_index > index + 1:
                previous = starts[next_index - 1]
                if end - previous > overlap or next_end - previous > size:
                    break
                next_index -= 1
            index = next_index
    return chunks
