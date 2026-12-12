"""Turn one uploaded document into bounded plain text for a single model turn.

Supported: PDF, DOCX, XLSX, CSV and plain text, plus legacy DOC through the
macOS ``textutil`` converter (run inside a sandbox that blocks network access,
file writes and reads outside the tool's own bundle).

Three rules shape this module:

- extraction is pure text, never code execution and never a shell string: the
  filename is not used as a path and the bytes are passed on stdin;
- every parser is bounded before it allocates: a 20 MB ZIP may legitimately
  inflate to gigabytes, so declared and actual entry sizes are checked and XML
  is read through a hard cap;
- everything returned is untrusted content. The caller marks it as data in the
  prompt; nothing here trusts the document's own instructions.

Errors are reported as a small fixed set of reasons so the Telegram layer can
show a translated message without leaking parser details.
"""

from __future__ import annotations

import csv
import io
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass

MAX_FILE_BYTES = 20 * 1024 * 1024
# Enough for a long report, small enough that history + tools + answer still fit
# one request on a 65k-token window.
MAX_TEXT_CHARS = 40_000
MAX_PDF_PAGES = 300
MAX_SHEETS = 8
MAX_SHEET_ROWS = 1000
MAX_SHEET_COLUMNS = 40
MAX_CELL_CHARS = 120
MAX_CSV_ROWS = 2000
MAX_CSV_COLUMNS = 60
# Bounds that protect memory before any parser runs. A ZIP bomb is a legal 20 MB
# upload, so the compressed size proves nothing: these caps apply to what the
# archive claims and to what is actually read from it.
MAX_XML_BYTES = 32 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 120 * 1024 * 1024
MAX_ZIP_MEMBERS = 4096
MAX_DOCX_BLOCKS = 20_000
MAX_DOCX_DEPTH = 64
# A PDF with fewer characters than this on several pages has no usable text
# layer, which is what a scan looks like. Single short pages still pass.
MIN_PDF_TEXT_CHARS = 40
_DOC_CONVERT_SECONDS = 25

_PDF_MAGIC = b"%PDF"
_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_UTF8_BOM = b"\xef\xbb\xbf"
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")

# textutil reads stdin and writes stdout under -stdin/-stdout, so the document
# never touches the file system and no path is ever interpolated.
_DOC_SANDBOX = (
    "(version 1)"
    "(allow default)"
    "(deny network*)"
    "(deny file-write*)"
    '(deny file-read* (subpath "/Users"))'
)
_DOC_EXECUTABLE = "/usr/bin/textutil"
_DOC_SANDBOX_EXECUTABLE = "/usr/bin/sandbox-exec"
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

REASON_TOO_LARGE = "too_large"
REASON_UNSUPPORTED = "unsupported"
REASON_UNREADABLE = "unreadable"
REASON_NEEDS_OCR = "needs_ocr"
REASON_PASSWORD = "password"


class DocumentError(ValueError):
    """A document that cannot be turned into text, with a fixed reason code."""

    REASONS = frozenset(
        {REASON_TOO_LARGE, REASON_UNSUPPORTED, REASON_UNREADABLE, REASON_NEEDS_OCR, REASON_PASSWORD}
    )

    def __init__(self, reason: str) -> None:
        if reason not in self.REASONS:
            raise ValueError(f"unknown document error reason: {reason}")
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Text of one document, already bounded and safe to place in a prompt."""

    name: str
    kind: str
    text: str
    notes: tuple[str, ...] = ()

    @property
    def header(self) -> str:
        parts = [f"name: {self.name}", f"type: {self.kind}"]
        parts.extend(self.notes)
        return "[document " + ", ".join(parts) + "]"


def extract_document(
    data: bytes,
    filename: str,
    *,
    max_chars: int = MAX_TEXT_CHARS,
    deadline: float | None = None,
) -> ExtractedDocument:
    """Return the text of ``data``; raise ``DocumentError`` when it cannot be read.

    ``deadline`` is an absolute ``time.monotonic()`` value. It is checked between
    pages, sheets, rows and blocks, so a pathological file stops working instead
    of merely abandoning a thread that keeps parsing.
    """

    if not isinstance(data, bytes) or not data:
        raise DocumentError(REASON_UNREADABLE)
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError(REASON_TOO_LARGE)
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    guard = _Deadline(deadline)
    name = _clean_name(filename)
    try:
        kind, text, notes = _extract(data, name, guard)
    except DocumentError as exc:
        # A scan has no text layer: the system OCR reads its pages instead.
        if exc.args[0] != REASON_NEEDS_OCR or not data.startswith(_PDF_MAGIC):
            raise
        kind, text, notes = _ocr_pdf(data, guard)
    # Blank lines stay: they are the paragraph breaks of a Markdown or text file,
    # and a translation made without them came back as one block of lines.
    text = _flatten(text, paragraphs=True)
    if len(text) > max_chars:
        notes = (*notes, f"truncated to {max_chars} of {len(text)} characters")
        text = text[:max_chars].rstrip()
    if not text.strip():
        raise DocumentError(REASON_NEEDS_OCR if kind == "PDF" else REASON_UNREADABLE)
    return ExtractedDocument(name=name, kind=kind, text=text, notes=notes)


def supported_hint() -> str:
    """Human-readable list of accepted formats, used in the rejection message."""

    return "PDF, DOCX, XLSX, CSV, TXT, DOC"


class _Deadline:
    """Absolute time budget shared by every parser, checked as work progresses."""

    __slots__ = ("_at",)

    def __init__(self, at: float | None) -> None:
        self._at = at

    def check(self) -> None:
        if self._at is not None and time.monotonic() > self._at:
            raise DocumentError(REASON_UNREADABLE)

    def remaining(self, cap: float) -> float:
        if self._at is None:
            return cap
        return max(0.0, min(cap, self._at - time.monotonic()))


def _extract(data: bytes, name: str, guard: _Deadline) -> tuple[str, str, tuple[str, ...]]:
    if data.startswith(_PDF_MAGIC):
        return _pdf(data, guard)
    if data.startswith(_ZIP_MAGIC):
        return _office_open_xml(data, guard)
    if data.startswith(_OLE_MAGIC):
        return _legacy_doc(data)
    # UTF-16 text is mostly NUL bytes, so the BOM has to be read before deciding
    # that a file is binary.
    if data.startswith((_UTF8_BOM, *_UTF16_BOMS)):
        return _delimited(data, guard)
    if _looks_binary(data):
        raise DocumentError(REASON_UNSUPPORTED)
    return _delimited(data, guard)


def _pdf(data: bytes, guard: _Deadline) -> tuple[str, str, tuple[str, ...]]:
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - dependency is declared
        raise DocumentError(REASON_UNSUPPORTED) from None
    # pypdf inflates each stream into memory (its own default cap is 75 MB per
    # stream), so the page count stays bounded here as well.
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(REASON_PASSWORD)
        pages = list(reader.pages)
    except DocumentError:
        raise
    except Exception:
        raise DocumentError(REASON_UNREADABLE) from None

    notes: list[str] = []
    chunks: list[str] = []
    for page in pages[:MAX_PDF_PAGES]:
        guard.check()
        try:
            chunks.append(page.extract_text() or "")
        except Exception:
            chunks.append("")
    if len(pages) > MAX_PDF_PAGES:
        notes.append(f"{MAX_PDF_PAGES} of {len(pages)} pages")
    text = "\n\n".join(chunk.strip() for chunk in chunks if chunk.strip())
    if len(pages) > 1 and len(text) < MIN_PDF_TEXT_CHARS:
        raise DocumentError(REASON_NEEDS_OCR)
    if not text.strip():
        raise DocumentError(REASON_NEEDS_OCR)
    shown = min(len(pages), MAX_PDF_PAGES)
    notes.insert(0, f"{shown} page" if shown == 1 else f"{shown} pages")
    return "PDF", text, tuple(notes)


def _office_open_xml(data: bytes, guard: _Deadline) -> tuple[str, str, tuple[str, ...]]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            _guard_archive(archive)
            names = set(archive.namelist())
            if "word/document.xml" in names:
                return ("DOCX", *_docx(archive, guard))
            if "xl/workbook.xml" in names:
                return ("XLSX", *_xlsx(data, guard))
    except DocumentError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, KeyError, OSError, EOFError):
        raise DocumentError(REASON_UNREADABLE) from None
    # A ZIP that is neither a Word nor an Excel document (PPTX, ODF, archive).
    raise DocumentError(REASON_UNSUPPORTED)


def _guard_archive(archive: zipfile.ZipFile) -> None:
    """Reject archives that would inflate far beyond one document's worth."""

    infos = archive.infolist()
    if len(infos) > MAX_ZIP_MEMBERS:
        raise DocumentError(REASON_TOO_LARGE)
    if sum(info.file_size for info in infos) > MAX_ZIP_UNCOMPRESSED_BYTES:
        raise DocumentError(REASON_TOO_LARGE)


def _read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    """Read one archive member through a hard cap.

    ``ZipInfo.file_size`` is attacker-controlled, so the cap is enforced while
    reading: whatever the header claims, at most ``MAX_XML_BYTES`` is inflated.
    """

    try:
        info = archive.getinfo(name)
    except KeyError:
        raise DocumentError(REASON_UNREADABLE) from None
    if info.file_size > MAX_XML_BYTES:
        raise DocumentError(REASON_TOO_LARGE)
    with archive.open(info) as member:
        payload = member.read(MAX_XML_BYTES + 1)
    if len(payload) > MAX_XML_BYTES:
        raise DocumentError(REASON_TOO_LARGE)
    return payload


def _docx(archive: zipfile.ZipFile, guard: _Deadline) -> tuple[str, tuple[str, ...]]:
    try:
        from defusedxml import ElementTree
    except ImportError:  # pragma: no cover - dependency is declared
        raise DocumentError(REASON_UNSUPPORTED) from None

    try:
        root = ElementTree.fromstring(_read_member(archive, "word/document.xml"))
    except DocumentError:
        raise
    except Exception:
        raise DocumentError(REASON_UNREADABLE) from None
    blocks: list[str] = []
    tables = _docx_walk(root, blocks, guard, depth=0)
    notes = [f"{len(blocks)} blocks"]
    if tables:
        notes.append(f"{tables} tables")
    return "\n".join(blocks), tuple(notes)


def _docx_walk(node, blocks: list[str], guard: _Deadline, *, depth: int) -> int:
    """Append paragraph text in document order and count tables.

    Table rows are rendered as ``cell | cell`` and their inner paragraphs are
    not visited again, so no row appears twice. Depth and block count are capped
    because a deeply nested body would otherwise recurse without limit.
    """

    if depth > MAX_DOCX_DEPTH:
        raise DocumentError(REASON_UNREADABLE)
    tables = 0
    for child in node:
        guard.check()
        if len(blocks) >= MAX_DOCX_BLOCKS:
            raise DocumentError(REASON_TOO_LARGE)
        tag = child.tag
        if tag == f"{_WORD_NS}tbl":
            tables += 1
            for row in child.findall(f"{_WORD_NS}tr"):
                cells = [
                    _flatten("".join(cell.itertext())) for cell in row.findall(f"{_WORD_NS}tc")
                ]
                if any(cells):
                    blocks.append(" | ".join(cells))
        elif tag == f"{_WORD_NS}p":
            text = _flatten("".join(child.itertext()))
            if text:
                blocks.append(text)
        elif isinstance(tag, str):
            tables += _docx_walk(child, blocks, guard, depth=depth + 1)
    return tables


def _xlsx(data: bytes, guard: _Deadline) -> tuple[str, tuple[str, ...]]:
    from openpyxl import load_workbook

    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception:
        raise DocumentError(REASON_UNREADABLE) from None
    try:
        total_sheets = len(workbook.worksheets)
        sheets = workbook.worksheets[:MAX_SHEETS]
        blocks: list[str] = []
        for sheet in sheets:
            rows: list[str] = []
            for row_index, row in enumerate(sheet.iter_rows(values_only=True)):
                guard.check()
                if row_index >= MAX_SHEET_ROWS:
                    rows.append(f"… {MAX_SHEET_ROWS} rows shown")
                    break
                cells = [_cell(value) for value in row[:MAX_SHEET_COLUMNS]]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append(f"### sheet: {sheet.title}\n" + "\n".join(rows))
    finally:
        workbook.close()
    notes = [f"{len(sheets)} sheets"]
    if total_sheets > len(sheets):
        notes.append(f"showing {MAX_SHEETS} of {total_sheets}")
    return "\n\n".join(blocks), tuple(notes)


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return _flatten(str(value))[:MAX_CELL_CHARS]


def _legacy_doc(data: bytes) -> tuple[str, str, tuple[str, ...]]:
    # Fixed paths only: a converter resolved through PATH could be swapped out.
    sandbox_ready = sys.platform == "darwin" and _path_is_executable(_DOC_SANDBOX_EXECUTABLE)
    if not sandbox_ready or not _path_is_executable(_DOC_EXECUTABLE):
        raise DocumentError(REASON_UNSUPPORTED)
    command = [
        _DOC_SANDBOX_EXECUTABLE,
        "-p",
        _DOC_SANDBOX,
        _DOC_EXECUTABLE,
        "-stdin",
        "-stdout",
        "-convert",
        "txt",
        "-format",
        "doc",
        "-encoding",
        "UTF-8",
    ]
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv, bytes on stdin
            command,
            input=data,
            capture_output=True,
            timeout=_DOC_CONVERT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        raise DocumentError(REASON_UNREADABLE) from None
    output = completed.stdout.decode("utf-8", "replace")
    # textutil reports parse failures on stdout and still exits 0, so the
    # message itself is the only reliable signal.
    if completed.returncode != 0 or output.lstrip().startswith("Error reading stdin"):
        raise DocumentError(REASON_UNREADABLE)
    return "DOC", output, ("converted from the legacy Word format",)


def _path_is_executable(path: str) -> bool:
    import os

    return os.path.isfile(path) and os.access(path, os.X_OK)


def _ocr_pdf(data: bytes, guard: _Deadline) -> tuple[str, str, tuple[str, ...]]:
    """A PDF of page pictures: the pages are read by the system OCR (macOS Vision)."""

    from brainy_core import ocr

    timeout = guard.remaining(ocr.OCR_SECONDS)
    if timeout < 1:
        raise DocumentError(REASON_NEEDS_OCR)
    try:
        pages, total = ocr.ocr_pdf(data, timeout=timeout)
    except ocr.OcrUnavailable:
        raise DocumentError(REASON_NEEDS_OCR) from None
    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise DocumentError(REASON_NEEDS_OCR)
    notes = [
        f"{len(pages)} page" if len(pages) == 1 else f"{len(pages)} pages",
        "scanned: text recognised by OCR, may contain recognition errors",
    ]
    if total > len(pages):
        notes.append(f"OCR read {len(pages)} of {total} pages")
    return "PDF", text, tuple(notes)


def _delimited(data: bytes, guard: _Deadline) -> tuple[str, str, tuple[str, ...]]:
    text = _decode_text(data)
    lines = [line for line in text.splitlines() if line.strip()]
    delimiter = _table_delimiter(lines[:20])
    if delimiter is None:
        # Prose: keep the text as written. Parsing it as CSV would turn every
        # comma into a column break.
        return "TXT", _flatten(text, paragraphs=True), ()
    rows: list[str] = []
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        for index, row in enumerate(reader):
            guard.check()
            if index >= MAX_CSV_ROWS:
                rows.append(f"… {MAX_CSV_ROWS} rows shown")
                break
            cells = [cell.strip()[:MAX_CELL_CHARS] for cell in row[:MAX_CSV_COLUMNS]]
            if any(cells):
                rows.append(" | ".join(cells))
    except csv.Error:
        raise DocumentError(REASON_UNREADABLE) from None
    return "CSV", "\n".join(rows), (f"delimiter {delimiter!r}",)


def _table_delimiter(lines: list[str]) -> str | None:
    """Return the delimiter when the lines really are a table, else None.

    A comma inside a sentence must not make prose a spreadsheet, so the sniffed
    delimiter has to appear the same number of times on at least two lines.
    """

    if len(lines) < 2:
        return None
    try:
        delimiter = csv.Sniffer().sniff("\n".join(lines), delimiters=",;\t|").delimiter
    except csv.Error:
        return None
    counts = {line.count(delimiter) for line in lines if line.strip()}
    if len(counts) != 1 or counts.pop() < 1:
        return None
    return delimiter


def _decode_text(data: bytes) -> str:
    if data.startswith(_UTF8_BOM):
        return data.decode("utf-8-sig", "replace")
    if data.startswith(_UTF16_BOMS):
        return data.decode("utf-16", "replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        from charset_normalizer import from_bytes

        best = from_bytes(data[:200_000]).best()
        if best is not None:
            output = best.output()
            return output.decode("utf-8", "replace") if isinstance(output, bytes) else str(output)
    except Exception:
        pass
    return data.decode("latin-1", "replace")


def _looks_binary(data: bytes) -> bool:
    sample = data[:4096]
    if not sample:
        return True
    controls = sum(1 for byte in sample if byte < 9 or 13 < byte < 32)
    return controls / len(sample) > 0.1


def _clean_name(filename: str | None) -> str:
    name = (filename or "document").replace("\\", "/").rsplit("/", 1)[-1]
    name = _CONTROL_CHARS.sub("", name)
    # The name sits inside the "[document …]" header the prompt tells the model
    # to treat as data, so whitespace is collapsed and brackets removed: a name
    # cannot open a second header or a new line.
    name = " ".join(name.split())
    name = name.replace("[", "(").replace("]", ")")
    return name[:120] or "document"


def _flatten(text: str, *, paragraphs: bool = False) -> str:
    """Collapse runs of spaces; with ``paragraphs`` one blank line between blocks stays."""

    text = _CONTROL_CHARS.sub(" ", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    if not paragraphs:
        return "\n".join(line for line in lines if line).strip()
    kept: list[str] = []
    for line in lines:
        if line or (kept and kept[-1]):
            kept.append(line)
    return "\n".join(kept).strip()


__all__ = [
    "MAX_FILE_BYTES",
    "MAX_TEXT_CHARS",
    "DocumentError",
    "ExtractedDocument",
    "REASON_NEEDS_OCR",
    "REASON_PASSWORD",
    "REASON_TOO_LARGE",
    "REASON_UNREADABLE",
    "REASON_UNSUPPORTED",
    "extract_document",
    "supported_hint",
]
