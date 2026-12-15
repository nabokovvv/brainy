"""Turning model text into a file the user can open - in memory, never on disk.

Two things happen here and nothing else:

* ``export_file`` converts text into bytes in one of the supported formats;
* ``sanitize_filename`` decides what the file may be called.

The bot delivers the bytes to the chat that asked for them. Nothing is written to
disk, nothing is executed, and no network call is made: a file the user uploads
is text by the time it reaches this module, and a file the model writes is text
this module converts.

Formats fall into two groups:

* verbatim text - ``md``, ``txt``, ``csv``, ``tsv``, ``json``, source code and
  anything else that is plain text;
* converted - ``html``, ``docx``, ``xlsx``, ``pdf``, rendered from a small block
  model parsed out of the model's markdown (``pyromark`` gives the events). A
  complete HTML document (``<!doctype html>``/``<html>``) is the exception: it is
  the page the user asked for and ships verbatim.

The block model exists so every renderer sees the same structure: a heading is a
heading in a Word file, in a PDF and in HTML, and a table is a table in all
three. Renderers never concatenate untrusted text into markup without escaping
it, and the docx/xlsx writers escape XML by hand because no XML library is used.
"""

from __future__ import annotations

import html
import io
import threading
import json as json_module
import re
import unicodedata

from brainy_core.math_text import latex_to_text
import zipfile
from dataclasses import dataclass, field
from typing import Any, Sequence

MAX_FILE_CHARS = 150_000
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PDF_CHARS = 120_000
MAX_TABLE_COLUMNS = 40
MAX_TABLE_ROWS = 1_000
MAX_XLSX_ROWS = 1_000
MAX_XLSX_COLUMNS = 40
MAX_FILENAME_CHARS = 64

REASON_UNSUPPORTED = "unsupported"
REASON_TOO_LARGE = "too_large"
REASON_EMPTY = "empty"
REASON_BROKEN = "broken"

MIME_TYPES = {
    "md": "text/markdown",
    "markdown": "text/markdown",
    "txt": "text/plain",
    "csv": "text/csv",
    "tsv": "text/tab-separated-values",
    "json": "application/json",
    "html": "text/html",
    "htm": "text/html",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pdf": "application/pdf",
}

# Formats whose meaning is structure, not raw text.
CONVERTED_FORMATS = frozenset({"html", "docx", "xlsx", "pdf"})

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SURROGATES = re.compile(r"[\ud800-\udfff]")
_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\[\]]')
_SPACES = re.compile(r"\s+")
_EXTENSION = re.compile(r"^[a-z0-9]{1,8}$")
_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff\U0000fe0f\U0000200d]"
)


class FileFormatError(ValueError):
    """A file that cannot be built. ``reason`` is a fixed token, never user text."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class FilePayload:
    """Bytes of one file, ready to be sent. Built in memory, never written."""

    filename: str
    data: bytes
    mime_type: str
    extension: str
    format: str
    # The text the file was built from; kept in the chat memory so the next
    # "improve it" or "continue" sees the file, not only its name.
    source: str = ""

    @property
    def byte_size(self) -> int:
        return len(self.data)


# --------------------------------------------------------------------------- #
# text hygiene


def clean_text(text: str) -> str:
    """Drop what cannot survive a text file: NULs, stray control bytes, surrogates."""

    if not isinstance(text, str):
        raise FileFormatError(REASON_BROKEN)
    text = _SURROGATES.sub("", text)
    text = _CONTROL.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\n").replace("\u2029", "\n")
    if len(text) > MAX_FILE_CHARS:
        raise FileFormatError(REASON_TOO_LARGE)
    return text


def sanitize_filename(raw: object, *, default_stem: str = "brainy") -> tuple[str, str]:
    """Return ``(filename, extension)`` safe to hand to Telegram.

    The name comes from the model, so it is treated as untrusted: path parts are
    dropped, separators and brackets become underscores, the stem is limited and
    the extension has to be a short alphanumeric token. A name without an
    extension gets ``.txt``, because the content already is text.
    """

    text = raw if isinstance(raw, str) else ""
    text = unicodedata.normalize("NFKC", text)
    text = _SURROGATES.sub("", _CONTROL.sub("", text))
    text = text.replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, extension = text.rpartition(".")
    if not dot or not stem:
        stem, extension = text, "txt"
    extension = extension.strip().lower()
    if not _EXTENSION.match(extension):
        # "archive.tar.gz" -> stem "archive.tar", extension "gz" is fine; but
        # "file.verylongextension" and "file." are not, so fall back to text.
        stem, extension = (stem if stem else text), "txt"
        if not _EXTENSION.match(extension):
            extension = "txt"
    stem = _UNSAFE_NAME.sub("_", stem)
    stem = _SPACES.sub(" ", stem).strip(" ._")
    if not stem:
        stem = default_stem
    stem = stem[:MAX_FILENAME_CHARS].rstrip(" ._") or default_stem
    return f"{stem}.{extension}", extension


# --------------------------------------------------------------------------- #
# a small block model, parsed once and rendered per format


@dataclass(frozen=True)
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    strike: bool = False
    link: str | None = None


@dataclass(frozen=True)
class Block:
    kind: str
    runs: tuple[Run, ...] = ()
    level: int = 0
    ordered: bool = False
    marker: str = ""
    code: str = ""
    lang: str = ""
    header: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    children: tuple["Block", ...] = field(default=())


def _options() -> int:
    import pyromark

    return int(
        pyromark.Options.ENABLE_TABLES
        | pyromark.Options.ENABLE_STRIKETHROUGH
        | pyromark.Options.ENABLE_TASKLISTS
    )


class _MarkdownParser:
    """Turn pyromark events into blocks.

    pyromark reports a simple tag as ``{"Start": "Strong"}`` and a tag with data
    as ``{"Start": {"Heading": {...}}}``, while a break arrives as the bare
    string ``"SoftBreak"``. Handling only one of those shapes is how a table
    silently swallows the rest of the document, so every event is normalised to
    ``(kind, value)`` first and dispatched by kind.
    """

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self.destinations: list[list[Block]] = [self.blocks]
        self.runs: list[Run] = []
        self.bold = 0
        self.italic = 0
        self.strike = 0
        self.link: str | None = None
        self.lists: list[dict[str, Any]] = []
        self.items: list[dict[str, Any]] = []
        self.table: dict[str, Any] | None = None
        self.code: list[str] | None = None
        self.code_lang = ""
        self.heading_level: int | None = None

    # -- blocks ----------------------------------------------------------- #

    @property
    def _target(self) -> list[Block]:
        return self.destinations[-1]

    def _run(self, text: str, *, code: bool = False) -> Run:
        return Run(
            text,
            bold=self.bold > 0,
            italic=self.italic > 0,
            strike=self.strike > 0,
            code=code,
            link=self.link,
        )

    def _flush(self, *, kind: str = "paragraph", **fields: Any) -> None:
        if self.runs and any(run.text for run in self.runs):
            self._target.append(Block(kind=kind, runs=tuple(self.runs), **fields))
        self.runs = []

    def _open_item(self) -> None:
        """Start one list item: its marker and depth are fixed here, not at the end.

        pyromark opens the outer item, then the inner list, then the inner item,
        and only then closes them. Emitting at ``End Item`` would print the
        nested line before its parent, so an item's text is flushed when the next
        block starts (a nested list, another item, or the end of the item).
        """

        entry = self.lists[-1] if self.lists else {"ordered": False, "n": 0}
        entry["n"] = entry.get("n", 0) + 1
        depth = max(0, len(self.lists) - 1)
        self.items.append(
            {
                "depth": depth,
                "ordered": bool(entry["ordered"]),
                "number": entry["n"],
            }
        )

    def _close_item(self) -> None:
        if self.items:
            item = self.items.pop()
            self._flush(
                kind="item",
                level=item["depth"],
                ordered=item["ordered"],
                marker=f"{item['number']}. " if item["ordered"] else "• ",
            )

    def _finish_table(self) -> None:
        table, self.table = self.table, None
        if table is None or not (table["header"] or table["rows"]):
            return
        self._flush()
        self._target.append(
            Block(
                kind="table",
                header=tuple(table["header"]),
                rows=tuple(table["rows"][:MAX_TABLE_ROWS]),
            )
        )

    def _finish_code(self) -> None:
        body = "".join(self.code or []).rstrip("\n")
        self.code = None
        if body:
            self._target.append(Block(kind="code", code=body, lang=self.code_lang))
        self.code_lang = ""

    # -- dispatch --------------------------------------------------------- #

    def feed(self, event: object) -> None:
        if isinstance(event, str):
            if event == "SoftBreak":
                self.runs.append(Run(" "))
            elif event == "HardBreak":
                self.runs.append(Run("\n"))
            elif event == "Rule":
                self._flush()
                self._target.append(Block(kind="rule"))
            return
        if not isinstance(event, dict) or len(event) != 1:
            return
        key, value = next(iter(event.items()))
        if key == "Start":
            self._start(value)
        elif key == "End":
            self._end(value)
        elif key == "Text":
            self._text(str(value))
        elif key == "Code":
            self._text(str(value), code=True)
        elif key == "TaskListMarker":
            self.runs.append(Run("☑ " if value else "☐ "))
        # InlineHtml / Html / Math / Footnote* carry markup we never re-emit.

    def _text(self, content: str, *, code: bool = False) -> None:
        if self.code is not None:
            self.code.append(content)
            return
        run = self._run(content, code=code)
        if self.table is not None:
            self.table["cell"].append(run)
        else:
            self.runs.append(run)

    def _start(self, value: object) -> None:
        name = value if isinstance(value, str) else next(iter(value), "")
        data = value.get(name) if isinstance(value, dict) else None
        if name == "Paragraph":
            self._flush()
        elif name == "Strong":
            self.bold += 1
        elif name == "Emphasis":
            self.italic += 1
        elif name == "Strikethrough":
            self.strike += 1
        elif name == "Link":
            self.link = str((data or {}).get("dest_url") or "") if isinstance(data, dict) else ""
        elif name == "Heading":
            level = 1
            if isinstance(data, dict):
                level = int(str(data.get("level", "H1")).lstrip("H") or 1)
            self.heading_level = max(1, min(level, 6))
            self._flush()
        elif name == "CodeBlock":
            self.code = []
            self.code_lang = ""
            if isinstance(data, dict) and data.get("Fenced"):
                self.code_lang = str(data["Fenced"])
        elif name == "List":
            if self.items:
                # "• первый" is written before the nested list is opened, so it has
                # to be emitted now; the inner items follow at a deeper level.
                parent = self.items[-1]
                self._flush(
                    kind="item",
                    level=parent["depth"],
                    ordered=parent["ordered"],
                    marker=f"{parent['number']}. " if parent["ordered"] else "• ",
                )
            self.lists.append({"ordered": data is not None, "n": 0})
        elif name == "Item":
            self._open_item()
        elif name == "Table":
            self._flush()
            self.table = {"header": (), "rows": [], "in_head": False, "row": [], "cell": []}
        elif name == "TableHead":
            if self.table is not None:
                self.table["in_head"] = True
                self.table["row"] = []
        elif name == "TableRow":
            if self.table is not None:
                self.table["row"] = []
        elif name == "TableCell":
            if self.table is not None:
                self.table["cell"] = []
        elif name == "BlockQuote":
            self._flush()
            self.destinations.append([])

    def _end(self, value: object) -> None:
        name = value if isinstance(value, str) else next(iter(value), "")
        if name == "Paragraph":
            self._flush()
        elif name == "Strong":
            self.bold = max(0, self.bold - 1)
        elif name == "Emphasis":
            self.italic = max(0, self.italic - 1)
        elif name == "Strikethrough":
            self.strike = max(0, self.strike - 1)
        elif name == "Link":
            self.link = None
        elif name == "Heading":
            self._flush(kind="heading", level=self.heading_level or 1)
            self.heading_level = None
        elif name == "CodeBlock":
            self._finish_code()
        elif name == "Item":
            self._close_item()
        elif name == "List":
            if self.lists:
                self.lists.pop()
        elif name == "TableCell" and self.table is not None:
            self.table["row"].append(" ".join(part.text for part in self.table["cell"]).strip())
            self.table["cell"] = []
        elif name == "TableHead" and self.table is not None:
            # pyromark wraps the head cells in TableHead without a TableRow.
            if self.table["row"]:
                self.table["header"] = tuple(self.table["row"])
                self.table["row"] = []
            self.table["in_head"] = False
        elif name == "TableRow" and self.table is not None:
            if self.table["row"]:
                if self.table["in_head"]:
                    self.table["header"] = tuple(self.table["row"])
                    self.table["in_head"] = False
                else:
                    self.table["rows"].append(tuple(self.table["row"]))
                self.table["row"] = []
        elif name == "Table":
            self._finish_table()
        elif name == "BlockQuote":
            inner = self.destinations.pop() if len(self.destinations) > 1 else []
            self._flush()
            if inner:
                self._target.append(Block(kind="quote", children=tuple(inner)))

    def result(self) -> tuple[Block, ...]:
        self._flush()
        while len(self.destinations) > 1:
            inner = self.destinations.pop()
            if inner:
                self._target.append(Block(kind="quote", children=tuple(inner)))
            self._flush()
        return tuple(self.blocks)


def parse_blocks(text: str) -> tuple[Block, ...]:
    """Parse markdown into blocks. Never raises: a broken document still renders."""

    import pyromark

    parser = _MarkdownParser()
    for event in pyromark.events(text, options=_options()):
        parser.feed(event)
    return parser.result()


def _plain_runs(runs: Sequence[Run]) -> str:
    parts: list[str] = []
    for run in runs:
        parts.append(run.text)
        if run.link and run.link not in run.text:
            parts.append(f" ({run.link})")
    return "".join(parts)


def blocks_to_text(blocks: Sequence[Block]) -> str:
    lines: list[str] = []
    for block in blocks:
        if block.kind == "heading":
            lines.append(_plain_runs(block.runs))
            lines.append("")
        elif block.kind == "paragraph":
            lines.append(_plain_runs(block.runs))
            lines.append("")
        elif block.kind == "item":
            lines.append("  " * block.level + block.marker + _plain_runs(block.runs))
        elif block.kind == "code":
            lines.extend(block.code.split("\n"))
            lines.append("")
        elif block.kind == "quote":
            lines.extend("> " + line for line in blocks_to_text(block.children).splitlines())
            lines.append("")
        elif block.kind == "rule":
            lines.append("—" * 12)
            lines.append("")
        elif block.kind == "table":
            width = max([len(block.header), *(len(row) for row in block.rows)] or [1])
            for row in (block.header, *block.rows):
                cells = list(row) + [""] * (width - len(row))
                lines.append(" | ".join(cells))
            lines.append("")
    return "\n".join(lines).strip() + "\n"


# --------------------------------------------------------------------------- #
# verbatim formats


def _verbatim(text: str) -> bytes:
    if not text.endswith("\n"):
        text += "\n"
    return text.encode("utf-8")


def _csv_from_blocks(blocks: Sequence[Block], delimiter: str) -> str:
    import csv as csv_module

    buffer = io.StringIO()
    writer = csv_module.writer(buffer, delimiter=delimiter, lineterminator="\n")
    tables = [block for block in blocks if block.kind == "table"]
    if not tables:
        return ""
    for index, table in enumerate(tables):
        if index:
            writer.writerow([])
        width = max([len(table.header), *(len(row) for row in table.rows)] or [1])
        for row in (table.header, *table.rows):
            cells = list(row) + [""] * (width - len(row))
            writer.writerow([cell[:MAX_FILE_CHARS] for cell in cells[:MAX_TABLE_COLUMNS]])
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# HTML


def _html_inline(runs: Sequence[Run]) -> str:
    parts: list[str] = []
    for run in runs:
        piece = html.escape(run.text)
        piece = piece.replace("\n", "<br>")
        if run.code:
            piece = f"<code>{piece}</code>"
        if run.bold:
            piece = f"<strong>{piece}</strong>"
        if run.italic:
            piece = f"<em>{piece}</em>"
        if run.strike:
            piece = f"<s>{piece}</s>"
        if run.link and re.match(r"^(https?://|mailto:)", run.link):
            piece = f'<a href="{html.escape(run.link, quote=True)}" rel="noopener noreferrer">{piece}</a>'
        parts.append(piece)
    return "".join(parts)


_HTML_STYLE = """
:root { color-scheme: light dark; }
body { margin: 0 auto; max-width: 46rem; padding: 2rem 1.25rem 4rem;
  font: 16px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: #1c1c1e; background: #ffffff; }
@media (prefers-color-scheme: dark) { body { color: #e8e8ea; background: #141416; } }
h1, h2, h3, h4 { line-height: 1.25; margin: 2rem 0 .6rem; }
h1 { font-size: 1.9rem; } h2 { font-size: 1.45rem; } h3 { font-size: 1.2rem; }
p, ul, ol, blockquote { margin: .75rem 0; }
ul, ol { padding-left: 1.4rem; }
code { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: .9em;
  background: rgba(127,127,127,.16); padding: .1em .35em; border-radius: .3em; }
pre { overflow-x: auto; padding: 1rem; border-radius: .6rem;
  background: rgba(127,127,127,.12); }
pre code { background: none; padding: 0; }
blockquote { border-left: 3px solid #8e8e93; margin-left: 0; padding-left: 1rem;
  color: #6c6c70; }
table { border-collapse: collapse; margin: 1rem 0; width: 100%; }
th, td { border: 1px solid rgba(127,127,127,.4); padding: .45rem .6rem;
  text-align: left; vertical-align: top; }
th { background: rgba(127,127,127,.12); }
hr { border: 0; border-top: 1px solid rgba(127,127,127,.4); margin: 2rem 0; }
""".strip()


def render_html(blocks: Sequence[Block], title: str) -> bytes:
    body: list[str] = []
    for block in blocks:
        if block.kind == "heading":
            level = max(1, min(block.level, 6))
            body.append(f"<h{level}>{_html_inline(block.runs)}</h{level}>")
        elif block.kind == "paragraph":
            body.append(f"<p>{_html_inline(block.runs)}</p>")
        elif block.kind == "item":
            tag = "ol" if block.ordered else "ul"
            style = f' style="margin-left:{block.level * 1.2:.1f}rem"' if block.level else ""
            body.append(f"<{tag}{style}><li>{_html_inline(block.runs)}</li></{tag}>")
        elif block.kind == "code":
            language = (
                f' class="language-{html.escape(block.lang, quote=True)}"' if block.lang else ""
            )
            body.append(f"<pre><code{language}>{html.escape(block.code)}</code></pre>")
        elif block.kind == "quote":
            body.append(f"<blockquote>{render_body(block.children)}</blockquote>")
        elif block.kind == "rule":
            body.append("<hr>")
        elif block.kind == "table":
            body.append(_html_table(block))
    document = (
        '<!doctype html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>\n{_HTML_STYLE}\n</style>\n</head>\n"
        f"<body>\n{chr(10).join(body)}\n</body>\n</html>\n"
    )
    return document.encode("utf-8")


def render_body(blocks: Sequence[Block]) -> str:
    return (
        render_html(blocks, "note")
        .decode("utf-8")
        .split("<body>\n", 1)[1]
        .rsplit("\n</body>", 1)[0]
    )


def _html_table(block: Block) -> str:
    head = ""
    if block.header:
        cells = "".join(f"<th>{html.escape(cell)}</th>" for cell in block.header)
        head = f"<thead><tr>{cells}</tr></thead>"
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in block.rows
    )
    return f"<table>{head}<tbody>{rows}</tbody></table>"


# --------------------------------------------------------------------------- #
# DOCX and XLSX: a minimal but valid OOXML package, no third-party writer


def _xml_text(value: str) -> str:
    cleaned = _SURROGATES.sub("", _CONTROL.sub("", value))
    return (
        cleaned.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _docx_run(
    text: str, *, bold: bool = False, italic: bool = False, code: bool = False, strike: bool = False
) -> str:
    if not text:
        return ""
    properties: list[str] = []
    if bold:
        properties.append("<w:b/>")
    if italic:
        properties.append("<w:i/>")
    if strike:
        properties.append("<w:strike/>")
    if code:
        properties.append(
            '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
        )
        properties.append('<w:sz w:val="20"/>')
    rpr = f"<w:rPr>{''.join(properties)}</w:rPr>" if properties else ""
    pieces = text.split("\n")
    body = []
    for index, piece in enumerate(pieces):
        if index:
            body.append("<w:br/>")
        body.append(f'<w:t xml:space="preserve">{_xml_text(piece)}</w:t>')
    return f"<w:r>{rpr}{''.join(body)}</w:r>"


def _docx_paragraph(
    runs: Sequence[Run], *, style: str = "", indent: int = 0, align_right: bool = False
) -> str:
    ppr: list[str] = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if align_right:
        ppr.append('<w:jc w:val="right"/>')
    if indent:
        ppr.append(f'<w:ind w:left="{indent * 360}"/>')
    properties = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    body = "".join(
        _docx_run(
            run.text,
            bold=run.bold or style.startswith("Heading") or style == "Title",
            italic=run.italic,
            code=run.code,
            strike=run.strike,
        )
        for run in runs
    )
    return f"<w:p>{properties}{body}</w:p>"


def render_docx(blocks: Sequence[Block], title: str) -> bytes:
    body: list[str] = []
    for block in blocks:
        if block.kind == "heading":
            level = max(1, min(block.level, 3))
            body.append(_docx_paragraph(block.runs, style=f"Heading{level}"))
        elif block.kind == "paragraph":
            body.append(_docx_paragraph(block.runs))
        elif block.kind == "item":
            indent = 1 + block.level
            marker = block.marker or "• "
            body.append(_docx_paragraph((Run(marker), *block.runs), indent=indent))
        elif block.kind == "code":
            for line in block.code.split("\n"):
                body.append(_docx_paragraph((Run(line, code=True),), indent=1))
            body.append("<w:p/>")
        elif block.kind == "quote":
            for paragraph in block.children:
                body.append(_docx_paragraph(paragraph.runs, style="Quote", indent=1))
        elif block.kind == "rule":
            body.append(
                '<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" '
                'w:space="1" w:color="A0A0A0"/></w:pBdr></w:pPr></w:p>'
            )
        elif block.kind == "table" and (block.header or block.rows):
            body.append(_docx_table(block))
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>" + "".join(body) + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>'
        "</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-'
        'officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-'
        'officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-'
        'package.core-properties+xml"/>'
        "</Types>"
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/'
        'relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        "</Relationships>"
    )
    document_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>'
        '<w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:style>'
        + "".join(
            f'<w:style w:type="paragraph" w:styleId="Heading{level}"><w:name w:val="heading {level}"/>'
            f'<w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="{360 - level * 90}" w:after="120"/>'
            f'<w:outlineLvl w:val="{level - 1}"/></w:pPr><w:rPr><w:b/>'
            f'<w:sz w:val="{38 - level * 4}"/></w:rPr></w:style>'
            for level in (1, 2, 3)
        )
        + '<w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/>'
        '<w:basedOn w:val="Normal"/><w:rPr><w:i/><w:color w:val="555555"/></w:rPr></w:style>'
        "</w:styles>"
    )
    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/'
        'core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{_xml_text(title)}</dc:title><cp:revision>1</cp:revision>"
        "</cp:coreProperties>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("docProps/core.xml", core)
        archive.writestr("word/document.xml", document)
        archive.writestr("word/_rels/document.xml.rels", document_rels)
        archive.writestr("word/styles.xml", styles)
    return buffer.getvalue()


def _docx_table(block: Block) -> str:
    width = max([len(block.header), *(len(row) for row in block.rows)] or [1])
    border = (
        "<w:tblBorders>"
        + "".join(
            f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="A0A0A0"/>'
            for side in ("top", "left", "bottom", "right", "insideH", "insideV")
        )
        + "</w:tblBorders>"
    )
    cell_width = max(1, 9000 // max(1, width))
    grid = "".join(f'<w:gridCol w:w="{cell_width}"/>' for _ in range(width))
    rows: list[str] = []
    for index, row in enumerate((block.header, *block.rows)):
        cells = list(row) + [""] * (width - len(row))
        rendered = []
        for cell in cells[:MAX_TABLE_COLUMNS]:
            shade = '<w:shd w:val="clear" w:fill="F2F2F2"/>' if index == 0 else ""
            rendered.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{cell_width}" w:type="dxa"/>{shade}<w:tcMar><w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tcMar><w:vAlign w:val="center"/></w:tcPr>'
                f"{_docx_paragraph((Run(cell, bold=index == 0),), align_right=_is_number(cell))}"
                "</w:tc>"
            )
        rows.append("<w:tr>" + "".join(rendered) + "</w:tr>")
    return (
        '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>'
        + border
        + '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
        '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar>'
        "</w:tblPr>"
        f"<w:tblGrid>{grid}</w:tblGrid>{''.join(rows)}</w:tbl>"
    )


def _sheet_rows(blocks: Sequence[Block], bold: set[int] | None = None) -> list[list[str]]:
    """Lay the blocks out as rows; ``bold`` collects 0-based indexes of header rows."""

    rows: list[list[str]] = []
    marks = bold if bold is not None else set()
    for block in blocks:
        if block.kind == "table":
            width = max([len(block.header), *(len(row) for row in block.rows)] or [1])
            if block.header:
                marks.add(len(rows))
                rows.append(list(block.header) + [""] * (width - len(block.header)))
            for row in block.rows:
                rows.append(list(row) + [""] * (width - len(row)))
        elif block.kind == "heading":
            if rows:
                rows.append([])
            marks.add(len(rows))
            rows.append([_plain_runs(block.runs)])
        elif block.kind == "paragraph":
            rows.append([_plain_runs(block.runs)])
        elif block.kind == "item":
            rows.append(["  " * block.level + (block.marker or "• ") + _plain_runs(block.runs)])
        elif block.kind == "code":
            rows.extend([line] for line in block.code.split("\n"))
        if len(rows) >= MAX_XLSX_ROWS:
            break
    return [row[:MAX_XLSX_COLUMNS] for row in rows[:MAX_XLSX_ROWS]]


_GROUPED_NUMBER = re.compile(r"[-+]?\d{1,3}(?:[ \u00a0\u202f\u2009]\d{3})+(?:[.,]\d+)?")
_PLAIN_NUMBER = re.compile(r"[-+]?\d{1,15}(?:[.,]\d+)?")


def _is_number(value: str) -> bool:
    """ "391", "-2,5", "12 600 000": a value that belongs right-aligned, as a number."""

    value = value.strip()
    return bool(_PLAIN_NUMBER.fullmatch(value) or _GROUPED_NUMBER.fullmatch(value))


def _number_value(value: str) -> str:
    """The xlsx form of a number cell: no group spaces, a dot for decimals."""

    return re.sub(r"[ \u00a0\u202f\u2009]", "", value.strip()).replace(",", ".")


def _column_name(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def render_xlsx(blocks: Sequence[Block], title: str) -> bytes:
    bold_rows: set[int] = set()
    rows = _sheet_rows(blocks, bold_rows)
    if not rows:
        raise FileFormatError(REASON_EMPTY)
    if not bold_rows and len(rows) > 1:
        # A bare CSV-like table without markdown header still reads its first
        # row as the header.
        bold_rows.add(0)
    sheet_rows: list[str] = []
    widths = [0] * (max((len(row) for row in rows), default=0) or 1)
    for number, row in enumerate(rows, start=1):
        cells = []
        for column, value in enumerate(row):
            if value:
                widths[column] = max(widths[column], min(len(value), 60))
            if value == "":
                continue
            # The header row is bold so it reads as a header without a separate
            # table object: style 1 is the bold cell format from styles.xml.
            style = ' s="1"' if number - 1 in bold_rows else ""
            if number - 1 not in bold_rows and _is_number(value):
                numeric = _number_value(value)
                cells.append(f'<c r="{_column_name(column)}{number}"{style}><v>{numeric}</v></c>')
            else:
                cells.append(
                    f'<c r="{_column_name(column)}{number}"{style} t="inlineStr">'
                    f'<is><t xml:space="preserve">{_xml_text(value)}</t></is></c>'
                )
        sheet_rows.append(f'<row r="{number}">' + "".join(cells) + "</row>")
    col_defs = "".join(
        f'<col min="{index + 1}" max="{index + 1}" width="{max(11, min(round(width * 1.15) + 2, 60))}"'
        ' customWidth="1"/>'
        for index, width in enumerate(widths)
    )
    sheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
        'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        f"<cols>{col_defs}</cols>"
        "<sheetData>" + "".join(sheet_rows) + "</sheetData></worksheet>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-'
        'officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-'
        'officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-'
        'officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-'
        'package.core-properties+xml"/>'
        "</Types>"
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/officeDocument" Target="xl/workbook.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/'
        'relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        "</Relationships>"
    )
    # Two fonts and two cell formats: normal, and bold for the header row.
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )
    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/'
        'core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{_xml_text(title)}</dc:title></cp:coreProperties>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("docProps/core.xml", core)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        archive.writestr("xl/styles.xml", styles)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# PDF


# A family is (regular, bold, italic, bold-italic, registered name). Bold matters:
# a report whose title and headings are the same weight as the body text reads as
# one grey block, and reportlab only emboldens a TrueType font when a real bold
# face is registered for the family.
_PDF_FAMILIES = (
    (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
        "BodyArial",
    ),
    (
        "/System/Library/Fonts/Supplemental/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/DejaVuSans-Oblique.ttf",
        "/System/Library/Fonts/Supplemental/DejaVuSans-BoldOblique.ttf",
        "BodyDejaVu",
    ),
)
# Single-face fonts are the fallback for text Arial cannot show (CJK, box drawing
# beyond the basics). No bold variant exists, so headings only get bigger.
_PDF_SINGLE_FONTS = (
    ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "BodyUnicode"),
    ("/Library/Fonts/Arial Unicode.ttf", "BodyUnicodeLib"),
    ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", "BodyTimes"),
)
_PDF_MONO_FAMILIES = (
    (
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "MonoCourier",
    ),
    ("/System/Library/Fonts/Menlo.ttc", None, "MonoMenlo"),
)

_font_cache: dict[str, Any] = {}
# Files are built in worker threads; one registration at a time.
_font_lock = threading.Lock()


def _register_family(
    regular: str, bold: str | None, italic: str | None, bold_italic: str | None, name: str
):
    """Register a face (or a family) and return ``(name, coverage)`` or None."""

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    try:
        pdfmetrics.registerFont(TTFont(name, regular))
    except Exception:
        return None
    coverage = set(pdfmetrics.getFont(name).face.charToGlyph)
    if bold:
        try:
            pdfmetrics.registerFont(TTFont(f"{name}-Bold", bold))
            pdfmetrics.registerFontFamily(
                name,
                normal=name,
                bold=f"{name}-Bold",
                italic=f"{name}-Italic" if italic else name,
                boldItalic=f"{name}-BoldItalic"
                if bold_italic
                else (f"{name}-Bold" if bold else name),
            )
            if italic:
                pdfmetrics.registerFont(TTFont(f"{name}-Italic", italic))
            if bold_italic:
                pdfmetrics.registerFont(TTFont(f"{name}-BoldItalic", bold_italic))
        except Exception:
            pass
    return name, coverage


def _load_body_font(text: str) -> tuple[str, set[int], bool]:
    with _font_lock:
        return _load_body_font_locked(text)


def _load_body_font_locked(text: str) -> tuple[str, set[int], bool]:
    """Pick the body face: a family with a real bold when it covers the text.

    Emoji are removed before coverage is measured: no system font has them, so
    counting them would reject every font and drop the page to Helvetica, which
    has no Cyrillic at all. When nothing covers everything, the face that covers
    the most wins; the few characters it lacks are dropped by ``_pdf_safe``.
    """

    needed = {ord(character) for character in _EMOJI.sub("", text) if character.strip()}
    candidates: list[tuple[str, set[int], bool]] = []
    for regular, bold, italic, bold_italic, name in _PDF_FAMILIES:
        registered = _font_cache.get(name) or _register_family(
            regular, bold, italic, bold_italic, name
        )
        if registered is None:
            continue
        _font_cache[name] = registered
        candidates.append((registered[0], registered[1], True))
    for path, name in _PDF_SINGLE_FONTS:
        registered = _font_cache.get(name) or _register_family(path, None, None, None, name)
        if registered is None:
            continue
        _font_cache[name] = registered
        candidates.append((registered[0], registered[1], False))
    for face, coverage, has_bold in candidates:
        if needed <= coverage:
            return face, coverage, has_bold
    if candidates:
        return max(candidates, key=lambda candidate: len(needed & candidate[1]))
    return "Helvetica", set(), False


def _load_mono_font() -> tuple[str, bool]:
    with _font_lock:
        return _load_mono_font_locked()


def _load_mono_font_locked() -> tuple[str, bool]:
    if "mono" in _font_cache:
        cached = _font_cache["mono"]
        return str(cached["name"]), bool(cached["bold"])
    for regular, bold, name in _PDF_MONO_FAMILIES:
        registered = _register_family(regular, bold, None, None, name)
        if registered is None:
            continue
        face, _coverage = registered
        _font_cache["mono"] = {"name": face, "coverage": set(), "bold": bool(bold)}
        return face, bool(bold)
    _font_cache["mono"] = {"name": "Courier", "coverage": set(), "bold": False}
    return "Courier", False


def _pdf_safe(text: str, coverage: set[int]) -> str:
    """Drop emoji (no system font here has them) and keep everything else."""

    text = _EMOJI.sub("", text)
    if coverage:
        text = "".join(
            character for character in text if ord(character) in coverage or character in "\n\t"
        )
    return text


def render_pdf(blocks: Sequence[Block], title: str) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT, TA_RIGHT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            HRFlowable,
            KeepTogether,
            ListFlowable,
            ListItem,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError:  # pragma: no cover - dependency is declared
        raise FileFormatError(REASON_UNSUPPORTED) from None
    import html as html_module

    plain_text = " ".join(
        _plain_runs(block.runs)
        + block.code
        + " ".join(block.header)
        + " ".join(cell for row in block.rows for cell in row)
        for block in blocks
    )
    body_name, coverage, has_bold = _load_body_font(plain_text)
    mono_name, mono_bold = _load_mono_font()

    base = ParagraphStyle(
        "Body",
        fontName=body_name,
        fontSize=10.5,
        leading=15,
        spaceAfter=6,
        alignment=TA_LEFT,
    )
    bold_name = f"{body_name}-Bold" if has_bold else body_name
    styles = {
        "heading": {
            level: ParagraphStyle(
                f"H{level}",
                parent=base,
                fontName=bold_name,
                fontSize=18 - level * 2,
                leading=(22 - level * 2),
                spaceBefore=14 if level > 1 else 4,
                spaceAfter=6,
            )
            for level in (1, 2, 3, 4, 5, 6)
        },
        "code": ParagraphStyle(
            "Code",
            parent=base,
            fontName=mono_name,
            fontSize=8.5,
            leading=11,
            leftIndent=6,
            backColor=colors.HexColor("#F2F2F4"),
            spaceBefore=2,
            spaceAfter=2,
        ),
        "quote": ParagraphStyle(
            "Quote", parent=base, leftIndent=12, textColor=colors.HexColor("#555555")
        ),
        "cell": ParagraphStyle("Cell", parent=base, fontSize=9.5, leading=12.5, spaceAfter=0),
    }

    def inline(runs: Sequence[Run]) -> str:
        parts: list[str] = []
        for run in runs:
            piece = html_module.escape(_pdf_safe(run.text, coverage))
            piece = piece.replace("\n", "<br/>")
            if run.code:
                piece = f'<font face="{mono_name}" size="9">{piece}</font>'
            if run.bold:
                piece = f"<b>{piece}</b>"
            if run.italic:
                piece = f"<i>{piece}</i>"
            if run.strike:
                piece = f"<strike>{piece}</strike>"
            parts.append(piece)
        return "".join(parts) or "&nbsp;"

    story: list[Any] = []
    pending_items: list[Any] = []

    def flush_items() -> None:
        nonlocal pending_items
        if pending_items:
            story.append(
                ListFlowable(
                    pending_items,
                    bulletType="bullet",
                    leftIndent=14,
                    bulletFontSize=10.5,
                    bulletOffsetY=-1,
                )
            )
            pending_items = []

    for block in blocks:
        if block.kind != "item":
            flush_items()
        if block.kind == "heading":
            level = max(1, min(block.level, 6))
            story.append(Paragraph(inline(block.runs), styles["heading"][level]))
        elif block.kind == "paragraph":
            story.append(Paragraph(inline(block.runs), base))
        elif block.kind == "item":
            pending_items.append(
                ListItem(Paragraph(inline(block.runs), base), leftIndent=10 + block.level * 12)
            )
        elif block.kind == "code":
            for line in block.code.split("\n"):
                story.append(
                    Paragraph(
                        html_module.escape(_pdf_safe(line, coverage)) or "&nbsp;", styles["code"]
                    )
                )
            story.append(Spacer(1, 4))
        elif block.kind == "quote":
            story.append(
                Paragraph(
                    inline(tuple(run for child in block.children for run in child.runs)),
                    styles["quote"],
                )
            )
        elif block.kind == "rule":
            story.append(
                HRFlowable(
                    width="100%",
                    thickness=0.6,
                    color=colors.HexColor("#A0A0A0"),
                    spaceBefore=6,
                    spaceAfter=8,
                )
            )
        elif block.kind == "table":
            width = max([len(block.header), *(len(row) for row in block.rows)] or [1])
            data = []
            cell_style = styles["cell"]
            head_style = ParagraphStyle("CellHead", parent=cell_style, fontName=bold_name)
            for row_index, row in enumerate((block.header, *block.rows)):
                cells = list(row) + [""] * (width - len(row))
                row_style = head_style if row_index == 0 and block.header else cell_style
                data.append(
                    [
                        Paragraph(
                            html_module.escape(_pdf_safe(cell, coverage)) or "&nbsp;",
                            ParagraphStyle("CellNum", parent=row_style, alignment=TA_RIGHT)
                            if _is_number(cell)
                            else row_style,
                        )
                        for cell in cells
                    ]
                )
            if data:
                table = Table(data, repeatRows=1 if block.header else 0, hAlign="LEFT")
                style = [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#A0A0A0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
                if block.header:
                    style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F4")))
                table.setStyle(TableStyle(style))
                story.append(KeepTogether([table]))
                story.append(Spacer(1, 8))
    flush_items()
    if not story:
        raise FileFormatError(REASON_EMPTY)

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
        author="Brainy",
    )

    def footer(canvas_object: Any, doc: Any) -> None:
        canvas_object.saveState()
        canvas_object.setFont(body_name, 7.5)
        canvas_object.setFillColor(colors.HexColor("#8E8E93"))
        canvas_object.drawRightString(A4[0] - 18 * mm, 9 * mm, str(doc.page))
        canvas_object.restoreState()

    try:
        document.build(story, onFirstPage=footer, onLaterPages=footer)
    except Exception as exc:
        raise FileFormatError(REASON_BROKEN) from exc
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# the entry point


def _render(blocks: Sequence[Block], text: str, extension: str, title: str) -> bytes:
    if extension in {"md", "markdown"}:
        return _verbatim(text)
    if extension in {"txt"}:
        return _verbatim(text if not blocks else blocks_to_text(blocks))
    if extension in {"csv", "tsv"}:
        delimiter = "\t" if extension == "tsv" else ","
        converted = _csv_from_blocks(blocks, delimiter)
        return _verbatim(converted or text)
    if extension == "json":
        try:
            json_module.loads(text)
        except ValueError:
            return _verbatim(text)
        return _verbatim(text)
    if extension in {"html", "htm"}:
        # A complete page (a game, an animation, a 3D scene) is what the user
        # asked for: it ships as written. The bot and Telegram never render it;
        # the user opens it in a browser. Anything else is a document in Markdown.
        if _HTML_DOCUMENT.match(text):
            return _verbatim(text)
        return render_html(blocks, title)
    if extension == "docx":
        return render_docx(blocks, title)
    if extension == "xlsx":
        return render_xlsx(blocks, title)
    if extension == "pdf":
        if len(text) > MAX_PDF_CHARS:
            raise FileFormatError(REASON_TOO_LARGE)
        return render_pdf(blocks, title)
    # Anything else that is text ships verbatim with its own extension: a .py or
    # .sql file is code, not a document to convert.
    return _verbatim(text)


_HTML_DOCUMENT = re.compile(r"\A\s*(?:<!--.*?-->\s*)*(?:<!doctype\s+html\b|<html\b)", re.I | re.S)


def export_file(filename: object, content: object) -> FilePayload:
    """Build one file from model text. Raises ``FileFormatError`` with a token."""

    if not isinstance(content, str):
        raise FileFormatError(REASON_BROKEN)
    text = clean_text(content)
    if not text.strip():
        raise FileFormatError(REASON_EMPTY)
    name, extension = sanitize_filename(filename)
    title = name.rsplit(".", 1)[0]
    converted = extension in CONVERTED_FORMATS or extension in {"csv", "tsv", "txt"}
    if converted and not (extension in {"html", "htm"} and _HTML_DOCUMENT.match(text)):
        # A rendered document cannot show LaTeX: formulas become Unicode text.
        text = latex_to_text(text)
    blocks = parse_blocks(text) if converted else ()
    data = _render(blocks, text, extension, title)
    if not data:
        raise FileFormatError(REASON_EMPTY)
    if len(data) > MAX_FILE_BYTES:
        raise FileFormatError(REASON_TOO_LARGE)
    return FilePayload(
        filename=name,
        data=data,
        mime_type=MIME_TYPES.get(extension, "text/plain"),
        extension=extension,
        format=extension,
        source=text,
    )


def supported_hint() -> str:
    return "md, txt, csv, json, html, docx, xlsx, pdf"


__all__ = [
    "CONVERTED_FORMATS",
    "FileFormatError",
    "FilePayload",
    "MAX_FILE_BYTES",
    "MAX_FILE_CHARS",
    "MIME_TYPES",
    "REASON_BROKEN",
    "REASON_EMPTY",
    "REASON_TOO_LARGE",
    "REASON_UNSUPPORTED",
    "blocks_to_text",
    "clean_text",
    "export_file",
    "parse_blocks",
    "render_docx",
    "render_html",
    "render_pdf",
    "render_xlsx",
    "sanitize_filename",
    "supported_hint",
]
