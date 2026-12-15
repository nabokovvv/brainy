"""Files the model writes: naming, conversion, and what must never leak."""

from __future__ import annotations

import io
import subprocess
import unittest
import zipfile

from brainy_core.file_export import (
    MAX_FILE_CHARS,
    FileFormatError,
    blocks_to_text,
    clean_text,
    export_file,
    parse_blocks,
    render_docx,
    render_html,
    render_pdf,
    render_xlsx,
    sanitize_filename,
)

SAMPLE = """# Отчёт за квартал

Обычный **жирный** текст, *курсив*, `код` и [ссылка](https://example.com).

| Город | Выручка | Рост |
|---|---:|---:|
| Москва | 1250 | 12% |
| Казань | 300 | -4% |

- первый
  - вложенный
1. нумерованный

> Цитата про **риски**.

```python
def total(xs):
    return sum(xs)
```
"""


class FilenameTests(unittest.TestCase):
    def test_a_path_is_reduced_to_its_last_part(self) -> None:
        self.assertEqual(sanitize_filename("../../etc/passwd"), ("passwd.txt", "txt"))

    def test_separators_and_brackets_become_underscores(self) -> None:
        name, extension = sanitize_filename('my:report[1] "final".md')
        self.assertEqual(extension, "md")
        self.assertNotIn(":", name)
        self.assertNotIn("[", name)
        self.assertNotIn("]", name)
        self.assertNotIn('"', name)

    def test_an_uppercase_extension_is_lowered(self) -> None:
        self.assertEqual(sanitize_filename("REPORT.PDF"), ("REPORT.pdf", "pdf"))

    def test_a_name_without_an_extension_becomes_text(self) -> None:
        self.assertEqual(sanitize_filename("notes"), ("notes.txt", "txt"))

    def test_an_absurd_extension_falls_back_to_text(self) -> None:
        name, extension = sanitize_filename("file.thisisnotanextension")
        self.assertEqual(extension, "txt")
        self.assertTrue(name.endswith(".txt"))

    def test_a_name_of_only_dots_gets_a_default_stem(self) -> None:
        self.assertEqual(sanitize_filename("..."), ("brainy.txt", "txt"))

    def test_a_very_long_stem_is_shortened(self) -> None:
        name, _ = sanitize_filename("я" * 300 + ".md")
        self.assertLessEqual(len(name), 70)

    def test_a_non_string_name_does_not_raise(self) -> None:
        self.assertEqual(sanitize_filename(None), ("brainy.txt", "txt"))
        self.assertEqual(sanitize_filename(42), ("brainy.txt", "txt"))

    def test_a_hidden_name_does_not_stay_hidden(self) -> None:
        name, _ = sanitize_filename(".env")
        self.assertFalse(name.startswith("."))


class TextHygieneTests(unittest.TestCase):
    def test_control_bytes_and_surrogates_are_removed(self) -> None:
        cleaned = clean_text("a\x00b\x07c\ud800d\re\n")
        self.assertEqual(cleaned, "abcd\ne\n")

    def test_too_much_text_is_refused(self) -> None:
        with self.assertRaises(FileFormatError) as caught:
            clean_text("x" * (MAX_FILE_CHARS + 1))
        self.assertEqual(caught.exception.reason, "too_large")

    def test_a_non_string_raises_a_token(self) -> None:
        with self.assertRaises(FileFormatError):
            clean_text(b"bytes")  # type: ignore[arg-type]


class BlockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.blocks = parse_blocks(SAMPLE)

    def test_headings_carry_their_level(self) -> None:
        headings = [(block.kind, block.level) for block in self.blocks if block.kind == "heading"]
        self.assertEqual(headings, [("heading", 1)])

    def test_a_second_heading_keeps_its_own_level(self) -> None:
        blocks = parse_blocks("# один\n\n### три\n\n#### четыре\n")
        self.assertEqual(
            [(block.level, block.runs[0].text) for block in blocks if block.kind == "heading"],
            [(1, "один"), (3, "три"), (4, "четыре")],
        )

    def test_a_table_keeps_its_header_and_rows(self) -> None:
        table = next(block for block in self.blocks if block.kind == "table")
        self.assertEqual(table.header, ("Город", "Выручка", "Рост"))
        self.assertEqual(table.rows, (("Москва", "1250", "12%"), ("Казань", "300", "-4%")))

    def test_a_nested_item_comes_after_its_parent(self) -> None:
        items = [(block.level, block.runs[0].text) for block in self.blocks if block.kind == "item"]
        self.assertEqual(items, [(0, "первый"), (1, "вложенный"), (0, "нумерованный")])

    def test_ordered_items_are_numbered(self) -> None:
        numbered = next(block for block in self.blocks if block.kind == "item" and block.ordered)
        self.assertEqual(numbered.marker, "1. ")

    def test_inline_marks_are_kept(self) -> None:
        paragraph = next(block for block in self.blocks if block.kind == "paragraph")
        marks = {run.text: (run.bold, run.italic, run.code, run.link) for run in paragraph.runs}
        self.assertTrue(marks["жирный"][0])
        self.assertTrue(marks["курсив"][1])
        self.assertTrue(marks["код"][2])
        self.assertEqual(marks["ссылка"][3], "https://example.com")

    def test_a_link_does_not_bleed_into_later_text(self) -> None:
        # Regression: an unhandled `End Link` made every following run a link.
        paragraph = next(block for block in self.blocks if block.kind == "paragraph")
        self.assertIsNone(paragraph.runs[-1].link)

    def test_a_quote_keeps_its_own_blocks(self) -> None:
        quote = next(block for block in self.blocks if block.kind == "quote")
        self.assertEqual(quote.children[0].kind, "paragraph")
        self.assertEqual(quote.children[0].runs[0].text, "Цитата про ")

    def test_a_fence_keeps_the_code_verbatim(self) -> None:
        code = next(block for block in self.blocks if block.kind == "code")
        self.assertEqual(code.lang, "python")
        self.assertEqual(code.code, "def total(xs):\n    return sum(xs)")

    def test_plain_text_rendering_flattens_the_blocks(self) -> None:
        text = blocks_to_text(self.blocks)
        self.assertIn("Отчёт за квартал", text)
        self.assertIn("  • вложенный", text)
        self.assertIn("Москва | 1250 | 12%", text)
        self.assertIn("https://example.com", text)

    def test_broken_markdown_still_parses(self) -> None:
        for text in ("", "```", "| a |\n|---", "- ", "###", "> ", "**", "\x00"):
            parse_blocks(text)


class VerbatimFormatTests(unittest.TestCase):
    def test_markdown_is_byte_for_byte_the_model_text(self) -> None:
        payload = export_file("note.md", "# Заголовок\n\nТекст\n")
        self.assertEqual(payload.data.decode(), "# Заголовок\n\nТекст\n")
        self.assertEqual(payload.mime_type, "text/markdown")

    def test_source_code_keeps_its_extension_and_is_not_converted(self) -> None:
        payload = export_file("fix.py", "def f():\n    return 1\n")
        self.assertEqual(payload.extension, "py")
        self.assertEqual(payload.data.decode(), "def f():\n    return 1\n")
        self.assertEqual(payload.mime_type, "text/plain")

    def test_a_markdown_table_becomes_real_csv(self) -> None:
        payload = export_file("data.csv", SAMPLE)
        rows = payload.data.decode().splitlines()
        self.assertEqual(rows[0], "Город,Выручка,Рост")
        self.assertEqual(rows[1], "Москва,1250,12%")

    def test_csv_quotes_a_cell_that_contains_a_comma(self) -> None:
        payload = export_file("data.csv", "| a | b |\n|---|---|\n| x,y | 2 |\n")
        self.assertIn('"x,y"', payload.data.decode())

    def test_tsv_uses_tabs(self) -> None:
        payload = export_file("data.tsv", "| a | b |\n|---|---|\n| 1 | 2 |\n")
        self.assertEqual(payload.data.decode().splitlines()[0], "a\tb")

    def test_json_is_passed_through_when_it_is_valid(self) -> None:
        payload = export_file("data.json", '{"a": 1}')
        self.assertEqual(payload.mime_type, "application/json")
        self.assertEqual(payload.data.decode(), '{"a": 1}\n')

    def test_empty_content_is_refused_with_a_token(self) -> None:
        for text in ("", "   \n\t "):
            with self.assertRaises(FileFormatError) as caught:
                export_file("note.md", text)
            self.assertEqual(caught.exception.reason, "empty")

    def test_oversized_content_is_refused_before_rendering(self) -> None:
        with self.assertRaises(FileFormatError) as caught:
            export_file("note.pdf", "x" * (MAX_FILE_CHARS + 10))
        self.assertEqual(caught.exception.reason, "too_large")


class HtmlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page = export_file("page.html", SAMPLE).data.decode()

    def test_it_is_a_complete_document(self) -> None:
        self.assertTrue(self.page.startswith("<!doctype html>"))
        self.assertIn("</html>", self.page)
        self.assertIn('<meta charset="utf-8">', self.page)

    def test_structure_survives(self) -> None:
        self.assertIn("<h1>Отчёт за квартал</h1>", self.page)
        self.assertIn("<table>", self.page)
        self.assertIn("<li>", self.page)
        self.assertIn("<pre><code", self.page)

    def test_markup_in_the_content_is_escaped_not_executed(self) -> None:
        page = export_file("x.html", "<script>alert(1)</script>\n\n**ok**").data.decode()
        self.assertNotIn("<script", page.lower())
        self.assertIn("<strong>ok</strong>", page)

    def test_comparison_signs_and_ampersands_survive_as_text(self) -> None:
        # A "<" that is not a tag still reaches the renderer as a text run, so it
        # has to be escaped: an unescaped one breaks the page around it.
        page = export_file("x.html", "цена < 100 & скидка > 5\n").data.decode()
        self.assertIn("цена &lt; 100 &amp; скидка &gt; 5", page)
        self.assertNotIn("цена < 100", page)


class DocxTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = export_file("report.docx", SAMPLE)

    def test_it_is_a_zip_with_the_parts_word_needs(self) -> None:
        with zipfile.ZipFile(io.BytesIO(self.payload.data)) as archive:
            names = set(archive.namelist())
        self.assertIn("[Content_Types].xml", names)
        self.assertIn("_rels/.rels", names)
        self.assertIn("word/document.xml", names)
        self.assertIn("word/styles.xml", names)

    def test_the_text_is_in_the_document(self) -> None:
        with zipfile.ZipFile(io.BytesIO(self.payload.data)) as archive:
            document = archive.read("word/document.xml").decode()
        self.assertIn("Отчёт за квартал", document)
        self.assertIn("Москва", document)
        self.assertIn("вложенный", document)
        self.assertIn("<w:tbl>", document)

    def test_xml_special_characters_are_escaped(self) -> None:
        payload = export_file("x.docx", "a < b & c > d\n")
        with zipfile.ZipFile(io.BytesIO(payload.data)) as archive:
            document = archive.read("word/document.xml").decode()
        self.assertIn("a &lt; b &amp; c &gt; d", document)

    def test_macos_can_read_it(self) -> None:
        # textutil is part of macOS; skip elsewhere so CI on another OS survives.
        import shutil
        import tempfile
        from pathlib import Path

        if not shutil.which("textutil"):
            self.skipTest("textutil is not available")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.docx"
            path.write_bytes(self.payload.data)
            result = subprocess.run(
                ["textutil", "-convert", "txt", "-stdout", str(path)],
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Отчёт за квартал", result.stdout)


class XlsxTests(unittest.TestCase):
    def test_a_table_becomes_rows_and_columns(self) -> None:
        import openpyxl

        payload = export_file("report.xlsx", SAMPLE)
        sheet = openpyxl.load_workbook(io.BytesIO(payload.data)).active
        values = [[cell.value for cell in row] for row in sheet.iter_rows()]
        self.assertIn(["Город", "Выручка", "Рост"], values)
        self.assertIn(["Москва", 1250, "12%"], values)

    def test_a_number_is_written_as_a_number(self) -> None:
        import openpyxl

        payload = export_file("x.xlsx", "| a | b |\n|---|---|\n| q | 1250 |\n")
        sheet = openpyxl.load_workbook(io.BytesIO(payload.data)).active
        self.assertEqual(sheet["B2"].value, 1250)
        self.assertIsInstance(sheet["B2"].value, int)

    def test_a_number_grouped_with_spaces_is_written_as_a_number(self) -> None:
        import openpyxl

        payload = export_file("x.xlsx", "| город | люди |\n|---|---|\n| Москва | 12 600 000 |\n")
        sheet = openpyxl.load_workbook(io.BytesIO(payload.data)).active
        self.assertEqual(sheet["B2"].value, 12600000)

    def test_one_column_of_prose_is_still_a_spreadsheet(self) -> None:
        payload = render_xlsx(parse_blocks("первая строка\n\nвторая строка\n"), "t")
        self.assertTrue(payload.startswith(b"PK"))


class PdfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = export_file("report.pdf", SAMPLE)

    def test_it_opens_and_has_the_text(self) -> None:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(self.payload.data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertGreaterEqual(len(reader.pages), 1)
        self.assertIn("Отчёт за квартал", text)
        self.assertIn("Москва", text)
        self.assertIn("1250", text)

    def test_it_keeps_cyrillic_not_boxes(self) -> None:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(self.payload.data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("риски", text)

    def test_emoji_are_dropped_instead_of_rendered_as_boxes(self) -> None:
        from pypdf import PdfReader

        payload = export_file("x.pdf", "Готово 🎨✅ конец\n")
        text = "\n".join(
            page.extract_text() or "" for page in PdfReader(io.BytesIO(payload.data)).pages
        )
        self.assertIn("Готово", text)
        self.assertIn("конец", text)

    def test_too_much_text_for_a_pdf_is_refused(self) -> None:
        with self.assertRaises(FileFormatError) as caught:
            export_file("x.pdf", "слово " * 21_000)  # 126k chars: over MAX_PDF_CHARS
        self.assertEqual(caught.exception.reason, "too_large")

    def test_empty_blocks_are_refused(self) -> None:
        with self.assertRaises(FileFormatError):
            render_pdf((), "t")


_TYPESET = """# Отчёт

Текст с **жирным**.

| Город | Выручка |
|---|---:|
| Москва | 1250000 |
"""


class TypographyTests(unittest.TestCase):
    """Headers must read as headers, numbers as numbers, in every rich format."""

    def test_pdf_embeds_a_real_bold_face_for_headings(self) -> None:
        from pypdf import PdfReader

        # No inline bold and no table: only the heading can pull in the bold face.
        reader = PdfReader(io.BytesIO(export_file("x.pdf", "# Отчёт\n\nпросто текст\n").data))
        fonts = {
            str(font.get_object().get("/BaseFont"))
            for page in reader.pages
            for font in ((page.get("/Resources") or {}).get("/Font") or {}).values()
        }
        self.assertTrue(any("Bold" in name for name in fonts), fonts)

    def test_emoji_do_not_push_the_pdf_onto_a_font_without_cyrillic(self) -> None:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(export_file("x.pdf", "Готово ✅🎨\n").data))
        self.assertIn("Готово", reader.pages[0].extract_text())

    def test_a_glyph_no_font_has_does_not_cost_the_whole_page(self) -> None:
        from pypdf import PdfReader

        # U+1D11E (musical G clef) is in no system font here: the page must keep
        # the best-covering font and lose only that one character.
        reader = PdfReader(io.BytesIO(export_file("x.pdf", "Готово \U0001d11e конец\n").data))
        text = reader.pages[0].extract_text()
        self.assertIn("Готово", text)
        self.assertIn("конец", text)

    def test_xlsx_header_and_headings_are_bold_and_data_is_not(self) -> None:
        import openpyxl

        sheet = openpyxl.load_workbook(io.BytesIO(export_file("x.xlsx", _TYPESET).data)).active
        bold = [row for row in range(1, sheet.max_row + 1) if sheet.cell(row, 1).font.bold]
        values = [sheet.cell(row, 1).value for row in bold]
        self.assertIn("Отчёт", values)
        self.assertIn("Город", values)
        self.assertNotIn("Москва", values)
        self.assertNotIn("Текст с жирным.", values)

    def test_numbers_grouped_with_spaces_are_numbers(self) -> None:
        from brainy_core.file_export import _is_number, _number_value

        for value in ("12 600 000", "5\u00a0500\u00a0000", "1 650 000,5", "-3 000", "391", "2,5"):
            with self.subTest(value=value):
                self.assertTrue(_is_number(value))
        for value in ("12 60 000", "1 2", "Москва", "2026-12-11", "1 650 000 руб"):
            with self.subTest(value=value):
                self.assertFalse(_is_number(value))
        self.assertEqual(_number_value("12 600 000"), "12600000")
        self.assertEqual(_number_value("1 650 000,5"), "1650000.5")

    def test_xlsx_header_row_stays_text_even_if_it_looks_numeric(self) -> None:
        import openpyxl

        sheet = openpyxl.load_workbook(
            io.BytesIO(export_file("x.xlsx", "| 2024 | 2025 |\n|---|---|\n| 1 | 2 |\n").data)
        ).active
        self.assertEqual(sheet["A1"].value, "2024")
        self.assertEqual(sheet["A2"].value, 1)

    def test_docx_numbers_are_right_aligned_and_text_is_not(self) -> None:
        with zipfile.ZipFile(io.BytesIO(export_file("x.docx", _TYPESET).data)) as archive:
            document = archive.read("word/document.xml").decode()
        right = document.split("1250000")[0].rsplit("<w:p>", 1)[-1]
        left = document.split("Москва")[0].rsplit("<w:p>", 1)[-1]
        self.assertIn('<w:jc w:val="right"/>', right)
        self.assertNotIn('<w:jc w:val="right"/>', left)


class HelperTests(unittest.TestCase):
    def test_a_complete_html_page_ships_as_written(self) -> None:
        # Live: a 3D aquarium in three.js came back as escaped code on a page.
        page = (
            "<!-- aquarium -->\n<!DOCTYPE html>\n<html><head><style>body{margin:0}</style></head>"
            "<body><script>const fish = 3; if (fish < 4) {}</script></body></html>"
        )

        payload = export_file("aquarium.html", page)

        self.assertEqual(payload.data, (page + "\n").encode())
        self.assertEqual(payload.mime_type, "text/html")

    def test_markdown_for_an_html_file_is_still_a_rendered_document(self) -> None:
        payload = export_file("report.html", "# Report\n\n<script>alert(1)</script> text\n")

        self.assertIn(b"<h1>Report</h1>", payload.data)
        self.assertNotIn(b"<script>alert(1)</script>", payload.data)

    def test_html_mentioned_inside_markdown_is_not_a_page(self) -> None:
        payload = export_file("note.html", "Use <!DOCTYPE html> at the top.\n")

        # Rendered as a document (inline markup is dropped), not shipped verbatim.
        self.assertNotIn(b"Use <!DOCTYPE html>", payload.data)
        self.assertIn(b"<p>Use", payload.data)

    def test_html_and_docx_can_be_rendered_from_blocks_directly(self) -> None:
        blocks = parse_blocks("# T\n\nтекст\n")
        self.assertIn(b"<h1>T</h1>", render_html(blocks, "T"))
        self.assertTrue(render_docx(blocks, "T").startswith(b"PK"))


if __name__ == "__main__":
    unittest.main()


class FontLockTests(unittest.TestCase):
    def test_fonts_register_under_the_lock(self) -> None:
        from unittest.mock import patch

        from brainy_core import file_export

        held: list[bool] = []
        real = file_export._register_family

        def spy(*args, **kwargs):
            held.append(file_export._font_lock.locked())
            return real(*args, **kwargs)

        with (
            patch.dict(file_export._font_cache, clear=True),
            patch.object(file_export, "_register_family", spy),
        ):
            file_export._load_body_font("Привет")
            file_export._load_mono_font()
        self.assertTrue(held)
        self.assertTrue(all(held))
