"""LaTeX becomes Unicode text; dollar signs that are money stay money."""

from __future__ import annotations

import unittest

from brainy_core.file_export import blocks_to_text, export_file, parse_blocks
from brainy_core import prompts
from brainy_core.math_text import latex_to_text


class LatexToTextTests(unittest.TestCase):
    def test_formulas_become_unicode(self) -> None:
        cases = {
            "Итого: $72 \\times 0{,}5 = 36$ км": "Итого: 72 × 0,5 = 36 км",
            "\\(t = \\dfrac{690}{60}\\) ч": "t = 690/60 ч",
            "$$S = \\pi r^2$$": "S = π r²",
            "\\[a \\cdot b\\]": "a ⋅ b",
            "Корень $\\sqrt{x+1}$ и $\\sqrt{2}$": "Корень √(x+1) и √2",
            "Пусть $x$ — число": "Пусть x — число",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(latex_to_text(source), expected)

    def test_money_is_not_a_formula(self) -> None:
        # The Markdown renderer read "$5-$10" as a formula and dropped both signs.
        for source in (
            "costs $5-$10 per month",
            "US$5 vs US$10",
            "Plus стоит $20, а Pro — $200.",
            "Скидка 5$ и 10$",
            "Итог: a=$5, b=$10",
            "в тикере $USD$ нет формулы",
        ):
            with self.subTest(source=source):
                converted = latex_to_text(source)
                self.assertEqual(converted.replace("\\$", "$"), source)
                self.assertNotIn("$", converted.replace("\\$", ""))

    def test_a_formula_next_to_a_price(self) -> None:
        self.assertEqual(latex_to_text("$E = mc^2$, а цена $3"), "E = mc², а цена \\$3")

    def test_code_is_left_alone(self) -> None:
        source = "Run `echo $HOME $x$`:\n\n```\nprice=$5 $x^2$\n```\nthen $x^2$"
        self.assertEqual(
            latex_to_text(source), "Run `echo $HOME $x$`:\n\n```\nprice=$5 $x^2$\n```\nthen x²"
        )

    def test_text_without_maths_is_unchanged(self) -> None:
        for source in ("", "plain answer", "a \\ b"):
            self.assertEqual(latex_to_text(source), source)

    def test_the_rule_forbids_latex(self) -> None:
        self.assertIn("never LaTeX", prompts.text("shared.math"))


class FileFormulaTests(unittest.TestCase):
    def test_a_rendered_document_shows_formulas_as_text(self) -> None:
        payload = export_file("solution.txt", "Ответ: $\\frac{1}{2} \\cdot 4 = 2$, цена $5-$10")
        self.assertEqual(payload.data.decode().strip(), "Ответ: ½ ⋅ 4 = 2, цена $5-$10")

    def test_markdown_and_code_files_keep_their_text(self) -> None:
        for name in ("notes.md", "script.sh"):
            with self.subTest(name=name):
                source = "echo $HOME and $x^2$"
                self.assertEqual(export_file(name, source).data.decode().rstrip("\n"), source)

    def test_a_full_html_page_is_not_touched(self) -> None:
        page = "<!doctype html><html><script>let s = `$${price}`; let t = '$x^2$';</script></html>"
        self.assertEqual(export_file("page.html", page).data.decode().rstrip("\n"), page)

    def test_parsed_blocks_keep_escaped_dollars(self) -> None:
        self.assertEqual(blocks_to_text(parse_blocks(latex_to_text("$5-$10"))).strip(), "$5-$10")


if __name__ == "__main__":
    unittest.main()
