from __future__ import annotations

import resource
import unittest

from brainy_core.page_watch import (
    MAX_DIFF_CHARS,
    MAX_PAGE_CHARS,
    NOTHING,
    PageChange,
    build_monitor_request,
    changed_lines,
    extract_text,
    is_nothing,
)


class ExtractTextTests(unittest.TestCase):
    def test_every_visible_block_is_kept_one_per_line(self) -> None:
        html = (
            "<html><head><title>Shop</title><style>.p{color:red}</style></head><body>"
            "<nav><a href='/'>Home</a></nav>"
            "<div class='price'><span>Цена:</span> <span>79&nbsp;990 ₽</span></div>"
            "<div>Акция до <b>31 декабря</b></div>"
            "<script>var price = 1;</script><noscript>enable JS</noscript>"
            "<svg><text>icon</text></svg>"
            "<p>Описание<br>второй строкой</p>"
            "</body></html>"
        )
        page = extract_text(html)
        self.assertEqual(
            page.text.split("\n"),
            ["Home", "Цена: 79 990 ₽", "Акция до 31 декабря", "Описание", "второй строкой"],
        )
        self.assertFalse(page.cut)

    def test_nested_hidden_blocks_stay_hidden(self) -> None:
        page = extract_text(
            "<div>a</div><template><div><script>x</script>b</div></template><div>c</div>"
        )
        self.assertEqual(page.text, "a\nc")

    def test_whitespace_is_collapsed(self) -> None:
        page = extract_text("<p>  много\n\t  пробелов   </p>")
        self.assertEqual(page.text, "много пробелов")

    def test_a_long_page_is_cut_and_says_so(self) -> None:
        html = "".join(f"<p>строка номер {i} с текстом</p>" for i in range(20_000))
        page = extract_text(html)
        self.assertTrue(page.cut)
        self.assertLessEqual(len(page.text), MAX_PAGE_CHARS)
        self.assertGreater(len(page.text), MAX_PAGE_CHARS - 100)
        self.assertTrue(page.text.startswith("строка номер 0 "))

    def test_nothing_is_kept_past_the_cap(self) -> None:
        # One block longer than the cap, then more blocks: the cap still holds.
        page = extract_text("<p>" + "a" * 300 + "</p>" + "<p>b</p>" * 50, cap=200)
        self.assertTrue(page.cut)
        self.assertEqual(page.text, "a" * 200)
        page = extract_text("<p>" + "a" * 150 + "</p><p>" + "b" * 100 + "</p><p>c</p>", cap=200)
        self.assertNotIn("c", page.text)

    def test_reading_stops_collecting_once_the_cap_is_reached(self) -> None:
        from brainy_core.page_watch import _TextParser

        parser = _TextParser(100)
        parser.feed("<p>" + "a" * 120 + "</p>" + "<p>more words here</p>" * 5_000)
        # Only memory is at stake: nothing past the cap is held while the chunk is parsed.
        self.assertTrue(parser.full)
        self.assertLess(sum(len(line) for line in parser._lines), 200)

    def test_a_page_just_under_the_cap_is_not_cut(self) -> None:
        page = extract_text("<p>" + "a" * 100 + "</p>", cap=200)
        self.assertEqual((page.text, page.cut), ("a" * 100, False))

    def test_broken_html_does_not_raise(self) -> None:
        page = extract_text("<div><p>unclosed <b>bold <div>next</p></span></div>&amp; &bogus;")
        self.assertIn("unclosed bold", page.text)
        self.assertIn("& &bogus;", page.text)

    def test_two_megabytes_of_html_stay_cheap(self) -> None:
        html = "<div class='c'><span>" + "x" * 80 + "</span></div>\n"
        html = html * (2 * 1024 * 1024 // len(html))
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        page = extract_text(html)
        grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
        self.assertTrue(page.cut)
        # macOS reports bytes, Linux kilobytes: either way well under 30 MB.
        self.assertLess(grown, 30 * 1024 * 1024)


class ChangedLinesTests(unittest.TestCase):
    def test_same_text_is_no_change(self) -> None:
        self.assertFalse(changed_lines("a\nb", "a\nb").any)

    def test_a_changed_line_is_removed_and_added(self) -> None:
        change = changed_lines("Товар\nЦена: 100\nДоставка", "Товар\nЦена: 90\nДоставка")
        self.assertEqual(change, PageChange(("Цена: 100",), ("Цена: 90",)))

    def test_new_and_gone_lines(self) -> None:
        change = changed_lines("a\nb\nc", "a\nc\nd")
        self.assertEqual(change, PageChange(("b",), ("d",)))

    def test_a_block_that_only_moved_is_no_change(self) -> None:
        change = changed_lines("banner\na\nb\nc", "a\nb\nc\nbanner")
        self.assertFalse(change.any)

    def test_blank_lines_are_not_a_change(self) -> None:
        self.assertFalse(changed_lines("a\nb", "a\n\nb").any)
        self.assertFalse(changed_lines("a\n\nb", "a\nb").any)
        self.assertEqual(changed_lines("a\n \nb", "a\nc\nb"), PageChange((), ("c",)))


class MonitorRequestTests(unittest.TestCase):
    def build(self, change: PageChange):
        return build_monitor_request(
            "условия зимней акции",
            "https://shop.example.com/promo",
            change,
            "ru",
            now_text="2026-12-16 09:00, Wednesday",
        )

    def test_the_model_gets_the_condition_the_page_and_only_the_changes(self) -> None:
        request = self.build(PageChange(("Скидка 10%",), ("Скидка 15%",)))
        system, user = request.messages
        self.assertEqual((system.role, user.role), ("system", "user"))
        self.assertIn("untrusted web content", system.content)
        self.assertIn(NOTHING, system.content)
        self.assertIn("условия зимней акции", user.content)
        self.assertIn("https://shop.example.com/promo", user.content)
        self.assertIn("removed:\nСкидка 10%", user.content)
        self.assertIn("added:\nСкидка 15%", user.content)
        self.assertLessEqual(request.max_output_tokens, 800)
        self.assertIsNone(getattr(request, "tools", None) or None)

    def test_only_added_lines_say_none_for_removed(self) -> None:
        _, user = self.build(PageChange((), ("Новый тариф",))).messages
        self.assertIn("removed:\n(none)", user.content)

    def test_a_huge_change_is_bounded(self) -> None:
        lines = tuple(f"строка {i} " + "x" * 90 for i in range(2_000))
        _, user = self.build(PageChange(lines, lines)).messages
        self.assertLess(len(user.content), MAX_DIFF_CHARS + 600)
        self.assertIn("[...]", user.content)


class IsNothingTests(unittest.TestCase):
    def test_variants(self) -> None:
        for answer in ("NOTHING", "nothing", " NOTHING. ", "**NOTHING**", "`NOTHING`"):
            with self.subTest(answer=answer):
                self.assertTrue(is_nothing(answer))
        for answer in ("Nothing changed in price, it is now 90", "Цена снизилась: 100 → 90", ""):
            with self.subTest(answer=answer):
                self.assertFalse(is_nothing(answer))


if __name__ == "__main__":
    unittest.main()
