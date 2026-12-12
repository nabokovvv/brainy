from __future__ import annotations

import unittest

from brainy_core.citations import figures, rank_sources, site
from brainy_core.evidence import Evidence, EvidenceBundle, GroundedSynthesizer


class FigureTests(unittest.TestCase):
    def test_comma_and_dot_are_one_figure_and_dates_are_left_out(self) -> None:
        self.assertEqual(figures("курс 90,0556 на 11.12.2026, в 2026 году, 1 евро"), {"90.0556"})
        self.assertEqual(figures("$20 per month, 200"), {"20", "200"})

    def test_site_drops_www(self) -> None:
        self.assertEqual(site("https://www.Example.com/a"), "example.com")


class RankSourcesTests(unittest.TestCase):
    def test_only_sources_holding_the_answer_figure_stay_best_first(self) -> None:
        candidates = [
            ("https://news.example.com/a", "Биржевой курс 92,70 на 11.12.2026."),
            ("https://cbr.example.ru/b", "Официальный курс евро 90,0556 на 11.12.2026."),
            ("https://fin.example.net/c", "Евро колебался, 11.12.2026."),
        ]

        picked = rank_sources(candidates, "Курс евро ЦБ на 11.12.2026 — 90,0556.", "курс евро?")

        self.assertEqual(picked, [1])

    def test_a_figure_from_the_question_is_no_evidence(self) -> None:
        candidates = [
            ("https://a.example/1", "Переводы от 500 долларов."),
            ("https://b.example/2", "Банк берёт комиссию три процента."),
        ]

        picked = rank_sources(
            candidates, "За 500 долларов банк возьмёт три процента.", "Комиссия за 500 долларов?"
        )

        # "500" only repeats the question, so it does not decide; words put B first.
        self.assertEqual(picked, [1, 0])

    def test_more_figures_rank_higher_and_one_link_per_site(self) -> None:
        candidates = [
            ("https://a.example/1", "ChatGPT Plus $20."),
            ("https://www.a.example/2", "ChatGPT Plus $20, Claude Pro $20, Max $100."),
            ("https://b.example/3", "Claude Pro $20, Max $100."),
        ]

        picked = rank_sources(candidates, "Plus — $20, Claude Max — $100.")

        self.assertEqual(picked, [1, 2])

    def test_without_figures_nothing_is_dropped_and_words_order(self) -> None:
        candidates = [
            ("https://a.example/1", "Погода в Москве."),
            ("https://b.example/2", "Генсек ООН Антониу Гутерриш."),
        ]

        picked = rank_sources(candidates, "Генсек ООН — Антониу Гутерриш.", "Кто генсек ООН?")

        self.assertEqual(picked, [1, 0])

    def test_a_rounded_figure_still_points_at_its_page(self) -> None:
        candidates = [
            ("https://a.example/1", "Курс евро за неделю: от 89 до 93."),
            ("https://b.example/2", "Официальный курс евро — 89,8726 руб."),
        ]

        self.assertEqual(rank_sources(candidates, "Курс евро — 89,87 ₽."), [1])
        # Rounding is to the answer's own places: "90" does not match "89,8726".
        self.assertEqual(rank_sources(candidates, "Курс около 90 ₽ и 93,1."), [0, 1])

    def test_a_two_digit_figure_does_not_keep_a_page_without_the_rate(self) -> None:
        candidates = [
            ("https://banki.example/1", "Курс евро ЦБ на 11 декабря — 90,0556."),
            ("https://frank.example/2", "11 декабря рубль укрепился."),
        ]

        picked = rank_sources(candidates, "Курс евро ЦБ на 11 декабря — 90,0556 рубля.")

        self.assertEqual(picked, [0])

    def test_a_two_digit_figure_orders_but_does_not_drop(self) -> None:
        candidates = [
            ("https://a.example/1", "Antonio Guterres is the UN Secretary-General."),
            ("https://b.example/2", "Guterres' term ends on 31 December 2026."),
        ]

        picked = rank_sources(
            candidates, "Гутерриш, срок истекает 31 декабря 2026 года.", "Кто генсек ООН?"
        )

        self.assertEqual(picked, [1, 0])

    def test_no_evidence_keeps_the_callers_order(self) -> None:
        candidates = [("https://a.example/1", "x"), ("https://b.example/2", "y")]

        self.assertEqual(rank_sources(candidates, ""), [0, 1])


class FixedPipelineCitationTests(unittest.TestCase):
    def test_fixed_pipeline_cites_the_snippet_with_the_figure(self) -> None:
        def item(rank: int, url: str, text: str) -> Evidence:
            return Evidence(f"e{rank}", text, url, "search", rank)

        bundle = EvidenceBundle(
            (
                item(1, "https://maaal.example/1", "Курс евро 92,70."),
                item(2, "https://maaal.example/2", "Курс евро 92,70 вырос."),
                item(3, "https://banki.example/3", "ЦБ установил курс евро 90,0556."),
            ),
            token_budget=1000,
        )

        cited = GroundedSynthesizer.select_citations(
            bundle, 3, answer="Курс евро ЦБ — 90,0556.", question="курс евро ЦБ"
        )

        self.assertEqual([c.canonical_url for c in cited], ["https://banki.example/3"])

    def test_without_an_answer_the_top_ranked_sources_are_cited(self) -> None:
        bundle = EvidenceBundle(
            tuple(
                Evidence(f"e{rank}", f"text {rank}", f"https://s{rank}.example/", "search", rank)
                for rank in (3, 1, 2, 4)
            ),
            token_budget=1000,
        )

        cited = GroundedSynthesizer.select_citations(bundle, 3)

        self.assertEqual([c.rank for c in cited], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
