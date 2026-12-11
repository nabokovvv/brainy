"""Tests for the in-memory char-budget rolling conversation memory."""

from __future__ import annotations

import unittest

from brainy_core.inference import ChatMessage
from brainy_core.memory import (
    BUDGET_LABEL_KEY,
    MAX_SENT_CHARS,
    MEMORY_BUDGET_OPTIONS,
    add_turn,
    clear,
    estimate_tokens,
    get_history,
    is_valid_budget,
    normalize_budget,
)


def _u(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def _a(text: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=text)


class MemoryBudgetTests(unittest.TestCase):
    def test_valid_budgets(self) -> None:
        self.assertEqual(MEMORY_BUDGET_OPTIONS, (0, 10_000, 50_000, 150_000))
        for budget in MEMORY_BUDGET_OPTIONS:
            self.assertTrue(is_valid_budget(budget))
        self.assertFalse(is_valid_budget(500))
        self.assertFalse(is_valid_budget(-1))

    def test_legacy_budgets_stay_valid_and_are_mapped_forward(self) -> None:
        # Chats stored 1000 / 10000 before the ladder changed; neither may be
        # treated as unknown (which would silently mean "no memory").
        self.assertTrue(is_valid_budget(1_000))
        self.assertTrue(is_valid_budget(10_000))
        self.assertEqual(normalize_budget(1_000), 10_000)
        # Still a selectable value, so it is not moved anywhere.
        self.assertEqual(normalize_budget(10_000), 10_000)
        self.assertEqual(normalize_budget(50_000), 50_000)
        self.assertEqual(normalize_budget(500), 0)

    def test_label_keys_cover_all_budgets(self) -> None:
        self.assertEqual(set(BUDGET_LABEL_KEY), set(MEMORY_BUDGET_OPTIONS))


class MemoryHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        clear(7)

    def tearDown(self) -> None:
        clear(7)

    def test_zero_budget_returns_no_history(self) -> None:
        add_turn(7, _u("hello"), _a("hi"))
        self.assertEqual(get_history(7, 0), ())

    def test_history_is_whole_messages_from_the_tail(self) -> None:
        add_turn(7, _u("first question"), _a("first answer"))
        add_turn(7, _u("second question"), _a("second answer"))

        history = get_history(7, 10_000)
        self.assertEqual(
            [m.content for m in history],
            ["first question", "first answer", "second question", "second answer"],
        )

    def test_history_drops_oldest_whole_messages_when_over_budget(self) -> None:
        # Each turn is ~16 chars; a 30-char budget keeps only the last turn.
        add_turn(7, _u("aaaa aaaa aaaa"), _a("bbbb bbbb bbbb"))
        add_turn(7, _u("cccc cccc cccc"), _a("dddd dddd dddd"))

        history = get_history(7, 30)
        contents = [m.content for m in history]
        self.assertNotIn("aaaa aaaa aaaa", contents)
        self.assertIn("cccc cccc cccc", contents)
        self.assertIn("dddd dddd dddd", contents)

    def test_history_never_splits_a_message(self) -> None:
        # A 40-char message must be kept whole, never truncated to fit budget=20.
        add_turn(7, _u("x" * 40), _a("y" * 40))
        history = get_history(7, 20)
        self.assertEqual([m.content for m in history], ["y" * 40])

    def test_empty_history_when_no_turns(self) -> None:
        self.assertEqual(get_history(7, 1000), ())

    def test_a_huge_history_is_trimmed_to_one_request(self) -> None:
        # The top budget is as large as a request can carry, but the question and
        # an attached document come out of the same ceiling: history shrinks.
        for index in range(60):
            add_turn(7, _u("q" * 4_000 + str(index)), _a("a" * 4_000))

        history = get_history(7, 150_000, reserve_chars=100_000)

        sent = sum(len(m.content) for m in history)
        self.assertLessEqual(sent, 50_000)
        self.assertGreater(len(history), 0)

    def test_reserve_larger_than_the_ceiling_yields_no_history(self) -> None:
        add_turn(7, _u("hello"), _a("hi"))
        self.assertEqual(get_history(7, 150_000, reserve_chars=MAX_SENT_CHARS), ())

    def test_token_estimate_never_undercounts_cyrillic(self) -> None:
        # Measured worst case on the free combo: 3.10 chars per token.
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abc"), 1)
        self.assertEqual(estimate_tokens("а" * 31), 11)

    def test_clear_removes_stored_history(self) -> None:
        add_turn(7, _u("q"), _a("a"))
        clear(7)
        self.assertEqual(get_history(7, 1000), ())


if __name__ == "__main__":
    unittest.main()
