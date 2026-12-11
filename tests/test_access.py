"""Access codes: what a buyer can redeem, and what nobody can do twice."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from brainy_core.access import (
    CODE_LENGTH,
    AccessStore,
    AttemptLimiter,
    generate_code,
    hash_code,
    looks_like_code,
    normalize_code,
)

_DAY = 86_400.0
_ROOT = Path(__file__).resolve().parent.parent


class CodeShapeTests(unittest.TestCase):
    def test_a_generated_code_normalizes_to_its_sixteen_characters(self) -> None:
        code = generate_code()
        self.assertRegex(code, r"^BRN-[0-9A-Z]{4}-[0-9A-Z]{4}-[0-9A-Z]{4}-[0-9A-Z]{4}$")
        self.assertEqual(len(normalize_code(code) or ""), CODE_LENGTH)

    def test_a_retyped_code_still_matches(self) -> None:
        code = "BRN-AB12-CD34-EF56-GH78"
        expected = normalize_code(code)
        for variant in (
            "brn-ab12-cd34-ef56-gh78",
            " BRN AB12 CD34 EF56 GH78 ",
            "AB12CD34EF56GH78",
            "BRN_AB12_CD34_EF56_GH78",
        ):
            with self.subTest(variant=variant):
                self.assertEqual(normalize_code(variant), expected)

    def test_lookalike_letters_are_read_as_digits(self) -> None:
        # O/I/L are not in the alphabet, so a buyer who reads 0 as O still gets in.
        self.assertEqual(normalize_code("BRN-OOOO-IIII-LLLL-0000"), "0000111111110000")

    def test_ordinary_text_is_not_a_code(self) -> None:
        for text in ("", "привет", "BRN-123", "what is a BRN code?", "x" * 16 + "!"):
            with self.subTest(text=text):
                self.assertIsNone(normalize_code(text))

    def test_only_the_prefixed_shape_is_recognised_without_a_prompt(self) -> None:
        self.assertTrue(looks_like_code("BRN-AB12-CD34-EF56-GH78"))
        self.assertTrue(looks_like_code("brn ab12 cd34 ef56 gh78"))
        # A 16-letter word in a normal message must reach the model.
        self.assertFalse(looks_like_code("ABCDEFGHJKMNPQRS"))
        self.assertFalse(looks_like_code("my code is BRN-AB12-CD34-EF56-GH78 thanks"))

    def test_every_code_in_a_message_is_found_however_it_is_typed(self) -> None:
        from brainy_core.access import contains_code, find_codes

        code = "BRN-AB12-CD34-EF56-GH78"
        variants = (
            f"вот мой код {code}",
            f"{code} спасибо",
            f"код: {code.lower()}",
            "BRN - AB12 - CD34 - EF56 - GH78",
            "brn ab12cd34 ef56gh78",
            "BRN-АВ12-СD34-ЕF56-GН78",  # Cyrillic А, В, С, Е, Н
            "x" * 500 + " " + code,  # a long text that quotes a code is still a credential
        )
        for text in variants:
            with self.subTest(text=text[-40:]):
                self.assertEqual(find_codes(text), [normalize_code(code)])
                self.assertTrue(contains_code(text))
        other = "BRN-ZZ12-CD34-EF56-GH78"
        self.assertEqual(len(find_codes(f"{code}\n{other}\n{code}")), 2)
        for text in (
            "расскажи, что такое BRN и зачем он нужен",
            "BRNO is a city",
            "ABCDEFGHJKMNPQRS",
        ):
            with self.subTest(text=text):
                self.assertEqual(find_codes(text), [])
                self.assertFalse(contains_code(text))

    def test_a_code_pasted_without_the_prefix_is_still_caught(self) -> None:
        from brainy_core.access import contains_code, find_codes

        code = "BRN-AB12-CD34-EF56-GH78"
        for text in (
            "AB12-CD34-EF56-GH78",
            "мой код ab12-cd34-ef56-gh78, спасибо",
            "AB12 - CD34 - EF56 - GH78",
            "АВ12-СD34-ЕF56-GН78",  # Cyrillic look-alikes
        ):
            with self.subTest(text=text):
                self.assertEqual(find_codes(text), [normalize_code(code)])
        # Dash-joined groups of four that are not codes reach the model.
        for text in (
            "карта 4276-1300-1234-5678",  # all digits
            "word-list-shoe-tree",  # all letters
            "2026-2027-2028-2029",
            "ab12 cd34 ef56 gh78",  # four words: only dashes join a bare code
            "uuid 123e4567-e89b-12d3-a456-426614174000",
            "AB12-CD34-EF56-GH78-IJ90",  # five groups: some other identifier
        ):
            with self.subTest(text=text):
                self.assertEqual(find_codes(text), [])
                self.assertFalse(contains_code(text))

    def test_every_generated_code_has_a_letter_and_a_digit(self) -> None:
        from brainy_core.access import find_codes

        # (22/32)**16 of raw draws are letters only: 3000 draws hit one almost surely.
        for _ in range(3000):
            code = generate_code()
            bare = code.split("-", 1)[1]
            self.assertEqual(find_codes(bare), [normalize_code(code)])

    def test_codes_are_random_enough_to_never_collide_in_a_batch(self) -> None:
        self.assertEqual(len({generate_code() for _ in range(2000)}), 2000)


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "access.sqlite3")
        self.store = AccessStore(self.path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_a_code_grants_its_days_once(self) -> None:
        (code,) = self.store.create_codes(30, now=1000.0)
        until = self.store.redeem(code, 7, now=2000.0)

        self.assertEqual(until, 2000.0 + 30 * _DAY)
        self.assertEqual(self.store.paid_until(7), until)
        self.assertIsNone(self.store.redeem(code, 7, now=3000.0))
        self.assertIsNone(self.store.redeem(code, 8, now=3000.0))
        self.assertEqual(self.store.paid_until(8), 0.0)

    def test_a_second_code_extends_instead_of_overwriting(self) -> None:
        first, second = self.store.create_codes(30, 2, now=0.0)
        self.store.redeem(first, 7, now=1000.0)
        until = self.store.redeem(second, 7, now=2000.0)

        self.assertEqual(until, 1000.0 + 60 * _DAY)

    def test_a_code_after_expiry_starts_from_now(self) -> None:
        first, second = self.store.create_codes(1, 2, now=0.0)
        self.store.redeem(first, 7, now=0.0)
        until = self.store.redeem(second, 7, now=10 * _DAY)

        self.assertEqual(until, 11 * _DAY)

    def test_an_unknown_code_grants_nothing(self) -> None:
        self.assertIsNone(self.store.redeem("BRN-0000-0000-0000-0000", 7))
        self.assertIsNone(self.store.redeem("not a code", 7))
        self.assertEqual(self.store.paid_until(7), 0.0)

    def test_the_database_never_holds_the_code_itself(self) -> None:
        (code,) = self.store.create_codes(30, note="funpay")
        self.store.redeem(code, 7)
        dump = "\n".join(sqlite3.connect(self.path).iterdump())

        self.assertNotIn(normalize_code(code), dump)
        self.assertNotIn(code, dump)
        self.assertIn(hash_code(normalize_code(code) or ""), dump)

    def test_two_chats_racing_for_one_code_get_it_once(self) -> None:
        (code,) = self.store.create_codes(30)
        results: list[float | None] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(20)

        def redeem(chat_id: int) -> None:
            store = AccessStore(self.path)
            try:
                barrier.wait()
                results.append(store.redeem(code, chat_id))
            except BaseException as exc:  # noqa: BLE001 - the test counts them
                errors.append(exc)
            finally:
                store.close()

        threads = [threading.Thread(target=redeem, args=(chat,)) for chat in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # Every loser hears "already used", none of them a database error that
        # the bot would turn into "try again later".
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 20)
        self.assertEqual(sum(1 for result in results if result is not None), 1)

    def test_grant_and_revoke(self) -> None:
        until = self.store.grant(7, 3, now=0.0)
        self.assertEqual(until, 3 * _DAY)
        self.assertTrue(self.store.revoke(7))
        self.assertEqual(self.store.paid_until(7), 0.0)
        self.assertFalse(self.store.revoke(7))

    def test_bounds_are_enforced(self) -> None:
        for days, count in ((0, 1), (-5, 1), (10_000, 1), (30, 0), (30, 5_000)):
            with self.subTest(days=days, count=count), self.assertRaises(ValueError):
                self.store.create_codes(days, count)


class AttemptLimiterTests(unittest.TestCase):
    def test_wrong_codes_block_for_the_window_then_expire(self) -> None:
        now = [0.0]
        limiter = AttemptLimiter(limit=3, window_seconds=60, clock=lambda: now[0])
        for _ in range(3):
            self.assertFalse(limiter.blocked(1))
            limiter.fail(1)
        self.assertTrue(limiter.blocked(1))
        self.assertFalse(limiter.blocked(2))
        now[0] = 61.0
        self.assertFalse(limiter.blocked(1))

    def test_a_right_code_clears_the_count(self) -> None:
        limiter = AttemptLimiter(limit=2, window_seconds=60, clock=lambda: 0.0)
        limiter.fail(1)
        limiter.reset(1)
        limiter.fail(1)
        self.assertFalse(limiter.blocked(1))


class CliTests(unittest.TestCase):
    def test_create_list_grant_status_revoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "a.sqlite3")

            def run(*args: str) -> str:
                result = subprocess.run(
                    [sys.executable, str(_ROOT / "tools" / "access_codes.py"), "--db", db, *args],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                )
                return result.stdout

            created = run("create", "--days", "30", "--count", "3", "--links", "@some_bot")
            lines = created.strip().splitlines()
            self.assertEqual(len(lines), 3)
            code, link = lines[0].split("\t")
            self.assertEqual(link, f"https://t.me/some_bot?start={code}")

            store = AccessStore(db)
            try:
                self.assertIsNotNone(store.redeem(code, 42))
            finally:
                store.close()
            listing = run("list")
            self.assertIn("redeemed 1, unused 2", listing)
            self.assertNotIn(code, listing)

            self.assertIn("access until", run("grant", "--chat", "5", "--days", "2"))
            self.assertIn("access until", run("status", "--chat", "5"))
            self.assertIn("revoked", run("revoke", "--chat", "5"))
            self.assertIn("free mode", run("status", "--chat", "5"))
            self.assertEqual(Path(db).stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
