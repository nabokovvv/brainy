"""Tests for storage module (UserSettingsRepo)."""

from __future__ import annotations

import tempfile
import unittest

from storage import (
    DEFAULT_MEMORY_BUDGET,
    AsyncUserSettingsRepo,
    MIGRATION_SQL,
    SCHEMA_VERSION,
    SQLiteUserSettingsRepo,
    UserSettingsRepo,
    open_repo,
)


class UserSettingsRepoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = UserSettingsRepo()

    def test_default_settings_are_created(self) -> None:
        settings = self.repo.upsert(chat_id=123)

        self.assertEqual(settings.chat_id, 123)
        self.assertFalse(settings.web_enabled)
        self.assertEqual(settings.language, "en")
        self.assertIsInstance(settings.updated_at, float)

    def test_get_returns_none_for_missing_chat(self) -> None:
        self.assertIsNone(self.repo.get(999))

    def test_upsert_updates_web_enabled(self) -> None:
        self.repo.upsert(123, web_enabled=False)

        updated = self.repo.upsert(123, web_enabled=True)

        self.assertTrue(updated.web_enabled)

    def test_upsert_updates_language(self) -> None:
        self.repo.upsert(123, language="en")

        updated = self.repo.upsert(123, language="ru")

        self.assertEqual(updated.language, "ru")

    def test_upsert_preserves_unset_fields(self) -> None:
        self.repo.upsert(123, web_enabled=True, language="de")

        updated = self.repo.upsert(123, language="fr")

        self.assertTrue(updated.web_enabled)
        self.assertEqual(updated.language, "fr")

    def test_delete_removes_existing_chat(self) -> None:
        self.repo.upsert(123)

        self.assertTrue(self.repo.delete(123))
        self.assertIsNone(self.repo.get(123))

    def test_delete_returns_false_for_missing_chat(self) -> None:
        self.assertFalse(self.repo.delete(999))

    def test_all_returns_all_chats(self) -> None:
        self.repo.upsert(1)
        self.repo.upsert(2)
        self.repo.upsert(3)

        all_settings = self.repo.all()

        self.assertEqual(len(all_settings), 3)
        chat_ids = {s.chat_id for s in all_settings}
        self.assertEqual(chat_ids, {1, 2, 3})

    def test_isolation_per_chat(self) -> None:
        self.repo.upsert(1, web_enabled=True, language="en")
        self.repo.upsert(2, web_enabled=False, language="ru")

        self.assertTrue(self.repo.get(1).web_enabled)
        self.assertFalse(self.repo.get(2).web_enabled)
        self.assertEqual(self.repo.get(1).language, "en")
        self.assertEqual(self.repo.get(2).language, "ru")

    def test_default_persona_is_assistant(self) -> None:
        settings = self.repo.upsert(123)

        self.assertEqual(settings.persona, "assistant")

    def test_upsert_updates_persona(self) -> None:
        self.repo.upsert(123, persona="assistant")

        updated = self.repo.upsert(123, persona="kawaii")

        self.assertEqual(updated.persona, "kawaii")

    def test_upsert_preserves_unset_persona(self) -> None:
        self.repo.upsert(123, web_enabled=True, language="de", persona="bro")

        updated = self.repo.upsert(123, language="fr")

        self.assertEqual(updated.persona, "bro")
        self.assertEqual(updated.language, "fr")


class SQLiteUserSettingsRepoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.NamedTemporaryFile(delete=False)
        self.tmp.close()
        self.repo = SQLiteUserSettingsRepo(self.tmp.name)

    def tearDown(self) -> None:
        self.repo.close()
        import os

        os.unlink(self.tmp.name)

    def test_schema_version_created(self) -> None:
        import sqlite3

        conn = sqlite3.connect(self.tmp.name)
        cur = conn.execute("SELECT version FROM schema_version")
        row = cur.fetchone()
        conn.close()
        self.assertEqual(row[0], SCHEMA_VERSION)

    def test_schema_sql_creates_user_settings_table(self) -> None:
        import sqlite3

        conn = sqlite3.connect(self.tmp.name)
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='user_settings'"
        )
        row = cur.fetchone()
        conn.close()
        self.assertIsNotNone(row)

    def test_crud_operations_persist(self) -> None:
        self.repo.upsert(100, web_enabled=True, language="es")
        settings = self.repo.get(100)

        self.assertIsNotNone(settings)
        self.assertEqual(settings.chat_id, 100)
        self.assertTrue(settings.web_enabled)
        self.assertEqual(settings.language, "es")

    def test_upsert_overwrites_existing(self) -> None:
        self.repo.upsert(100, web_enabled=False)
        updated = self.repo.upsert(100, web_enabled=True)

        self.assertTrue(updated.web_enabled)

    def test_delete_removes_from_db(self) -> None:
        self.repo.upsert(100)
        self.repo.delete(100)

        self.assertIsNone(self.repo.get(100))

    def test_all_returns_all_rows(self) -> None:
        self.repo.upsert(1)
        self.repo.upsert(2)

        all_settings = self.repo.all()

        self.assertEqual(len(all_settings), 2)

    def test_crud_persists_persona(self) -> None:
        self.repo.upsert(300, web_enabled=False, language="en", persona="kawaii")
        settings = self.repo.get(300)

        self.assertIsNotNone(settings)
        self.assertEqual(settings.persona, "kawaii")

    def test_default_persona_is_assistant(self) -> None:
        self.repo.upsert(301)

        settings = self.repo.get(301)

        self.assertEqual(settings.persona, "assistant")

    def test_persona_persists_across_new_connection(self) -> None:
        self.repo.upsert(302, persona="bro")
        self.repo.close()

        new_repo = SQLiteUserSettingsRepo(self.tmp.name)
        settings = new_repo.get(302)
        new_repo.close()

        self.assertIsNotNone(settings)
        self.assertEqual(settings.persona, "bro")

    def test_context_manager_closes_connection(self) -> None:
        with SQLiteUserSettingsRepo(self.tmp.name) as repo:
            repo.upsert(1)
        # Should not raise
        self.assertTrue(True)

    def test_persists_across_new_connection(self) -> None:
        self.repo.upsert(200, web_enabled=True, language="fr")
        self.repo.close()

        new_repo = SQLiteUserSettingsRepo(self.tmp.name)
        settings = new_repo.get(200)
        new_repo.close()

        self.assertIsNotNone(settings)
        self.assertTrue(settings.web_enabled)
        self.assertEqual(settings.language, "fr")

    def test_wal_mode_enabled(self) -> None:
        import sqlite3

        conn = sqlite3.connect(self.tmp.name)
        cur = conn.execute("PRAGMA journal_mode")
        row = cur.fetchone()
        conn.close()
        self.assertEqual(row[0].lower(), "wal")

    def test_foreign_keys_enabled(self) -> None:
        # foreign_keys is per-connection; verify on repo's connection
        cur = self.repo._conn.execute("PRAGMA foreign_keys")
        row = cur.fetchone()
        self.assertEqual(row[0], 1)


class AsyncUserSettingsRepoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.NamedTemporaryFile(delete=False)
        self.tmp.close()
        self.repo = AsyncUserSettingsRepo(SQLiteUserSettingsRepo(self.tmp.name))

    async def asyncTearDown(self) -> None:
        await self.repo.close()
        import os

        os.unlink(self.tmp.name)

    async def test_serialized_repo_persists_preferences(self) -> None:
        await self.repo.upsert(42, language="ru", web_enabled=True, persona="bro")

        settings = await self.repo.get(42)

        self.assertIsNotNone(settings)
        self.assertEqual(settings.language, "ru")
        self.assertTrue(settings.web_enabled)
        self.assertEqual(settings.persona, "bro")
        self.assertEqual(settings.memory_budget, DEFAULT_MEMORY_BUDGET)

    async def test_serialized_repo_persists_memory_budget(self) -> None:
        await self.repo.upsert(43, memory_budget=10000)
        settings = await self.repo.get(43)
        self.assertIsNotNone(settings)
        self.assertEqual(settings.memory_budget, 10000)
        default = await self.repo.get(44)
        self.assertIsNone(default)


class OpenRepoFactoryTests(unittest.TestCase):
    def test_returns_in_memory_by_default(self) -> None:
        repo = open_repo()

        self.assertIsInstance(repo, UserSettingsRepo)
        self.assertNotIsInstance(repo, SQLiteUserSettingsRepo)

    def test_returns_sqlite_when_path_given(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name

        try:
            repo = open_repo(tmp_path)
            self.assertIsInstance(repo, SQLiteUserSettingsRepo)
            repo.close()
        finally:
            import os

            os.unlink(tmp_path)


class MigrationStubTests(unittest.TestCase):
    def test_migration_2_adds_persona_column(self) -> None:
        from storage import MIGRATION_SQL

        self.assertIn(2, MIGRATION_SQL)
        self.assertIn("ALTER TABLE user_settings ADD COLUMN persona", MIGRATION_SQL[2])

    def test_schema_version_constant_matches_latest_migration(self) -> None:
        # A fresh database initializes to SCHEMA_VERSION; migrations must target
        # the same version so an older database reaches it after upgrade.
        self.assertEqual(max(MIGRATION_SQL, default=SCHEMA_VERSION), SCHEMA_VERSION)

    def test_v1_database_migrates_to_add_persona(self) -> None:
        import sqlite3

        from storage import SQLiteUserSettingsRepo

        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
        try:
            conn = sqlite3.connect(tmp_path)
            conn.executescript(
                """
                CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                INSERT INTO schema_version (version) VALUES (1);
                CREATE TABLE user_settings (
                    chat_id INTEGER PRIMARY KEY,
                    web_enabled INTEGER NOT NULL DEFAULT 0,
                    language TEXT NOT NULL DEFAULT 'en',
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.commit()
            conn.close()

            repo = SQLiteUserSettingsRepo(tmp_path)
            repo.upsert(1, web_enabled=True, language="ru", persona="bro")
            settings = repo.get(1)
            repo.close()
            self.assertIsNotNone(settings)
            self.assertEqual(settings.persona, "bro")
            self.assertEqual(settings.language, "ru")
        finally:
            import os

            os.unlink(tmp_path)


class MemoryBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = UserSettingsRepo()

    def test_default_memory_budget_is_the_ladder_default(self) -> None:
        settings = self.repo.upsert(123)
        self.assertEqual(settings.memory_budget, 50_000)

    def test_upsert_updates_memory_budget(self) -> None:
        self.repo.upsert(123, memory_budget=1000)
        updated = self.repo.upsert(123, memory_budget=10000)
        self.assertEqual(updated.memory_budget, 10000)

    def test_upsert_preserves_unset_memory_budget(self) -> None:
        self.repo.upsert(123, web_enabled=True, language="de", memory_budget=0)
        updated = self.repo.upsert(123, language="fr")
        self.assertEqual(updated.memory_budget, 0)
        self.assertEqual(updated.language, "fr")


class SQLiteMemoryBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.NamedTemporaryFile(delete=False)
        self.tmp.close()
        self.repo = SQLiteUserSettingsRepo(self.tmp.name)

    def tearDown(self) -> None:
        self.repo.close()
        import os

        os.unlink(self.tmp.name)

    def test_default_memory_budget_is_the_ladder_default(self) -> None:
        self.repo.upsert(100)
        settings = self.repo.get(100)
        self.assertIsNotNone(settings)
        self.assertEqual(settings.memory_budget, 50_000)

    def test_legacy_budgets_are_moved_up_by_the_migration(self) -> None:
        # A chat that picked "~1000 characters" before the ladder changed must
        # not end up on a value the settings screen no longer offers, and must
        # not be dropped to "no memory" either.
        self.repo.upsert(200, memory_budget=0)
        self.repo.upsert(201, memory_budget=0)
        self.repo._conn.execute("UPDATE user_settings SET memory_budget = 1000 WHERE chat_id = 200")
        self.repo._conn.execute(
            "UPDATE user_settings SET memory_budget = 10000 WHERE chat_id = 201"
        )
        self.repo._conn.execute("UPDATE schema_version SET version = 3")
        self.repo._conn.commit()
        self.repo.close()

        migrated = SQLiteUserSettingsRepo(self.tmp.name)
        first = migrated.get(200)
        second = migrated.get(201)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(first.memory_budget, 10_000)
        # 10000 is still on the ladder: the migration must leave it alone.
        self.assertEqual(second.memory_budget, 10_000)

    def test_crud_persists_memory_budget(self) -> None:
        self.repo.upsert(101, web_enabled=False, language="en", memory_budget=10000)
        settings = self.repo.get(101)
        self.assertIsNotNone(settings)
        self.assertEqual(settings.memory_budget, 10000)

    def test_memory_budget_persists_across_new_connection(self) -> None:
        self.repo.upsert(102, memory_budget=0)
        self.repo.close()
        new_repo = SQLiteUserSettingsRepo(self.tmp.name)
        settings = new_repo.get(102)
        new_repo.close()
        self.assertIsNotNone(settings)
        self.assertEqual(settings.memory_budget, 0)


class MigrationV1ToV3Tests(unittest.TestCase):
    def test_v1_database_migrates_through_persona_and_memory(self) -> None:
        import sqlite3

        from storage import SQLiteUserSettingsRepo

        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
        try:
            conn = sqlite3.connect(tmp_path)
            conn.executescript(
                """
                CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                INSERT INTO schema_version (version) VALUES (1);
                CREATE TABLE user_settings (
                    chat_id INTEGER PRIMARY KEY,
                    web_enabled INTEGER NOT NULL DEFAULT 0,
                    language TEXT NOT NULL DEFAULT 'en',
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.commit()
            conn.close()

            repo = SQLiteUserSettingsRepo(tmp_path)
            repo.upsert(1, web_enabled=True, language="ru", persona="bro", memory_budget=10000)
            settings = repo.get(1)
            repo.close()
            self.assertIsNotNone(settings)
            self.assertEqual(settings.persona, "bro")
            self.assertEqual(settings.memory_budget, 10000)
            self.assertEqual(settings.language, "ru")
        finally:
            import os

            os.unlink(tmp_path)


if __name__ == "__main__":
    unittest.main()
