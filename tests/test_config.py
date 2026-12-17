from __future__ import annotations

import unittest
import os
import subprocess
import sys

from config import ConfigurationError, Settings


class SettingsTests(unittest.TestCase):
    def test_local_settings_need_no_external_keys(self) -> None:
        settings = Settings.from_env({})

        settings.validate()

        self.assertEqual(settings.llm_client, "ollama")
        self.assertEqual(settings.search_backend, "disabled")
        self.assertEqual(settings.search_fallback_backend, "disabled")
        self.assertFalse(settings.web_enabled_default)
        self.assertEqual(settings.whisper_backend, "cpp")

    def test_cloud_voice_needs_the_gateway_key_and_keeps_local_fallbacks(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "OMNIROUTER_API_KEY"):
            Settings.from_env({"WHISPER_BACKEND": "cloud"}).validate()

        settings = Settings.from_env({"WHISPER_BACKEND": "cloud", "OMNIROUTER_API_KEY": "k"})
        settings.validate()

        self.assertEqual(settings.stt_cloud_model, "groq/whisper-large-v3-turbo")
        self.assertTrue(settings.rumble_script and settings.whisper_cpp_model)

    def test_documents_go_to_the_chat_provider_by_default(self) -> None:
        settings = Settings.from_env({})

        settings.validate()

        self.assertEqual(settings.document_llm, "chat")

    def test_document_llm_accepts_the_local_model(self) -> None:
        settings = Settings.from_env({"DOCUMENT_LLM": " LOCAL "})

        settings.validate()

        self.assertEqual(settings.document_llm, "local")

    def test_unknown_document_llm_is_rejected(self) -> None:
        settings = Settings.from_env({"DOCUMENT_LLM": "remote-ish"})

        with self.assertRaisesRegex(ConfigurationError, "DOCUMENT_LLM"):
            settings.validate()

    def test_image_generation_is_off_by_default(self) -> None:
        settings = Settings.from_env({})

        settings.validate()

        self.assertEqual(settings.image_models, ())

    def test_image_models_are_tried_in_the_order_they_are_written(self) -> None:
        settings = Settings.from_env(
            {
                "OMNIROUTER_API_KEY": "test-key",
                "IMAGE_MODELS": " vendor/one , vendor/two,, ",
            }
        )

        settings.validate()

        self.assertEqual(settings.image_models, ("vendor/one", "vendor/two"))

    def test_image_model_is_configured_with_its_limits(self) -> None:
        settings = Settings.from_env(
            {
                "OMNIROUTER_API_KEY": "test-key",
                "IMAGE_MODEL": " vendor/image-model ",
                "IMAGE_TIMEOUT": "45",
                "IMAGE_DAILY_LIMIT": "30",
                "IMAGE_USER_DAILY_LIMIT": "3",
            }
        )

        settings.validate()

        self.assertEqual(settings.image_models, ("vendor/image-model",))
        self.assertEqual(settings.image_timeout_seconds, 45.0)
        self.assertEqual((settings.image_daily_limit, settings.image_user_daily_limit), (30, 3))

    def test_image_model_requires_the_omnirouter_key(self) -> None:
        settings = Settings.from_env({"IMAGE_MODEL": "vendor/image-model"})

        with self.assertRaisesRegex(ConfigurationError, "IMAGE_MODEL requires OMNIROUTER_API_KEY"):
            settings.validate()

    def test_image_limits_and_timeout_are_validated(self) -> None:
        base = {"OMNIROUTER_API_KEY": "test-key", "IMAGE_MODEL": "vendor/image-model"}
        invalid = {
            "IMAGE_TIMEOUT": "181",
            "IMAGE_DAILY_LIMIT": "0",
            "IMAGE_USER_DAILY_LIMIT": "0",
            "IMAGE_SIZE": "big",
        }
        for name, value in invalid.items():
            with self.subTest(name=name):
                settings = Settings.from_env({**base, name: value})

                with self.assertRaisesRegex(ConfigurationError, name):
                    settings.validate()

    def test_omnirouter_requires_key_when_enabled(self) -> None:
        settings = Settings.from_env({"LLM_CLIENT": "omnirouter"})

        with self.assertRaisesRegex(ConfigurationError, "OMNIROUTER_API_KEY"):
            settings.validate()

    def test_omnirouter_alias_is_configured(self) -> None:
        settings = Settings.from_env({"LLM_CLIENT": "omnirouter", "OMNIROUTER_API_KEY": "test-key"})

        settings.validate()

        self.assertEqual(settings.omnirouter_model, "brainy-chat")

    def test_rumble_backend_is_accepted_with_default_paths(self) -> None:
        settings = Settings.from_env({"WHISPER_BACKEND": " Rumble "})

        settings.validate(require_telegram=False)
        self.assertEqual(settings.whisper_backend, "rumble")
        self.assertTrue(settings.rumble_script.endswith("transcribe.py"))

    def test_python_whisper_is_an_explicit_development_override(self) -> None:
        settings = Settings.from_env({"WHISPER_BACKEND": "python"})

        settings.validate()

        self.assertEqual(settings.whisper_backend, "python")

    def test_telegram_token_is_checked_only_for_bot_runtime(self) -> None:
        settings = Settings.from_env({})

        with self.assertRaisesRegex(ConfigurationError, "TELEGRAM_TOKEN"):
            settings.validate(require_telegram=True)

    def test_whitespace_token_is_not_accepted(self) -> None:
        settings = Settings.from_env({"TELEGRAM_TOKEN": "   "})

        with self.assertRaisesRegex(ConfigurationError, "TELEGRAM_TOKEN"):
            settings.validate(require_telegram=True)

    def test_empty_ollama_model_is_rejected(self) -> None:
        settings = Settings.from_env({"OLLAMA_MODEL": "   "})

        with self.assertRaisesRegex(ConfigurationError, "OLLAMA_MODEL"):
            settings.validate()

    def test_whisper_model_name_is_normalized(self) -> None:
        settings = Settings.from_env({"WHISPER_MODEL": "  base  "})

        settings.validate()

        self.assertEqual(settings.whisper_model, "base")

    def test_cpp_whisper_requires_explicit_paths(self) -> None:
        settings = Settings.from_env(
            {
                "WHISPER_BACKEND": "cpp",
                "WHISPER_CPP_EXECUTABLE": " ",
                "WHISPER_CPP_MODEL": " ",
                "WHISPER_CPP_FFMPEG": " ",
            }
        )

        with self.assertRaisesRegex(ConfigurationError, "WHISPER_CPP"):
            settings.validate()

    def test_unknown_remote_provider_is_rejected(self) -> None:
        settings = Settings.from_env(
            {"LLM_CLIENT": "together", "TOGETHER_AI_API_KEY": "not-a-real-key"}
        )

        with self.assertRaisesRegex(ConfigurationError, "omnirouter.*ollama"):
            settings.validate()

    def test_legacy_yandex_backend_is_removed(self) -> None:
        settings = Settings.from_env({"SEARCH_BACKEND": "yandex"})

        with self.assertRaisesRegex(ConfigurationError, "SEARCH_BACKEND"):
            settings.validate(require_web=False)

    def test_context_supports_owner_confirmed_64k_limit(self) -> None:
        settings = Settings.from_env({"OLLAMA_CONTEXT_TOKENS": "65536"})
        settings.validate()

        self.assertEqual(settings.ollama_context_tokens, 65_536)

    def test_context_above_model_limit_is_rejected(self) -> None:
        settings = Settings.from_env({"OLLAMA_CONTEXT_TOKENS": "65537"})

        with self.assertRaisesRegex(ConfigurationError, "65536"):
            settings.validate()

    def test_invalid_numeric_environment_values_are_configuration_errors(self) -> None:
        cases = (
            ("OLLAMA_TIMEOUT", "soon", "must be a number"),
            ("OLLAMA_CONTEXT_TOKENS", "lots", "must be an integer"),
        )
        for name, value, message in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ConfigurationError, message):
                    Settings.from_env({name: value})

    def test_web_agent_is_on_by_default_and_can_be_switched_off(self) -> None:
        self.assertTrue(Settings.from_env({}).web_agent_enabled)
        self.assertFalse(Settings.from_env({"WEB_AGENT_ENABLED": "false"}).web_agent_enabled)
        with self.assertRaisesRegex(ConfigurationError, "Invalid boolean"):
            Settings.from_env({"WEB_AGENT_ENABLED": "maybe"})

    def test_file_output_is_on_by_default_and_can_be_switched_off(self) -> None:
        self.assertTrue(Settings.from_env({}).file_output_enabled)
        self.assertFalse(Settings.from_env({"FILE_OUTPUT_ENABLED": "false"}).file_output_enabled)
        with self.assertRaisesRegex(ConfigurationError, "Invalid boolean"):
            Settings.from_env({"FILE_OUTPUT_ENABLED": "later"})

    def test_feedback_chats_are_parsed_and_checked(self) -> None:
        self.assertEqual(Settings.from_env({}).feedback_chat_ids, ())
        self.assertEqual(
            Settings.from_env({"FEEDBACK_CHAT_ID": "215324216, -1002402157873"}).feedback_chat_ids,
            (215324216, -1002402157873),
        )
        with self.assertRaisesRegex(ConfigurationError, "FEEDBACK_CHAT_ID"):
            Settings.from_env({"FEEDBACK_CHAT_ID": "@mychannel"})

    def test_access_codes_are_off_by_default(self) -> None:
        settings = Settings.from_env({})
        self.assertFalse(settings.access_codes_enabled)
        self.assertTrue(settings.access_db_path.endswith("access.sqlite3"))
        self.assertTrue(Settings.from_env({"ACCESS_CODES_ENABLED": "true"}).access_codes_enabled)
        with self.assertRaisesRegex(ConfigurationError, "Invalid boolean"):
            Settings.from_env({"ACCESS_CODES_ENABLED": "maybe"})

    def test_invalid_web_enabled_default_flag_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "Invalid boolean"):
            Settings.from_env({"WEB_ENABLED_DEFAULT": "sometimes"})

    def test_timeout_matches_provider_maximum(self) -> None:
        settings = Settings.from_env({"OLLAMA_TIMEOUT": "121"})

        with self.assertRaisesRegex(ConfigurationError, "120"):
            settings.validate()

    def test_unknown_search_backend_is_rejected_even_when_web_is_off(self) -> None:
        settings = Settings.from_env({"SEARCH_BACKEND": "surprise"})

        with self.assertRaisesRegex(ConfigurationError, "SEARCH_BACKEND"):
            settings.validate()

    def test_unknown_search_fallback_is_rejected(self) -> None:
        settings = Settings.from_env({"SEARCH_FALLBACK_BACKEND": "paid-provider"})
        with self.assertRaisesRegex(ConfigurationError, "SEARCH_FALLBACK_BACKEND"):
            settings.validate()

    def test_rotation_backend_enables_the_web_search_adapter(self) -> None:
        settings = Settings.from_env(
            {
                "SEARCH_BACKEND": "rotation",
                "WEB_ENABLED_DEFAULT": "true",
                "BRAVE_SEARCH_API_KEY": "test-key",
            }
        )

        settings.validate()

    def test_removed_legacy_environment_knobs_do_not_break_local_import(self) -> None:
        env = os.environ.copy()
        env.update(
            {
                "WEB_ENABLED_DEFAULT": "false",
                "RERANK_THRESHOLD": "not-a-number",
                "ENTITY_SEARCH_LIMIT": "not-a-number",
            }
        )

        result = subprocess.run(
            [sys.executable, "-c", "import config"],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
