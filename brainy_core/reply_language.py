"""The one sentence every system prompt uses to pick the reply language.

The chat's language setting stays the default. Texts the user will use
elsewhere (a translation, a letter, a post) follow the language they are meant
for: a live test had an English request for an English email answered in
Russian, because the old rule only allowed another language when asked for
"explicitly".
"""

from __future__ import annotations

from brainy_core import prompts


def reply_language_rule(language: str) -> str:
    return prompts.render(
        "shared.language_rule", language=language, math=prompts.text("shared.math")
    )


__all__ = ["reply_language_rule"]
