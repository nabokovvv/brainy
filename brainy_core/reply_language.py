"""The one sentence every system prompt uses to pick the reply language.

The chat's language setting stays the default. Texts the user will use
elsewhere (a translation, a letter, a post) follow the language they are meant
for: a live test had an English request for an English email answered in
Russian, because the old rule only allowed another language when asked for
"explicitly".
"""

from __future__ import annotations

from brainy_core.math_text import MATH_RULE


def reply_language_rule(language: str) -> str:
    return (
        f"Reply in the language identified by code '{language}' (the user's chosen language), "
        "unless the user explicitly asks for another one. Exception for a text the user will "
        "use elsewhere: a translation is written in the target language, in full, paragraph "
        "by paragraph, without shortening; a letter, post or message requested in another "
        "language, or requested while writing in another language, is written in that "
        f"language. Keep any comment around such a text in '{language}'. " + MATH_RULE
        # Rides along here because every prompt that writes for the chat uses this sentence.
    )


__all__ = ["reply_language_rule"]
