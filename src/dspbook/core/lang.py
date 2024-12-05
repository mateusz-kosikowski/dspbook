"""Language of the text the program puts into plots (axis labels).

The book exists in Polish and English, and both editions ask the reader to
run ``dspbook analyze … --plot``. The labels follow the reader's language:
DSPBOOK_LANG=pl or en decides; without it, a Polish system locale (LC_ALL,
LC_MESSAGES or LANG starting with "pl") gives Polish labels, anything else
English. (The lesson notebooks have their own switch, dspbook.notebook.lang.)
"""

from __future__ import annotations

import os


def language() -> str:
    lang = os.environ.get("DSPBOOK_LANG", "").lower()
    if lang in ("pl", "en"):
        return lang
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        value = os.environ.get(var, "")
        if value:
            return "pl" if value.lower().startswith("pl") else "en"
    return "en"


def tr(pl: str, en: str) -> str:
    """The label in the reader's language."""
    return pl if language() == "pl" else en
