"""Language of the lesson notebooks' messages (Polish or English edition).

The Polish notebooks (notebooks/*.ipynb) use the default, "pl". The English
notebooks (notebooks/en/*.ipynb) call ``set_language("en")`` in their first
code cell; DSPBOOK_LANG=en in the environment does the same. Every message a
student sees is written as ``tr("po polsku", "in English")``.
"""

from __future__ import annotations

import os

_lang = os.environ.get("DSPBOOK_LANG", "pl")


def set_language(lang: str) -> None:
    """Choose the language of the messages: "pl" or "en"."""
    global _lang
    if lang not in ("pl", "en"):
        raise ValueError(f'language must be "pl" or "en", not {lang!r}')
    _lang = lang


def language() -> str:
    return _lang


def tr(pl: str, en: str) -> str:
    """The message in the current language."""
    return en if _lang == "en" else pl
