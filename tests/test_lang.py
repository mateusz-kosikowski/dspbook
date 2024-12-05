"""Plot labels follow the reader's language (dspbook.core.lang)."""

from dspbook.core.lang import language, tr


def _env(monkeypatch, **values):
    for var in ("DSPBOOK_LANG", "LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(var, raising=False)
    for var, value in values.items():
        monkeypatch.setenv(var, value)


def test_explicit_setting_wins(monkeypatch):
    _env(monkeypatch, DSPBOOK_LANG="en", LANG="pl_PL.UTF-8")
    assert language() == "en"
    _env(monkeypatch, DSPBOOK_LANG="pl", LANG="en_GB.UTF-8")
    assert tr("Czas [s]", "Time [s]") == "Czas [s]"


def test_locale_decides_without_setting(monkeypatch):
    _env(monkeypatch, LANG="pl_PL.UTF-8")
    assert language() == "pl"
    _env(monkeypatch, LANG="en_US.UTF-8")
    assert language() == "en"
    _env(monkeypatch, LC_ALL="pl_PL.UTF-8", LANG="en_US.UTF-8")
    assert language() == "pl"


def test_default_is_english(monkeypatch):
    _env(monkeypatch)
    assert tr("Czas [s]", "Time [s]") == "Time [s]"
