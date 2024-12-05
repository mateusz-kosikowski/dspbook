"""Fixtures shared by the desktop app tests (tests/test_app*.py).

They import Qt only when used, so the rest of the suite runs without PySide6.
"""

from types import SimpleNamespace

import pytest


@pytest.fixture
def fake_card(monkeypatch):
    """LiveEngine.start without sounddevice: the stream only claims to be active."""
    from dspbook.core.engine import LiveEngine

    def start(self, device=None, in_channels=None):
        if self._program is None:
            raise RuntimeError("set a source first")
        self._stream = SimpleNamespace(active=True)

    def stop(self):
        self._stream = None

    monkeypatch.setattr(LiveEngine, "start", start)
    monkeypatch.setattr(LiveEngine, "stop", stop)


@pytest.fixture
def window(qtbot, fake_card):
    """The main window with ``biquad`` in the chain."""
    from dspbook.app.window import MainWindow

    w = MainWindow(plugin="biquad")
    qtbot.addWidget(w)
    return w


@pytest.fixture
def clean_registry(monkeypatch):
    """The plugin registry, restored after the test (plugins it registers vanish)."""
    from dspbook.core import registry

    registry.discover()
    monkeypatch.setattr(registry, "_registry", dict(registry._registry))
    return registry
