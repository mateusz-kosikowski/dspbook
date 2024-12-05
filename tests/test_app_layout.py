"""The desktop app's layout: the effect picker and the source card, one
parameter panel for the source or a stage, the offline tools window, and
movable docks whose layout is kept. Offscreen, without a sound card."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QDockWidget  # noqa: E402

from dspbook.app.browser import is_effect, is_offline_tool  # noqa: E402
from dspbook.app.window import MainWindow  # noqa: E402
from dspbook.core.io import write_wav  # noqa: E402
from dspbook.core.plugin import Analyzer, Generator, Instrument, Processor, Transform  # noqa: E402
from dspbook.core.registry import available, create  # noqa: E402
from dspbook.core.signal import Signal  # noqa: E402
from dspbook.interactive.session import demo_names  # noqa: E402

SR = 48000


# --- picking effects and sources --------------------------------------------------
def test_effect_picker_lists_effects_only(window):
    names = {it.text(0) for it in window.effect_picker.browser.items()}
    assert names == {c.name for c in available() if issubclass(c, Processor)}
    assert not names & {"sine", "polysynth", "loudness", "time-stretch"}


def test_add_button_opens_the_picker_and_a_choice_joins_the_chain(window):
    window.chain_editor.add.click()
    picker = window.effect_picker
    assert picker.isVisible()
    picker.browser.select("echo")
    picker.browser._activated(picker.browser.tree.currentItem())
    assert not picker.isVisible()
    assert [s.name for s in window.session.chain] == ["biquad", "echo"]
    assert window.selected == 1 and not window.inspecting_source


def test_source_menu_groups_the_sources(window):
    card = window.source_card
    card.fill_menu()
    groups = {a.text(): a.menu() for a in card.menu.actions() if a.menu()}
    texts = {g: {a.text() for a in m.actions()} for g, m in groups.items()}
    assert texts["♪ Przykłady"] == set(demo_names(SR))
    gens = {c.name for c in available() if issubclass(c, Generator)
            and not issubclass(c, Instrument)}
    assert texts["∿ Generatory"] == gens
    assert texts["🎹 Instrumenty"] == {c.name for c in available() if issubclass(c, Instrument)}
    plain = {a.text() for a in card.menu.actions() if not a.menu()}
    assert {"📄 Plik WAV…", "🎤 Wejście audio"} <= plain
    effects = {c.name for c in available() if issubclass(c, Processor)}
    assert not effects & set(card.actions_by_text())     # no effect is offered as a source


@pytest.mark.parametrize("kind, name, label", [
    ("demo", "chord-c-major", "♪ chord-c-major"),
    ("generator", "sine", "∿ sine"),
    ("instrument", "polysynth", "🎹 polysynth"),
    ("input", "", "🎤 wejście audio"),
])
def test_picking_a_source_shows_it_and_its_parameters(window, kind, name, label):
    window.source_card.actions_by_text()[name or "🎤 Wejście audio"].trigger()
    assert window.session.source.kind == kind
    assert window.source_card.button.text() == label
    assert window.inspecting_source
    assert window.source_card.button.isChecked()
    assert window.inspector.currentWidget() is window.source_scroll
    assert window.dock_params.windowTitle() == "Parametry: źródło"
    assert window.chain_editor.list.currentRow() == -1


def test_a_file_from_the_menu(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    path = tmp_path / "x.wav"
    write_wav(path, Signal(np.zeros(4800), SR), "float32")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    window.source_card.actions_by_text()["📄 Plik WAV…"].trigger()
    assert window.session.source.kind == "file"
    assert window.source_card.button.text() == "📄 x.wav"


# --- one parameter panel ----------------------------------------------------------------
def test_the_panel_follows_the_selection(window):
    window.add_stage("gain")
    assert window.dock_params.windowTitle() == "Parametry: 2. gain"
    assert window.inspector.currentWidget() is window.param_scroll
    window.source_card.button.click()
    assert window.inspecting_source
    assert window.inspector.currentWidget() is window.source_scroll
    assert window.chain_editor.list.currentRow() == -1
    window.chain_editor.list.setCurrentRow(1)              # the stage that was selected before
    assert not window.inspecting_source
    assert window.inspector.currentWidget() is window.param_scroll
    assert not window.source_card.button.isChecked()
    assert window.dock_params.windowTitle() == "Parametry: 2. gain"
    assert window.panel.plugin_cls.name == "gain"


def test_source_change_in_the_panel_updates_the_card(window):
    window.select_source()
    window.source_panel.set_generator("white-noise")
    assert window.source_card.button.text() == "∿ white-noise"


# --- offline tools in their own window ---------------------------------------------------
def test_tools_menu_lists_offline_tools_only(window):
    window.fill_tools_menu()
    subs = {a.text(): {b.text() for b in a.menu().actions()}
            for a in window.tools_menu.actions() if a.menu()}
    assert subs["&Analiza"] == {c.name for c in available() if issubclass(c, Analyzer)}
    assert subs["&Przekształcenia"] == {c.name for c in available()
                                        if issubclass(c, Transform)
                                        and not issubclass(c, Processor)}
    assert {c.name for c in available() if is_offline_tool(c)} \
        == subs["&Analiza"] | subs["&Przekształcenia"]
    assert not any(is_effect(c) and is_offline_tool(c) for c in available())


def test_choosing_a_tool_opens_its_window(window):
    window.fill_tools_menu()
    sub = next(a.menu() for a in window.tools_menu.actions() if a.text() == "&Analiza")
    next(a for a in sub.actions() if a.text() == "levels").trigger()
    assert window.offline_window.isVisible()
    assert window.offline.plugin_cls.name == "levels"
    assert window.offline.tool_box.currentData() == "levels"


def test_tool_list_in_the_window(window):
    window.offline_window.show_tool()
    box = window.offline.tool_box
    box.setCurrentIndex(box.findData("pitch"))
    box.activated.emit(box.currentIndex())
    assert window.offline.plugin_cls.name == "pitch"


def test_offline_tool_on_a_wav_file(window, qtbot, tmp_path):
    path = tmp_path / "tone.wav"
    tone = create("sine", SR, freq=440.0, amp=0.25).generate(0.5)
    write_wav(path, tone, "float32")
    window.choose_plugin("levels")
    window.offline.set_input_file(str(path))
    assert window.offline.from_file.isChecked()
    window.offline.run()
    qtbot.waitUntil(lambda: not window.offline.running, timeout=20000)
    assert window.offline.result == pytest.approx(create("levels", SR).analyze(tone))
    window.offline.set_input_file(None)                 # back to the source through the chain
    assert window.offline.from_chain.isChecked()


def test_tools_window_closes_with_the_main_window(qtbot, fake_card):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.offline_window.show_tool()
    w.close()
    assert not w.offline_window.isVisible()


# --- docks --------------------------------------------------------------------------------
def test_four_movable_docks_in_the_view_menu(window):
    docks = window.findChildren(QDockWidget)
    assert {d.objectName() for d in docks} == {"chain", "params", "views", "keyboard"}
    want = (QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable)
    for d in docks:
        assert d.features() & want == want
    view = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Widok")
    texts = [a.text() for a in view.actions()]
    for d in docks:
        assert d.windowTitle() in texts or d.toggleViewAction() in view.actions()
    assert "Układ &domyślny" in texts


def test_default_layout_brings_docks_back(window):
    window.show()
    window.dock_views.setFloating(True)
    window.dock_params.hide()
    window.default_layout()
    assert not window.dock_views.isFloating()
    assert window.dock_params.isVisible()
    assert window.dockWidgetArea(window.dock_chain) == Qt.DockWidgetArea.TopDockWidgetArea
    assert window.dockWidgetArea(window.dock_views) == Qt.DockWidgetArea.BottomDockWidgetArea
    assert not window.dock_keyboard.isVisible()          # no instrument


def test_keyboard_dock_follows_the_source(window):
    window.show()
    window.pick_source("instrument", "polysynth")
    assert window.dock_keyboard.isVisible()
    window.pick_source("demo", "impulse")
    assert not window.dock_keyboard.isVisible()


def test_the_layout_is_kept_between_runs(qtbot, fake_card, tmp_path):
    settings = QSettings(str(tmp_path / "app.ini"), QSettings.Format.IniFormat)
    first = MainWindow(settings=settings)
    qtbot.addWidget(first)
    first.show()
    first.dock_views.hide()
    first.resize(700, 520)                              # within the offscreen 800×600 screen
    size = (first.width(), first.height())              # as far as the minimum size allows
    first.close()                                       # saves
    second = MainWindow(settings=settings)
    qtbot.addWidget(second)
    second.show()
    assert second.dock_views.isHidden()
    assert (second.width(), second.height()) == size


def test_the_window_fits_a_full_hd_screen(window):
    window.show()
    assert window.width() <= 1920 and window.height() <= 1080
    hint = window.minimumSizeHint()
    assert hint.width() <= 1280 and hint.height() <= 720
