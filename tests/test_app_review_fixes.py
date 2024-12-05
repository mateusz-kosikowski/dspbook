"""Regression tests for the review of milestone 5 and the new layout: stuck
notes, half-applied presets, user plugin mistakes, the keyboard dock, menus
and the toolbar. Offscreen, without a sound card."""

import json
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QFocusEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

from dspbook.app.keyboard import PianoKeyboard  # noqa: E402
from dspbook.app.source import generator_names  # noqa: E402
from dspbook.app.window import MainWindow  # noqa: E402
from dspbook.core.io import read_wav, write_wav  # noqa: E402
from dspbook.core.plugin import Instrument  # noqa: E402
from dspbook.core.registry import get  # noqa: E402
from dspbook.core.signal import Signal  # noqa: E402
from dspbook.interactive.session import Session, Source  # noqa: E402

SR = 48000
N = 512


@pytest.fixture
def warnings_shown(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    return shown


@pytest.fixture
def synth(window):
    window.pick_source("instrument", "polysynth")
    return window


def blocks(window, n=1):
    return np.concatenate([window.engine.render_block(N) for _ in range(n)])


def bump_mtime(path, step):
    t = time.time() + step
    os.utime(path, (t, t))


# --- stuck notes -------------------------------------------------------------------
def test_shift_during_a_held_key_does_not_keep_the_note(synth):
    w = synth
    QTest.keyPress(w, Qt.Key.Key_A)
    QTest.keyRelease(w, Qt.Key.Key_A, Qt.KeyboardModifier.ShiftModifier)
    blocks(w)
    assert w.keyboard.held == set() and w.instrument.sounding == set()


def test_losing_the_window_releases_held_keys(synth):
    w = synth
    QTest.keyPress(w, Qt.Key.Key_S)
    blocks(w)
    QApplication.sendEvent(w, QEvent(QEvent.Type.ActivationChange))   # w is not active
    blocks(w)
    assert w.keyboard.held == set() and w.instrument.sounding == set()


def test_keyboard_focus_out_releases_its_notes(qtbot):
    kb = PianoKeyboard()
    qtbot.addWidget(kb)
    offs = []
    kb.note_off.connect(offs.append)
    kb.key_event(Qt.Key.Key_A, True)
    kb.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
    assert offs == [60] and kb.held == set()


def test_a_second_mouse_button_does_not_orphan_a_note(qtbot):
    kb = PianoKeyboard(low=48, octaves=2)
    kb.resize(700, 120)
    qtbot.addWidget(kb)
    events = []
    kb.note_on.connect(lambda n: events.append(("on", n)))
    kb.note_off.connect(lambda n: events.append(("off", n)))
    c = kb.key_rect(60).center().toPoint()
    d = QPointF(kb.key_rect(62).center().x(), kb.height() - 5).toPoint()
    QTest.mousePress(kb, Qt.MouseButton.LeftButton, pos=c)
    QTest.mousePress(kb, Qt.MouseButton.RightButton, pos=d)
    QTest.mouseRelease(kb, Qt.MouseButton.RightButton, pos=d)
    QTest.mouseRelease(kb, Qt.MouseButton.LeftButton, pos=c)
    assert events == [("on", 60), ("off", 60)]
    assert kb.held == set()


def test_closing_midi_releases_its_notes_and_focus_loss_does_not(synth):
    w = synth
    w.midi_note(True, 64, 1.0)
    w.keyboard.release_all()                       # e.g. the keyboard lost the focus
    blocks(w)
    assert w.instrument.sounding == {64}           # the MIDI key is still held
    w.close_midi()
    blocks(w)
    assert w.instrument.sounding == set() and w.keyboard.midi_held == set()


def test_stop_silences_notes_the_keyboard_did_not_start(synth):
    w = synth
    w.play_button.setChecked(True)
    w.instrument.note_on(70)
    blocks(w)
    w.stop()
    blocks(w)
    assert w.instrument.sounding == set()


def test_a_key_after_leaving_the_instrument_plays_nothing(synth):
    w = synth
    w.pick_source("generator", "sine")
    w.stop()
    QTest.keyPress(w, Qt.Key.Key_A)
    assert not w.engine.running


def test_midi_port_is_opened_by_name():
    from dspbook.app.midi import MidiInput

    pytest.importorskip("rtmidi")
    with pytest.raises(ValueError, match="no MIDI port"):
        MidiInput().open("no such port 12345")


# --- presets ----------------------------------------------------------------------
def test_preset_with_a_missing_file_changes_nothing(synth, tmp_path, warnings_shown):
    w = synth
    QTest.keyPress(w, Qt.Key.Key_A)
    blocks(w)
    before = w.current_session().to_dict()
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"version": 1, "source": {"kind": "file",
                                                         "name": str(tmp_path / "gone.wav")},
                                "chain": [{"name": "compressor"}]}))
    assert not w.open_preset(str(path))
    assert warnings_shown and "gone.wav" in warnings_shown[0]
    assert w.current_session().to_dict() == before
    assert w.engine.program.source is w.instrument   # still playable
    QTest.keyRelease(w, Qt.Key.Key_A)
    blocks(w)
    assert w.instrument.sounding == set()


def test_analyzer_values_survive_a_preset(window, qtbot, fake_card, tmp_path):
    window.choose_plugin("pitch")
    window.offline.panel.editors["fmax"].set_value(600.0)
    path = tmp_path / "p.json"
    window.save_preset(str(path))
    other = MainWindow(plugin=None)
    qtbot.addWidget(other)
    other.open_preset(str(path))
    assert other.offline.panel.values()["fmax"] == 600.0


def test_saving_an_instrument_uses_its_values(synth, qtbot, tmp_path):
    w = synth
    w.source_panel.duration.setValue(0.5)
    for key, value in (("wave", "square"), ("amp", 0.6)):
        w.source_panel.gen_panel.changed.emit(key, value)
    job = w.render_to(str(tmp_path / "s.wav"))
    qtbot.waitUntil(lambda: job not in w._jobs, timeout=10000)
    src = Source("instrument", "polysynth", {"wave": "square", "amp": 0.6}, 0.5)
    want = w._session_copy().render(src.load(SR))
    assert np.allclose(read_wav(tmp_path / "s.wav").samples, want.samples, atol=1e-6)


def test_instrument_during_playback_at_another_rate(window, tmp_path, warnings_shown):
    path = tmp_path / "x.wav"
    write_wav(path, Signal(0.1 * np.ones(4410), 44100), "float32")
    window.source_panel.set_file(str(path))
    window.play_button.setChecked(True)
    window.pick_source("instrument", "polysynth")
    assert warnings_shown == []
    assert window.engine.running and window.engine.sr == SR
    assert window.engine.program.source is window.instrument


# --- user plugins --------------------------------------------------------------------
PLUGIN = '''
from dspbook import Analyzer, Param, Processor, register

@register
class Scale(Processor):
    name = "{name}"
    params = (Param("k", 2.0, "factor"{kmax}),)

    def __init__(self, sr, **values):
        {init_line}
        super().__init__(sr, **values)

    def process_block(self, block):
        return self.p.k * block

@register
class Peak(Analyzer):
    name = "{tool}"

    def analyze(self, signal):
        return {{"peak": float(abs(signal.samples).max())}}
'''


def write_plugin(path, name="test-scale", tool="test-peak", kmax="", init_line="pass", step=1):
    path.write_text(PLUGIN.format(name=name, tool=tool, kmax=kmax, init_line=init_line))
    bump_mtime(path, step)


@pytest.fixture
def user_plugin(window, clean_registry, tmp_path):
    path = tmp_path / "mine.py"
    write_plugin(path)
    window.load_plugin(str(path))
    window.add_stage("test-scale")
    return window, path


def test_load_again_after_a_rename_removes_the_old_stage(user_plugin):
    w, path = user_plugin
    write_plugin(path, name="test-scale2", step=2)
    w.load_plugin(str(path))                          # the menu again, not the watcher
    assert [s.name for s in w.session.chain] == ["biquad"]
    assert "test-scale" in w.message.text()
    assert all("test-scale " not in c and "test-scale'" not in c for c in w.commands())


def test_a_bug_in_plugin_code_is_shown_on_the_stage(user_plugin):
    w, path = user_plugin
    write_plugin(path, init_line="undefined_name", step=3)
    assert w.reload_changed_plugins() == [str(path)]  # no exception into the event loop
    assert w.errors[1].startswith("Błąd w kodzie wtyczki: NameError")
    assert w.live[1] is None
    w.update_response()                                # nor from the response view


def test_reload_keeps_the_same_stage_selected(window, clean_registry, tmp_path):
    path = tmp_path / "mine.py"
    write_plugin(path)
    window.load_plugin(str(path))
    window.clear_chain()
    for name in ("test-scale", "biquad", "echo", "compressor"):
        window.add_stage(name)
    window.select_stage(2)                             # echo
    write_plugin(path, name="test-other", step=4)
    window.reload_changed_plugins()
    assert window.session.chain[window.selected].name == "echo"
    assert window.panel.plugin_cls.name == "echo"


def test_values_the_new_version_refuses_go_back_to_the_default(user_plugin):
    w, path = user_plugin
    w.select_stage(1)
    w.panel.changed.emit("k", 3.0)
    write_plugin(path, kmax=", max=2.5", step=5)    # 3.0 is now too much
    w.reload_changed_plugins()
    assert w.session.chain[1].params == {}
    assert w.live[1].processor.p.k == 2.0


def test_an_offline_tool_removed_from_the_file_is_cleared(user_plugin):
    w, path = user_plugin
    w.choose_plugin("test-peak")
    assert w.offline.run_button.isEnabled()
    write_plugin(path, tool="test-peak2", step=6)
    w.reload_changed_plugins()
    assert w.offline.plugin_cls is None
    assert not w.offline.run_button.isEnabled()
    assert w.offline.tool_box.currentData() is None


def test_a_save_that_replaces_the_file_reloads_it(user_plugin, qtbot):
    """Editors that write a temporary file and rename it over the original."""
    w, path = user_plugin
    old = get("test-scale")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(PLUGIN.format(name="test-scale", tool="test-peak", kmax="",
                                 init_line="pass") + "\n# saved\n")
    bump_mtime(tmp, 7)
    os.replace(tmp, path)
    qtbot.waitUntil(lambda: get("test-scale") is not old, timeout=5000)
    assert type(w.live[1].processor) is get("test-scale")


def test_loading_reports_the_plugins_found(window, clean_registry, tmp_path):
    path = tmp_path / "mine.py"
    write_plugin(path)
    window.load_plugin(str(path))
    assert window.message.text().startswith("Wczytano mine.py: test-peak, test-scale")


# --- layout ---------------------------------------------------------------------------
def test_hidden_keyboard_stays_hidden_while_editing(synth):
    w = synth
    w.show()
    w.dock_keyboard.hide()                             # Widok → Klawiatura off
    w.source_panel.gen_panel.changed.emit("amp", 0.5)
    assert w.dock_keyboard.isHidden()
    w.pick_source("demo", "impulse")
    w.pick_source("instrument", "polysynth")           # a new instrument: shown again
    assert not w.dock_keyboard.isHidden()


def test_keyboard_hidden_after_restore_without_an_instrument(qtbot, fake_card, tmp_path):
    from PySide6.QtCore import QSettings

    settings = QSettings(str(tmp_path / "app.ini"), QSettings.Format.IniFormat)
    first = MainWindow(settings=settings)
    qtbot.addWidget(first)
    first.show()
    first.pick_source("instrument", "polysynth")
    first.close()
    second = MainWindow(settings=settings)             # starts on the demo source
    qtbot.addWidget(second)
    second.show()
    assert second.dock_keyboard.isHidden()


def test_toolbar_fits_1280_while_playing(window):
    window.engine.meters.clipped = 1234
    window.engine.meters.xruns = 99
    window.output_peak = window.input_peak = 0.5
    window.play_button.setChecked(True)
    window.engine.latency = (0.0123, 0.0456)
    window._show_meters()
    assert window.toolbar.sizeHint().width() <= 1280
    assert "⚠" in window.clip_label.text()


def test_generators_list_has_no_instruments():
    names = generator_names()
    assert "sine" in names
    assert not any(issubclass(get(n), Instrument) for n in names)


def test_effect_search_survives_a_reload(window):
    b = window.effect_picker.browser
    b.search.setText("reverb")
    shown = {it.text(0) for it in b.items() if not it.isHidden()}
    b.populate()
    assert {it.text(0) for it in b.items() if not it.isHidden()} == shown


def test_menus_do_not_pile_up(window):
    def count():
        return len(window.findChildren(QMenu))
    window.source_card.fill_menu()
    window.fill_tools_menu()
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    before = count()
    for _ in range(10):
        window.source_card.fill_menu()
        window.fill_tools_menu()
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert count() == before


def test_preset_from_a_notebook_session_round_trips(window, tmp_path):
    s = Session(source=Source("instrument", "polysynth", {"wave": "square"}))
    s.add("gain", db=-3.0)
    path = tmp_path / "p.json"
    s.save(path)
    assert window.open_preset(str(path))
    assert window.current_session().to_dict() == s.to_dict()
