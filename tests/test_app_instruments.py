"""The desktop app, milestone 5: the keyboard and instruments, MIDI, presets
and plugins loaded from a file (reloaded when it changes). Offscreen,
without a sound card."""

import json
import os
import shlex
import time
import uuid

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from dspbook.app import midi as midi_module  # noqa: E402
from dspbook.app import window as window_module  # noqa: E402
from dspbook.app.keyboard import PianoKeyboard, is_black, midi_to_note  # noqa: E402
from dspbook.app.midi import parse  # noqa: E402
from dspbook.app.window import MainWindow  # noqa: E402
from dspbook.core.engine import InstrumentSource  # noqa: E402
from dspbook.core.io import read_wav  # noqa: E402
from dspbook.core.registry import create, get  # noqa: E402
from dspbook.interactive.session import Session, Source, Stage  # noqa: E402

SR = 48000
N = 512


@pytest.fixture
def warnings_shown(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    return shown


def play(window, key=Qt.Key.Key_A):
    QTest.keyPress(window, key)


def blocks(window, n=4):
    return np.concatenate([window.engine.render_block(N) for _ in range(n)])


# --- the keyboard widget ----------------------------------------------------------
@pytest.fixture
def keyboard(qtbot):
    kb = PianoKeyboard(low=48, octaves=2)
    kb.resize(700, 120)
    qtbot.addWidget(kb)
    events = []
    kb.note_on.connect(lambda n: events.append(("on", n)))
    kb.note_off.connect(lambda n: events.append(("off", n)))
    return kb, events


def test_note_names():
    assert [midi_to_note(n) for n in (60, 61, 69, 48)] == ["C4", "C#4", "A4", "C3"]
    assert [is_black(n) for n in (60, 61, 64, 66)] == [False, True, False, True]


def test_computer_keys_play_the_c4_octave(keyboard):
    kb, events = keyboard
    for key in (Qt.Key.Key_A, Qt.Key.Key_W, Qt.Key.Key_K):
        assert kb.key_event(key, True)
        assert kb.key_event(key, False)
    assert events == [("on", 60), ("off", 60), ("on", 61), ("off", 61), ("on", 72), ("off", 72)]
    assert not kb.key_event(Qt.Key.Key_Q, True)        # not a note key


def test_held_key_repeats_without_new_notes(keyboard):
    kb, events = keyboard
    kb.key_event(Qt.Key.Key_D, True)
    for _ in range(3):
        kb.key_event(Qt.Key.Key_D, True, auto_repeat=True)
        kb.key_event(Qt.Key.Key_D, False, auto_repeat=True)
    kb.key_event(Qt.Key.Key_D, False)
    assert events == [("on", 64), ("off", 64)]


def test_octave_change_still_stops_the_note_that_sounds(keyboard):
    kb, events = keyboard
    kb.key_event(Qt.Key.Key_A, True)
    kb.key_event(Qt.Key.Key_X, True)                   # octave up while A is held
    kb.key_event(Qt.Key.Key_A, False)
    kb.key_event(Qt.Key.Key_A, True)
    kb.key_event(Qt.Key.Key_A, False)
    kb.key_event(Qt.Key.Key_Z, True)
    kb.key_event(Qt.Key.Key_Z, True)
    kb.key_event(Qt.Key.Key_A, True)
    assert events == [("on", 60), ("off", 60), ("on", 72), ("off", 72), ("on", 48)]


def test_mouse_plays_black_keys_on_top_and_slides(keyboard, qtbot):
    kb, events = keyboard
    black = kb.key_rect(61)
    white = kb.key_rect(62)
    assert kb.note_at(black.center().x(), black.center().y()) == 61
    low = QPointF(black.center().x(), kb.height() - 5)  # under the black key: a white one
    assert kb.note_at(low.x(), low.y()) in (60, 62)
    QTest.mousePress(kb, Qt.MouseButton.LeftButton, pos=black.center().toPoint())
    QTest.mouseMove(kb, QPointF(white.center().x(), kb.height() - 5).toPoint())
    QTest.mouseRelease(kb, Qt.MouseButton.LeftButton,
                       pos=QPointF(white.center().x(), kb.height() - 5).toPoint())
    assert events == [("on", 61), ("off", 61), ("on", 62), ("off", 62)]
    assert kb.held == set()


def test_losing_focus_releases_held_notes(keyboard):
    kb, events = keyboard
    kb.key_event(Qt.Key.Key_A, True)
    kb.key_event(Qt.Key.Key_G, True)
    kb.release_all()
    assert sorted(events) == [("off", 60), ("off", 67), ("on", 60), ("on", 67)]
    assert kb.held == set()


# --- playing an instrument in the window ------------------------------------------
@pytest.fixture
def synth(window):
    """polysynth picked from the source card's menu."""
    window.source_card.actions_by_text()["polysynth"].trigger()
    return window


def test_choosing_an_instrument_makes_it_the_source(synth):
    w = synth
    assert w.session.source.kind == "instrument"
    assert isinstance(w.engine.program.source, InstrumentSource)
    assert w.engine.program.source is w.instrument
    assert not w.dock_keyboard.isHidden()
    assert w.inspecting_source                        # its parameters are shown
    assert w.inspector.currentWidget() is w.source_scroll
    assert [s.name for s in w.session.chain] == ["biquad"]  # the chain stays


def test_a_key_starts_playback_and_plays_through_the_chain(synth):
    w = synth
    assert not w.engine.running
    play(w)
    assert w.engine.running
    assert w.play_button.isChecked()
    y = blocks(w)
    ref = create("polysynth", SR)
    ref.note_on(60)
    x = np.concatenate([ref.render(N) for _ in range(4)])
    expected = w.live[0].processor.clone()
    expected.reset()
    assert np.allclose(y[:, 0], expected.process(x))   # source through the biquad
    QTest.keyRelease(w, Qt.Key.Key_A)
    blocks(w, 1)
    assert w.instrument.sounding == set()


def test_space_and_b_still_work_with_an_instrument(synth):
    w = synth
    QTest.keyClick(w, Qt.Key.Key_Space)
    assert w.engine.running
    QTest.keyClick(w, Qt.Key.Key_B)
    assert w.engine.bypass_all
    QTest.keyClick(w, Qt.Key.Key_Space)
    assert not w.engine.running


def test_changing_a_parameter_keeps_the_notes_playing(synth):
    w = synth
    play(w)
    blocks(w, 1)
    inst = w.instrument
    w.source_panel.gen_panel.editors["amp"].set_value(0.6)
    w.source_panel.gen_panel.changed.emit("amp", 0.6)
    assert w.instrument is inst and w.engine.program.source is inst
    y = blocks(w, 1)
    assert inst.instrument.p.amp == 0.6
    assert inst.sounding == {60}
    assert np.abs(y).max() > 0.05
    assert w.session.source.params == {"amp": 0.6}


def test_stopping_releases_every_note(synth):
    w = synth
    play(w, Qt.Key.Key_A)
    play(w, Qt.Key.Key_D)
    blocks(w, 1)
    w.stop()
    w.engine.render_block(N)
    assert w.instrument.sounding == set()
    assert w.keyboard.held == set()


def test_save_renders_the_notes_pattern(synth, qtbot, tmp_path):
    w = synth
    w.source_panel.duration.setValue(0.5)
    path = tmp_path / "synth.wav"
    job = w.render_to(str(path))
    qtbot.waitUntil(lambda: job not in w._jobs, timeout=10000)
    expected = w._session_copy().render(Source("instrument", "polysynth", duration=0.5).load(SR))
    assert np.allclose(read_wav(path).samples, expected.samples, atol=1e-6)


def test_offline_tools_get_the_notes_pattern(synth):
    sig = synth.offline_input()
    assert sig.n >= 2 * SR and np.abs(sig.samples).max() > 0.01


def test_back_to_a_sound_drops_the_instrument(synth):
    w = synth
    play(w)
    w.source_panel.set_generator("sine")
    assert w.instrument is None
    assert w.dock_keyboard.isHidden()
    play(w)                                       # now an ordinary key: nothing happens
    assert w.session.source.kind == "generator"


def test_instrument_at_the_base_rate_after_a_file_at_another(synth, tmp_path):
    from dspbook.core.io import write_wav
    from dspbook.core.signal import Signal

    w = synth
    path = tmp_path / "x.wav"
    write_wav(path, Signal(np.zeros(4410), 44100), "float32")
    w.source_panel.set_file(str(path))
    assert w.engine.sr == 44100
    w.source_panel.set_instrument("polysynth")
    assert w.engine.sr == SR and w.instrument.sr == SR
    assert w.engine.program.source is w.instrument


# --- MIDI ----------------------------------------------------------------------------
@pytest.mark.parametrize("message, expected", [
    ([0x90, 60, 127], (True, 60, 1.0)),
    ([0x93, 64, 64], (True, 64, 64 / 127)),          # any channel
    ([0x90, 60, 0], (False, 60, 0.0)),               # note on, velocity 0 = off
    ([0x80, 60, 40], (False, 60, 0.0)),
    ([0xB0, 1, 10], None),                           # control change
    ([0xF8], None),                                  # clock
])
def test_midi_messages(message, expected):
    assert parse(message) == expected


def test_midi_notes_play_the_instrument_and_light_the_keys(synth):
    w = synth
    w.midi_note(True, 67, 0.5)
    assert w.engine.running
    assert 67 in w.keyboard.midi_held
    blocks(w, 1)
    assert w.instrument.sounding == {67}
    w.midi_note(False, 67, 0.0)
    blocks(w, 1)
    assert w.instrument.sounding == set()
    assert w.keyboard.midi_held == set()


def test_midi_without_an_instrument_says_what_to_do(window):
    window.midi_note(True, 60, 1.0)
    assert "instrument" in window.message.text()
    assert not window.engine.running


def test_midi_menu_without_rtmidi(window, monkeypatch):
    monkeypatch.setattr(window_module, "rtmidi_module", lambda: None)
    window.fill_midi_menu()
    actions = window.midi_menu.actions()
    assert len(actions) == 1 and not actions[0].isEnabled()
    assert "python-rtmidi" in actions[0].text()


def test_midi_from_a_virtual_port(synth, qtbot):
    rtmidi = pytest.importorskip("rtmidi")
    port = f"dspbook-test-{os.getpid()}-{uuid.uuid4().hex[:6]}"   # unique: runs may overlap
    out = rtmidi.MidiOut()
    try:
        out.open_virtual_port(port)
    except Exception:
        pytest.skip("this system has no virtual MIDI ports")
    try:
        qtbot.waitUntil(lambda: any(port in p for p in midi_module.midi_ports()),
                        timeout=3000)
        w = synth
        w.fill_midi_menu()
        act = next(a for a in w.midi_menu.actions() if port in a.text())
        act.trigger()
        assert port in w.midi.port_name
        out.send_message([0x90, 62, 100])
        qtbot.waitUntil(lambda: 62 in w.keyboard.midi_held, timeout=3000)
        blocks(w, 1)
        assert w.instrument.sounding == {62}
        w.fill_midi_menu()
        assert next(a for a in w.midi_menu.actions() if port in a.text()).isChecked()
    finally:
        synth.midi.close()
        out.close_port()
        del out


# --- presets -------------------------------------------------------------------------
@pytest.fixture
def setup(window):
    """A setup with a bit of everything: values, a bypassed stage, an analyzer."""
    w = window
    w.panel.changed.emit("f0", 2500.0)
    w.add_stage("gain")
    w.panel.changed.emit("db", -4.5)
    w.add_stage("compressor")
    w.chain_editor.bypass_changed.emit(2, True)
    w.source_panel.set_generator("sine")
    w.source_panel.gen_panel.changed.emit("freq", 330.0)
    w.choose_plugin("loudness")
    return w


def test_preset_round_trip(setup, qtbot, fake_card, tmp_path):
    path = tmp_path / "p.json"
    assert setup.save_preset(str(path))
    saved = json.loads(path.read_text())
    assert [s["name"] for s in saved["chain"]] == ["biquad", "gain", "compressor"]
    assert saved["chain"][2]["bypass"] is True
    assert saved["analyzer"]["name"] == "loudness"

    other = MainWindow(plugin=None)
    qtbot.addWidget(other)
    assert other.open_preset(str(path))
    assert other.current_session().to_dict() == setup.current_session().to_dict()
    assert other.source_panel.gen_panel.values()["freq"] == 330.0
    assert other.offline.plugin_cls is get("loudness")
    assert [s.bypass for s in other.engine.program.stages] == [False, False, True]
    # the same sound comes out (once the slider ramps in `setup` have settled)
    a, b = blocks(setup, 8)[-N:], blocks(other, 8)[-N:]
    assert np.abs(a).max() > 0.01
    assert np.allclose(a, b)


def test_preset_at_another_rate(window, tmp_path):
    path = tmp_path / "p.json"
    Session(sr=44100, source=Source("demo", "impulse")).save(path)
    assert window.open_preset(str(path))
    assert window.engine.sr == 44100
    assert window.session.chain == []
    assert window.engine.program.source.sr == 44100
    assert window.selected == -1 and window.panel is None


@pytest.mark.parametrize("content, message", [
    ('{"version": 1, "chain": [{"name": "zzz"}]}', "zzz"),
    ('{"version": 1, "chain": [{"name": "time-stretch"}]}', "czasie rzeczywistym"),
    ('{"version": 1, "chain": [{"name": "gain", "params": {"db": "loud"}}]}', "db"),
    ("not json", "Expecting value"),
])
def test_bad_preset_changes_nothing(window, tmp_path, warnings_shown, content, message):
    path = tmp_path / "p.json"
    path.write_text(content)
    before = window.current_session().to_dict()
    assert not window.open_preset(str(path))
    assert message in warnings_shown[0]
    assert window.current_session().to_dict() == before


def test_copy_as_command(setup):
    text = setup.copy_command()
    assert text == "\n".join(setup.current_session().commands())
    assert QApplication.clipboard().text() == text
    assert "dspbook chain 'biquad:f0=2500 | gain:db=-4.5'" in text
    assert "dspbook analyze loudness" in text


def test_copy_as_command_with_the_audio_input(window):
    window.source_panel.set_input()
    assert window.copy_command() is None
    assert "live only" in window.message.text()


# --- plugins from a file ----------------------------------------------------------------
PLUGIN = '''
import numpy as np
from dspbook import Generator, Param, Processor, Signal, register

@register
class Scale(Processor):
    name = "test-scale"
    category = "effect"
    params = (Param("k", 2.0, "factor"),{extra_param})

    def process_block(self, block):
        return {expr}

@register
class Dc(Generator):
    name = "test-dc"
    params = (Param("level", 0.1, "level"),)

    def generate(self, duration):
        return Signal(np.full(int(duration * self.sr), {dc}), self.sr)
'''


def write_plugin(path, expr="self.p.k * block", extra_param="", dc="self.p.level"):
    path.write_text(PLUGIN.format(expr=expr, extra_param=extra_param, dc=dc))
    t = time.time() + 1 + len(expr)               # a new mtime even within one second
    os.utime(path, (t, t))


@pytest.fixture
def user_plugin(window, clean_registry, tmp_path):
    path = tmp_path / "my_plugins.py"
    write_plugin(path, extra_param='\n              Param("bias", 0.0, "offset")')
    assert window.load_plugin(str(path)) == ["test-dc", "test-scale"]
    window.choose_plugin("test-scale")
    window.choose_plugin("test-dc")
    return window, path


def test_loaded_plugins_appear_in_the_lists(user_plugin):
    w, path = user_plugin
    names = [it.text(0) for it in w.browser.items()]
    assert "test-scale" in names and "test-dc" not in names   # the picker has effects only
    assert "test-dc" in w.source_card.actions_by_text()       # a source
    assert w.source_panel.generator.findText("test-dc") >= 0
    assert str(path) in w.watcher.files()


def test_reload_takes_the_new_code_and_keeps_the_values(user_plugin):
    w, path = user_plugin
    w.select_stage(1)
    w.panel.changed.emit("k", 3.0)
    w.panel.changed.emit("bias", 0.1)
    y = blocks(w, 8)[-N:]                         # DC through the settled chain
    assert np.allclose(y, 0.3, atol=1e-3)
    write_plugin(path, expr="-self.p.k * block")    # no "bias" any more
    assert w.reload_changed_plugins() == [str(path)]
    assert w.session.chain[1].params == {"k": 3.0}  # bias dropped: the new version has none
    assert w.live[1].processor.spec().keys() == {"k"}
    assert np.allclose(blocks(w, 1), -y)
    assert "Przeładowano" in w.message.text()


def test_reload_of_the_source_generator(user_plugin):
    w, path = user_plugin
    w.source_panel.gen_panel.changed.emit("level", 0.25)
    write_plugin(path, dc="-self.p.level")
    w.reload_changed_plugins()
    assert w.session.source.params == {"level": 0.25}
    assert np.allclose(w.signal.samples, -0.25)


def test_a_broken_save_keeps_the_previous_version_playing(user_plugin):
    w, path = user_plugin
    y = blocks(w, 8)[-N:]
    path.write_text(path.read_text() + "\nthis is not python\n")
    os.utime(path, (time.time() + 100, time.time() + 100))
    assert w.reload_changed_plugins() == [str(path)]
    assert "działa poprzednia wersja" in w.message.text()
    assert "line" in w.message.text()
    assert np.allclose(blocks(w, 1), y)
    assert [s.name for s in w.session.chain] == ["biquad", "test-scale"]


def test_a_plugin_removed_from_the_file_leaves_the_chain(user_plugin):
    w, path = user_plugin
    path.write_text(PLUGIN.format(expr="block", extra_param="", dc="0.0")
                    .replace('name = "test-scale"', 'name = "test-renamed"'))
    os.utime(path, (time.time() + 200, time.time() + 200))
    w.reload_changed_plugins()
    assert [s.name for s in w.session.chain] == ["biquad"]
    assert "test-scale" in w.message.text()
    names = [it.text(0) for it in w.browser.items()]
    assert "test-renamed" in names and "test-scale" not in names


def test_unchanged_file_is_not_reloaded(user_plugin):
    w, _ = user_plugin
    stage = w.live[1]
    assert w.reload_changed_plugins() == []
    assert w.live[1] is stage


def test_saving_the_file_reloads_it(user_plugin, qtbot):
    """The file watcher, end to end."""
    w, path = user_plugin
    old = get("test-scale")
    write_plugin(path, expr="0.5 * block")
    qtbot.waitUntil(lambda: get("test-scale") is not old, timeout=5000)
    assert w.live[1].processor.__class__ is get("test-scale")


def test_plugin_files_given_at_start_are_watched(qtbot, fake_card, clean_registry, tmp_path):
    path = tmp_path / "p.py"
    write_plugin(path)
    w = MainWindow(plugin="test-scale", plugin_files=[str(path)])
    qtbot.addWidget(w)
    assert str(path) in w.watcher.files()
    assert [s.name for s in w.session.chain] == ["test-scale"]


def test_commands_name_the_plugin_file(user_plugin, monkeypatch):
    w, path = user_plugin
    cmds = w.commands()
    assert all(c.startswith(f"dspbook --plugins {path} ") for c in cmds)
    # and they run
    from dspbook.cli import main

    monkeypatch.chdir(path.parent)
    for c in cmds:
        main(shlex.split(c)[1:])
    assert read_wav(path.parent / "wynik.wav").n > 0


def test_a_file_without_plugins_says_so(window, clean_registry, tmp_path):
    path = tmp_path / "empty.py"
    path.write_text("x = 1\n")
    assert window.load_plugin(str(path)) == []
    assert "@register" in window.message.text()


def test_a_broken_file_is_reported(window, clean_registry, tmp_path, warnings_shown, monkeypatch):
    path = tmp_path / "bad.py"
    path.write_text("import no_such_module\n")
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    window.choose_plugin_file()
    assert "no_such_module" in warnings_shown[0]
    assert str(path) not in window.plugin_files


def test_stage_values_survive_a_reload(user_plugin):
    w, path = user_plugin
    st = Stage("test-scale", {"k": 4.0})
    w.session.chain[1] = st
    write_plugin(path, extra_param="")
    w.reload_changed_plugins()
    assert w.session.chain[1].params == {"k": 4.0}
