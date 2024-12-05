"""The desktop app, offscreen and without a sound card."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from dspbook.app.browser import PluginBrowser, playable, usable  # noqa: E402
from dspbook.app.params import ParamPanel  # noqa: E402
from dspbook.app.window import QUIET_BLOCKS_S as QUIET_S, MainWindow  # noqa: E402
from dspbook.cli import build_parser  # noqa: E402
from dspbook.core.engine import LiveEngine  # noqa: E402
from dspbook.core.io import read_wav, write_wav  # noqa: E402
from dspbook.core.plugin import Processor  # noqa: E402
from dspbook.core.registry import available  # noqa: E402
from dspbook.core.signal import Signal  # noqa: E402

PLAYABLE = [cls for cls in available() if playable(cls)]
PROCESSORS = [cls for cls in PLAYABLE if issubclass(cls, Processor)]


def only(window, name):
    """A chain of one processor."""
    window.clear_chain()
    window.add_stage(name)


@pytest.mark.parametrize("cls", PLAYABLE, ids=lambda c: c.name)
def test_param_panel_shows_the_defaults(qtbot, cls):
    panel = ParamPanel(cls)
    qtbot.addWidget(panel)
    assert list(panel.editors) == [p.name for p in cls.params]
    for p in cls.params:
        assert panel.editors[p.name].value() == p.default, p.name


def test_browser_lists_usable_plugins_and_filters(qtbot):
    b = PluginBrowser()
    qtbot.addWidget(b)
    names = {it.text(0) for it in b.items()}
    assert names == {cls.name for cls in available() if usable(cls)}
    assert {"time-stretch", "pitch", "biquad", "sine"} <= names
    b.search.setText("reverb")
    shown = {it.text(0) for it in b.items() if not it.isHidden()}
    assert shown == {"convolution-reverb", "fdn-reverb", "schroeder-reverb"}


def test_slider_reaches_the_live_plugin(window):
    ed = window.panel.editors["f0"]
    ed.slider.setValue(800)
    want = ed.value()
    assert want != 1000.0
    window._install()
    window.engine.render_block(256)
    assert window.stage.processor.p.f0 == want
    assert window.session.chain[0].params == {"f0": want}


def test_invalid_value_is_reported_not_applied(window):
    window.panel.editors["f0"].box.setValue(30000.0)        # above Nyquist at 48 kHz
    assert "Niepoprawne" in window.panel.error.text()
    assert "f0" not in window.session.chain[0].params
    window.panel.editors["f0"].box.setValue(2000.0)
    assert window.panel.error.isHidden()
    assert window.session.chain[0].params["f0"] == 2000.0


def test_reset_restores_defaults(window):
    window.panel.editors["q"].box.setValue(3.0)
    window.panel.reset()
    assert window.session.chain[0].params == {}
    window._install()
    window.engine.render_block(64)
    assert window.stage.processor.p.q == 0.7071


def test_playback_meters_and_ab(window, qtbot):
    window.play_button.click()
    assert window.engine.running
    assert window.play_button.text().startswith("■")
    for _ in range(20):
        window.engine.render_block(512)
    window.poll()
    assert window.output_peak > 0
    assert "−∞" not in window.level_label.text()
    window.ab_button.click()
    assert window.engine.bypass_all
    window.ab_button.click()
    assert not window.engine.bypass_all
    window.play_button.click()
    assert not window.engine.running


def test_playback_stops_after_the_sound_dies_away(window):
    only(window, "gain")
    window.loop_box.setChecked(False)
    window.play_button.click()
    src = window.engine.program.source
    blocks = len(src.samples) // 512 + int(1.0 * window.engine.sr / 512)
    for _ in range(blocks):
        window.engine.render_block(512)
        window.poll()
        if not window.engine.running:
            break
    assert not window.engine.running
    assert src.pos == 0                         # rewound for the next play


@pytest.mark.parametrize("cls", PROCESSORS, ids=lambda c: c.name)
def test_every_processor_plays_or_says_why_not(window, cls):
    only(window, cls.name)
    window._install()
    for _ in range(4):
        y = window.engine.render_block(512)
        assert y.shape == (512, window.engine.out_channels)
        assert np.all(np.isfinite(y))
    if not window.engine.program.stages:        # e.g. echo-canceller needs two channels
        assert cls.name in window.message.text()


def test_views_update_from_the_scope(window):
    window._install()
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)
        window.engine.render_block(512)
        window.poll()
    window.update_response()
    x, y = window.response.curve.getData()
    assert len(x) > 100 and np.all(np.isfinite(y))


def test_generator_becomes_the_source(window):
    window.choose_plugin("sine")
    assert window.session.source.kind == "generator"
    assert window.session.source.name == "sine"
    panel = window.source_panel.gen_panel
    name = next(n for n in panel.editors if n.startswith("freq"))
    panel.editors[name].box.setValue(1000.0)
    assert window.session.source.params[name] == 1000.0
    x = window.signal.samples
    zero_crossings = np.sum(np.diff(np.signbit(x[:4800])))
    assert abs(zero_crossings - 200) <= 2      # 1000 Hz over 0.1 s


def test_wav_at_another_rate_rebuilds_the_engine(window, tmp_path):
    path = tmp_path / "a.wav"
    write_wav(path, Signal(0.1 * np.ones(4410), 44100))
    window.source_panel.set_file(str(path))
    assert window.engine.sr == 44100
    assert window.stage.processor.sr == 44100
    window._install()
    window.engine.render_block(128)
    window.source_panel._kind_changed(0)        # back to a demo sound at 48 kHz
    assert window.engine.sr == 48000


def test_save_renders_the_tail(window, qtbot, tmp_path):
    only(window, "fdn-reverb")
    path = tmp_path / "out.wav"
    job = window.render_to(str(path))
    qtbot.waitUntil(lambda: job not in window._jobs, timeout=20000)
    out = read_wav(path)
    assert out.sr == window.signal.sr
    assert out.n > window.signal.n              # the reverb tail is kept


def test_cli_has_the_app_command():
    args = build_parser().parse_args(["app", "--block", "256", "--plugin", "echo"])
    assert args.block == 256 and args.plugin == "echo"


# --- regressions from the review ------------------------------------------------

@pytest.fixture
def no_dialogs(monkeypatch):
    """Record warnings instead of opening a modal dialog (which would block)."""
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    return shown


def test_stage_comes_back_after_a_rate_change_makes_it_invalid(window, tmp_path):
    window.panel.editors["f0"].box.setValue(20000.0)
    assert window.stage is not None
    path = tmp_path / "low.wav"
    write_wav(path, Signal(0.1 * np.ones(2205), 22050))
    window.source_panel.set_file(str(path))       # 20 kHz is above the new Nyquist
    assert window.engine.sr == 22050
    assert window.stage is None
    assert "Niepoprawne" in window.panel.error.text()
    assert not window.panel.error.isHidden()
    window.panel.editors["f0"].box.setValue(2000.0)
    assert window.stage is not None
    assert window.stage.processor.sr == 22050
    assert window.stage.processor.p.f0 == 2000.0
    assert window.session.chain[0].params == {"f0": 2000.0}
    assert window.panel.error.isHidden()
    assert window.engine.program.stages == (window.stage,)


def test_rejected_value_is_put_back_in_the_editor(window):
    only(window, "phaser")
    window.panel.editors["fmax"].box.setValue(3000.0)
    window.panel.editors["fmin"].box.setValue(5000.0)     # above fmax: refused
    assert "Niepoprawne" in window.panel.error.text()
    assert window.panel.editors["fmin"].value() == window.stage.processor._requested_values()["fmin"]
    assert "fmin" not in window.session.chain[0].params


def test_defaults_are_applied_together(window):
    only(window, "phaser")
    window.panel.editors["fmin"].box.setValue(100.0)
    window.panel.editors["fmax"].box.setValue(150.0)
    assert window.session.chain[0].params == {"fmin": 100.0, "fmax": 150.0}
    # One at a time, the default fmin (above 150) would be refused against fmax.
    window.panel.reset()
    assert window.session.chain[0].params == {}
    assert window.panel.error.isHidden()
    defaults = {p.name: p.default for p in window.stage.processor.params}
    window._install()
    window.engine.render_block(64)
    assert window.stage.processor.param_values() == defaults
    assert window.panel.values() == defaults


def test_generator_reset_clears_its_values(window):
    window.choose_plugin("sine")
    panel = window.source_panel.gen_panel
    name = next(n for n in panel.editors if n.startswith("freq"))
    panel.editors[name].box.setValue(1000.0)
    panel.reset()
    assert window.session.source.params == {}


@pytest.mark.parametrize("change", ["block", "rate"])
def test_failed_restart_shows_stopped(window, monkeypatch, no_dialogs, tmp_path, change):
    window.play_button.click()
    assert window.engine.running

    def refuse(self, device=None, in_channels=None):
        self._stream = None                        # start() closes the old stream first
        raise RuntimeError("device refused")

    monkeypatch.setattr(LiveEngine, "start", refuse)
    if change == "block":
        window.block_box.setCurrentIndex(0)
    else:
        path = tmp_path / "b.wav"
        write_wav(path, Signal(0.1 * np.ones(4410), 44100))
        window.source_panel.set_file(str(path))
    assert no_dialogs                              # the user is told
    assert not window.play_button.isChecked()
    assert window.play_button.text().startswith("▶")
    assert not window.timer.isActive()


def test_space_and_b_leave_focused_widgets_alone(window, qtbot):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.keyClick(window, Qt.Key.Key_Space)       # the window itself: play
    assert window.engine.running
    QTest.keyClick(window, Qt.Key.Key_Space)
    assert not window.engine.running
    looping = window.loop_box.isChecked()
    QTest.keyClick(window.loop_box, Qt.Key.Key_Space)
    assert window.loop_box.isChecked() != looping  # the checkbox got it
    assert not window.engine.running
    QTest.keyClick(window.chain_editor.list, Qt.Key.Key_B)
    assert not window.engine.bypass_all            # type-ahead in the list
    QTest.keyClick(window.browser.search, Qt.Key.Key_B)
    assert window.browser.search.text() == "b"
    assert not window.engine.bypass_all
    QTest.keyClick(window, Qt.Key.Key_B)
    assert window.engine.bypass_all


def test_block_size_outside_the_list_is_kept(qtbot, fake_card, tmp_path):
    w = MainWindow(block_size=300)
    qtbot.addWidget(w)
    assert w.block_box.currentData() == 300 == w.engine.block_size
    path = tmp_path / "c.wav"
    write_wav(path, Signal(0.1 * np.ones(4410), 44100))
    w.source_panel.set_file(str(path))             # rebuilds the engine
    assert w.engine.block_size == 300


def test_unknown_plugin_is_a_one_line_error():
    from dspbook.app import main

    with pytest.raises(SystemExit) as e:
        main(["--plugin", "nope"])
    assert str(e.value).startswith("error:") and "nope" in str(e.value)


def test_a_file_that_fails_to_load_is_not_shown_as_the_source(window, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav file")
    before = window.session.source
    window.source_panel.set_file(str(bad))
    assert "Nie da się" in window.message.text()
    assert window.source_panel.source is before
    assert window.source_panel.kind.currentData() == before.kind
    assert window.source_panel.demo.currentText() == before.name


def test_loop_after_the_end_starts_again(window):
    only(window, "gain")
    window.loop_box.setChecked(False)
    window.play_button.click()
    src = window.engine.program.source
    for _ in range(len(src.samples) // 512 + 2):
        window.engine.render_block(512)
    assert src.finished
    window.loop_box.setChecked(True)
    assert not src.finished and src.loop
    for _ in range(int(QUIET_S * window.engine.sr / 512) + 4):
        window.engine.render_block(512)
        window.poll()
    assert window.engine.running                   # a loop never stops by itself
