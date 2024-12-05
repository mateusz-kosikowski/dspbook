"""The desktop app, milestone 3: chains, audio input, devices, latency,
offline tools and the filter views. Offscreen, without a sound card."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QModelIndex, Qt  # noqa: E402

from dspbook.app.browser import PluginBrowser  # noqa: E402
from dspbook.app.devices import AudioSettings, Device, DeviceDialog  # noqa: E402
from dspbook.app.filters import (  # noqa: E402
    MAX_ROOTS, cascade_group_delay, chain_impulse_response, poles_zeros, sections,
)
from dspbook.app.window import EMPTY_CHAIN, card_latency  # noqa: E402
from dspbook.core.engine import InputSource  # noqa: E402
from dspbook.core.registry import create  # noqa: E402
from dspbook.core.signal import Signal  # noqa: E402
from dspbook.dsp import iir  # noqa: E402
from dspbook.dsp.response import freq_response  # noqa: E402
from dspbook.interactive.session import Session, Stage  # noqa: E402
from dspbook.plugins.analysis import measure_response  # noqa: E402

SR = 48000


def play_through(window, blocks: int, block: int = 512) -> np.ndarray:
    """The engine's output for ``blocks`` blocks, first channel."""
    return np.concatenate([window.engine.render_block(block)[:, 0] for _ in range(blocks)])


def chain_of(window, *names):
    window.clear_chain()
    for name in names:
        window.add_stage(name)


# --- filter analysis (no Qt) ------------------------------------------------------
def test_biquad_sections_are_its_coefficients_and_match_the_measurement():
    p = create("biquad", SR, kind="peak", f0=1500.0, q=2.0, gain_db=9.0)
    secs = sections(p)
    b, a = iir.rbj_biquad("peak", 1500.0, SR, 2.0, 9.0)
    assert len(secs) == 1
    np.testing.assert_allclose(secs[0][0], b)
    np.testing.assert_allclose(secs[0][1], a)
    _, f, H = measure_response(p, 8192)
    _, Hc = freq_response(b, a, 4096, SR)
    np.testing.assert_allclose(np.abs(H[:4096]), np.abs(Hc), atol=1e-6)


def test_butterworth_poles_are_inside_the_unit_circle():
    p = create("butterworth", SR, order=6, cutoff=2000.0)
    z, poles = poles_zeros(sections(p))
    assert len(poles) == 6
    assert np.all(np.abs(poles) < 1)


def test_linear_phase_fir_has_constant_group_delay():
    p = create("fir", SR)
    secs = sections(p)
    f, tau = cascade_group_delay(secs, 1024, SR)
    passband = f < 0.5 * p.p.cutoff
    np.testing.assert_allclose(tau[passband], (len(secs[0][0]) - 1) / 2, atol=1e-6)
    assert p.latency() == (len(secs[0][0]) - 1) // 2


@pytest.mark.parametrize("name", ["convolution-reverb", "compressor", "chorus", "gain"])
def test_effects_have_no_sections(name):
    assert sections(create(name, SR)) is None


def test_long_fir_gets_no_roots():
    assert poles_zeros([(np.ones(MAX_ROOTS + 1), np.array([1.0]))]) is None
    z, p = poles_zeros([(np.ones(4), np.array([1.0]))])
    assert len(z) == 3


def test_chain_impulse_response_is_the_convolution_of_the_stages():
    a = create("biquad", SR, f0=500.0)
    b = create("biquad", SR, kind="highpass", f0=3000.0)
    n = 4096
    ha = chain_impulse_response([a.clone()], n)
    hb = chain_impulse_response([b.clone()], n)
    hab = chain_impulse_response([a.clone(), b.clone()], n)
    np.testing.assert_allclose(hab, np.convolve(ha, hb)[:n], atol=1e-12)


def test_card_latency_sums_a_duplex_stream():
    assert card_latency(None) == 0.0
    assert card_latency(0.01) == 0.01
    assert card_latency((0.005, 0.01)) == pytest.approx(0.015)


# --- the chain -------------------------------------------------------------------------
def test_live_chain_equals_the_offline_render(window):
    chain_of(window, "biquad", "echo", "gain")
    window.loop_box.setChecked(False)
    window._install()
    sig = window.signal
    n = 30 * 512
    live = play_through(window, 30)
    off = window._session_copy().render(sig).samples
    off = off[:, 0] if off.ndim == 2 else off
    np.testing.assert_allclose(live, np.clip(off[:n], -1, 1), atol=1e-9)


def test_add_select_and_edit_the_right_stage(window):
    chain_of(window, "biquad", "gain")
    assert [s.name for s in window.session.chain] == ["biquad", "gain"]
    assert window.selected == 1
    assert window.panel.plugin_cls.name == "gain"
    window.chain_editor.list.setCurrentRow(0)
    assert window.selected == 0
    assert window.panel.plugin_cls.name == "biquad"
    window.panel.editors["f0"].box.setValue(500.0)
    assert window.session.chain[0].params == {"f0": 500.0}
    assert window.session.chain[1].params == {}
    window.engine.render_block(64)
    assert window.live[0].processor.p.f0 == 500.0
    assert window.engine.program.stages == tuple(window.live)


def test_move_reorders_the_session_and_the_engine(window):
    chain_of(window, "biquad", "echo", "gain")
    window.move_stage(2, 0)
    assert [s.name for s in window.session.chain] == ["gain", "biquad", "echo"]
    assert [st.name for st in window.engine.program.stages] == ["gain", "biquad", "echo"]
    assert window.selected == 0
    assert window.chain_editor.list.item(0).text().startswith("1. gain")
    window.chain_editor.list.setCurrentRow(1)
    window.chain_editor.down.click()
    assert [s.name for s in window.session.chain] == ["gain", "echo", "biquad"]


def test_dragging_a_row_moves_the_stage(window, qtbot):
    chain_of(window, "biquad", "echo", "gain")
    model = window.chain_editor.list.model()
    model.moveRow(QModelIndex(), 0, QModelIndex(), 3)     # first row to the end
    qtbot.waitUntil(lambda: [s.name for s in window.session.chain] == ["echo", "gain", "biquad"])
    assert [st.name for st in window.engine.program.stages] == ["echo", "gain", "biquad"]


def test_remove_and_clear(window):
    chain_of(window, "biquad", "echo")
    window.chain_editor.list.setCurrentRow(0)
    window.chain_editor.remove.click()
    assert [s.name for s in window.session.chain] == ["echo"]
    assert [st.name for st in window.engine.program.stages] == ["echo"]
    window.chain_editor.clear.click()
    assert window.session.chain == [] and window.live == []
    assert window.engine.program.stages == ()
    assert window.panel is None
    assert window.empty_label.text() == EMPTY_CHAIN


def test_bypassing_a_stage_skips_it_live_and_offline(window):
    chain_of(window, "gain", "biquad")
    window.select_stage(0)
    window.panel.editors["db"].box.setValue(-12.0)
    item = window.chain_editor.list.item(0)
    item.setCheckState(Qt.CheckState.Unchecked)            # the user unticks "gain"
    assert window.session.chain[0].bypass
    assert window.live[0].bypass
    window.loop_box.setChecked(False)
    window._install()
    live = play_through(window, 10)
    # without the gain stage: the biquad alone
    alone = Session(sr=SR, chain=[Stage("biquad")]).render(window.signal).samples
    alone = alone[:, 0] if alone.ndim == 2 else alone
    np.testing.assert_allclose(live, alone[:len(live)], atol=1e-9)
    assert window._session_copy().chain[0].bypass


def test_a_stage_that_cannot_run_is_left_out_and_marked(window):
    chain_of(window, "gain", "echo-canceller", "biquad")    # echo-canceller needs 2 channels
    assert window.signal.channels == 1
    assert [st.name for st in window.engine.program.stages] == ["gain", "biquad"]
    assert window.run_errors[1] and "kan." in window.run_errors[1]
    item = window.chain_editor.list.item(1)
    assert "⚠" in item.text() and item.toolTip() == window.run_errors[1]
    window.select_stage(1)
    assert not window.panel.error.isHidden()
    assert "echo-canceller" in window.message.text()


def test_stage_loads_show_while_playing(window):
    chain_of(window, "biquad", "gain")
    window.set_stage_bypass(1, True)
    window.play_button.click()
    for _ in range(20):
        window.engine.render_block(512)
    loads = window.stage_loads()
    assert loads[0] is not None and loads[0] >= 0
    assert loads[1] is None                                 # bypassed
    window.poll()
    assert "%" in window.chain_editor.list.item(0).text()
    window.play_button.click()
    assert window.stage_loads() == [None, None]


def test_rate_change_rebuilds_every_stage(window, tmp_path):
    from dspbook.core.io import write_wav

    chain_of(window, "biquad", "echo")
    path = tmp_path / "a.wav"
    write_wav(path, Signal(0.1 * np.ones(4410), 44100))
    window.source_panel.set_file(str(path))
    assert window.engine.sr == 44100
    assert all(live.processor.sr == 44100 for live in window.live)
    assert [st.name for st in window.engine.program.stages] == ["biquad", "echo"]


# --- latency, input, devices -----------------------------------------------------------
def test_latency_counts_the_card_and_the_plugins(window):
    chain_of(window, "fir", "gain")
    lat = window.live[0].latency()
    assert lat > 0
    assert window.latency_seconds() == (0.0, lat / SR)
    window.play_button.click()
    window.engine.latency = (0.004, 0.006)
    card, plugins = window.latency_seconds()
    assert card == pytest.approx(0.010) and plugins == pytest.approx(lat / SR)
    window.poll()
    assert "11,0 ms" in window.latency_label.text()           # card + plugins
    assert "Karta 10,0" in window.latency_label.toolTip()
    window.set_stage_bypass(0, True)                        # a bypassed stage adds no delay
    assert window.latency_seconds()[1] == 0.0


def test_audio_input_source_goes_through_the_chain(window):
    chain_of(window, "gain")
    window.panel.editors["db"].box.setValue(-6.0)
    window.source_panel.kind.setCurrentIndex(window.source_panel.kind.findData("input"))
    assert window.session.source.kind == "input"
    assert window.signal is None
    src = window.engine.program.source
    assert isinstance(src, InputSource) and src.channels == 1
    x = np.full((512, 1), 0.5)
    for _ in range(10):                                     # past the gain ramp
        y = window.engine.render_block(512, x)
    np.testing.assert_allclose(y[:, 0], 0.5 * 10 ** (-6 / 20), rtol=1e-9)
    with pytest.raises(ValueError, match="na żywo"):
        window.offline_input()
    window.save_wav()                                       # explains instead of a dialog
    assert "Wejścia na żywo" in window.message.text()


def test_input_uses_the_chosen_devices_and_channels(window, monkeypatch):
    calls = []
    real_start = type(window.engine).start

    def start(self, device=None, in_channels=None):
        calls.append((device, in_channels))
        real_start(self, device, in_channels)

    monkeypatch.setattr(type(window.engine), "start", start)
    window.set_audio(AudioSettings(input=3, output=1, in_channels=2))
    window.source_panel.set_input()
    assert window.engine.program.source.channels == 2
    window.play_button.click()
    assert calls[-1] == ((3, 1), 2)
    window.source_panel.kind.setCurrentIndex(0)            # back to a demo sound: output only
    window.play_button.click()
    window.play_button.click()
    assert calls[-1] == (1, None)


def test_changing_devices_while_playing_reopens_the_stream(window, monkeypatch):
    calls = []
    real_start = type(window.engine).start
    monkeypatch.setattr(type(window.engine), "start",
                        lambda self, device=None, in_channels=None:
                        (calls.append(device), real_start(self, device, in_channels)))
    window.play_button.click()
    window.set_audio(AudioSettings(output=7))
    assert calls[-1] == 7 and window.engine.running


def test_audio_settings_device_argument():
    assert AudioSettings().device(True) is None
    assert AudioSettings(output=2).device(False) == 2
    assert AudioSettings(input=1, output=2).device(True) == (1, 2)
    assert AudioSettings(input=1, output=2).device(False) == 2


def test_device_dialog_lists_and_returns_choices(qtbot):
    devices = [Device(0, "Mic", 1, 0), Device(1, "Speakers", 0, 2), Device(2, "Interface", 2, 2)]
    d = DeviceDialog(AudioSettings(output=2), devices)
    qtbot.addWidget(d)
    outs = [d.output.itemText(i) for i in range(d.output.count())]
    ins = [d.input.itemText(i) for i in range(d.input.count())]
    assert len(outs) == 3 and "Mic" not in " ".join(outs)
    assert len(ins) == 3 and "Speakers" not in " ".join(ins)
    assert d.settings() == AudioSettings(None, 2, 1)
    d.input.setCurrentIndex(d.input.findData(0))
    d.channels.setValue(2)
    assert d.settings() == AudioSettings(0, 2, 2)


# --- offline tools -------------------------------------------------------------------------
def run_tool(window, qtbot, name, **params):
    window.choose_plugin(name)
    assert window.offline_window.isVisible()           # a window of its own
    for key, value in params.items():
        window.offline.panel.editors[key].set_value(value)
    job = window.offline.run()
    assert job is not None
    qtbot.waitUntil(lambda: not window.offline.running, timeout=30000)
    return window.offline


def test_analyzer_runs_in_the_background_and_shows_its_result(window, qtbot):
    chain_of(window, "gain")
    off = run_tool(window, qtbot, "spectrum")
    assert isinstance(off.result, dict)
    assert off.text.toPlainText().strip()
    assert off.figure.axes                                  # the analyzer's own plot
    assert off.status.text() == "Gotowe."
    assert not off.save_button.isVisible()


def test_analyzer_sees_the_source_through_the_chain(window, qtbot):
    chain_of(window, "gain")
    window.panel.editors["db"].box.setValue(-20.0)
    off = run_tool(window, qtbot, "levels")
    want = create("levels", SR).analyze(window.offline_input())
    assert off.result == pytest.approx(want)
    dry = create("levels", SR).analyze(window.signal)
    assert off.result != pytest.approx(dry)


def test_transform_result_can_become_the_source(window, qtbot):
    window.clear_chain()
    off = run_tool(window, qtbot, "time-stretch", rate=0.5)
    out = off.result
    assert isinstance(out, Signal)
    assert out.duration == pytest.approx(2 * window.signal.duration, rel=0.05)
    assert off.save_button.isEnabled() and off.source_button.isEnabled()
    off.source_button.click()
    assert window.session.source.kind == "file"
    np.testing.assert_allclose(window.signal.samples, out.samples.astype(np.float32), atol=1e-7)


def test_cancel_discards_the_result(window, qtbot):
    off = window.offline
    window.choose_plugin("time-stretch")
    job = off.run()
    off.cancel()
    assert not off.running and off.status.text() == "Przerwano."
    assert off.run_button.isEnabled()
    qtbot.waitUntil(lambda: not off._alive, timeout=30000)  # the abandoned job has finished
    assert off.result is None
    assert off.status.text() == "Przerwano."
    assert job is not None


@pytest.fixture
def broken_tool():
    """A transform that refuses odd ``n`` and fails while running for n = 2."""
    from dspbook.core.plugin import Param, Transform
    from dspbook.core.registry import register, unregister

    @register
    class Broken(Transform):
        name = "test-broken"
        category = "transform"
        params = (Param("n", 0, "a number", min=0, max=10),)

        def validate(self, p):
            if p.n % 2:
                raise ValueError("n must be even")

        def apply(self, signal):
            raise RuntimeError("it broke")

    yield Broken
    unregister("test-broken")


def test_invalid_tool_parameters_do_not_start(window, broken_tool):
    window.choose_plugin("test-broken")
    window.offline.panel.editors["n"].set_value(3)
    assert window.offline.run() is None
    assert "Nie da się uruchomić" in window.offline.status.text()
    assert "n must be even" in window.offline.status.text()
    assert not window.offline.running


def test_a_failing_tool_reports_the_error(window, qtbot, broken_tool):
    window.choose_plugin("test-broken")
    window.offline.panel.editors["n"].set_value(2)
    assert window.offline.run() is not None
    qtbot.waitUntil(lambda: not window.offline.running, timeout=30000)
    assert window.offline.status.text() == "Błąd: it broke"
    assert window.offline.result is None
    assert window.offline.run_button.isEnabled()


def test_offline_tools_refuse_the_live_input(window):
    window.source_panel.set_input()
    window.choose_plugin("levels")
    assert window.offline.run() is None
    assert "na żywo" in window.offline.status.text()


# --- the response view ---------------------------------------------------------------------
def test_response_view_shows_poles_zeros_and_group_delay_for_a_filter(window):
    chain_of(window, "biquad", "gain")
    window.select_stage(0)
    window.update_response()
    r = window.response
    px, py = r.poles_item.getData()
    zx, zy = r.zeros_item.getData()
    assert len(px) == 2 and len(zx) == 2
    assert np.all(np.hypot(px, py) < 1)
    assert len(r.delay_curve.getData()[0]) > 100
    assert len(r.chain_curve.getData()[0]) > 100           # the chain of two
    assert r.zplane.isEnabled()


def test_response_view_for_an_effect_has_magnitude_only(window):
    chain_of(window, "compressor")
    window.update_response()
    r = window.response
    assert len(r.curve.getData()[0]) > 100
    assert len(r.poles_item.getData()[0]) == 0
    assert not r.zplane.isEnabled()
    assert r.NO_COEFFS in r.note.text()


def test_response_of_a_convolution_reverb_is_quick(window):
    chain_of(window, "convolution-reverb")
    window.update_response()                                # used to factor an 86 400-tap "FIR"
    assert not window.response.zplane.isEnabled()


# --- the browser ------------------------------------------------------------------------------
def test_browser_uses_a_plugin_on_activation_only(qtbot):
    b = PluginBrowser()
    qtbot.addWidget(b)
    got = []
    b.chosen.connect(got.append)
    b.select("echo")
    assert got == []                                        # selecting only describes it
    assert "echo" in b.info.text()
    assert b.use_button.text() == "Dodaj do łańcucha"
    b.use_button.click()
    assert got == ["echo"]
    b.select("pitch")
    assert b.use_button.text() == "Otwórz analizę"
    b.tree.itemActivated.emit(b.tree.currentItem(), 0)
    assert got == ["echo", "pitch"]
