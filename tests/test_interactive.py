"""The shared layer of the interactive front ends: controls, sessions, live engine."""

import json
import shlex
import sys
import types

import numpy as np
import pytest

from dspbook import Param, available, create, read_wav
from dspbook.cli import main as cli_main
from dspbook.core.engine import SCOPE_SAMPLES, BufferSource, InputSource, LiveEngine, LiveStage
from dspbook.core.signal import Signal
from dspbook.interactive import Control, controls_for
from dspbook.interactive.controls import SLIDER_STEPS
from dspbook.interactive.session import Session, Source, Stage

SR = 48000
PARAMS = [(c, p) for c in available() for p in c.params]
IDS = [f"{c.name}.{p.name}" for c, p in PARAMS]


@pytest.mark.parametrize("cls,param", PARAMS, ids=IDS)
def test_every_control_value_is_accepted_by_the_param(cls, param):
    c = Control.from_param(param, SR)
    if c.kind == "slider":
        assert c.lo < c.hi
        values = [c.from_position(k) for k in (0, 1, SLIDER_STEPS // 2, SLIDER_STEPS - 1, SLIDER_STEPS)]
    elif c.kind == "choice":
        values = list(c.options)
    elif c.kind == "switch":
        values = [True, False]
    elif c.kind == "number":
        values = [v for v in (c.lo, c.hi) if v is not None] or [param.default]
        values = [int(v) for v in values]
    else:
        values = [param.default]
    for v in values:
        assert param.coerce(v) == v


@pytest.mark.parametrize("cls,param", PARAMS, ids=IDS)
def test_slider_positions_round_trip(cls, param):
    c = Control.from_param(param, SR)
    if c.kind != "slider":
        pytest.skip("not a slider")
    for k in range(0, SLIDER_STEPS + 1, 37):
        v = c.from_position(k)
        assert c.from_position(c.to_position(v)) == pytest.approx(v, rel=1e-2, abs=c.step or 0)
    # the default is reachable: at most one step (or 1 %) away
    d = c.from_position(c.to_position(param.default))
    if c.lo <= param.default <= c.hi:
        assert d == pytest.approx(param.default, rel=1e-2, abs=c.step or 0)


def test_controls_cover_every_parameter():
    for cls in available():
        assert [c.name for c in controls_for(cls, SR)] == [p.name for p in cls.params]


@pytest.mark.parametrize("plugin,name,kind,scale", [
    ("biquad", "f0", "slider", "log"),        # frequency: 20 Hz .. below Nyquist
    ("biquad", "q", "slider", "log"),         # 0.05 .. 100
    ("biquad", "gain_db", "slider", "lin"),
    ("biquad", "kind", "choice", "lin"),
    ("compressor", "ratio", "slider", "log"),
    ("compressor", "attack_ms", "slider", "log"),  # min 0: slider from 0.1 ms
    ("chorus", "rate", "slider", "log"),      # LFO: 0.01 .. 10 Hz
    ("quantizer", "bits", "slider", "lin"),   # small integer range
    ("quantizer", "seed", "number", "lin"),   # no useful range
    ("fir", "numtaps", "number", "lin"),      # integer range too wide for a slider
    ("spectrogram", "n_fft", "choice", "lin"),  # powers of two
    ("resample", "target_sr", "number", "lin"),
    ("echo-canceller", "adapt", "switch", "lin"),
    ("chord", "notes", "text", "lin"),
])
def test_control_kinds(plugin, name, kind, scale):
    cls = next(c for c in available() if c.name == plugin)
    c = Control.from_param(cls.spec()[name], SR)
    assert (c.kind, c.scale) == (kind, scale)


def test_frequency_slider_stops_below_nyquist():
    c = Control.from_param(Param("f0", 1000.0, unit="Hz", min=0.0), 8000)
    assert c.hi < 4000 and c.lo == 20.0


def test_resample_target_rate_reaches_192k():
    cls = next(c for c in available() if c.name == "resample")
    c = Control.from_param(cls.spec()["target_sr"], SR)
    assert c.hi == 192000


def test_powers_of_two_respect_bounds():
    c = Control.from_param(Param("n_fft", 1024, min=100, max=5000))
    assert c.options == (128, 256, 512, 1024, 2048, 4096)


def _slider_ok(c, default):
    """A usable slider: a non-empty range that holds the default (a log slider
    cannot hold 0 or less; such a default is typed into the number box)."""
    assert c.lo < c.hi
    if c.scale == "log" and default <= 0:
        return
    assert c.lo <= default <= c.hi
    c.from_position(c.to_position(default))


@pytest.mark.parametrize("cls,param", PARAMS, ids=IDS)
def test_every_slider_range_holds_its_default(cls, param):
    c = Control.from_param(param, SR)
    if c.kind == "slider":
        _slider_ok(c, param.default)
    elif c.kind == "choice":
        assert param.default in c.options


@pytest.mark.parametrize("param", [
    Param("gain_db", 0.0, unit="dB"),               # float, default 0, no bounds
    Param("x", 0.0),
    Param("x", 0.0, min=0.0),
    Param("x", 0.0, max=0.0),
    Param("offset", 0.0, unit="ms"),
    Param("thr", -20.0, unit="dB", max=0.0),        # default below a max of 0
    Param("x", -50.0, max=10.0),
    Param("x", 3.0, min=2.0),
    Param("x", -3.0),
    Param("f", 0.0, unit="Hz", min=0.0),
], ids=repr)
def test_sliders_for_unusual_params(param):
    c = Control.from_param(param, SR)
    assert c.kind == "slider"
    _slider_ok(c, param.default)
    for k in (0, SLIDER_STEPS // 2, SLIDER_STEPS):
        assert param.coerce(c.from_position(k)) == c.from_position(k)


def test_float_default_zero_unbounded_is_symmetric():
    c = Control.from_param(Param("gain_db", 0.0, unit="dB"))
    assert c.lo == -c.hi and c.hi >= 12
    c = Control.from_param(Param("x", 0.0))
    assert (c.lo, c.hi) == (-1.0, 1.0)


def test_powers_of_two_include_a_small_default():
    c = Control.from_param(Param("block", 8))
    assert c.options[0] == 8 and 8 in c.options


def test_typed_values_clamp_to_hard_bounds_only():
    c = Control.from_param(Param("t", 5.0, unit="ms", min=0.0, max=1000.0))
    assert c.lo == 0.1                     # slider starts above 0 (log)
    assert c.clamp(0.0) == 0.0             # but 0 can be typed
    assert c.clamp(2000.0) == 1000.0


# --- Session -----------------------------------------------------------------


def _session():
    s = Session(sr=SR, source=Source("generator", "fm", {"freq": 330.0, "index": 3.0}, 0.5))
    s.add("biquad", kind="peak", f0=1200.0, gain_db=6.0)
    s.add("compressor", ratio=3.0)
    s.add("gain", db=-3.0).bypass = True
    s.analyzer = Stage("levels")
    return s


def test_session_json_round_trip(tmp_path):
    s = _session()
    s.save(tmp_path / "p.json")
    back = Session.load(tmp_path / "p.json")
    assert back.to_dict() == s.to_dict()
    # defaults are not stored; bypass is
    d = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert d["chain"][0]["params"] == {"kind": "peak", "f0": 1200.0, "gain_db": 6.0}
    assert d["chain"][2]["bypass"] is True


def test_session_rejects_bad_presets():
    with pytest.raises(ValueError):
        Session.from_dict({"version": 99})
    with pytest.raises(ValueError):
        Session.from_dict({"version": 1, "chain": [{"name": "biquad", "params": {"f0": -1}}]})
    with pytest.raises(ValueError):
        Session().add("sine")                    # a generator is not a chain stage


def test_session_render_matches_the_plugins():
    s = _session()
    src = s.source.load(SR)
    y = src
    for name, params in (("biquad", dict(kind="peak", f0=1200.0, gain_db=6.0)),
                         ("compressor", dict(ratio=3.0))):
        y = create(name, SR, **params).apply(y)
    np.testing.assert_allclose(s.render().samples, y.samples)


def test_session_commands_reproduce_the_render(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = _session()
    cmds = s.commands("wynik.wav")
    assert cmds[-1].startswith("dspbook analyze levels")
    for cmd in cmds[:-1]:
        argv = shlex.split(cmd)
        assert argv[0] == "dspbook"
        cli_main(argv[1:])
    got = read_wav(tmp_path / "wynik.wav").samples
    # The commands write 32-bit float files: only float32 rounding remains.
    np.testing.assert_allclose(got, s.render().samples, atol=1e-6)


def test_session_commands_keep_samples_beyond_full_scale(tmp_path, monkeypatch):
    # A sine at 0.9 raised by 6 dB peaks at about 1.8: int16 files would clip it.
    monkeypatch.chdir(tmp_path)
    s = Session(sr=SR, source=Source("generator", "sine", {"amp": 0.9}, 0.2))
    s.add("gain", db=6.0)
    for cmd in s.commands("wynik.wav"):
        assert "--subtype float32" in cmd or not cmd.startswith(("dspbook gen", "dspbook chain"))
        cli_main(shlex.split(cmd)[1:])
    want = s.render().samples
    assert np.max(np.abs(want)) > 1.5
    np.testing.assert_allclose(read_wav(tmp_path / "wynik.wav").samples, want, atol=1e-6)


def test_session_commands_for_a_demo_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = Session(sr=SR, source=Source("demo", "sine-440"))
    s.add("gain", db=-6.0)
    for cmd in s.commands():
        cli_main(shlex.split(cmd)[1:])
    assert read_wav(tmp_path / "wynik.wav").n == SR * 2


def test_spec_refuses_values_it_cannot_express():
    st = Stage("convolution-reverb")
    st.set("ir", "a,b.wav")
    with pytest.raises(ValueError):
        st.spec_text()


# --- LiveEngine ----------------------------------------------------------------

def _noise(n=4000, channels=1, amp=0.1, seed=0):
    x = amp * np.random.default_rng(seed).standard_normal((n, channels))
    return Signal(x[:, 0] if channels == 1 else x, SR)


def _run(engine, n, block):
    out = []
    while sum(len(b) for b in out) < n:
        out.append(engine.render_block(min(block, n - sum(len(b) for b in out))))
    return np.concatenate(out)


@pytest.mark.parametrize("block", [1, 64, 333, 4096])
def test_engine_output_matches_offline_apply(block):
    sig = _noise()
    specs = [("biquad", dict(kind="peak", f0=2000.0, gain_db=6.0)),
             ("compressor", dict(threshold_db=-30.0, ratio=4.0)),
             ("echo", dict(delay=0.01, feedback=0.5))]
    eng = LiveEngine(SR, block, out_channels=1)
    eng.configure(BufferSource(sig, loop=False), [LiveStage(create(n, SR, **p)) for n, p in specs])
    got = _run(eng, sig.n, block)[:, 0]
    want = sig
    for n, p in specs:
        want = create(n, SR, **p).apply(want, block_size=block)
    np.testing.assert_allclose(got, want.samples[:sig.n], atol=1e-12)


def test_engine_mono_source_through_pan_gives_stereo():
    eng = LiveEngine(SR, 256, out_channels=2)
    prog = eng.configure(BufferSource(_noise()), [LiveStage(create("pan", SR, pan=1.0))])
    assert prog.out_channels == 2
    y = eng.render_block(256)
    assert y.shape == (256, 2) and np.allclose(y[:, 0], 0.0) and np.any(y[:, 1] != 0)


def test_engine_mono_output_goes_to_every_channel():
    eng = LiveEngine(SR, 64, out_channels=2)
    eng.configure(BufferSource(_noise()), [])
    y = eng.render_block(64)
    np.testing.assert_array_equal(y[:, 0], y[:, 1])


def test_chain_swap_keeps_stage_state():
    sig = _noise(8000)
    echo = LiveStage(create("echo", SR, delay=0.005, feedback=0.7))
    eng = LiveEngine(SR, 128, out_channels=1)
    eng.configure(BufferSource(sig, loop=False), [echo])
    first = _run(eng, 4000, 128)
    eng.set_chain([echo, LiveStage(create("gain", SR, db=0.0))])   # a stage added after
    second = _run(eng, 4000, 128)
    want = create("echo", SR, delay=0.005, feedback=0.7).apply(sig, block_size=128).samples[:8000]
    np.testing.assert_allclose(np.concatenate([first, second])[:, 0], want, atol=1e-12)


def test_bypass_stage_and_bypass_all():
    sig = _noise()
    eng = LiveEngine(SR, 100, out_channels=1)
    gain = LiveStage(create("gain", SR, db=-20.0, ramp_ms=0.0))
    eng.configure(BufferSource(sig, loop=False), [gain])
    np.testing.assert_allclose(eng.render_block(100)[:, 0], 0.1 * sig.samples[:100])
    gain.bypass = True
    np.testing.assert_allclose(eng.render_block(100)[:, 0], sig.samples[100:200])
    gain.bypass, eng.bypass_all = False, True
    np.testing.assert_allclose(eng.render_block(100)[:, 0], sig.samples[200:300])


def test_set_param_reaches_every_channel_instance():
    eng = LiveEngine(SR, 64, out_channels=2)
    st = LiveStage(create("biquad", SR))
    eng.configure(BufferSource(_noise(channels=2)), [st])
    assert len(st.instances) == 2
    st.set_param("f0", 500.0)
    eng.render_block(64)
    assert [i.p.f0 for i in st.instances] == [500.0, 500.0]
    with pytest.raises(ValueError):
        st.set_param("f0", -1.0)                     # validated before any instance changes
    assert [i._requested.get("f0") for i in st.instances] == [500.0, 500.0]


def test_meters_peaks_scope_and_clipping():
    sig = Signal(np.full(1000, 0.5), SR)
    eng = LiveEngine(SR, 100, out_channels=1)
    eng.configure(BufferSource(sig), [LiveStage(create("gain", SR, db=12.0, ramp_ms=0.0))])
    y = eng.render_block(100)
    m = eng.meters
    assert m.peak_in == 0.5 and m.peak_out == 1.0 and m.clipped == 1 and m.blocks == 1
    assert np.max(np.abs(y)) <= 1.0
    assert np.allclose(m.scope_snapshot()[-100:], 1.0)
    assert np.allclose(m.scope_snapshot()[:-100], 0.0)
    _run(eng, SCOPE_SAMPLES + 50, 100)
    assert np.allclose(m.scope_snapshot(), 1.0)
    assert 0 < m.load and 0 < eng.program.stages[0].load


def test_buffer_source_loops_or_finishes():
    sig = Signal(np.arange(1.0, 6.0) / 10, SR)
    looped = BufferSource(sig, loop=True)
    np.testing.assert_allclose(looped.read(7, None)[:, 0], [.1, .2, .3, .4, .5, .1, .2])
    once = BufferSource(sig, loop=False)
    np.testing.assert_allclose(once.read(7, None)[:, 0], [.1, .2, .3, .4, .5, 0, 0])
    assert once.finished
    once.rewind()
    assert not once.finished and once.read(1, None)[0, 0] == 0.1


def test_engine_rejects_mismatched_rates():
    eng = LiveEngine(SR, 64)
    with pytest.raises(ValueError):
        eng.configure(BufferSource(Signal(np.zeros(10), 44100)), [])
    with pytest.raises(ValueError):
        eng.configure(BufferSource(_noise()), [LiveStage(create("gain", 44100))])
    with pytest.raises(TypeError):
        LiveStage(create("normalize", SR))           # a Transform, not a block processor


def _fake_output_sd(calls=3):
    sd = types.ModuleType("sounddevice")

    class CallbackAbort(Exception):
        pass

    class OutputStream:
        def __init__(self, samplerate, blocksize, channels, dtype, device, callback, latency):
            self.callback, self.channels, self.blocksize = callback, channels, blocksize
            self.active, self.latency, self.out = True, 0.005, []

        def __enter__(self):
            for _ in range(calls):
                out = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                try:
                    self.callback(out, self.blocksize, None, None)
                except CallbackAbort:
                    self.active = False
                    break
                self.out.append(out)
            sd.last = self
            return self

        def __exit__(self, *exc):
            self.active = False
            return False

    sd.CallbackAbort, sd.OutputStream = CallbackAbort, OutputStream
    return sd


def test_start_plays_a_buffer_on_an_output_stream(monkeypatch):
    sd = _fake_output_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    eng = LiveEngine(SR, 64, out_channels=2)
    eng.configure(BufferSource(Signal(np.full(1000, 0.25), SR)), [])
    eng.start()
    assert eng.running and eng.latency == 0.005
    assert sd.last.out[0].shape == (64, 2) and np.allclose(sd.last.out[0], 0.25)
    eng.stop()
    assert not eng.running


def test_start_reports_a_failing_stage(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_output_sd())
    eng = LiveEngine(SR, 64, out_channels=1)
    st = LiveStage(create("gain", SR))
    st.instances[0].process = lambda block: 1 / 0
    eng.configure(BufferSource(_noise()), [st])
    eng.start()
    assert isinstance(eng.error, ZeroDivisionError)
    eng.stop()


def test_input_source_takes_the_first_channels():
    src = InputSource(1)
    x = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.testing.assert_array_equal(src.read(3, x)[:, 0], [0, 2, 4])


def test_new_channel_instances_get_queued_changes():
    st = LiveStage(create("biquad", SR))
    st.prepare(1)
    st.set_param("f0", 700.0)                         # queued, not applied yet
    st.prepare(2)                                     # source became stereo
    for inst in st.instances:
        inst.process(np.zeros(4))
    assert [i.p.f0 for i in st.instances] == [700.0, 700.0]


def test_new_channel_instances_take_all_queued_changes_at_once():
    # Queued fmin=4000 is valid only together with queued fmax=6000; replaying
    # the changes one by one on a copy with the old fmax used to fail.
    eng = LiveEngine(SR, 64, out_channels=2)
    st = LiveStage(create("phaser", SR))
    eng.configure(BufferSource(_noise()), [st])
    for name, value in (("fmin", 300.0), ("fmax", 6000.0), ("fmin", 4000.0)):
        st.set_param(name, value)
    eng.set_source(BufferSource(_noise(channels=2)))
    assert len(st.instances) == 2
    eng.render_block(64)
    assert [(i.p.fmin, i.p.fmax) for i in st.instances] == [(4000.0, 6000.0)] * 2


def test_set_bypass_reprepares_the_channels_after_it():
    # stereo -> echo-canceller (2 -> 1) -> gain: with the canceller bypassed,
    # gain must see (and attenuate) both channels.
    sig = _noise(channels=2)
    eng = LiveEngine(SR, 64, out_channels=2)
    ec = LiveStage(create("echo-canceller", SR))
    gain = LiveStage(create("gain", SR, db=-20.0, ramp_ms=0.0))
    eng.configure(BufferSource(sig, loop=False), [ec, gain])
    assert eng.program.out_channels == 1
    eng.set_bypass(ec, True)
    assert eng.program.out_channels == 2 and len(gain.instances) == 2
    y = eng.render_block(64)
    np.testing.assert_allclose(y, 0.1 * sig.samples[:64])
    eng.set_bypass(0, False)                          # by index, back to 2 -> 1
    assert eng.program.out_channels == 1 and not ec.bypass
    assert eng.render_block(64).shape == (64, 2)


def test_bypassed_stage_is_not_prepared_for_channels_it_cannot_take():
    eng = LiveEngine(SR, 64, out_channels=2)
    ec = LiveStage(create("echo-canceller", SR))
    ec.bypass = True
    eng.configure(BufferSource(_noise()), [ec])      # mono: fine while bypassed
    assert eng.render_block(64).shape == (64, 2)


def test_multichannel_stage_passes_an_empty_block():
    st = LiveStage(create("pan", SR))
    st.prepare(1)
    assert st.process(np.zeros((0, 1))).shape == (0, 2)


def _fake_sd_with_input():
    sd = _fake_output_sd(calls=1)

    class Stream:
        def __init__(self, samplerate, blocksize, channels, dtype, device, callback, latency):
            self.channels, self.active, self.latency = channels, True, (0.005, 0.005)
            indata = np.zeros((blocksize, channels[0]), dtype=np.float32)
            outdata = np.zeros((blocksize, channels[1]), dtype=np.float32)
            callback(indata, outdata, blocksize, None, None)

        def __enter__(self):
            sd.last = self
            return self

        def __exit__(self, *exc):
            self.active = False
            return False

    sd.Stream = Stream
    return sd


def test_switching_to_the_input_while_running_reopens_the_stream(monkeypatch):
    sd = _fake_sd_with_input()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    eng = LiveEngine(SR, 64, out_channels=2)
    eng.configure(BufferSource(_noise()), [])
    eng.start()
    assert isinstance(sd.last, sd.OutputStream)
    eng.set_source(InputSource(1))
    assert eng.running and isinstance(sd.last, sd.Stream) and sd.last.channels == (1, 2)
    eng.set_source(InputSource(2))                    # more input channels: reopened
    assert sd.last.channels == (2, 2)
    eng.set_source(BufferSource(_noise()))
    assert eng.running and isinstance(sd.last, sd.OutputStream)
    eng.stop()
    eng.set_source(InputSource(1))                    # stopped: nothing is opened
    assert not eng.running
