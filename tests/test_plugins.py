"""Behaviour of individual plugins."""

import re
from pathlib import Path

import numpy as np
import pytest

from dspbook import Analyzer, Generator, Instrument, Signal, Transform, available, create
from dspbook.core.chain import build_chain, parse_spec, run_chain
from dspbook.core.io import write_wav
from dspbook.dsp import loudness
from dspbook.plugins.analysis import measure_response

SR = 48000
ROOT = Path(__file__).resolve().parents[1]


def tone(f=440.0, seconds=0.5, amp=0.5, sr=SR):
    return amp * np.sin(2 * np.pi * f * np.arange(int(seconds * sr)) / sr)


def noise(seconds=0.5, amp=0.2, seed=0):
    return amp * np.random.default_rng(seed).standard_normal(int(seconds * SR))


def test_registry_has_all_kinds():
    kinds = {c.category for c in available()}
    assert {"generator", "synth", "instrument", "filter", "effect", "dynamics", "spatial",
            "transform", "analysis"} <= kinds
    assert len(available()) >= 50


# --- generators and instruments --------------------------------------------

@pytest.mark.parametrize("cls", [c for c in available() if issubclass(c, Generator)])
def test_generators(cls):
    sig = cls(SR).generate(0.25)
    assert sig.n == SR // 4 and np.max(np.abs(sig.samples)) <= 1.0
    assert np.all(np.isfinite(sig.samples))


def test_polysynth_plays_a_sequence_and_releases():
    synth = create("polysynth", SR, notes="C4 E4+G4 - C5", step=0.1, gate=0.5, release=0.05)
    sig = synth.generate(0.6)
    x = sig.samples
    assert sig.n == int(0.6 * SR) and np.max(np.abs(x)) > 0.05
    rest = x[int(0.26 * SR):int(0.3 * SR)]          # step 3 is a rest; step 2 released by 0.2 s
    assert np.max(np.abs(rest)) < 1e-3


def test_polysynth_live_render_is_block_invariant():
    def play(block):
        s = create("polysynth", SR, voices=4)
        events = {0: [("on", "C4")], 3000: [("on", "E4"), ("on", "G4")], 9000: [("off", "C4")],
                  15000: [("off", "E4"), ("off", "G4")]}
        out, i, n = [], 0, 24000
        while i < n:
            for kind, note in events.get(i, []):
                (s.note_on if kind == "on" else s.note_off)(note)
            nxt = min([t for t in events if t > i] + [n])
            k = min(block, nxt - i)
            out.append(s.render(k))
            i += k
        return np.concatenate(out)

    ref = play(24000)
    for block in (64, 333):
        assert np.allclose(play(block), ref, atol=1e-7)


def test_polysynth_param_change_does_not_cut_sounding_notes():
    s = create("polysynth", SR)
    assert isinstance(s, Instrument)
    s.note_on(60)
    s.render(2000)
    s.set_param("wave", "square")                 # rebuilds the engine for new notes
    y = s.render(256)
    assert np.max(np.abs(y)) > 0.01               # the old note keeps sounding
    s.note_off(60)
    s.render(SR)
    assert np.max(np.abs(s.render(256))) == 0.0


# --- analyzers, transforms, chains -----------------------------------------

@pytest.mark.parametrize("cls", [c for c in available() if issubclass(c, Analyzer)])
def test_analyzers_run(cls):
    sig = create("chord", SR).generate(1.0)
    assert isinstance(cls(SR).analyze(sig), dict)


def test_loudness_analyzer():
    t = np.arange(3 * SR) / SR
    x = 10 ** (-23 / 20) * np.sin(2 * np.pi * 1000 * t)
    r = create("loudness", SR).analyze(Signal(np.stack([x, x], axis=1), SR))
    assert r["integrated_lufs"] == pytest.approx(-23.0, abs=0.1)
    assert r["true_peak_dbtp"] == pytest.approx(-23.0, abs=0.2)
    silent = create("loudness", SR).analyze(Signal(np.zeros(SR), SR))
    assert silent["integrated_lufs"] == -np.inf


def test_formants_rejects_frame_past_end():
    with pytest.raises(ValueError, match="past the end"):
        create("formants", SR, at=5.0).analyze(Signal(np.ones(SR), SR))


@pytest.mark.parametrize(
    "cls", [c for c in available() if issubclass(c, Transform) and not hasattr(c, "process_block")]
)
def test_transforms_run(cls):
    sig = Signal(np.concatenate([noise(0.5), tone(seconds=0.5)]), SR)
    out = cls(SR).apply(sig)
    assert np.all(np.isfinite(out.samples)) and out.n > 0


def test_chain():
    assert parse_spec("biquad:kind=highpass,f0=80 | gain:db=-3") == [
        ("biquad", {"kind": "highpass", "f0": "80"}),
        ("gain", {"db": "-3"}),
    ]
    out = run_chain(build_chain("resample:target_sr=16000 | biquad:f0=2000", SR),
                    Signal(noise(0.2), SR))
    assert out.sr == 16000


@pytest.mark.parametrize("spec", ["", " | ", ":db=3", "gain:=3", "gain:db", "sine"])
def test_chain_errors(spec):
    with pytest.raises(ValueError):
        build_chain(spec, SR)


# --- effects --------------------------------------------------------------

def test_echo_repeats_with_feedback():
    x = np.zeros(SR)
    x[0] = 1.0
    y = create("echo", SR, delay=0.1, feedback=0.5, mix=0.5).process(x)
    d = int(0.1 * SR)
    assert y[0] == pytest.approx(0.5)                          # dry, crossfaded
    assert np.allclose(y[[d, 2 * d, 3 * d]], [0.5, 0.25, 0.125])


def test_echo_delay_change_keeps_echoes():
    p = create("echo", SR, delay=0.01, feedback=0.0, mix=1.0)
    x = np.zeros(1000)
    x[100] = 1.0
    p.process(x[:200])
    p.set_param("delay", 0.02)                      # longer: pending echo is kept, later
    y = p.process(np.zeros(2000))
    assert np.max(np.abs(y)) == pytest.approx(1.0)


def test_distortion_oversampling_reduces_aliasing():
    x = tone(3150.0, 0.5, 0.9)

    def aliasing(factor):
        y = create("distortion", SR, shape="hard", drive=8.0, oversample=factor,
                   level_db=0.0).apply(Signal(x, SR)).samples[:len(x)]
        f = np.fft.rfftfreq(len(y), 1 / SR)
        Y = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        k = f / 3150.0
        return Y[(np.abs(k - np.round(k)) > 0.05) & (f > 100)].sum()

    assert aliasing(8) < 0.2 * aliasing(1)


def test_convolution_reverb_with_ir_file(tmp_path):
    ir = np.zeros(4410)
    ir[0], ir[2205] = 1.0, 0.5
    path = tmp_path / "ir.wav"
    write_wav(path, Signal(ir, 44100), "float32")
    p = create("convolution-reverb", SR, ir=str(path), mix=1.0, block=64)
    x = np.zeros(SR // 10)
    x[0] = 1.0
    y = p.apply(Signal(x, SR)).samples
    peaks = np.sort(np.argsort(np.abs(y))[-2:])
    assert abs(peaks[1] - peaks[0] - SR // 20) <= 2         # echo moved to 48 kHz timing


def test_convolution_reverb_rejects_silent_ir(tmp_path):
    path = tmp_path / "silent.wav"
    write_wav(path, Signal(np.zeros(100), SR), "float32")
    with pytest.raises(ValueError, match="silent"):
        create("convolution-reverb", SR, ir=str(path))


def test_svf_cutoff_sweep_is_smooth():
    p = create("svf", SR, cutoff=200.0, q=2.0)
    x = tone(100.0, 0.2)
    a = p.process(x[:4800])
    p.set_param("cutoff", 8000.0)
    b = p.process(x[4800:])
    y = np.concatenate([a, b])
    assert np.max(np.abs(np.diff(y))) < 0.05


def test_gain_change_is_click_free():
    g = create("gain", SR, db=0.0)
    a = g.process(np.ones(256))
    g.set_param("db", -20.0)
    b = g.process(np.ones(2048))
    assert np.max(np.abs(np.diff(np.concatenate([a, b])))) < 0.01


def test_gain_ramp_time_change_mid_ramp():
    g = create("gain", SR, db=0.0, ramp_ms=100.0)
    g.set_param("db", -40.0)
    g.process(np.ones(100))
    g.set_param("ramp_ms", 1.0)
    y = g.process(np.ones(2000))
    assert y[-1] == pytest.approx(0.01)


def test_phaser_runs_and_mix_zero_is_dry():
    x = noise(0.2)
    assert np.allclose(create("phaser", SR, mix=0.0).process(x), x)


# --- echo canceller --------------------------------------------------------

ROOM = 0.3 * np.random.default_rng(99).standard_normal(300) * np.exp(-np.arange(300) / 60)


def echo_scene(seconds=2.0, near=None, seed=0):
    """Far-end noise through a fixed room echo path, plus optional near-end speech."""
    from scipy.signal import lfilter
    rng = np.random.default_rng(seed)
    far = 0.3 * rng.standard_normal(int(seconds * SR))
    h = ROOM
    mic = lfilter(h, 1, far) + 1e-3 * rng.standard_normal(len(far))
    if near is not None:
        mic = mic + near
    return far, mic


def test_echo_canceller_removes_echo():
    far, mic = echo_scene()
    out = create("echo-canceller", SR).process(np.stack([far, mic], axis=1))
    assert out.shape == (len(far), 1)                      # [far-end, mic] in, residual out
    out = out[:, 0]
    erle = 10 * np.log10(np.mean(mic[-SR // 2:] ** 2) / np.mean(out[-SR // 2:] ** 2))
    assert erle > 30


def test_echo_canceller_frozen_keeps_near_end_speech():
    far, mic = echo_scene(1.0)
    p = create("echo-canceller", SR)
    p.process(np.stack([far, mic], axis=1))                # converge on echo only
    p.set_param("adapt", False)
    near = 0.2 * np.sin(2 * np.pi * 300 * np.arange(SR // 2) / SR)
    far2, mic2 = echo_scene(0.5, near=near, seed=1)
    out = p.process(np.stack([far2, mic2], axis=1))[:, 0]
    assert np.corrcoef(out, near)[0, 1] > 0.9              # talker kept, filter not disturbed


def test_echo_canceller_needs_two_channels():
    with pytest.raises(ValueError, match="2 channels"):
        create("echo-canceller", SR).process(np.zeros((10, 1)))
    with pytest.raises(ValueError, match="2 channels"):
        create("echo-canceller", SR).process(np.zeros(10))


# --- dynamics -------------------------------------------------------------

def test_compressor_reduces_loud_tone():
    x = tone(1000.0, 0.5, 1.0)
    y = create("compressor", SR, threshold_db=-20.0, ratio=4.0, knee_db=0.0).process(x)
    assert 20 * np.log10(np.max(np.abs(y[SR // 4:]))) < -10


def test_gate_closes_on_quiet_noise():
    x = np.concatenate([tone(seconds=0.2), noise(0.5, amp=0.001)])
    y = create("gate", SR, threshold_db=-45.0).process(x)
    assert np.max(np.abs(y[-SR // 10:])) < 1e-4
    assert np.max(np.abs(y[:SR // 10])) > 0.3


def test_limiter_respects_ceiling():
    x = np.concatenate([noise(0.2), 3 * noise(0.2, seed=1)])
    out = create("limiter", SR, ceiling_db=-3.0).apply(Signal(x, SR))
    assert np.max(np.abs(out.samples)) <= 10 ** (-3 / 20) + 1e-12


# --- spatial --------------------------------------------------------------

def test_pan_mono_to_stereo():
    y = create("pan", SR, pan=0.0).process(np.ones(10))
    assert y.shape == (10, 2) and np.allclose(y, np.sqrt(0.5))
    st = np.ones((10, 2))
    assert np.allclose(create("pan", SR).process(st), 1.0)            # balance: centre = unity
    left = create("pan", SR, pan=-1.0).process(st)
    assert np.allclose(left[:, 1], 0.0) and np.allclose(left[:, 0], np.sqrt(2))
    with pytest.raises(ValueError):
        create("pan", SR).process(np.ones((4, 3)))


def test_stereo_width():
    st = np.stack([noise(0.1), noise(0.1, seed=1)], axis=1)
    y = create("stereo-width", SR, width=0.0).process(st)
    assert np.allclose(y[-100:, 0], y[-100:, 1])
    assert create("stereo-width", SR).process(st[:, 0]).shape == (len(st), 2)


def test_binaural_plugin_matches_offline_model():
    from dspbook.dsp import spatial
    x = noise(0.2)
    plug = create("binaural", SR, azimuth=70.0).process(x)
    assert np.allclose(plug, spatial.spherical_head(x, SR, 70.0))


def test_measure_response_of_multichannel_processor():
    _, f, H = measure_response(create("pan", SR, pan=-1.0), 1024)
    assert np.allclose(np.abs(H), 1.0)


def test_measure_response_of_eq():
    _, f, H = measure_response(create("eq", SR, mid1_freq=1000.0, mid1_gain=6.0), SR)
    assert 20 * np.log10(np.abs(H[1000])) == pytest.approx(6.0, abs=0.1)


# --- quantizer ------------------------------------------------------------

def test_quantizer_bits():
    x = tone(997.0, 0.2, 0.99)
    y = create("quantizer", SR, bits=8).process(x)
    snr = 10 * np.log10(np.sum(x ** 2) / np.sum((y - x) ** 2))
    assert snr == pytest.approx(6.02 * 8 + 1.76, abs=1.0)


# --- README example -------------------------------------------------------

def test_readme_plugin_example(monkeypatch):
    from dspbook.core import registry
    monkeypatch.setattr(registry, "_registry", dict(registry._registry))
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    # the plugin example, not an earlier block (e.g. the Colab "!pip install" line)
    code = next(b for b in re.findall(r"```python\n(.*?)```", text, re.S) if "@register" in b)
    scope: dict = {}
    exec(compile(code, "README.md", "exec"), scope)
    p = create("tremolo", SR)
    x = noise(0.1)
    whole = p.clone().process(x)
    q = p.clone()
    parts = np.concatenate([q.process(x[i:i + 100]) for i in range(0, len(x), 100)])
    assert np.allclose(whole, parts)
    assert loudness  # imported module is used by other tests; keep linters quiet


def test_binaural_direction_change_is_crossfaded():
    p = create("binaural", SR, azimuth=-90.0)
    x = tone(500.0, 0.2, 0.5)
    a = p.process(x[:4800])
    p.set_param("azimuth", 90.0)                     # jump from left to right
    b = p.process(x[4800:])
    y = np.concatenate([a, b])
    steps = np.max(np.abs(np.diff(y, axis=0)), axis=1)
    assert steps[4795:4805].max() < 2 * steps[:4790].max()


def test_fir_kaiser_window_reaches_attenuation():
    _, f, H = measure_response(create("fir", SR, cutoff=2000.0, numtaps=201, window="kaiser",
                                      atten_db=80.0), 1 << 15)
    assert 20 * np.log10(np.abs(H[f > 3500]).max()) < -80.0


def test_flanger_feedback_flushes_denormals():
    p = create("flanger", SR, feedback=0.95, rate=0.0)
    x = np.zeros(SR * 20)
    x[0] = 1.0
    p.process(x)
    buf = p.line.buf
    assert np.all((buf == 0) | (np.abs(buf) >= 1e-30))
