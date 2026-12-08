"""The plugin framework: parameters, the real-time processor contract, registry."""

import sys
import threading
import time
import types
import warnings

import numpy as np
import pytest

from dspbook import Param, PluginError, Processor, Signal, UnknownPluginError, available, create, get
from dspbook.core import registry
from dspbook.core.plugin import MAX_TAIL_S, Generator
from dspbook.core.realtime import BenchResult, SmoothedValue, bench, live
from dspbook.dsp.blocks import LinearRamp
from dspbook.dsp.dynamics import LookaheadLimiter

SR = 48000
PROCESSORS = sorted(c.name for c in available() if issubclass(c, Processor))

# Non-default settings that exercise feedback, oversampling, lookahead, modulation...
NONDEFAULT = {
    "fir": dict(kind="bandpass", cutoff=500.0, high=3000.0, numtaps=63),
    "biquad": dict(kind="peak", f0=3000.0, q=4.0, gain_db=9.0),
    "butterworth": dict(kind="highpass", cutoff=200.0, order=7),
    "svf": dict(mode="bandpass", cutoff=800.0, q=5.0),
    "eq": dict(low_gain=6.0, mid1_gain=-9.0, mid2_gain=4.0, high_gain=-3.0),
    "quantizer": dict(bits=6, dither="tpdf", noise_shaping=True),
    "gain": dict(db=-12.0),
    "echo": dict(delay=0.01, feedback=0.8, mix=0.6),
    "chorus": dict(feedback=0.3, rate=3.0),
    "flanger": dict(feedback=-0.9, base_ms=0.5),
    "phaser": dict(stages=6, feedback=0.7, rate=2.0),
    "schroeder-reverb": dict(rt60=0.3, mix=0.8),
    "fdn-reverb": dict(rt60=0.5, damping=0.0, mix=1.0),
    "convolution-reverb": dict(block=64, rt60=0.2),
    "distortion": dict(shape="hard", oversample=3, mix=0.5),
    "compressor": dict(threshold_db=-30.0, ratio=10.0, knee_db=0.0, attack_ms=0.0),
    "limiter": dict(ceiling_db=-12.0, lookahead_ms=2.0),
    "gate": dict(threshold_db=-20.0, ratio=100.0),
    "pan": dict(pan=-0.7),
    "stereo-width": dict(width=2.5),
    "binaural": dict(azimuth=-120.0),
    "echo-canceller": dict(taps=64, mu=0.8),
}

# A parameter to toggle between two valid values while audio runs (incl. structural ones).
TOGGLE = {
    "fir": ("numtaps", 31, 63), "biquad": ("f0", 500.0, 4000.0),
    "butterworth": ("order", 2, 6), "svf": ("cutoff", 300.0, 3000.0),
    "eq": ("mid1_gain", -6.0, 6.0), "quantizer": ("bits", 6, 10),
    "gain": ("db", -6.0, 0.0), "echo": ("delay", 0.002, 0.005),
    "chorus": ("rate", 0.5, 3.0), "flanger": ("feedback", 0.2, -0.5),
    "phaser": ("stages", 2, 8), "schroeder-reverb": ("rt60", 0.3, 2.0),
    "fdn-reverb": ("rt60", 0.3, 2.0), "convolution-reverb": ("block", 32, 64),
    "distortion": ("oversample", 2, 4), "compressor": ("ratio", 2.0, 8.0),
    "limiter": ("lookahead_ms", 1.0, 3.0), "gate": ("threshold_db", -40.0, -20.0),
    "pan": ("pan", -1.0, 1.0), "stereo-width": ("width", 0.0, 2.0),
    "binaural": ("azimuth", -60.0, 60.0),
    "echo-canceller": ("taps", 32, 96),
}


def test_every_processor_has_test_settings():
    assert set(NONDEFAULT) == set(PROCESSORS) == set(TOGGLE)


def signal_for(name, seconds=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = 0.3 * rng.standard_normal(n) + 0.5 * np.sin(2 * np.pi * 220 * np.arange(n) / SR)
    cls = get(name)
    return np.stack([x, 0.5 * np.roll(x, 7)], axis=1) if cls.multichannel else x


def run_blocks(proc, x, block):
    return np.concatenate([proc.process(x[i:i + block]) for i in range(0, len(x), block)])


# --- Param ----------------------------------------------------------------

@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", float("nan"), float("inf")])
def test_param_rejects_non_finite(bad):
    with pytest.raises(ValueError, match="gain"):
        Param("gain", 0.0).coerce(bad)
    with pytest.raises(ValueError, match="taps"):
        Param("taps", 3).coerce(bad)


def test_param_errors_name_the_parameter():
    with pytest.raises(ValueError, match="^f0: "):
        Param("f0", 1.0).coerce("abc")
    with pytest.raises(ValueError, match="flag"):
        Param("flag", False).coerce("maybe")
    with pytest.raises(ValueError, match="mode"):
        Param("mode", "a", choices=("a", "b")).coerce("c")


def test_param_coercion():
    assert Param("n", 1).coerce("4") == 4
    assert Param("n", 1).coerce("4.0") == 4
    with pytest.raises(ValueError):
        Param("n", 1).coerce("4.5")
    assert Param("x", False).coerce("on") is True
    assert Param("x", True).coerce("0") is False
    assert Param("s", "").coerce(5) == "5"


def test_duplicate_param_names_rejected_at_class_creation():
    with pytest.raises(TypeError, match="duplicate"):
        class Bad(Generator):
            name = "bad-dup"
            params = (Param("a", 1.0), Param("a", 2.0))

            def generate(self, duration):
                return Signal(np.zeros(1), SR)


@pytest.mark.parametrize("sr", [0, -1, float("nan"), float("inf"), "48000", True])
def test_invalid_sampling_rate(sr):
    with pytest.raises(ValueError):
        create("gain", sr)


@pytest.mark.parametrize("name,params", [
    ("fir", dict(kind="bandpass", cutoff=3000.0, high=1000.0)),
    ("fir", dict(cutoff=30000.0)),
    ("fir", dict(kind="bandstop", high=24000.0)),
    ("biquad", dict(f0=24000.0)),
    ("butterworth", dict(cutoff=0.0)),
    ("svf", dict(cutoff=25000.0)),
    ("eq", dict(high_freq=30000.0)),
    ("phaser", dict(fmin=3000.0, fmax=1000.0)),
    ("chord", dict(notes="C4+H9")),
    ("chord", dict(notes="+")),
    ("polysynth", dict(notes="C4 X#4")),
])
def test_cross_parameter_validation(name, params):
    with pytest.raises(ValueError):
        create(name, SR, **params)


def test_set_param_validates_before_queueing():
    p = create("fir", SR, kind="bandpass", cutoff=500.0, high=3000.0)
    with pytest.raises(ValueError):
        p.set_param("high", 400.0)                  # below cutoff
    with pytest.raises(ValueError):
        p.set_param("nope", 1.0)
    p.process(np.zeros(4))
    assert p.p.high == 3000.0


def test_set_param_validates_against_queued_changes():
    # Two changes before the next block: each is valid alone (fmin=1500 with
    # fmax=2000, fmax=1000 with fmin=200), together they are not.
    p = create("phaser", SR, fmin=200.0, fmax=2000.0)
    p.set_param("fmin", 1500.0)
    with pytest.raises(ValueError):
        p.set_param("fmax", 1000.0)
    p.process(np.zeros(4))
    assert (p.p.fmin, p.p.fmax) == (1500.0, 2000.0)


def test_set_param_applies_at_next_block():
    p = create("gain", SR, db=0.0, ramp_ms=0.0)
    p.set_param("db", -20.0)
    assert p.p.db == 0.0                            # queued, not applied yet
    y = p.process(np.ones(10))
    assert p.p.db == -20.0 and y[-1] == pytest.approx(0.1)


# --- the processor contract -----------------------------------------------

@pytest.mark.parametrize("name", PROCESSORS)
def test_empty_block(name):
    p = create(name, SR)
    y = p.process(np.zeros(0))
    assert y.shape[0] == 0
    if p.multichannel:
        assert p.process(np.zeros((0, 2))).shape == (0, p.output_channels(2))
    # Still works afterwards.
    assert len(p.process(signal_for(name)[:10])) == 10


@pytest.mark.parametrize("name", PROCESSORS)
@pytest.mark.parametrize("settings", ["default", "nondefault"])
def test_block_size_invariance(name, settings):
    """The real-time contract: output must not depend on block size."""
    params = NONDEFAULT[name] if settings == "nondefault" else {}
    x = signal_for(name)
    proto = create(name, SR, **params)
    whole = proto.clone().process(x)
    for block in (1, 7, 64, 1000):
        y = run_blocks(proto.clone(), x, block)
        assert np.allclose(y, whole, atol=1e-12), f"block {block}"


@pytest.mark.parametrize("name", PROCESSORS)
def test_same_value_set_param_keeps_output(name):
    """Changing a parameter to its current value must not touch the state."""
    x = signal_for(name, 0.1)
    half = len(x) // 2
    ref = create(name, SR, **NONDEFAULT[name]).process(x)
    for pname, value in create(name, SR, **NONDEFAULT[name]).param_values().items():
        p = create(name, SR, **NONDEFAULT[name])
        a = p.process(x[:half])
        p.set_param(pname, value)
        b = p.process(x[half:])
        assert np.allclose(np.concatenate([a, b]), ref, atol=1e-12), pname


@pytest.mark.parametrize("name", ["echo", "fdn-reverb", "schroeder-reverb", "chorus",
                                  "flanger", "biquad", "butterworth", "eq", "fir", "svf"])
def test_parameter_change_keeps_signal_running(name):
    """After a real change, the effect continues (tail, delay line) instead of restarting."""
    pname, v1, v2 = TOGGLE[name]
    x = signal_for(name, 0.1)
    p = create(name, SR, **{pname: v1})
    p.process(x)
    p.set_param(pname, v2)
    continued = p.process(np.zeros(256))
    assert np.max(np.abs(continued)) > 1e-6       # a restarted processor would output silence


@pytest.mark.parametrize("name", PROCESSORS)
def test_set_param_from_another_thread_is_safe(name):
    pname, v1, v2 = TOGGLE[name]
    p = create(name, SR)
    x = signal_for(name, 0.2)
    errors, outputs = [], []
    stop = threading.Event()

    def gui():
        # Far faster than any real GUI (thousands of changes per second), but
        # not a busy loop: millions of changes a second outpace drain() on a
        # slow CI machine, and the audio thread then never finishes a block.
        k = 0
        while not stop.is_set():
            p.set_param(pname, v1 if k % 2 else v2)
            k += 1
            time.sleep(1e-4)

    t = threading.Thread(target=gui)
    t.start()
    try:
        for i in range(0, len(x), 64):
            try:
                outputs.append(p.process(x[i:i + 64]))
            except Exception as e:          # pragma: no cover - this is what we test for
                errors.append(e)
    finally:
        stop.set()
        t.join()
    assert errors == []
    assert np.all(np.isfinite(np.concatenate(outputs)))


@pytest.mark.parametrize("name", PROCESSORS)
def test_apply_length_and_finiteness(name):
    x = signal_for(name, 0.05)
    sig = Signal(x, SR)
    p = create(name, SR, **NONDEFAULT[name])
    out = p.apply(sig)
    tail = min(p.tail(), MAX_TAIL_S)
    assert out.n == len(x) + int(round(tail * SR))
    assert np.all(np.isfinite(out.samples))
    if p.multichannel:
        assert out.channels == p.output_channels(2)


def test_apply_caps_unbounded_tails():
    sr = 8000
    p = create("echo", sr, delay=10.0, feedback=0.99)
    assert p.tail() > 1000
    out = p.apply(Signal(np.r_[1.0, np.zeros(99)], sr))
    assert out.n == 100 + MAX_TAIL_S * sr
    out = p.apply(Signal(np.zeros(100), sr), max_tail_s=1.0)
    assert out.n == 100 + sr


@pytest.mark.parametrize("name,params", [
    ("biquad", dict(kind="peak", q=20.0, gain_db=12.0, f0=200.0)),
    ("butterworth", dict(cutoff=40.0, order=8)),
    ("fir", dict(numtaps=2001)),
    ("chorus", {}),
    ("flanger", dict(feedback=0.95)),
    ("eq", dict(mid1_q=15.0, mid1_gain=12.0, mid1_freq=100.0)),
])
def test_tail_covers_the_ringing(name, params):
    x = np.zeros(200)
    x[0] = 1.0
    p = create(name, SR, **params)
    assert p.tail() > 0
    y = p.apply(Signal(x, SR)).samples
    assert np.max(np.abs(y[-50:])) < 3e-3 * np.max(np.abs(y))


@pytest.mark.parametrize("name,params", [
    ("fir", dict(cutoff=5000.0)),
    ("convolution-reverb", dict(mix=0.0)),
    ("distortion", dict(mix=0.0, level_db=0.0, oversample=4)),
    ("limiter", {}),
])
def test_latency_is_compensated(name, params):
    x = np.zeros(4000)
    x[1000] = 0.5
    out = create(name, SR, **params).apply(Signal(x, SR)).samples
    assert int(np.argmax(np.abs(out))) == 1000


def test_multichannel_and_mono_inputs():
    st = signal_for("compressor")
    comp = create("compressor", SR)
    assert comp.process(st[:, 0]).ndim == 1         # mono in, mono out
    y = create("compressor", SR, threshold_db=-40.0).process(st)
    gain = y / np.where(np.abs(st) > 1e-6, st, np.nan)
    ok = ~np.isnan(gain).any(axis=1)
    assert np.allclose(gain[ok, 0], gain[ok, 1])     # linked: same gain on both channels
    with pytest.raises(ValueError):
        create("biquad", SR).process(st)             # mono processor given 2-D input


def test_per_channel_apply_for_mono_processors():
    x = np.stack([signal_for("biquad"), signal_for("biquad", seed=1)], axis=1)
    out = create("biquad", SR).apply(Signal(x, SR))
    mono = create("biquad", SR).apply(Signal(x[:, 1], SR))
    assert np.allclose(out.samples[:, 1], mono.samples)


def test_apply_rejects_bad_block_size_and_rate():
    p = create("gain", SR)
    with pytest.raises(ValueError):
        p.apply(Signal(np.zeros(10), SR), block_size=0)
    with pytest.raises(ValueError):
        p.apply(Signal(np.zeros(10), 44100))


def test_limiter_plugin_never_needs_its_clip():
    rng = np.random.default_rng(5)
    x = 3 * rng.standard_normal((20000, 2))
    plugin = create("limiter", SR, ceiling_db=-6.0).process(x)
    raw = LookaheadLimiter(SR, -6.0).process(x)
    assert np.max(np.abs(plugin - raw)) < 1e-14      # the safety clip changes nothing real


# --- real-time helpers ----------------------------------------------------

def test_smoothed_value_alias_and_bench():
    assert SmoothedValue is LinearRamp
    r = bench(create("biquad", SR), block_size=128, seconds=0.05)
    assert isinstance(r, BenchResult) and r.budget_ms == pytest.approx(1000 * 128 / SR)
    with pytest.raises(ValueError):
        bench(create("biquad", SR), block_size=0)
    # wtyczki wielokanałowe dostają stereo (echo-canceller wymaga 2 kanałów)
    r = bench(create("echo-canceller", SR), block_size=128, seconds=0.05)
    assert r.mean_ms > 0


def test_live_without_sounddevice(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    with pytest.raises(RuntimeError, match="realtime"):
        live(create("gain", SR), duration=0.01)


def fake_sounddevice(frames=64, calls=3, status=None):
    sd = types.ModuleType("sounddevice")

    class CallbackAbort(Exception):
        pass

    class Stream:
        def __init__(self, samplerate, blocksize, channels, dtype, device, callback,
                     latency="high"):
            self.callback, self.channels, self.active = callback, channels, True
            self.requested_latency = latency
            self.latency = (0.004, 0.004)
            self.out = []

        def __enter__(self):
            for _ in range(calls):
                indata = np.ones((frames, self.channels[0]), dtype=np.float32) * 0.1
                outdata = np.zeros((frames, self.channels[1]), dtype=np.float32)
                try:
                    self.callback(indata, outdata, frames, None, status)
                except CallbackAbort:
                    self.active = False
                    break
                self.out.append(outdata.copy())
            self.active = False
            sd.last = self
            return self

        def __exit__(self, *exc):
            return False

    sd.CallbackAbort, sd.Stream = CallbackAbort, Stream
    return sd


def test_live_runs_processor_in_callback(monkeypatch):
    sd = fake_sounddevice()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    live(create("gain", SR, db=-20.0, ramp_ms=0.0), block_size=64, duration=1.0)
    assert np.allclose(sd.last.out[-1], 0.01, atol=1e-6)
    assert sd.last.requested_latency == "low"
    live(create("pan", SR, pan=1.0), block_size=64, duration=1.0)        # mono in, stereo out
    assert sd.last.out[-1].shape == (64, 2)


def test_live_counts_xruns(monkeypatch, capsys):
    # the card flags an under/overflow in every callback: live() counts and reports them
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice(calls=3, status="output underflow"))
    live(create("gain", SR), block_size=64, duration=1.0)
    assert "3 callback(s) reported under/overflow" in capsys.readouterr().out


def test_live_reports_callback_errors(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice())

    class Boom(Processor):
        name = "test-boom"

        def process_block(self, block):
            raise ZeroDivisionError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        live(Boom(SR), duration=1.0)


# --- registry -------------------------------------------------------------

def test_unknown_plugin(clean_registry):
    with pytest.raises(UnknownPluginError, match="no plugin named 'zzz'"):
        get("zzz")
    assert "'zzz'" in str(UnknownPluginError("no plugin named 'zzz'"))
    with pytest.raises(PluginError):
        available("nonsense")


def test_name_clash_names_both_classes(clean_registry):
    class Gain2(Processor):
        name = "gain"

        def process_block(self, block):
            return block

    with pytest.raises(PluginError, match="already used by dspbook.plugins.effects.Gain"):
        registry.register(Gain2)


def test_reregistering_same_class_is_allowed(clean_registry):
    def define():
        class Again(Processor):
            name = "test-again"

            def process_block(self, block):
                return block
        return Again

    first, second = define(), define()            # same module and qualified name
    registry.register(first)
    registry.register(second)
    assert get("test-again") is second


def test_load_plugin_file(clean_registry, tmp_path):
    f = tmp_path / "my_plugins.py"
    f.write_text(
        "import numpy as np\n"
        "from dspbook import Processor, register\n"
        "@register\n"
        "class Invert(Processor):\n"
        "    name = 'test-invert'\n"
        "    def process_block(self, block):\n"
        "        return -block\n"
    )
    assert registry.load_plugin_file(f) == ["test-invert"]
    assert np.array_equal(create("test-invert", SR).process(np.ones(3)), -np.ones(3))
    with pytest.raises(PluginError, match="does not exist"):
        registry.load_plugin_file(tmp_path / "missing.py")
    bad = tmp_path / "bad.py"
    bad.write_text("raise ImportError('broken dependency')\n")
    with pytest.raises(PluginError, match="broken dependency"):
        registry.load_plugin_file(bad)


class FakeEntryPoint:
    def __init__(self, name, loader, dist="fake-package"):
        self.name, self.value, self._loader = name, f"{dist}:{name}", loader
        self.dist = types.SimpleNamespace(name=dist)

    def load(self):
        return self._loader()


def test_broken_entry_points_warn_and_builtins_survive(clean_registry, monkeypatch):
    class Good(Processor):
        name = "test-good-ep"

        def process_block(self, block):
            return block

    class Clash(Processor):
        name = "gain"

        def process_block(self, block):
            return block

    def broken():
        raise ImportError("missing numba")

    eps = [FakeEntryPoint("broken", broken), FakeEntryPoint("clash", lambda: Clash),
           FakeEntryPoint("good", lambda: Good)]
    monkeypatch.setattr(registry, "entry_points", lambda group: eps)
    monkeypatch.setattr(registry, "_discovered", False)
    with pytest.warns(RuntimeWarning) as record:
        registry.discover()
    messages = " ".join(str(w.message) for w in record)
    assert "missing numba" in messages and "fake-package" in messages and "'gain'" in messages
    assert get("test-good-ep") is Good
    assert get("gain").__module__ == "dspbook.plugins.effects"
    assert len(available()) >= 50


def test_discover_retries_after_failure(clean_registry, monkeypatch):
    monkeypatch.setattr(registry, "_discovered", False)
    monkeypatch.setattr(registry, "BUILTIN_MODULES", ("dspbook.no_such_module",))
    with pytest.raises(ImportError):
        registry.discover()
    assert registry._discovered is False


def test_env_var_plugins(clean_registry, monkeypatch, tmp_path):
    good = tmp_path / "env_plugin.py"
    good.write_text(
        "from dspbook import Processor, register\n"
        "@register\n"
        "class EnvP(Processor):\n"
        "    name = 'test-env'\n"
        "    def process_block(self, block):\n"
        "        return block\n"
    )
    monkeypatch.setenv(registry.ENV_VAR, f"{good}{registry.os.pathsep}{tmp_path / 'nope.py'}")
    monkeypatch.setattr(registry, "_discovered", False)
    with pytest.warns(RuntimeWarning, match="nope.py"):
        registry.discover()
    assert get("test-env").name == "test-env"


def test_categories():
    cats = registry.categories()
    for c in ("analysis", "dynamics", "effect", "filter", "generator", "instrument",
              "spatial", "synth", "transform"):
        assert c in cats
