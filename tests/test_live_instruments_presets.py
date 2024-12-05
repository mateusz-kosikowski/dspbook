"""Milestone 5 without Qt: the live instrument source, instrument sessions,
the `dspbook preset` command, and reloading a plugin file."""

import json
import os
import shlex
import sys
import threading
import time

import numpy as np
import pytest

from dspbook.cli import main
from dspbook.core.engine import InstrumentSource, LiveEngine, LiveStage
from dspbook.core.io import read_wav
from dspbook.core.registry import PluginError, create, get
from dspbook.interactive.session import Session, Source, Stage

SR = 48000
N = 512


def polysynth(**params):
    return create("polysynth", SR, **params)


# --- the instrument source ---------------------------------------------------------
def test_notes_are_queued_until_the_next_block():
    src = InstrumentSource(polysynth())
    src.note_on(60)
    assert not src.sounding                         # nothing touched outside the audio thread
    y = src.read(N, None)
    assert y.shape == (N, 1)
    assert np.abs(y).max() > 0.05
    assert src.sounding == {60}


def test_note_off_lets_the_sound_die_away():
    src = InstrumentSource(polysynth(release=0.05))
    src.note_on(69)
    src.read(N, None)
    src.note_off(69)
    tail = np.concatenate([src.read(N, None) for _ in range(20)])   # 0.21 s > release
    assert src.sounding == set()
    assert np.abs(tail[-N:]).max() < 1e-6


def test_the_instrument_matches_direct_note_calls():
    """Queued events give the same samples as calling the instrument directly."""
    ref = polysynth()
    src = InstrumentSource(polysynth())
    ref.note_on(60)
    ref.note_on(64, 0.5)
    src.note_on(60)
    src.note_on(64, 0.5)
    a = np.concatenate([ref.render(N) for _ in range(4)])
    b = np.concatenate([src.read(N, None)[:, 0] for _ in range(4)])
    assert np.array_equal(a, b)


def test_all_notes_off_releases_every_sounding_note():
    src = InstrumentSource(polysynth(release=0.01))
    for note in (60, 64, 67):
        src.note_on(note)
    src.read(N, None)
    src.all_notes_off()
    for _ in range(5):
        y = src.read(N, None)
    assert src.sounding == set()
    assert np.abs(y).max() < 1e-6


def test_parameters_are_checked_at_once_and_applied_in_the_audio_thread():
    src = InstrumentSource(polysynth())
    with pytest.raises(ValueError, match="wave"):
        src.set_param("wave", "triangle")
    with pytest.raises(ValueError, match="unknown parameter"):
        src.set_param("nope", 1)
    src.set_param("amp", 0.1)
    assert src.instrument.p.amp == 0.3              # still the old value
    src.read(N, None)
    assert src.instrument.p.amp == 0.1


def test_parameter_change_keeps_sounding_notes():
    """polysynth applies a new envelope to the next notes; one already
    sounding goes on, so changing a slider while holding a key does not cut it."""
    src = InstrumentSource(polysynth())
    src.note_on(60)
    src.read(N, None)
    src.set_param("attack", 0.2)
    y = src.read(N, None)
    assert np.abs(y).max() > 0.05


def test_only_an_instrument_can_be_played():
    with pytest.raises(TypeError, match="not an instrument"):
        InstrumentSource(create("sine", SR))


def test_engine_plays_an_instrument_through_the_chain():
    eng = LiveEngine(SR, N)
    src = InstrumentSource(polysynth())
    eng.configure(src, [LiveStage(create("gain", SR, db=-6.0))])
    src.note_on(57)
    y = eng.render_block(N)
    assert y.shape == (N, 2)
    ref = polysynth()
    ref.note_on(57)
    assert np.allclose(y[:, 0], 10 ** (-6 / 20) * ref.render(N))


def test_engine_rejects_an_instrument_at_another_rate():
    eng = LiveEngine(SR, N)
    with pytest.raises(ValueError, match="44100 Hz"):
        eng.configure(InstrumentSource(create("polysynth", 44100)), [])


def test_notes_from_another_thread_are_not_lost():
    """Note events from a MIDI thread while the audio thread renders."""
    src = InstrumentSource(polysynth(voices=64))
    notes = list(range(40, 90))
    start = threading.Barrier(2)                    # both threads really overlap

    def play():
        start.wait()
        for n in notes:
            src.note_on(n)
            time.sleep(0.0005)

    t = threading.Thread(target=play)
    t.start()
    start.wait()
    reads = 0
    while t.is_alive():
        src.read(64, None)
        reads += 1
    t.join()
    assert reads > 1
    src.read(64, None)
    assert src.sounding == set(notes)


# --- sessions with an instrument ---------------------------------------------------
def test_instrument_source_round_trips_and_plays_its_notes():
    src = Source("instrument", "polysynth", {"notes": "A4 - A4", "step": 0.1, "release": 0.01}, duration=0.5)
    again = Source.from_dict(json.loads(json.dumps(src.to_dict())))
    assert again == src
    sig = again.load(SR)
    assert sig.n == SR // 2
    assert np.abs(sig.samples[:2000]).max() > 0.05             # first step: A4
    assert np.abs(sig.samples[int(0.15 * SR):int(0.2 * SR)]).max() < 1e-3   # the rest


def test_instrument_source_must_be_an_instrument():
    with pytest.raises(ValueError, match="not an instrument"):
        Source("instrument", "sine").load(SR)


def test_instrument_session_commands_generate_the_notes(tmp_path, monkeypatch):
    s = Session(source=Source("instrument", "polysynth", {"wave": "square"}, duration=0.5))
    s.add("gain", db=-3.0)
    cmds = s.commands()
    assert cmds[0].startswith("dspbook gen polysynth -o zrodlo.wav -d 0.5")
    assert "-p wave=square" in cmds[0]
    monkeypatch.chdir(tmp_path)
    for c in cmds:
        main(shlex.split(c)[1:])
    assert np.allclose(read_wav("wynik.wav").samples, s.render().samples, atol=1e-6)


# --- dspbook preset ---------------------------------------------------------------
@pytest.fixture
def preset(tmp_path):
    s = Session(source=Source("generator", "sine", {"freq": 500.0}, duration=0.3))
    s.add("gain", db=-6.0)
    s.add("biquad", kind="lowpass", f0=2000.0).bypass = True
    s.analyzer = Stage("loudness")
    path = tmp_path / "p.json"
    s.save(path)
    return path, s


def test_preset_renders_like_the_session(preset, tmp_path, capsys):
    path, s = preset
    out = tmp_path / "out.wav"
    main(["preset", str(path), "-o", str(out)])
    assert np.allclose(read_wav(out).samples, s.render().samples, atol=1e-6)
    text = capsys.readouterr().out
    assert "wrote" in text and "lufs" in text.lower()           # the analyzer's summary too


def test_preset_prints_its_commands(preset, capsys):
    path, s = preset
    main(["preset", str(path), "--commands"])
    assert capsys.readouterr().out.splitlines() == s.commands()


def test_preset_without_analyzer_needs_an_output(tmp_path):
    path = tmp_path / "p.json"
    Session(source=Source("generator", "sine", duration=0.1)).save(path)
    with pytest.raises(SystemExit, match="-o"):
        main(["preset", str(path)])


@pytest.mark.parametrize("content, message", [
    ("{", "Expecting"),
    ("[1]", "JSON object"),
    ('{"version": 1, "sr": null}', "malformed preset"),
    ('{"version": 1, "chain": {"a": 1}}', "list of stages"),
    ('{"version": 1, "chain": [{"name": "gain", "params": [1]}]}', "malformed preset"),
    ('{"version": 1, "chain": [{"name": "spectrum"}]}', "cannot be a stage"),
    ('{"version": 1, "analyzer": {"name": "gain"}}', "not an analyzer"),
    ('{"version": 1, "sr": 0}', "must be positive"),
    ('{"version": 7}', "unsupported preset version"),
    ('{"version": 1, "source": {"kind": "demo", "name": "impulse"}, "chain": [{"name": "zzz"}]}',
     "no plugin named 'zzz'"),
    ('{"version": 1, "source": {"kind": "input"}}', "live only"),
])
def test_bad_presets_are_one_line_errors(tmp_path, content, message):
    path = tmp_path / "p.json"
    path.write_text(content)
    with pytest.raises(SystemExit, match=message):
        main(["preset", str(path), "-o", str(tmp_path / "x.wav")])


def test_app_takes_a_preset(monkeypatch, tmp_path):
    import dspbook.app

    got = []
    monkeypatch.setattr(dspbook.app, "run", lambda *a: got.append(a) or 0)
    plugin = tmp_path / "p.py"
    plugin.write_text("x = 1\n")
    with pytest.raises(SystemExit):
        main(["--plugins", str(plugin), "app", "--preset", "p.json", "--block", "256"])
    assert got == [(48000, 256, "biquad", [str(plugin)], "p.json")]


def test_app_refuses_a_preset_with_an_offline_stage(tmp_path):
    pytest.importorskip("PySide6")
    from dspbook.app import run

    path = tmp_path / "p.json"
    s = Session(source=Source("demo", "impulse"))
    s.add("normalize")                               # fine offline, not in the live chain
    s.save(path)
    with pytest.raises(SystemExit, match="normalize runs offline only"):
        run(preset=str(path))


def test_preset_with_an_analyzer_and_no_output(tmp_path, capsys):
    path = tmp_path / "p.json"
    s = Session(source=Source("generator", "sine", duration=0.2))
    s.analyzer = Stage("levels")
    s.save(path)
    main(["preset", str(path)])
    assert "peak" in capsys.readouterr().out.lower()
    assert list(tmp_path.iterdir()) == [path]          # nothing written


def test_commands_name_the_output_and_warn_without_a_chain(preset, tmp_path, capsys):
    path, s = preset
    main(["preset", str(path), "--commands", "-o", "x.wav"])
    assert "-o x.wav" in capsys.readouterr().out
    bare = tmp_path / "bare.json"
    Session(source=Source("generator", "sine", duration=0.2)).save(bare)
    main(["preset", str(bare), "--commands", "-o", "x.wav"])
    assert "x.wav is not written" in capsys.readouterr().err


# --- reloading a plugin file --------------------------------------------------------
PLUGIN = '''
from dspbook import Processor, Param, register

@register
class Scale(Processor):
    name = "test-scale"
    params = (Param("k", {k}, "factor"),)

    def process_block(self, block):
        return {expr}
'''


def write(path, k=2.0, expr="self.p.k * block", extra=""):
    path.write_text(PLUGIN.format(k=k, expr=expr) + extra)


def test_reload_replaces_the_class(clean_registry, tmp_path):
    f = tmp_path / "scale.py"
    write(f)
    assert clean_registry.load_plugin_file(f) == ["test-scale"]
    old = get("test-scale")
    write(f, expr="-self.p.k * block")
    assert clean_registry.load_plugin_file(f) == ["test-scale"]   # names, also on a reload
    new = get("test-scale")
    assert new is not old
    assert np.array_equal(new(SR).process(np.ones(2)), -2 * np.ones(2))


def test_reload_removes_plugins_no_longer_in_the_file(clean_registry, tmp_path):
    f = tmp_path / "scale.py"
    write(f, extra='''
@register
class Other(Processor):
    name = "test-other"

    def process_block(self, block):
        return block
''')
    assert clean_registry.load_plugin_file(f) == ["test-other", "test-scale"]
    write(f)
    assert clean_registry.load_plugin_file(f) == ["test-scale"]
    with pytest.raises(LookupError):
        get("test-other")


@pytest.mark.parametrize("broken, where", [
    ("this is not python\n", "line"),
    ("\nraise RuntimeError('oops')\n", "(line 12)"),
])
def test_failed_reload_keeps_the_previous_version(clean_registry, tmp_path, broken, where):
    f = tmp_path / "scale.py"
    write(f)
    clean_registry.load_plugin_file(f)
    good = get("test-scale")
    write(f, k=5.0, extra=broken)                       # registers, then fails
    with pytest.raises(PluginError, match=r"line") as info:
        clean_registry.load_plugin_file(f)
    assert where in str(info.value)
    assert get("test-scale") is good                    # not the half-loaded new one
    assert get("test-scale")(SR).p.k == 2.0


def test_reload_cannot_take_a_builtin_name(clean_registry, tmp_path):
    f = tmp_path / "scale.py"
    write(f)
    clean_registry.load_plugin_file(f)
    f.write_text(PLUGIN.format(k=1.0, expr="block").replace("test-scale", "gain"))
    with pytest.raises(PluginError, match="already used"):
        clean_registry.load_plugin_file(f)
    assert get("gain").__module__ == "dspbook.plugins.effects"
    assert get("test-scale")(SR).p.k == 2.0


def test_rename_of_the_class_keeps_the_plugin_name(clean_registry, tmp_path):
    f = tmp_path / "scale.py"
    write(f)
    clean_registry.load_plugin_file(f)
    f.write_text(PLUGIN.format(k=2.0, expr="block").replace("class Scale", "class Renamed"))
    assert clean_registry.load_plugin_file(f) == ["test-scale"]
    assert get("test-scale").__name__ == "Renamed"


def test_reload_within_one_second_runs_the_new_code(clean_registry, tmp_path):
    """Same size, same mtime: a bytecode cache would run the old code."""
    f = tmp_path / "scale.py"
    write(f, expr="0.5 * block")
    clean_registry.load_plugin_file(f)
    stamp = os.stat(f).st_mtime
    write(f, expr="0.7 * block")
    os.utime(f, (stamp, stamp))
    clean_registry.load_plugin_file(f)
    assert np.allclose(get("test-scale")(SR).process(np.ones(2)), 0.7)


def test_failed_first_load_leaves_nothing_behind(clean_registry, tmp_path, monkeypatch):
    """Not even plugins registered by a helper module the file imported."""
    helper = tmp_path / "dspbook_test_helper.py"
    helper.write_text(PLUGIN.format(k=1.0, expr="block").replace("test-scale", "test-helper"))
    monkeypatch.syspath_prepend(str(tmp_path))
    f = tmp_path / "broken.py"
    f.write_text("import dspbook_test_helper\nraise RuntimeError('oops')\n")
    before = set(clean_registry._registry)
    with pytest.raises(PluginError, match="oops"):
        clean_registry.load_plugin_file(f)
    assert set(clean_registry._registry) == before
    assert clean_registry._module_name(f) not in sys.modules
    sys.modules.pop("dspbook_test_helper", None)


def test_instrument_values_are_checked_against_the_queued_ones():
    """With lo < hi required: lo=1.5 then hi=1.2 must be refused when queued
    (each is fine against the applied values), and hi=5 then lo=3 accepted."""
    from dspbook.core.plugin import Instrument, Param

    class Range(Instrument):
        name = "test-range"
        params = (Param("lo", 1.0), Param("hi", 2.0))

        def validate(self, p):
            if not p.lo < p.hi:
                raise ValueError("lo must be below hi")

        def note_on(self, note, velocity=1.0):
            pass

        def note_off(self, note):
            pass

        def render(self, n):
            return np.zeros(n)

        def generate(self, duration):
            raise NotImplementedError

    src = InstrumentSource(Range(SR))
    src.set_param("lo", 1.5)
    with pytest.raises(ValueError, match="below"):
        src.set_param("hi", 1.2)
    src.set_param("hi", 5.0)
    src.set_param("lo", 3.0)
    src.read(16, None)                                  # no error in the audio thread
    assert (src.instrument.p.lo, src.instrument.p.hi) == (3.0, 5.0)
