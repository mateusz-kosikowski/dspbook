"""Synthesizers (chapter 19)."""

from __future__ import annotations

import numpy as np

from ..core.plugin import Generator, Instrument, Param
from ..core.registry import register
from ..core.signal import Signal
from ..dsp import synth
from ..dsp.generators import note_to_midi

ADSR_PARAMS = (
    Param("attack", 0.01, "envelope attack", "s", min=0.0),
    Param("decay", 0.1, "envelope decay", "s", min=0.0),
    Param("sustain", 0.7, "sustain level", min=0.0, max=1.0),
    Param("release", 0.3, "envelope release", "s", min=1e-4),
)


def _env(plugin, n: int) -> np.ndarray:
    p = plugin.p
    return synth.adsr(n, plugin.sr, p.attack, p.decay, p.sustain, p.release)


@register
class PolyBlep(Generator):
    name = "polyblep"
    category = "synth"
    summary = "Band-limited saw/square oscillator (PolyBLEP) with ADSR"
    chapter = 19
    params = (
        Param("freq", 110.0, "frequency", "Hz", min=0.0),
        Param("wave", "saw", "waveform", choices=("saw", "square", "saw-naive")),
        Param("amp", 0.5, "peak amplitude", min=0.0, max=1.0),
        *ADSR_PARAMS,
    )

    def generate(self, duration: float) -> Signal:
        n = int(round(duration * self.sr))
        if self.p.wave == "saw":
            x = synth.saw_polyblep(self.p.freq, self.sr, n)
        elif self.p.wave == "square":
            x = synth.square_polyblep(self.p.freq, self.sr, n)
        else:
            x = synth.saw_naive(synth.phase_ramp(self.p.freq, self.sr, n))
        return Signal(self.p.amp * x * _env(self, n), self.sr, {"generator": self.name})


@register
class FM(Generator):
    name = "fm"
    category = "synth"
    summary = "Two-operator FM (Chowning); index follows the envelope"
    chapter = 19
    params = (
        Param("freq", 220.0, "carrier frequency", "Hz", min=0.0),
        Param("ratio", 1.4, "modulator/carrier frequency ratio", min=0.0),
        Param("index", 5.0, "modulation index", min=0.0),
        Param("amp", 0.5, "peak amplitude", min=0.0, max=1.0),
        *ADSR_PARAMS,
    )

    def generate(self, duration: float) -> Signal:
        n = int(round(duration * self.sr))
        env = _env(self, n)
        x = synth.fm(self.p.freq, self.p.freq * self.p.ratio, self.p.index, self.sr, n, env)
        return Signal(self.p.amp * x * env, self.sr, {"generator": self.name})


@register
class KarplusStrong(Generator):
    name = "karplus-strong"
    category = "synth"
    summary = "Plucked string"
    chapter = 19
    params = (
        Param("freq", 196.0, "frequency", "Hz", min=20.0),
        Param("decay", 0.996, "loop gain", min=0.0, max=1.0),
        Param("amp", 0.5, "peak amplitude", min=0.0, max=1.0),
        Param("seed", 0, "random seed"),
    )

    def generate(self, duration: float) -> Signal:
        n = int(round(duration * self.sr))
        x = synth.karplus_strong(self.p.freq, self.sr, n, self.p.decay, self.p.seed)
        peak = np.max(np.abs(x)) or 1.0
        return Signal(self.p.amp * x / peak, self.sr, {"generator": self.name})


@register
class Additive(Generator):
    name = "additive"
    category = "synth"
    summary = "Additive synthesis: harmonics with amplitude 1/k^slope"
    chapter = 19
    params = (
        Param("freq", 220.0, "fundamental", "Hz", min=0.0),
        Param("harmonics", 20, "number of harmonics", min=1),
        Param("slope", 1.0, "amplitude roll-off exponent", min=0.0),
        Param("odd_only", False, "odd harmonics only (square-like)"),
        Param("amp", 0.5, "peak amplitude", min=0.0, max=1.0),
        *ADSR_PARAMS,
    )

    def generate(self, duration: float) -> Signal:
        n = int(round(duration * self.sr))
        k = np.arange(1, self.p.harmonics + 1)
        amps = 1.0 / k**self.p.slope
        if self.p.odd_only:
            amps[k % 2 == 0] = 0.0
        x = synth.additive(self.p.freq, self.sr, n, amps)
        peak = np.max(np.abs(x)) or 1.0
        return Signal(self.p.amp * x / peak * _env(self, n), self.sr, {"generator": self.name})


def parse_steps(text: str) -> list[list[int]]:
    """'C4 E4+G4 - C5' -> [[60], [64, 67], [], [72]] (MIDI notes per step; '-' = rest)."""
    steps = []
    for token in text.split():
        steps.append([] if token == "-" else [note_to_midi(n) for n in token.split("+") if n])
    return steps


@register
class PolySynthInstrument(Instrument):
    name = "polysynth"
    summary = "Polyphonic PolyBLEP synth; playable live (note_on/note_off/render)"
    chapter = 19
    params = (
        Param("wave", "saw", "oscillator", choices=("saw", "square")),
        Param("voices", 8, "polyphony", min=1, max=64),
        Param("notes", "C4 E4 G4 C5+E5", "generate(): steps separated by spaces, "
                                          "chords joined with '+', '-' = rest"),
        Param("step", 0.25, "generate(): step length", "s", min=0.01, max=10.0),
        Param("gate", 0.8, "generate(): fraction of a step a note is held", min=0.05, max=1.0),
        Param("amp", 0.3, "output level", min=0.0, max=1.0),
        *ADSR_PARAMS,
    )
    ENGINE_PARAMS = ("wave", "voices", "attack", "decay", "sustain", "release")

    def validate(self, p) -> None:
        parse_steps(p.notes)

    def setup(self) -> None:
        if not hasattr(self, "engine"):
            self.engine = self._new_engine()

    def on_param_change(self, name: str) -> None:
        """Voice structure and envelopes apply to the next notes; sounding notes go on."""
        if name in self.ENGINE_PARAMS:
            old, self.engine = self.engine, self._new_engine()
            self._fading = [v for v in old.voices if v.env.active]

    def _new_engine(self) -> synth.PolySynth:
        p = self.p
        return synth.PolySynth(self.sr, p.voices, p.wave, attack=p.attack, decay=p.decay,
                               sustain=p.sustain, release=p.release)

    def note_on(self, note, velocity: float = 1.0) -> None:
        self.engine.note_on(note_to_midi(note) if isinstance(note, str) else int(note), velocity)

    def note_off(self, note) -> None:
        midi = note_to_midi(note) if isinstance(note, str) else int(note)
        self.engine.note_off(midi)
        for v in getattr(self, "_fading", []):
            if v.note == midi and v.env.stage != "release":
                v.env.note_off()

    def render(self, n: int) -> np.ndarray:
        out = self.engine.render(n)
        fading = getattr(self, "_fading", [])
        for v in fading:
            out += v.render(n)
        self._fading = [v for v in fading if v.env.active]
        return self.p.amp * out

    def generate(self, duration: float) -> Signal:
        p = self.p
        self.engine, self._fading = self._new_engine(), []
        n_total = max(0, int(round(duration * self.sr)))
        events: dict[int, list[tuple[str, int]]] = {}
        for k, notes in enumerate(parse_steps(p.notes)):
            on = int(round(k * p.step * self.sr))
            off = int(round((k + p.gate) * p.step * self.sr))
            for note in notes:
                events.setdefault(on, []).append(("on", note))
                events.setdefault(off, []).append(("off", note))
        out, pos = [], 0
        for t in sorted(set(events) | {n_total}):
            if t > n_total:
                break
            out.append(self.render(t - pos))
            pos = t
            for kind, note in sorted(events.get(t, []), key=lambda e: e[0] != "off"):
                (self.note_on if kind == "on" else self.note_off)(note)
        x = np.concatenate(out) if out else np.zeros(0)
        return Signal(x, self.sr, {"generator": self.name, "notes": p.notes})
