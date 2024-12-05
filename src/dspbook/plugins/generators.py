"""Test-signal generators (chapters 2–3)."""

from __future__ import annotations

from ..core.plugin import Generator, Param
from ..core.registry import register
from ..core.signal import Signal
from ..dsp import generators as g

AMP = Param("amp", 0.5, "peak amplitude", min=0.0, max=1.0)


def _signal(x, sr, name, **meta) -> Signal:
    return Signal(x, sr, {"generator": name, **meta})


@register
class Sine(Generator):
    name = "sine"
    summary = "Pure sine tone"
    chapter = 3
    params = (Param("freq", 440.0, "frequency", "Hz", min=0.0), AMP)

    def generate(self, duration: float) -> Signal:
        return _signal(g.sine(self.p.freq, duration, self.sr, self.p.amp), self.sr, self.name)


@register
class Chirp(Generator):
    name = "chirp"
    summary = "Linear frequency sweep"
    chapter = 3
    params = (
        Param("f0", 20.0, "start frequency", "Hz", min=0.0),
        Param("f1", 20000.0, "end frequency", "Hz", min=0.0),
        AMP,
    )

    def generate(self, duration: float) -> Signal:
        x = g.linear_chirp(self.p.f0, self.p.f1, duration, self.sr, self.p.amp)
        return _signal(x, self.sr, self.name)


@register
class ExpSweep(Generator):
    name = "exp-sweep"
    summary = "Exponential sweep for impulse-response measurement"
    chapter = 3
    params = (
        Param("f0", 20.0, "start frequency", "Hz", min=1.0),
        Param("f1", 20000.0, "end frequency", "Hz", min=1.0),
        AMP,
    )

    def generate(self, duration: float) -> Signal:
        x = g.exp_sweep(self.p.f0, self.p.f1, duration, self.sr, self.p.amp)
        return _signal(x, self.sr, self.name)


@register
class WhiteNoise(Generator):
    name = "white-noise"
    summary = "Gaussian white noise (amp = standard deviation)"
    chapter = 3
    params = (Param("amp", 0.1, "standard deviation", min=0.0, max=1.0), Param("seed", 0, "random seed"))

    def generate(self, duration: float) -> Signal:
        return _signal(g.white_noise(duration, self.sr, self.p.amp, self.p.seed), self.sr, self.name)


@register
class PinkNoise(Generator):
    name = "pink-noise"
    summary = "1/f noise (amp = standard deviation)"
    chapter = 3
    params = (Param("amp", 0.1, "standard deviation", min=0.0, max=1.0), Param("seed", 0, "random seed"))

    def generate(self, duration: float) -> Signal:
        return _signal(g.pink_noise(duration, self.sr, self.p.amp, self.p.seed), self.sr, self.name)


@register
class Impulse(Generator):
    name = "impulse"
    summary = "Single unit impulse"
    chapter = 3
    params = (Param("at", 0.0, "position", "s", min=0.0), Param("amp", 1.0, "height", min=-1.0, max=1.0))

    def generate(self, duration: float) -> Signal:
        return _signal(g.impulse(duration, self.sr, self.p.at, self.p.amp), self.sr, self.name)


@register
class SquareNaive(Generator):
    name = "square-naive"
    summary = "Square wave sampled from its definition (aliases)"
    chapter = 2
    params = (Param("freq", 440.0, "frequency", "Hz", min=0.0), AMP)

    def generate(self, duration: float) -> Signal:
        return _signal(g.square_naive(self.p.freq, duration, self.sr, self.p.amp), self.sr, self.name)


@register
class Chord(Generator):
    name = "chord"
    summary = "Sum of sines given as note names, e.g. notes=C4+E4+G4"
    chapter = 3
    params = (Param("notes", "C4+E4+G4", "notes joined with '+'"), AMP)

    def validate(self, p) -> None:
        notes = [n for n in p.notes.split("+") if n]
        if not notes:
            raise ValueError("chord needs at least one note")
        for n in notes:
            g.note_to_midi(n)

    def generate(self, duration: float) -> Signal:
        notes = [n for n in self.p.notes.split("+") if n]
        freqs = [g.note_to_hz(n) for n in notes]
        return _signal(g.chord(freqs, duration, self.sr, self.p.amp), self.sr, self.name, notes=notes)
