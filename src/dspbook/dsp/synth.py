"""Sound synthesis (Chapter 19)."""

import numpy as np
from scipy.signal import lfilter

from .svf import SVF


def phase_ramp(freq, sr, n, phase0=0.0):
    """Phase normalized to [0, 1): a phase accumulator.
    freq can be an array (frequency modulation)."""
    inc = np.asarray(freq, float) / sr
    inc = np.broadcast_to(inc, (n,))
    acc = np.concatenate([[0], np.cumsum(inc)[:-1]])
    return (phase0 + acc) % 1


def poly_blep(t, dt):
    """Polynomial band-limited step correction (PolyBLEP).
    Smooths the discontinuity within ±dt of the step."""
    dt = np.broadcast_to(dt, np.shape(t))
    y = np.zeros_like(t)
    a = t < dt
    u = t[a] / dt[a]
    y[a] = 2 * u - u * u - 1
    b = t > 1 - dt
    u = (t[b] - 1) / dt[b]
    y[b] = u * u + 2 * u + 1
    return y


def saw_naive(phase):
    return 2 * phase - 1


def saw_polyblep(freq, sr, n, phase0=0.0):
    """Sawtooth with reduced aliasing."""
    p = phase_ramp(freq, sr, n, phase0)
    dt = np.broadcast_to(np.asarray(freq, float) / sr, (n,))
    return 2 * p - 1 - poly_blep(p, dt)


def square_polyblep(freq, sr, n, phase0=0.0):
    """Square = two steps per period, each corrected."""
    p = phase_ramp(freq, sr, n, phase0)
    dt = np.broadcast_to(np.asarray(freq, float) / sr, (n,))
    y = np.where(p < 0.5, 1.0, -1.0)
    y += poly_blep(p, dt)
    return y - poly_blep((p + 0.5) % 1, dt)


def subtractive(freq, sr, n, env, f_min, f_max, q=0.7071):
    """Subtractive synthesis: a PolyBLEP sawtooth through
    an SVF lowpass whose cutoff follows the envelope
    env ∈ [0, 1] exponentially:
    f_c = f_min (f_max / f_min)^env; the same envelope
    controls the loudness."""
    env = np.broadcast_to(np.asarray(env, float), (n,))
    cutoff = f_min * (f_max / f_min) ** env
    saw = saw_polyblep(freq, sr, n)
    return env * SVF(sr).process(saw, cutoff, q)


def additive(f0, sr, n, amps):
    """Additive synthesis: Σ a_k sin(2π k f0 t),
    harmonics above f_s/2 are skipped."""
    t = np.arange(n) / sr
    y = np.zeros(n)
    for k, a in enumerate(amps, start=1):
        if k * f0 < sr / 2:
            y += a * np.sin(2 * np.pi * k * f0 * t)
    return y


def fm(fc, fm_, index, sr, n, index_env=None):
    """FM synthesis (Chowning):
    y = sin(2π fc t + I(t) sin(2π fm t))."""
    t = np.arange(n) / sr
    I = index if index_env is None else index * index_env
    return np.sin(2 * np.pi * fc * t
                  + I * np.sin(2 * np.pi * fm_ * t))


def adsr(n, sr, attack=0.01, decay=0.1, sustain=0.7,
         release=0.2, note_off=None):
    """ADSR envelope (piecewise linear).

    note_off: the instant the key is released [s]; by
    default such that the release ends with the end of the
    sound, but not before the attack is over. Times shorter
    than one sample are treated as one sample.
    """
    dt = 1 / sr
    attack, decay, release = (max(v, dt) for v in
                              (attack, decay, release))
    t = np.arange(n) / sr
    if note_off is None:
        T = n / sr
        note_off = max(T - release, min(attack, T))
    knots = [0, attack, attack + decay]
    env = np.interp(t, knots, [0, 1, sustain])
    level = np.interp(note_off, knots, [0, 1, sustain])
    rel = t >= note_off
    fade = 1 - (t[rel] - note_off) / release
    env[rel] = level * np.clip(fade, 0, None)
    return env


def karplus_strong(freq, sr, n, decay=0.996, rng=None):
    """Plucked string (Karplus, Strong; tuning by
    Jaffe, Smith): a noise burst circulates in the loop
    y[n] = x[n] + ρ · A(z) · ½(y[n-N] + y[n-N-1]),
    ρ = decay (the loop gain).

    Averaging two samples delays by ½ sample, so the
    loop period is N + ½ + d. The fraction d comes from
    the Thiran allpass A(z) = (c + z⁻¹)/(1 + c z⁻¹),
    c = (1 - d)/(1 + d). Without it the loop period
    would be N + 1/2 and the string would be out of tune.
    The whole thing is linear, so one lfilter computes it.
    """
    rng = np.random.default_rng(rng)
    P = sr / freq                      # desired period
    if P < 3:  # validation
        raise ValueError("f too high (> f_s/3)")
    # d ∈ [0.1, 1.1): with d close to zero, the pole of the
    # Thiran filter (z = -c) lies close to z = -1 and decays slowly
    N = int(P - 0.5 - 0.1)
    d = P - 0.5 - N
    c = (1 - d) / (1 + d)
    x = np.zeros(n)
    x[:N] = rng.uniform(-1, 1, min(N, n))
    # denominator: (1 + c z⁻¹) - ρ/2 (1 + z⁻¹)(c + z⁻¹) z⁻ᴺ
    a = np.zeros(N + 3)
    a[0], a[1] = 1.0, c
    a[N:N + 3] -= decay / 2 * np.array([c, 1 + c, 1.0])
    return lfilter([1.0, c], a, x)


def midi_to_hz(note):
    """MIDI note number → frequency (A4 = 69 = 440 Hz)."""
    return 440.0 * 2 ** ((note - 69) / 12)


class ADSREnvelope:
    """ADSR envelope as a state machine - for live playing,
    when we do not know in advance when the key will be
    released. States: attack → decay → sustain,
    and after note_off → release from the current level.

    Each stage is computed from the sample counter `pos`,
    not by adding increments: a floating-point sum would
    depend on how the signal is split into blocks."""

    def __init__(self, sr, attack=0.01, decay=0.1,
                 sustain=0.7, release=0.2):
        self.n = {"attack": max(1, round(attack * sr)),
                  "decay": max(1, round(decay * sr)),
                  "release": max(1, round(release * sr))}
        self.sustain = sustain
        self.stage, self.pos = "idle", 0
        self.level = self.start = 0.0

    def note_on(self):
        """The attack starts from the current level."""
        self.stage, self.pos = "attack", 0
        self.start = self.level

    def note_off(self):
        if self.stage != "idle":
            self.stage, self.pos = "release", 0
            self.start = self.level

    @property
    def active(self):
        return self.stage != "idle"

    def _levels(self, p):
        r = (p + 1) / self.n[self.stage]
        if self.stage == "attack":
            return self.start + (1 - self.start) * r
        if self.stage == "decay":
            return 1 - (1 - self.sustain) * r
        return self.start * (1 - r)

    def render(self, n):
        out = np.empty(n)
        i = 0
        while i < n:
            if self.stage in ("idle", "sustain"):
                sus = self.stage == "sustain"
                out[i:] = self.sustain if sus else 0.0
                break
            total = self.n[self.stage]
            k = min(n - i, total - self.pos)
            pos = self.pos + np.arange(k)
            out[i:i + k] = self._levels(pos)
            self.level = out[i + k - 1]
            self.pos += k
            i += k
            if self.pos == total:
                self.stage = {"attack": "decay",
                              "decay": "sustain",
                              "release": "idle"}[self.stage]
                self.pos, self.start = 0, self.level
        return out


class Voice:
    """One voice: a PolyBLEP oscillator and an ADSR envelope.
    The oscillator phase carries over between blocks."""

    def __init__(self, sr, wave="saw", **adsr_params):
        self.sr, self.wave = sr, wave
        self.env = ADSREnvelope(sr, **adsr_params)
        self.note, self.freq, self.gain = None, 0.0, 0.0
        self.phase = 0.0

    def start(self, note, velocity=1.0):
        """A new voice starts at phase 0; a voice stolen from
        another note keeps its phase and envelope level -
        otherwise the waveform would jump and click."""
        if not self.env.active:
            self.phase = 0.0
        self.note, self.freq = note, midi_to_hz(note)
        self.gain = velocity
        self.env.note_on()

    def render(self, n):
        osc = (saw_polyblep if self.wave == "saw"
               else square_polyblep)
        y = osc(self.freq, self.sr, n, self.phase)
        step = n * self.freq / self.sr
        self.phase = (self.phase + step) % 1
        return self.gain * y * self.env.render(n)


class PolySynth:
    """Polyphonic synthesizer: assigns voices to notes;
    when no voice is free, we take the oldest one
    (voice stealing)."""

    def __init__(self, sr, voices=8, wave="saw", **adsr):
        self.voices = [Voice(sr, wave, **adsr)
                       for _ in range(voices)]
        self.order = []                    # oldest voice first

    def note_on(self, note, velocity=1.0):
        free = [v for v in self.voices if not v.env.active]
        v = free[0] if free else self.order[0]
        if v in self.order:
            self.order.remove(v)
        v.start(note, velocity)
        self.order.append(v)

    def note_off(self, note):
        for v in self.voices:
            if v.note == note and v.env.stage != "release":
                v.env.note_off()

    def render(self, n):
        out = np.zeros(n)
        for v in self.voices:
            if v.env.active:
                out += v.render(n)
        self.order = [v for v in self.order if v.env.active]
        return out
