"""Test signals (Chapter 3)."""

import numpy as np

A4_HZ = 440.0
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F",
              "F#", "G", "G#", "A", "A#", "B")


def time_axis(duration, sr):
    """Sampling instants t_n = n / f_s."""
    return np.arange(int(round(duration * sr))) / sr


def sine(freq, duration, sr, amp=1.0, phase=0.0):
    """x[n] = A sin(2π f n / f_s + φ)."""
    t = time_axis(duration, sr)
    return amp * np.sin(2 * np.pi * freq * t + phase)


def linear_chirp(f0, f1, duration, sr, amp=1.0):
    """The frequency rises linearly from f0 to f1.

    The phase is the integral of the instantaneous frequency:
    φ(t) = 2π (f0 t + (f1 - f0) t² / (2T)).
    """
    t = time_axis(duration, sr)
    k = (f1 - f0) / duration
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    return amp * np.sin(phase)


def exp_sweep(f0, f1, duration, sr, amp=1.0):
    """Exponential sweep (Farina) for measuring
    an impulse response."""
    t = time_axis(duration, sr)
    L = duration / np.log(f1 / f0)
    phase = 2 * np.pi * f0 * L * (np.exp(t / L) - 1)
    return amp * np.sin(phase)


def exp_sweep_inverse(f0, f1, duration, sr):
    """Inverse filter of exp_sweep: the time-reversed signal
    with an envelope falling 6 dB/octave. The convolution
    sweep * inverse gives an impulse band-limited to [f0, f1]."""
    t = time_axis(duration, sr)
    L = duration / np.log(f1 / f0)
    sweep = exp_sweep(f0, f1, duration, sr)
    inv = sweep[::-1] * np.exp(-t / L)
    # normalization: 0 dB gain at the center of the band
    n = 2 * len(sweep)
    H = np.abs(np.fft.rfft(sweep, n) * np.fft.rfft(inv, n))
    k = int(round(np.sqrt(f0 * f1) * n / sr))
    return inv / H[k]


def white_noise(duration, sr, amp=1.0, rng=None):
    """White noise with a normal distribution."""
    rng = np.random.default_rng(rng)
    n = int(round(duration * sr))
    return amp * rng.standard_normal(n)


def pink_noise(duration, sr, amp=1.0, rng=None):
    """Pink noise: spectral density ~ 1/f.

    We shape the spectrum of white noise: amplitude ~ 1/sqrt(f).
    """
    rng = np.random.default_rng(rng)
    n = int(round(duration * sr))
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X), dtype=float)
    f[0] = 1.0                   # avoid division by 0
    X[0] = 0.0                   # no DC component
    x = np.fft.irfft(X / np.sqrt(f), n)
    return amp * x / np.std(x)


def impulse(duration, sr, at=0.0, amp=1.0):
    """Kronecker delta δ[n - n0]."""
    x = np.zeros(int(round(duration * sr)))
    x[int(round(at * sr))] = amp
    return x


def square_naive(freq, duration, sr, amp=1.0):
    """Square wave straight from the definition (aliased!):
    +A in the first half of the period, -A in the second.
    We compute it from the phase, not from the sign of a
    sine - near zero the sign depends on rounding errors."""
    phase = (freq * time_axis(duration, sr)) % 1.0
    return amp * np.where(phase < 0.5, 1.0, -1.0)


def note_to_midi(note):
    """'A4' -> 69, 'C#3' -> 49 (MIDI note number)."""
    name, octave = note[:-1].upper(), note[-1]
    if name not in NOTE_NAMES or not octave.isdigit():
        raise ValueError(f"unknown note {note!r}")
    return 12 * (int(octave) + 1) + NOTE_NAMES.index(name)


def note_to_hz(note):
    """'A4' -> 440.0, 'C#3' -> 138.59 (equal temperament:
    f = 440 · 2^((m - 69) / 12))."""
    return A4_HZ * 2 ** ((note_to_midi(note) - 69) / 12)


def chord(freqs, duration, sr, amp=1.0):
    """Sum of sinusoids with equal amplitudes."""
    x = sum(sine(f, duration, sr) for f in freqs)
    return amp * x / len(freqs)
