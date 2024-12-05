"""Phase vocoder: time stretching and pitch shifting (Chapter 16)."""

from fractions import Fraction

import numpy as np

from .resample import resample_poly
from .stft import istft, stft


def time_stretch(x, rate, n_fft=2048, hop=512):
    """rate > 1 speeds up, rate < 1 slows down,
    the pitch does not change.

    For each output frame (every `hop`) we read the input
    at time t = m · rate (in frames), interpolate the
    magnitude and accumulate the phase increment of the bin.
    """
    S = stft(x, n_fft, hop)
    omega = 2 * np.pi * hop * np.arange(S.shape[1]) / n_fft
    steps = np.arange(0, len(S) - 1, rate)
    phase = np.angle(S[0])
    out = np.empty((len(steps), S.shape[1]), dtype=complex)
    for m, t in enumerate(steps):
        i, frac = int(t), t - int(t)
        mag = ((1 - frac) * np.abs(S[i])
               + frac * np.abs(S[i + 1]))
        out[m] = mag * np.exp(1j * phase)
        # deviation from the "nominal" increment ω·hop
        dphi = np.angle(S[i + 1]) - np.angle(S[i]) - omega
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
        phase += omega + dphi
    return istft(out, n_fft, hop, length=int(len(x) / rate))


def pitch_shift(x, semitones, n_fft=2048, hop=512):
    """Stretch time by r = 2^(s/12), then change f_s
    by 1/r: the length returns to the original, pitch × r."""
    r = Fraction(2 ** (semitones / 12))
    r = r.limit_denominator(200)
    y = time_stretch(x, 1 / float(r), n_fft, hop)
    y = resample_poly(y, r.denominator, r.numerator)
    return np.pad(y[:len(x)], (0, max(0, len(x) - len(y))))
