"""Nonlinearities, distortion and oversampling (Chapter 17)."""

import numpy as np

from .fir import sinc_lowpass
from .iir import FilterStream
from .resample import resample_poly


def hard_clip(x, threshold=1.0):
    """Hard clipping: a sharp corner = many
    high harmonics."""
    return np.clip(x, -threshold, threshold)


def soft_clip_tanh(x, drive=1.0):
    """tanh(k x) / tanh(k): gentle saturation,
    odd harmonics only. For k → 0 the curve
    becomes the straight line y = x."""
    if drive < 1e-6:
        return np.array(x, dtype=float)
    return np.tanh(drive * x) / np.tanh(drive)


def soft_clip_cubic(x, drive=1.0):
    """Cubic polynomial x - x³/3 (flattened
    for |x| > 1), normalized to ±1."""
    v = np.clip(drive * x, -1, 1)
    return 1.5 * (v - v**3 / 3)


def asymmetric(x, drive=1.0, bias=0.2):
    """Shifting the operating point adds even harmonics
    (a "tube" character) - and a DC component, which
    a DC filter removes afterwards.

    We normalize by a CONSTANT (the largest |y| for
    |x| ≤ 1), not by the peak of the current block:
    otherwise the result would depend on how the signal
    is split into blocks.
    """
    t = np.tanh
    y = t(drive * (x + bias)) - t(drive * bias)
    peak = max(t(drive * (1 + bias)) - t(drive * bias),
               t(drive * bias) - t(drive * (bias - 1)))
    return y / peak


SHAPES = {
    "hard": lambda x, k: hard_clip(k * x),
    "tanh": soft_clip_tanh,
    "cubic": soft_clip_cubic,
}


def oversampled(fn, x, factor=4):
    """A nonlinearity generates harmonics above f_s/2.
    We compute it at f_s · factor, then filter and
    decimate. Harmonics up to factor · f_s/2 are removed
    before decimation, so aliasing drops (by tens of dB)
    but does not vanish: higher harmonics still fold
    back at f_s · factor."""
    if factor == 1:
        return fn(x)
    up = resample_poly(x, factor, 1)
    return resample_poly(fn(up), 1, factor)[:len(x)]


class Oversampler:
    """Oversampling for a stream of blocks (Chapters 11, 17).

    Up: zero insertion + an FIR filter with state,
    down: the same filter + every `factor`-th sample.
    Latency: (len(h) - 1) / factor input samples.
    """

    def __init__(self, factor=4, taps_per_phase=16):
        self.L = factor
        # len(h) - 1 divisible by L
        n = 2 * factor * taps_per_phase + 1
        self.h = sinc_lowpass(n, 0.45, factor)  # f_s=factor
        self.up_f = FilterStream(factor * self.h)
        self.down_f = FilterStream(self.h)

    def latency(self):
        return (len(self.h) - 1) // self.L

    def process(self, x, fn):
        up = np.zeros(len(x) * self.L)
        up[::self.L] = x
        y = fn(self.up_f.process(up))
        return self.down_f.process(y)[::self.L]
