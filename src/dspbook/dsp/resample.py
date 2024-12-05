"""Sample rate conversion (Chapter 16)."""

from math import gcd

import numpy as np

from .fir import kaiser_lowpass


def upsample_zeros(x, L):
    """Inserts L - 1 zeros between the samples."""
    y = np.zeros(len(x) * L)
    y[::L] = x
    return y


def polyphase_interpolate(x, L, h):
    """Interpolation ×L without multiplying by the inserted
    zeros.

    Phase k of the filter (h[k], h[k+L], ...) computes the
    samples with indices nL + k:
        y[nL + k] = Σ_m h[mL + k] x[n - m].
    """
    y = np.zeros(len(x) * L)
    for k in range(L):
        phase = h[k::L]
        y[k::L] = np.convolve(x, phase)[:len(x)]
    return y


def resample_poly(x, up, down, atten_db=80.0):
    """Changes f_s by the factor up/down: polyphase
    interpolation ×up, filter, decimation ÷down.
    We compensate the filter delay (linear phase)."""
    g = gcd(up, down)
    up, down = up // g, down // g
    if up == down == 1:
        return np.array(x, dtype=float)
    h = _filter(up, down, atten_db)
    delay = (len(h) - 1) // 2
    xp = np.concatenate([x, np.zeros(delay // up + 2)])
    y = polyphase_interpolate(xp, up, h)[delay:]
    n_out = -(-len(x) * up // down)        # ceiling
    return y[::down][:n_out]


def _filter(up, down, atten_db):
    """Anti-aliasing/anti-imaging filter at f_s · up."""
    sr = float(up)               # input f_s = 1
    cutoff = 0.5 * min(1.0, up / down)
    transition = 0.1 * cutoff
    h = kaiser_lowpass(cutoff - transition / 2, transition,
                       atten_db, sr)
    return up * h


def resample(x, sr_in, sr_out):
    g = gcd(int(sr_in), int(sr_out))
    up, down = int(sr_out) // g, int(sr_in) // g
    return resample_poly(x, up, down)


def resample_linear(x, ratio):
    """The simplest linear interpolation (for comparison:
    no filter = aliasing). ratio = f_out / f_in."""
    t = np.arange(int(len(x) * ratio)) / ratio
    return np.interp(t, np.arange(len(x)), x)
