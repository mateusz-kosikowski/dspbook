"""Equalizers and crossovers (Chapter 10)."""

import numpy as np

from .iir import butterworth_sos, rbj_biquad


def parametric_eq(bands, sr):
    """Parametric equalizer as a cascade of biquads.
    bands: a list of (kind, f0, q, gain_dB), e.g.
    [("lowshelf", 100, 0.7, 3), ("peak", 2500, 1.5, -4)].
    Returns the matrix of SOS sections (b0 b1 b2 a0 a1 a2)."""
    sos = [np.concatenate(rbj_biquad(kind, f0, sr, q, g))
           for kind, f0, q, g in bands]
    return np.array(sos).reshape(-1, 6)


def linkwitz_riley(order, cutoff, sr):
    """Linkwitz–Riley crossover of order 4 or 8: each band
    is a Butterworth filter of order order/2 applied
    twice. Both bands are at -6 dB at the crossover point
    and in phase, so their sum has a flat magnitude
    response (it is an allpass).
    Returns (sos_low, sos_high)."""
    if order not in (4, 8):
        raise ValueError("LR crossover order: 4 or 8")
    lp = butterworth_sos(order // 2, cutoff, sr, "lowpass")
    hp = butterworth_sos(order // 2, cutoff, sr, "highpass")
    return np.vstack([lp, lp]), np.vstack([hp, hp])
