"""Algorithmic reverb: Schroeder and FDN (Chapter 14)."""

import numpy as np
from scipy.linalg import hadamard
from scipy.signal import lfilter

from .blocks import flush_denormals
from .delay import feedback_comb, schroeder_allpass

SCHROEDER_COMBS_MS = (29.7, 37.1, 41.1, 43.7)
SCHROEDER_ALLPASS = ((5.0, 0.7), (1.7, 0.7))


def rt60_gain(delay, rt60, sr):
    """Gain of a loop with a delay of `delay` samples at
    which the signal falls by 60 dB in the time rt60:
    g = 10^(-3 D / (RT60 · f_s))."""
    return 10 ** (-3 * delay / (rt60 * sr))


def energy_decay_curve(h):
    """Schroeder's energy decay curve in dB:
    the energy still remaining from instant n on,
    relative to the total energy of the response."""
    edc = np.cumsum(np.asarray(h, float)[::-1] ** 2)[::-1]
    if edc[0] == 0:  # validation
        raise ValueError("the impulse response is silent")
    tiny = np.finfo(float).tiny
    return 10 * np.log10(np.maximum(edc / edc[0], tiny))


def decay_time(h, sr, top_db=-5.0, bottom_db=-35.0):
    """Reverberation time from the slope of the EDC: a line
    fitted between top_db and bottom_db, extended to -60 dB
    (T30 for -5…-35 dB, T20 for -5…-25 dB)."""
    edc = energy_decay_curve(h)
    if not edc.min() < bottom_db < top_db < 0:  # validation
        raise ValueError("the EDC does not reach bottom_db")
    i0 = int(np.argmax(edc < top_db))
    i1 = int(np.argmax(edc < bottom_db))
    t = np.arange(i0, i1) / sr
    slope = np.polyfit(t, edc[i0:i1], 1)[0]
    return -60.0 / slope


def schroeder_reverb(x, sr, rt60=1.5):
    """4 parallel comb filters + 2 allpass filters in
    series. Returns the reverb signal only."""
    wet = np.zeros(len(x))
    for ms in SCHROEDER_COMBS_MS:
        D = int(ms * sr / 1000)
        wet += feedback_comb(x, D, rt60_gain(D, rt60, sr))
    wet /= len(SCHROEDER_COMBS_MS)
    for ms, g in SCHROEDER_ALLPASS:
        wet = schroeder_allpass(wet, int(ms * sr / 1000), g)
    return wet


FDN_DELAYS_MS = (29.3, 31.7, 37.9, 41.1,
                 43.3, 47.9, 53.3, 59.1)


class FDN:
    """Feedback delay network (Jot, Chaigne).

    N delay lines, a feedback matrix A (orthogonal
    Hadamard / sqrt(N) - it preserves energy), gains g_i
    that set RT60, and damping of high frequencies by
    a one-pole filter (so RT60 applies to low
    frequencies; high ones die away faster).

    The trick for fast processing: the input of line i
    appears at its output after D_i samples, so a block
    shorter than min(D_i) can be computed vectorized.
    The lines are ring buffers (as in FeedbackDelay).
    """

    def __init__(self, sr, rt60=2.0, damping=0.3,
                 delays_ms=FDN_DELAYS_MS):
        self.sr = sr
        self.D = [int(ms * sr / 1000) for ms in delays_ms]
        N = len(self.D)
        self.A = hadamard(N) / np.sqrt(N)
        self.set_rt60(rt60)
        self.damp = damping
        self.lines = [np.zeros(D) for D in self.D]
        self.pos = [0] * N
        self.lp_state = np.zeros(N)

    def set_rt60(self, rt60):
        """New reverberation time without cutting off the tail."""
        self.g = np.array([rt60_gain(D, rt60, self.sr)
                           for D in self.D])

    def process(self, x):
        y = np.empty(len(x))
        step = min(self.D)
        for s in range(0, len(x), step):
            y[s:s + step] = self._chunk(x[s:s + step])
        return y

    def _chunk(self, x):
        L = len(x)
        idx = [(p + np.arange(L)) % D
               for p, D in zip(self.pos, self.D)]
        pairs = zip(self.lines, idx)
        out = np.stack([ln[i] for ln, i in pairs])
        out = self._lowpass(out) * self.g[:, None]
        fb = flush_denormals(self.A @ out + x[None, :])
        for ln, i, f in zip(self.lines, idx, fb):
            ln[i] = f
        self.pos = [(p + L) % D
                    for p, D in zip(self.pos, self.D)]
        return out.sum(axis=0) / len(self.D)

    def _lowpass(self, v):
        """y[n] = (1 - d) v[n] + d y[n-1] in each line."""
        d = self.damp
        if d == 0:
            return v
        zi = (d * self.lp_state)[:, None]
        y, _ = lfilter([1 - d], [1, -d], v, axis=1, zi=zi)
        self.lp_state = flush_denormals(y[:, -1].copy())
        return y
