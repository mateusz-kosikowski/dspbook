"""Delay lines and the effects built on them (Chapter 13)."""

from math import comb

import numpy as np
from scipy.signal import lfilter

from .blocks import TINY, flush_denormals


class DelayLine:
    """Ring buffer with a fractional-delay read
    (linear interpolation)."""

    def __init__(self, max_delay):
        self.buf = np.zeros(int(np.ceil(max_delay)) + 2)
        self.w = 0                       # write index

    def write(self, x):
        self.buf[self.w] = x
        self.w = (self.w + 1) % len(self.buf)

    def read(self, delay):
        """The sample from `delay` samples ago (delay ≥ 1)."""
        pos = self.w - delay
        i = int(np.floor(pos))
        frac = pos - i
        N = len(self.buf)
        a, b = self.buf[i % N], self.buf[(i + 1) % N]
        return a + frac * (b - a)

    def write_block(self, x):
        idx = (self.w + np.arange(len(x))) % len(self.buf)
        self.buf[idx] = x
        self.w = (self.w + len(x)) % len(self.buf)

    def read_block(self, delays):
        """Vectorized read AFTER writing a block: sample i
        of the block delayed by delays[i] (≥ 0) samples.
        Requires len(delays) + max(delays) + 2 ≤ len(buf)."""
        n = len(delays)
        pos = self.w - n + np.arange(n) - delays
        i = np.floor(pos).astype(int)
        frac = pos - i
        N = len(self.buf)
        a, b = self.buf[i % N], self.buf[(i + 1) % N]
        return a + frac * (b - a)


def check_delay(D):
    """A feedback loop needs a delay of ≥ 1 sample:
    with D = 0 the output would depend on itself."""
    if D < 1:
        raise ValueError(f"delay {D} < 1 sample")


def feedback_comb(x, D, g):
    """y[n] = x[n] + g y[n - D]
    → H(z) = 1 / (1 - g z^-D)."""
    check_delay(D)  # validation
    a = np.zeros(D + 1)
    a[0], a[D] = 1.0, -g
    return lfilter([1.0], a, x)


def schroeder_allpass(x, D, g):
    """y[n] = -g x[n] + x[n-D] + g y[n-D]
    → |H| = 1 at all frequencies."""
    check_delay(D)  # validation
    b = np.zeros(D + 1)
    a = np.zeros(D + 1)
    b[0], b[D] = -g, 1.0
    a[0], a[D] = 1.0, -g
    return lfilter(b, a, x)


def echo(x, sr, delay_s, feedback=0.4, mix=0.5):
    """Echo with (positive) feedback, 0 ≤ g < 1:
    w[n] = x[n-D] + g w[n-D] - the successive repeats have
    amplitudes 1, g, g², ...; y = (1 - mix) x + mix · w."""
    D = int(round(delay_s * sr))
    check_delay(D)  # validation
    b = np.zeros(D + 1)
    b[D] = 1.0
    a = np.zeros(D + 1)
    a[0], a[D] = 1.0, -feedback
    return (1 - mix) * x + mix * lfilter(b, a, x)


def modulated_delay(x, sr, base_ms, depth_ms, rate_hz,
                    feedback=0.0, mix=0.5):
    """Delay modulated by an LFO.
    base ≈ 1–5 ms: flanger, base ≈ 15–30 ms: chorus."""
    base = base_ms * sr / 1000
    depth = depth_ms * sr / 1000
    line = DelayLine(base + depth + 2)
    y = np.empty(len(x))
    for n, xn in enumerate(x):
        lfo = np.sin(2 * np.pi * rate_hz * n / sr)
        d = line.read(base + depth * (1 + lfo) / 2 + 1)
        line.write(xn + feedback * d)
        y[n] = (1 - mix) * xn + mix * d
    return y


class FeedbackDelay:
    """Feedback delay loop, block version:
    v[n] = x[n] + g v[n-D],  returns w[n] = v[n-D].

    From this one element we build:
      comb        y = x + g w   (= v),
      echo        y = (1 - mix) x + mix · w,
      allpass     y = -g v + w.
    The output of the line depends only on the past, so
    stretches no longer than D are computed vectorized.
    The buffer is circular: v[n] is written to the slot
    from which we have just read v[n-D], so the cost of
    a block depends on its length, not on D.
    """

    def __init__(self, D, g):
        check_delay(D)  # validation
        self.buf = np.zeros(int(D))
        self.pos = 0                     # oldest sample
        self.g = g

    def process(self, x):
        D = len(self.buf)
        w_out = np.empty(len(x))
        for s in range(0, len(x), D):
            xb = x[s:s + D]
            idx = (self.pos + np.arange(len(xb))) % D
            w = self.buf[idx]
            self.buf[idx] = flush_denormals(xb + self.g * w)
            self.pos = (self.pos + len(xb)) % D
            w_out[s:s + len(xb)] = w
        return w_out

    def resize(self, D):
        """Changes the delay without clearing the contents:
        the newest samples stay, new slots are silence."""
        check_delay(D)  # validation
        old = np.roll(self.buf, -self.pos)  # oldest first
        if D <= len(old):
            self.buf = old[len(old) - D:].copy()
        else:
            pad = np.zeros(D - len(old))
            self.buf = np.concatenate([pad, old])
        self.pos = 0


def lagrange_fd(d, order=3):
    """Fractional delay with an FIR filter (Lagrange
    interpolation): h[k] = Π_{m≠k} (d - m) / (k - m).
    Most accurate when d lies close to order / 2."""
    if not 0 <= d <= order:
        raise ValueError("d must lie in [0, order]")
    k = np.arange(order + 1)
    h = np.ones(order + 1)
    for m in range(order + 1):
        others = k != m
        h[others] *= (d - m) / (k[others] - m)
    return h


def thiran_allpass(d, order=1):
    """Fractional delay with a Thiran allpass filter:
    |H| = 1, group delay ≈ d at low frequencies.
    Stable for d > K - 1 (K: the order).
      a_k = (-1)^k C(K,k) Π_n (d-K+n) / (d-K+k+n),
    n = 0..K, b = a in reverse order."""
    K = order
    if d <= K - 1:
        raise ValueError("Thiran requires d > order - 1")
    a = np.ones(K + 1)
    for k in range(1, K + 1):
        n = np.arange(K + 1)
        a[k] = ((-1) ** k * comb(K, k)
                * np.prod((d - K + n) / (d - K + k + n)))
    return a[::-1].copy(), a


class Phaser:
    """Phaser: a chain of first-order allpass filters
    A(z) = (c + z⁻¹) / (1 + c z⁻¹), whose cutoff frequency
    is swept by an LFO (logarithmically between fmin and
    fmax). The sum with the dry signal has notches where
    the phase of the chain = -π.
    """

    def __init__(self, sr, stages=4, fmin=200.0,
                 fmax=2000.0, rate=0.5, feedback=0.0):
        self.sr, self.stages = sr, stages
        self.fmin, self.fmax = fmin, fmax
        self.rate, self.feedback = rate, feedback
        self.x1 = np.zeros(stages)   # x[n-1] of each stage
        self.y1 = np.zeros(stages)   # y[n-1] of each stage
        self.last = 0.0              # for the feedback
        self.phase = 0.0             # LFO phase [cycles]

    def coefficients(self, n):
        """Coefficients for the next n samples. The LFO phase
        is accumulated (not computed from the sample index),
        so a change of rate causes no jump in frequency."""
        inc = self.rate / self.sr
        ph = self.phase + inc * np.arange(n)
        lfo = (1 + np.sin(2 * np.pi * ph)) / 2
        fc = self.fmin * (self.fmax / self.fmin) ** lfo
        w = np.tan(np.pi * fc / self.sr)
        return (w - 1) / (w + 1)

    def process(self, x):
        c = self.coefficients(len(x))
        y = np.empty(len(x))
        x1, y1, last = self.x1, self.y1, self.last
        for i, xi in enumerate(x):
            v = xi + self.feedback * last
            for s in range(self.stages):
                out = c[i] * v + x1[s] - c[i] * y1[s]
                x1[s], y1[s] = v, out
                v = out
            y[i] = last = v
        inc = self.rate / self.sr
        self.phase = (self.phase + inc * len(x)) % 1.0
        # clear the whole loop state, feedback included, of
        # denormal numbers (Chapter 11)
        flush_denormals(self.x1)
        flush_denormals(self.y1)
        self.last = last if abs(last) > TINY else 0.0
        return y
