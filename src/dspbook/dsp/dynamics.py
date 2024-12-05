"""Dynamics processors (Chapter 15).

Compressor structure (Giannoulis, Massberg, Reiss 2012):
level detector [dB] → gain computer →
smoothing (attack/release) → multiplying the signal.
"""

import numpy as np


def time_constant(ms, sr):
    """Coefficient of a one-pole filter: after `ms` the step
    response reaches 1 - 1/e ≈ 63%."""
    return np.exp(-1000.0 / (ms * sr)) if ms > 0 else 0.0


def envelope_peak(x, sr, attack_ms=1.0, release_ms=100.0):
    """Peak detector: rises fast, falls slowly."""
    aa = time_constant(attack_ms, sr)
    ar = time_constant(release_ms, sr)
    env = np.empty(len(x))
    e = 0.0
    for n, v in enumerate(np.abs(x)):
        a = aa if v > e else ar
        e = a * e + (1 - a) * v
        env[n] = e
    return env


def envelope_rms(x, sr, window_ms=50.0):
    """RMS value: smoothed power, then the square root."""
    a = time_constant(window_ms, sr)
    p = np.empty(len(x))
    acc = 0.0
    for n, v in enumerate(x * x):
        acc = a * acc + (1 - a) * v
        p[n] = acc
    return np.sqrt(p)


def compressor_gain(level_db, threshold_db, ratio,
                    knee_db=0.0):
    """Static compressor curve with a soft knee.
    Returns the gain change in dB (≤ 0)."""
    x = np.asarray(level_db, dtype=float)
    over = x - threshold_db
    out = x.copy()
    hard = 2 * over > knee_db
    out[hard] = threshold_db + over[hard] / ratio
    if knee_db > 0:
        soft = np.abs(2 * over) <= knee_db
        out[soft] = x[soft] + ((1 / ratio - 1)
                    * (over[soft] + knee_db / 2) ** 2
                    / (2 * knee_db))
    return out - x


def expander_gain(level_db, threshold_db, ratio,
                  range_db=-80.0):
    """Downward expander: below the threshold a drop in
    level is multiplied by `ratio`. A gate = a large ratio."""
    x = np.asarray(level_db, dtype=float)
    g = np.where(x < threshold_db,
                 (ratio - 1) * (x - threshold_db), 0.0)
    return np.maximum(g, range_db)


def smooth_gain(gain_db, sr, attack_ms, release_ms,
                state=0.0):
    """Gain smoothing: attack when the gain falls
    (compression increases), release when it rises."""
    aa = time_constant(attack_ms, sr)
    ar = time_constant(release_ms, sr)
    out = np.empty(len(gain_db))
    g = state
    for n, target in enumerate(gain_db):
        a = aa if target < g else ar
        g = a * g + (1 - a) * target
        out[n] = g
    return out, g


def to_db(x, floor_db=-120.0):
    floor = 10 ** (floor_db / 20)
    return 20 * np.log10(np.maximum(np.abs(x), floor))


def compressor(x, sr, threshold_db=-20.0, ratio=4.0,
               attack_ms=5.0, release_ms=100.0,
               knee_db=6.0, makeup_db=0.0):
    level = to_db(x)
    g = compressor_gain(level, threshold_db, ratio, knee_db)
    g, _ = smooth_gain(g, sr, attack_ms, release_ms)
    return x * 10 ** ((g + makeup_db) / 20)


class LookaheadLimiter:
    """Limiter with lookahead that GUARANTEES
    |y| ≤ ceiling - without clipping.

    1. required attenuation t[n] = min(0, ceiling - level[n]),
    2. minimum of t over a window of L + 1 samples ahead,
    3. instant attack, exponential release,
    4. moving average of L + 1 values (smooth attack).
    An average of values that are each ≤ t[p] is also
    ≤ t[p], so at the peak p the attenuation is enough.
    The sound is delayed by L samples - that is the cost
    (latency). Several channels: one shared gain (keeps
    the stereo image).
    """

    def __init__(self, sr, ceiling_db=-1.0,
                 lookahead_ms=5.0, release_ms=80.0):
        L = int(round(lookahead_ms * sr / 1000))
        self.L = max(1, L)
        self.ceiling_db = ceiling_db
        self.ar = time_constant(release_ms, sr)
        self.targets = np.zeros(self.L)  # t[n] held ahead
        self.box = np.zeros(self.L)      # tail of the average
        self.g = 0.0                     # state [dB]
        self.audio = None                 # delayed signal

    def gain_db(self, level_db):
        L, n = self.L, len(level_db)
        win = np.lib.stride_tricks.sliding_window_view
        need = np.minimum(0.0, self.ceiling_db - level_db)
        t = np.concatenate([self.targets, need])
        hold = win(t, L + 1).min(axis=1)
        self.targets = t[n:]
        g = np.empty(n)
        state, ar = self.g, self.ar
        for i, h in enumerate(hold):
            if h < state:
                state = h
            else:
                state = ar * state + (1 - ar) * h
            g[i] = state
        self.g = state
        z = np.concatenate([self.box, g])
        self.box = z[n:]
        return win(z, L + 1).mean(axis=1)

    def process(self, x):
        if len(x) == 0:
            return np.array(x, dtype=float)
        x2 = x[:, None] if x.ndim == 1 else x
        if self.audio is None:
            self.audio = np.zeros((self.L, x2.shape[1]))
        level = to_db(np.max(np.abs(x2), axis=1))
        gain = 10 ** (self.gain_db(level) / 20)
        stream = np.concatenate([self.audio, x2])
        n = len(x2)
        delayed, self.audio = stream[:n], stream[n:]
        return (delayed * gain[:, None]).reshape(x.shape)
