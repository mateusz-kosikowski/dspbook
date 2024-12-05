"""MDCT - the basis of the MP3/AAC/Opus/Vorbis codecs (Chapter 21)."""

import numpy as np


def sine_window(N):
    """A window that meets the Princen–Bradley condition:
    w[n]² + w[n + N/2]² = 1."""
    return np.sin(np.pi * (np.arange(N) + 0.5) / N)


def _basis(M):
    n = np.arange(2 * M)
    k = np.arange(M)[:, None]
    return np.cos(np.pi / M * (n + 0.5 + M / 2) * (k + 0.5))


def mdct(frame):
    """2M samples → M coefficients (critical sampling)."""
    return _basis(len(frame) // 2) @ frame


def imdct(X):
    """M coefficients → 2M samples with time-domain
    aliasing that cancels on overlap-add (TDAC)."""
    M = len(X)
    return (2 / M) * (_basis(M).T @ X)


def mdct_analysis(x, M):
    """Frames of 2M every M samples with a sine window."""
    w = sine_window(2 * M)
    xp = np.pad(x, (M, M + (-len(x)) % M))
    return np.array([mdct(xp[s:s + 2 * M] * w)
                     for s in range(0, len(xp) - M, M)])


def mdct_synthesis(C, M, length):
    w = sine_window(2 * M)
    y = np.zeros(M * (len(C) + 1))
    for i, X in enumerate(C):
        y[i * M:i * M + 2 * M] += imdct(X) * w
    return y[M:M + length]
