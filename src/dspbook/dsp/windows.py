"""Window functions (Chapter 6).

The periodic window (periodic=True) is used in spectral
analysis and the STFT, the symmetric one in FIR filter design.
"""

import numpy as np


def cosine_sum(N, coeffs, periodic=True):
    """w[n] = Σ (-1)^k a_k cos(2πkn / M),
    M = N (periodic) or N - 1 (symmetric)."""
    if N == 1:
        return np.ones(1)
    M = N if periodic else N - 1
    n = np.arange(N)
    w = np.zeros(N)
    for k, a in enumerate(coeffs):
        w += (-1) ** k * a * np.cos(2 * np.pi * k * n / M)
    return w


def rectangular(N, periodic=True):
    return np.ones(N)


def hann(N, periodic=True):
    return cosine_sum(N, (0.5, 0.5), periodic)


def hamming(N, periodic=True):
    return cosine_sum(N, (0.54, 0.46), periodic)


def blackman(N, periodic=True):
    return cosine_sum(N, (0.42, 0.5, 0.08), periodic)


def kaiser(N, beta=8.6, periodic=False):
    """Kaiser window: w[n] = I0(β sqrt(1 - r²)) / I0(β)."""
    if N == 1:
        return np.ones(1)
    M = N if periodic else N - 1
    r = 2 * np.arange(N) / M - 1
    arg = beta * np.sqrt(np.clip(1 - r**2, 0, None))
    return np.i0(arg) / np.i0(beta)


WINDOWS = {
    "rectangular": rectangular,
    "hann": hann,
    "hamming": hamming,
    "blackman": blackman,
    "kaiser": kaiser,
}


def get_window(name, N, periodic=True):
    if isinstance(name, np.ndarray):
        return name
    try:
        fn = WINDOWS[name]
    except KeyError:
        msg = f"unknown window {name!r}"
        raise ValueError(msg) from None
    if fn is kaiser:
        return kaiser(N, periodic=periodic)
    return fn(N, periodic)


def coherent_gain(w):
    """Gain for a sinusoid (the mean of the window)."""
    return np.mean(w)


def enbw_bins(w):
    """Equivalent noise bandwidth in bins:
    ENBW = N Σw² / (Σw)²."""
    return len(w) * np.sum(w**2) / np.sum(w) ** 2
