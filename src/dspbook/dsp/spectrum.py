"""Amplitude spectrum and power spectral density (Chapter 6)."""

import numpy as np

from .windows import get_window


def to_db(x, ref=1.0, floor_db=-120.0):
    """20 log10(|x| / ref), with a lower limit."""
    floor = ref * 10 ** (floor_db / 20)
    return 20 * np.log10(np.maximum(np.abs(x), floor) / ref)


def power_to_db(p, ref=1.0, floor_db=-120.0):
    """10 log10(p / ref)."""
    floor = ref * 10 ** (floor_db / 10)
    return 10 * np.log10(np.maximum(p, floor) / ref)


def amplitude_spectrum(x, sr, window="hann", n_fft=None):
    """One-sided spectrum scaled so that a sinusoid
    of amplitude A gives a peak of height ≈ A."""
    w = get_window(window, len(x))
    n_fft = n_fft or len(x)
    if n_fft < len(x):  # validation
        raise ValueError("n_fft < len(x): the FFT would "
                         "truncate the signal")
    X = np.fft.rfft(x * w, n_fft)
    mag = 2 * np.abs(X) / np.sum(w)
    mag[0] /= 2                       # DC component
    if n_fft % 2 == 0:
        mag[-1] /= 2                  # Nyquist bin
    freqs = np.arange(len(X)) * sr / n_fft
    return freqs, mag


def welch_psd(x, sr, n_fft=1024, hop=None, window="hann"):
    """Welch's method: the average of the periodograms
    of overlapping segments (V²/Hz)."""
    if len(x) < n_fft:  # validation
        raise ValueError(f"signal shorter than a segment "
                         f"n_fft = {n_fft}")
    hop = hop or n_fft // 2
    w = get_window(window, n_fft)
    starts = range(0, len(x) - n_fft + 1, hop)
    P = np.mean([np.abs(np.fft.rfft(x[s:s + n_fft] * w))**2
                 for s in starts], axis=0)
    P /= sr * np.sum(w**2)
    P[1:] *= 2                        # one-sided spectrum
    if n_fft % 2 == 0:
        P[-1] /= 2
    freqs = np.arange(len(P)) * sr / n_fft
    return freqs, P
