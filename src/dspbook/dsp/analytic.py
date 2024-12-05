"""Hilbert transform and the analytic signal (Chapter 9)."""

import numpy as np

from .windows import get_window


def analytic_signal(x):
    """z = x + j·H{x}: we zero the negative frequencies
    and double the positive ones (DC and Nyquist unchanged)."""
    N = len(x)
    h = np.zeros(N)
    h[0] = 1.0
    if N % 2 == 0:
        h[N // 2] = 1.0
        h[1:N // 2] = 2.0
    else:
        h[1:(N + 1) // 2] = 2.0
    return np.fft.ifft(np.fft.fft(x) * h)


def envelope(x):
    """Amplitude envelope: |z|."""
    return np.abs(analytic_signal(x))


def instantaneous_frequency(x, sr):
    """f(t) = (1/2π) dφ/dt from the phase of the analytic
    signal (length len(x) - 1)."""
    phase = np.unwrap(np.angle(analytic_signal(x)))
    return np.diff(phase) * sr / (2 * np.pi)


def hilbert_fir(numtaps, window="hamming"):
    """FIR approximation of the Hilbert transformer
    (for real-time use): h[n] = 2/(πn) for odd n,
    0 for even n, with a window.
    The real part must be delayed by (numtaps-1)/2."""
    if numtaps % 2 == 0:
        raise ValueError("numtaps must be odd")
    n = np.arange(numtaps) - (numtaps - 1) // 2
    h = np.zeros(numtaps)
    odd = n % 2 != 0
    h[odd] = 2 / (np.pi * n[odd])
    return h * get_window(window, numtaps, periodic=False)
