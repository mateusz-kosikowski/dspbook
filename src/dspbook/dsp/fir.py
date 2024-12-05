"""FIR filter design by the window method (Chapter 9)."""

import numpy as np

from .windows import get_window, kaiser


def sinc_lowpass(numtaps, cutoff, sr, window="hamming"):
    """Ideal lowpass h[n] = 2 f_c sinc(2 f_c n), truncated
    by a window and normalized to a gain of 1 at 0 Hz.
    f_c = cutoff / sr (normalized frequency)."""
    fc = cutoff / sr
    n = np.arange(numtaps) - (numtaps - 1) / 2
    w = get_window(window, numtaps, periodic=False)
    h = 2 * fc * np.sinc(2 * fc * n) * w
    return h / np.sum(h)


def sinc_highpass(numtaps, cutoff, sr, window="hamming"):
    """Spectral inversion: δ[n - center] - h_LP[n].
    Requires an odd number of coefficients."""
    if numtaps % 2 == 0:
        raise ValueError("a high-pass filter needs "
                         "an odd number "
                         "of coefficients")
    h = -sinc_lowpass(numtaps, cutoff, sr, window)
    h[numtaps // 2] += 1
    return h


def sinc_bandpass(numtaps, low, high, sr, window="hamming"):
    """Difference of two lowpass filters,
    gain 1 at the center of the band."""
    fc1, fc2 = low / sr, high / sr
    n = np.arange(numtaps) - (numtaps - 1) / 2
    w = get_window(window, numtaps, periodic=False)
    h = (2 * fc2 * np.sinc(2 * fc2 * n)
         - 2 * fc1 * np.sinc(2 * fc1 * n)) * w
    f0 = (low + high) / 2 / sr
    gain = np.abs(np.sum(h * np.exp(-2j * np.pi * f0 * n)))
    return h / gain


def sinc_bandstop(numtaps, low, high, sr, window="hamming"):
    """Bandstop = δ - bandpass (without normalization)."""
    if numtaps % 2 == 0:
        raise ValueError("a bandstop filter needs "
                         "an odd number "
                         "of coefficients")
    fc1, fc2 = low / sr, high / sr
    n = np.arange(numtaps) - (numtaps - 1) / 2
    w = get_window(window, numtaps, periodic=False)
    h = -(2 * fc2 * np.sinc(2 * fc2 * n)
          - 2 * fc1 * np.sinc(2 * fc1 * n)) * w
    h[numtaps // 2] += 1
    return h


def kaiser_order(atten_db, transition_hz, sr):
    """Kaiser's formulas: the number of coefficients and β
    for an attenuation A [dB] and a transition band width."""
    dw = 2 * np.pi * transition_hz / sr
    n = (atten_db - 7.95) / (2.285 * dw) + 1
    numtaps = int(np.ceil(n))
    if atten_db > 50:
        beta = 0.1102 * (atten_db - 8.7)
    elif atten_db > 21:
        beta = (0.5842 * (atten_db - 21) ** 0.4
                + 0.07886 * (atten_db - 21))
    else:
        beta = 0.0
    return numtaps, beta


def kaiser_lowpass(cutoff, transition_hz, atten_db, sr):
    numtaps, beta = kaiser_order(atten_db, transition_hz,
                                 sr)
    numtaps |= 1                     # odd: type I
    return sinc_lowpass(numtaps, cutoff, sr,
                        window=kaiser(numtaps, beta))


def fir_filter(x, h):
    """FIR filtering: y[n] = Σ h[k] x[n-k],
    the result has the same length as x."""
    y = np.zeros(len(x))
    for k, hk in enumerate(h[:len(x)]):
        y[k:] += hk * x[:len(x) - k]
    return y
