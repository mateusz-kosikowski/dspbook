"""Cepstrum and pitch from the cepstrum (Chapter 20)."""

import numpy as np

from .pitch import is_silent, lag_range, parabolic
from .windows import hann


def real_cepstrum(x, n_fft=None):
    """c[q] = IDFT{ log |DFT{x}| }. The periodicity of the
    spectrum (harmonics every f0) gives a peak at q = f_s / f0;
    the spectral envelope (formants) stays at small q."""
    n_fft = n_fft or len(x)
    mag = np.abs(np.fft.rfft(x, n_fft))
    return np.fft.irfft(np.log(mag + 1e-12), n_fft)


def cepstral_pitch(frame, sr, fmin=50.0, fmax=1000.0,
                   share=0.6):
    """f0 from the cepstrum: the peak in the quefrency range
    [f_s/fmax, f_s/fmin]; NaN for silence.

    Peaks repeat every period (T, 2T, 3T, ...), and when T
    is not an integer, the first one spreads over two
    samples and can be lower than the second. So we sum
    each peak with its neighbors and take the FIRST one
    that reaches at least `share` of the highest.
    Sounds with only odd harmonics (square wave, clarinet)
    can give an octave error.
    """
    if is_silent(frame):
        return np.nan
    c = real_cepstrum(frame * hann(len(frame)))
    lo, hi = lag_range(sr, fmin, fmax, len(c) // 2)
    if lo >= hi:
        return np.nan
    seg = c[lo - 1:hi + 2]
    mid = seg[1:-1]
    peaks = lo + np.nonzero((mid > seg[:-2])
                            & (mid >= seg[2:]))[0]
    if len(peaks) == 0:
        return np.nan
    score = c[peaks - 1] + c[peaks] + c[peaks + 1]
    q = peaks[score >= share * score.max()][0]
    return sr / parabolic(c, q)
