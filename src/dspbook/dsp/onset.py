"""Onset and tempo detection (Chapter 20)."""

import numpy as np

from .stft import stft


def spectral_flux(x, n_fft=1024, hop=256):
    """Sum of the positive increases of the magnitude
    spectrum (log-compressed) between frames.
    Before the signal starts we assume silence."""
    M = np.log1p(100 * np.abs(stft(x, n_fft, hop)))
    diff = np.diff(M, axis=0, prepend=np.zeros_like(M[:1]))
    return np.maximum(diff, 0).sum(axis=1)


def pick_peaks(odf, sr_frames, delta=0.1, wait_s=0.05,
               avg_s=0.1):
    """A local maximum above the moving average + delta,
    at least `wait_s` after the previous one."""
    odf = odf / (np.max(odf) + 1e-12)
    w = max(1, int(avg_s * sr_frames))
    box = np.ones(2 * w + 1) / (2 * w + 1)
    mean = np.convolve(odf, box, mode="same")
    wait = int(wait_s * sr_frames)
    peaks, last = [], -wait - 1
    for i in range(len(odf) - 1):
        before = odf[i - 1] if i > 0 else 0.0
        if (odf[i] >= before and odf[i] > odf[i + 1]
                and odf[i] > mean[i] + delta
                and i - last > wait):
            peaks.append(i)
            last = i
    return np.array(peaks, dtype=int)


def onsets(x, sr, n_fft=1024, hop=256, delta=0.1):
    """Onset times in seconds.

    Note: a frame "sees" an onset before its center
    reaches it, so the results are early by about
    0.25 n_fft / f_s on average (for n_fft = 1024 at
    22.05 kHz: about 12 ms). This is the limit of the
    time resolution of the STFT - a shorter window
    reduces the error.
    """
    odf = spectral_flux(x, n_fft, hop)
    return pick_peaks(odf, sr / hop, delta) * hop / sr


def tempo(x, sr, hop=256, bpm_range=(60, 200)):
    """Tempo from the autocorrelation of the onset
    detection function. Returns NaN when the signal has
    no onsets or is too short for the range bpm_range."""
    odf = spectral_flux(x, hop=hop)
    odf = odf - odf.mean()
    if not np.any(np.abs(odf) > 1e-9):
        return np.nan
    r = np.correlate(odf, odf, mode="full")[len(odf) - 1:]
    fr = sr / hop
    lo = int(np.ceil(fr * 60 / bpm_range[1]))
    hi = min(int(fr * 60 / bpm_range[0]), len(r) - 1)
    if lo > hi:
        return np.nan
    lag = lo + int(np.argmax(r[lo:hi + 1]))
    return 60 * fr / lag
