"""Perceptual scales, MFCC and the chromagram (Chapters 20 and 21)."""

import warnings

import numpy as np

from .stft import stft


def hz_to_mel(f):
    """Mel scale (HTK variant)."""
    return 2595 * np.log10(1 + np.asarray(f) / 700)


def mel_to_hz(m):
    return 700 * (10 ** (np.asarray(m) / 2595) - 1)


def hz_to_bark(f):
    """Bark scale (Zwicker and Terhardt)."""
    f = np.asarray(f)
    return (13 * np.arctan(0.00076 * f)
            + 3.5 * np.arctan((f / 7500) ** 2))


def erb(f):
    """Equivalent rectangular bandwidth
    (Glasberg and Moore)."""
    return 24.7 * (4.37 * np.asarray(f) / 1000 + 1)


def mel_filterbank(n_mels, n_fft, sr, fmin=0.0, fmax=None,
                   norm="slaney"):
    """Matrix (n_mels, n_fft/2+1) of triangular filters
    spaced evenly on the mel scale."""
    fmax = fmax or sr / 2
    m = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax),
                    n_mels + 2)
    edges = mel_to_hz(m)
    f = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, len(f)))
    for i in range(n_mels):
        lo, mid, hi = edges[i:i + 3]
        rise = (f - lo) / (mid - lo)
        fall = (hi - f) / (hi - mid)
        fb[i] = np.maximum(0, np.minimum(rise, fall))
    empty = np.nonzero(fb.max(axis=1) == 0)[0]  # validation
    if len(empty):  # validation
        msg = (f"{len(empty)} mel filter(s) without an FFT "
               "bin: increase n_fft or decrease n_mels")
        warnings.warn(msg, stacklevel=2)
    if norm == "slaney":            # constant area under each filter
        fb *= (2 / (edges[2:] - edges[:-2]))[:, None]
    return fb


def dct_ii(x, axis=-1):
    """Type-II DCT with orthonormal normalization:
    C[k] = s_k Σ x[n] cos(π k (2n + 1) / (2N))."""
    x = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    N = x.shape[-1]
    n, k = np.arange(N), np.arange(N)[:, None]
    C = np.cos(np.pi * k * (2 * n + 1) / (2 * N))
    C *= np.sqrt(2 / N)
    C[0] /= np.sqrt(2)
    return np.moveaxis(x @ C.T, -1, axis)


def mel_spectrogram(x, sr, n_mels=40, n_fft=1024, hop=256):
    """Power in the mel bands, shape (frames, n_mels)."""
    P = np.abs(stft(x, n_fft, hop)) ** 2
    return P @ mel_filterbank(n_mels, n_fft, sr).T


def mfcc(x, sr, n_mfcc=13, n_mels=40, n_fft=1024, hop=256):
    """Mel-frequency cepstral coefficients:
    log of the band energies, then the DCT."""
    M = mel_spectrogram(x, sr, n_mels, n_fft, hop)
    return dct_ii(10 * np.log10(M + 1e-10))[:, :n_mfcc]


def chroma(x, sr, n_fft=4096, hop=1024, fmin=55.0):
    """Energy in the 12 pitch classes (C, C#, ..., B)."""
    P = np.abs(stft(x, n_fft, hop)) ** 2
    f = np.arange(n_fft // 2 + 1) * sr / n_fft
    ok = f >= fmin
    semitones = np.round(12 * np.log2(f[ok] / 440.0))
    pc = semitones.astype(int) + 9
    C = np.zeros((len(P), 12))
    for c in range(12):
        C[:, c] = P[:, ok][:, pc % 12 == c].sum(axis=1)
    peak = C.max(axis=1, keepdims=True)
    return C / np.maximum(peak, 1e-12)
