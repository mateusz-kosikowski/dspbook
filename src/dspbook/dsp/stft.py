"""Short-time Fourier transform (Chapter 7)."""

import numpy as np

from .windows import get_window


def frames(x, n_fft, hop):
    """Splits the signal into frames of length n_fft every
    hop samples (a view, without copying the data)."""
    windows = np.lib.stride_tricks.sliding_window_view
    view = windows(x, n_fft)
    return view[::hop]


def stft(x, n_fft=1024, hop=256, window="hann",
         center=True):
    """Returns the matrix S[m, k]: frame m, bin k.
    center=True: frame m is centered on sample m·hop; at the
    end we add one more hop of zeros, so that the last
    samples lie under the middle part of some window."""
    if center:
        x = np.pad(x, (n_fft // 2, n_fft // 2 + hop))
    w = get_window(window, n_fft)
    return np.fft.rfft(frames(x, n_fft, hop) * w, axis=1)


def istft(S, n_fft=1024, hop=256, window="hann",
          center=True, length=None):
    """Inverse STFT by overlap-add (OLA) with
    normalization by Σ w². Where Σ w² is close to zero
    (the edges), we do not divide - that would amplify errors.
    The frames alone do not tell the original length:
    without `length` we return hop·⌊L/hop⌋ samples, so to
    recover the whole signal, pass length = L."""
    w = get_window(window, n_fft)
    fr = np.fft.irfft(S, n=n_fft, axis=1) * w
    n_out = n_fft + hop * (len(fr) - 1)
    y = np.zeros(n_out)
    wsum = np.zeros(n_out)
    for m, f in enumerate(fr):
        y[m * hop:m * hop + n_fft] += f
        wsum[m * hop:m * hop + n_fft] += w**2
    ok = wsum > 1e-3 * wsum.max()
    y[ok] /= wsum[ok]
    if center:
        y = y[n_fft // 2:]
        if length is None:
            y = y[:len(y) - n_fft // 2 - hop]
    if length is not None:
        y = np.pad(y[:length], (0, max(0, length - len(y))))
    return y


def frame_times(n_frames, hop, sr):
    """Frame centers in seconds (for center=True)."""
    return np.arange(n_frames) * hop / sr


def griffin_lim(mag, n_fft=1024, hop=256, window="hann",
                n_iter=50, length=None, rng=None):
    """Recovers the phase from the magnitude spectrum alone:
    ISTFT and STFT in turn, keeping the known magnitude."""
    rng = np.random.default_rng(rng)
    phase = np.exp(2j * np.pi * rng.random(mag.shape))
    for _ in range(n_iter):
        x = istft(mag * phase, n_fft, hop, window,
                  length=length)
        S = stft(x, n_fft, hop, window)
        phase = np.exp(1j * np.angle(S))
    return istft(mag * phase, n_fft, hop, window,
                 length=length)
