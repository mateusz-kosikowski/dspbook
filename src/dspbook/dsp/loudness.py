"""Loudness measurement: LUFS (ITU-R BS.1770, EBU R 128)
and true peak (Chapter 15)."""

import numpy as np
from scipy.signal import sosfilt

from .resample import resample_poly


def k_weighting(sr):
    """K-weighting filter: a +4 dB shelf above about 1.7 kHz
    (effect of the head) and a highpass at about 38 Hz.
    Coefficients for any f_s from prototypes that give
    the values of the BS.1770 standard at 48 kHz."""
    K = np.tan(np.pi * 1681.974450955533 / sr)
    Q = 0.7071752369554196
    Vh = 10 ** (3.999843853973347 / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    shelf = [(Vh + Vb * K / Q + K * K) / a0,
             2 * (K * K - Vh) / a0,
             (Vh - Vb * K / Q + K * K) / a0,
             1.0, 2 * (K * K - 1) / a0,
             (1 - K / Q + K * K) / a0]
    K = np.tan(np.pi * 38.13547087602444 / sr)
    Q = 0.5003270373238773
    a0 = 1 + K / Q + K * K
    highpass = [1.0, -2.0, 1.0,
                1.0, 2 * (K * K - 1) / a0,
                (1 - K / Q + K * K) / a0]
    return np.array([shelf, highpass])


def block_powers(x, sr, block_s=0.4, overlap=0.75):
    """Mean power of the K-weighted signal in blocks
    (400 ms, 75% overlap), summed over channels.
    BS.1770 gives the surround channels (Ls, Rs) a weight of
    1.41; here we handle mono and stereo (weight 1)."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    n = int(round(block_s * sr))
    if len(x) < n:                  # shorter than one block
        return np.zeros(0)
    y = sosfilt(k_weighting(sr), x, axis=0)
    hop = int(round(n * (1 - overlap)))
    starts = range(0, len(y) - n + 1, hop)
    return np.array([np.mean(y[s:s + n] ** 2, axis=0).sum()
                     for s in starts])


def to_lufs(power):
    with np.errstate(divide="ignore"):
        return -0.691 + 10 * np.log10(power)


def integrated_loudness(x, sr):
    """Integrated loudness [LUFS] with gating:
    1) absolute gate at -70 LUFS (silence),
    2) relative gate: 10 LU below the mean
       of the blocks that passed gate 1."""
    z = block_powers(x, sr)
    z = z[to_lufs(z) > -70.0]
    if len(z) == 0:
        return -np.inf
    relative = to_lufs(np.mean(z)) - 10.0
    z = z[to_lufs(z) > relative]
    return float(to_lufs(np.mean(z)))


def momentary_loudness(x, sr):
    """Momentary loudness: 400 ms blocks every 100 ms."""
    return to_lufs(block_powers(x, sr))


def short_term_loudness(x, sr):
    """Short-term loudness: 3 s windows every 100 ms
    (EBU Tech 3341: at least 10 readings per second)."""
    return to_lufs(block_powers(x, sr, 3.0, 1 - 0.1 / 3))


def true_peak(x, sr):
    """True peak [dBTP]: the peak of the signal
    reconstructed between the samples. We compute it
    after oversampling (×4 at 48 kHz, BS.1770 Annex 2).
    The sample peak can be up to 3 dB lower.
    The interpolation filter has a finite bandwidth, so
    the result can come out slightly below the sample
    peak - we return the larger of the two values."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    if x.size == 0:
        return -np.inf
    factor = max(1, int(np.ceil(192000 / sr)))
    peak = 0.0
    for c in x.T:
        up = np.abs(resample_poly(c, factor, 1))
        peak = max(peak, up.max(), np.abs(c).max())
    with np.errstate(divide="ignore"):
        return float(20 * np.log10(peak))
