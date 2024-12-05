"""Noise reduction in the STFT domain (Chapter 7).

We assume that the start of the recording (noise_s seconds)
contains noise only - from it we estimate its power spectrum.
"""

import numpy as np

from .stft import istft, stft


def noise_psd(Y, sr, hop, noise_s):
    m = max(1, int(noise_s * sr / hop))
    return np.mean(np.abs(Y[:m]) ** 2, axis=0)


def spectral_subtraction(x, sr, noise_s=0.5, n_fft=1024,
                         hop=256, alpha=2.0, floor=0.02):
    """|Ŝ|² = max(|Y|² - α P̂_V, β² |Y|²), phase unchanged.
    Y: STFT of the noisy signal, P̂_V: noise power.
    α > 1 (oversubtraction) and the floor β limit
    "musical noise"."""
    Y = stft(x, n_fft, hop)
    Pv = noise_psd(Y, sr, hop, noise_s)
    P = np.abs(Y) ** 2
    mag = np.sqrt(np.maximum(P - alpha * Pv, floor**2 * P))
    return istft(mag * np.exp(1j * np.angle(Y)), n_fft, hop,
                 length=len(x))


def wiener(x, sr, noise_s=0.5, n_fft=1024, hop=256,
           floor=0.05, smooth=0.98):
    """Wiener filter G = ξ / (1 + ξ) with the a priori
    SNR ξ estimated by the "decision-directed" method
    (Ephraim, Malah 1984)."""
    Y = stft(x, n_fft, hop)
    Pv = np.maximum(noise_psd(Y, sr, hop, noise_s), 1e-12)
    out = np.empty_like(Y)
    prev = np.zeros(Y.shape[1])   # |Ŝ|² of the previous frame
    for m, Ym in enumerate(Y):
        post = np.abs(Ym) ** 2 / Pv      # a posteriori SNR
        xi = (smooth * prev / Pv
              + (1 - smooth) * np.maximum(post - 1, 0))
        G = np.maximum(xi / (1 + xi), floor)
        out[m] = G * Ym
        prev = np.abs(out[m]) ** 2
    return istft(out, n_fft, hop, length=len(x))
