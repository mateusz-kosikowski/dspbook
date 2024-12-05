"""Quantization, dither and noise shaping (Chapters 2 and 8)."""

import numpy as np

DITHERS = ("none", "rpdf", "tpdf")


def quant_step(bits):
    """Quantization step Δ for the range [-1, 1)."""
    return 2.0 / 2**bits


def dither_noise(n, bits, kind, rng):
    """Dither noise: 'rpdf' - rectangular ±Δ/2,
    'tpdf' - triangular, the sum of two RPDF (±Δ).

    Random numbers are drawn in pairs (n, 2), so
    splitting the signal into blocks does not change
    the result.
    """
    if kind not in DITHERS:  # validation
        raise ValueError(f"dither: one of {DITHERS}")
    delta = quant_step(bits)
    if kind == "none":
        return np.zeros(n)
    if kind == "rpdf":
        return rng.uniform(-delta / 2, delta / 2, n)
    d = rng.uniform(-delta / 2, delta / 2, (n, 2))
    return d.sum(axis=1)


def quantize(x, bits, dither="none", rng=None):
    """Uniform quantization with optional dither."""
    rng = np.random.default_rng(rng)
    delta = quant_step(bits)
    d = dither_noise(len(x), bits, dither, rng)
    y = delta * np.round((x + d) / delta)
    return np.clip(y, -1.0, 1.0 - delta)


def noise_shaped_quantize(x, bits, h=(1.0,), state=None):
    """Quantization with error feedback.

    v[n] = x[n] - Σ h_k e[n-k],  y[n] = Q(v[n]),
    e[n] = Q(v[n]) - v[n]  (the error of the quantizer alone).
    The noise then has the transfer function 1 - Σ h_k z^-k;
    for h = (1,) this is the highpass filter 1 - z^-1.

    Clipping to the range [-1, 1) is done AFTER computing
    the error: the clipping error must not enter the loop,
    or it would grow without bound. Returns (y, state) -
    the state is the last errors e, needed for block-wise
    processing.
    """
    delta = quant_step(bits)
    h = [float(c) for c in h]
    e = [0.0] * len(h) if state is None else list(state)
    y = np.empty(len(x))
    for n, xn in enumerate(x):
        v = xn - sum(hk * ek for hk, ek in zip(h, e))
        yq = delta * round(v / delta)
        e = [yq - v] + e[:-1]
        y[n] = min(max(yq, -1.0), 1.0 - delta)
    return y, e


def snr_db(reference, test):
    """SNR = 10 log10(P_signal / P_error)."""
    err = np.asarray(test) - np.asarray(reference)
    ratio = np.sum(reference**2) / np.sum(err**2)
    return 10 * np.log10(ratio)


def theoretical_snr_db(bits):
    """SNR of a full-scale sinusoid: 6.02 N + 1.76 dB."""
    return 6.02 * bits + 1.76
