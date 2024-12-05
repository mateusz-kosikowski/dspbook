"""Filter responses: magnitude, phase, group delay (Chapters 4 and 8)."""

import numpy as np


def freq_response(b, a=(1.0,), n=1024, sr=2.0):
    """H(e^jω) = B(e^jω) / A(e^jω) for ω ∈ [0, π).

    Returns (frequencies in Hz, complex values).
    """
    w = np.pi * np.arange(n) / n
    def E(c):
        k = np.arange(len(c))
        return np.exp(-1j * np.outer(w, k))
    H = (E(b) @ np.asarray(b)) / (E(a) @ np.asarray(a))
    return w * sr / (2 * np.pi), H


def sos_response(sos, n=1024, sr=2.0):
    H = np.ones(n, dtype=complex)
    for s in sos:
        f, Hs = freq_response(s[:3], s[3:], n, sr)
        H *= Hs
    return f, H


def group_delay(b, a=(1.0,), n=1024, sr=2.0):
    """τ(ω) = -dφ/dω in samples, by the exact formula:
    for a polynomial C(e^jω) = Σ c_k e^-jωk the delay
    is Re{Σ k c_k e^-jωk / Σ c_k e^-jωk}, and
    τ = τ_B - τ_A. Differentiating the phase numerically
    gives jumps of π at the zeros of the response.
    At the zeros themselves (C = 0) the result is undefined."""
    w = np.pi * np.arange(n) / n

    def tau(c):
        c = np.asarray(c, dtype=float)
        E = np.exp(-1j * np.outer(w, np.arange(len(c))))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.real((E @ (np.arange(len(c)) * c))
                           / (E @ c))

    return w * sr / (2 * np.pi), tau(b) - tau(a)


def zeros_poles(b, a=(1.0,)):
    """Zeros and poles of H(z) = B(z)/A(z), where b, a are
    the coefficients of z⁰, z⁻¹, z⁻², ...

    We multiply the numerator and the denominator by z^(M-1)
    (M = number of coefficients of the longer polynomial):
    both become polynomials in z of the same degree, and
    the missing coefficients (trailing zeros) give roots
    at z = 0.
    """
    M = max(len(b), len(a))
    pad = lambda c: np.pad(np.asarray(c, float),
                           (0, M - len(c)))
    return np.roots(pad(b)), np.roots(pad(a))


def dtft(x, freqs, sr=2.0):
    """Discrete-time Fourier transform (DTFT)
    at arbitrary frequencies:
        X(f) = Σ_n x[n] e^(-j2π f n / f_s).
    Unlike in the DFT, f is continuous; the DFT is the
    DTFT sampled at f_k = k f_s / N."""
    n = np.arange(len(x))
    f = np.atleast_1d(freqs)
    return np.exp(-2j * np.pi * np.outer(f, n) / sr) @ x
