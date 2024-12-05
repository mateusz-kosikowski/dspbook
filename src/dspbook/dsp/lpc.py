"""Linear prediction and formants (Chapter 20)."""

import numpy as np

from .windows import hamming


def autocorrelation(x, order):
    """r[k] = Σ x[n] x[n+k] for k = 0..order."""
    return np.array([x[:len(x) - k] @ x[k:]
                     for k in range(order + 1)])


def levinson_durbin(r, order):
    """Solves the Yule–Walker equations in O(p²).
    Returns (a with a[0] = 1, the prediction error,
    the reflection coefficients k).

    When the prediction error falls to zero (silence or
    a fully predictable signal), we stop early:
    higher orders add nothing, and dividing by 0
    would give NaN.
    """
    a = np.zeros(order + 1)
    a[0] = 1.0
    err = r[0]
    k = np.zeros(order)
    for i in range(1, order + 1):
        if err <= 1e-12 * max(r[0], 1e-300):
            break
        acc = r[i] + a[1:i] @ r[i - 1:0:-1]
        k[i - 1] = -acc / err
        rev = a[i - 1::-1][:i]
        a[1:i + 1] = a[1:i + 1] + k[i - 1] * rev
        err *= 1 - k[i - 1] ** 2
    return a, err, k


def lpc(x, order):
    """Coefficients of the filter A(z) = 1 + Σ a_k z^-k:
    the model x[n] ≈ -Σ a_k x[n-k]."""
    xw = x * hamming(len(x), periodic=False)
    r = autocorrelation(xw, order)
    a, err, _ = levinson_durbin(r, order)
    return a, err


def formants(a, sr, min_hz=90.0, max_bw=400.0):
    """Formants from the poles of 1/A(z): the frequency
    from the angle, the bandwidth from the pole radius."""
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0]
    f = np.angle(roots) * sr / (2 * np.pi)
    bw = -np.log(np.abs(roots)) * sr / np.pi
    ok = (f > min_hz) & (bw < max_bw)
    order = np.argsort(f[ok])
    return f[ok][order], bw[ok][order]
