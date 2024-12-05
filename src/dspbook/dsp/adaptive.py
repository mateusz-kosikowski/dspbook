"""Adaptive filters: LMS, NLMS, RLS (Chapter 12).

Every function takes the input x and the desired signal d
and returns (output y, error e, final weights w).
"""

import numpy as np


def lms(x, d, n_taps, mu):
    """w ← w + μ e[n] u[n],  e[n] = d[n] - wᵀu[n]."""
    w = np.zeros(n_taps)
    u = np.zeros(n_taps)            # x[n], x[n-1], ...
    y, e = np.zeros(len(x)), np.zeros(len(x))
    for n in range(len(x)):
        u = np.roll(u, 1)
        u[0] = x[n]
        y[n] = w @ u
        e[n] = d[n] - y[n]
        w += mu * e[n] * u
    return y, e, w


def nlms(x, d, n_taps, mu=0.5, eps=1e-6):
    """LMS with the step size normalized by the input energy:
    convergence does not depend on the signal level."""
    w = np.zeros(n_taps)
    u = np.zeros(n_taps)
    y, e = np.zeros(len(x)), np.zeros(len(x))
    for n in range(len(x)):
        u = np.roll(u, 1)
        u[0] = x[n]
        y[n] = w @ u
        e[n] = d[n] - y[n]
        w += mu * e[n] * u / (eps + u @ u)
    return y, e, w


def rls(x, d, n_taps, lam=0.999, delta=0.01):
    """Recursive least squares:
    fast convergence at a cost of O(N²) per sample.

    Without excitation (silence) P grows like λ^-n and after
    a few seconds overflows to inf/NaN. So when the trace
    of P exceeds a limit, we start again from P = I/δ.
    Rounding errors break the symmetry of P; with a small λ
    (0.99) P loses positive definiteness and the filter
    diverges, so we symmetrize P after every step.
    """
    p_limit = 1e4 * n_taps / delta
    w = np.zeros(n_taps)
    P = np.eye(n_taps) / delta
    u = np.zeros(n_taps)
    y, e = np.zeros(len(x)), np.zeros(len(x))
    for n in range(len(x)):
        u = np.roll(u, 1)
        u[0] = x[n]
        Pu = P @ u
        k = Pu / (lam + u @ Pu)
        y[n] = w @ u
        e[n] = d[n] - y[n]
        w += k * e[n]
        P = (P - np.outer(k, Pu)) / lam
        P = (P + P.T) / 2            # keep P symmetric
        if not 0 < np.trace(P) < p_limit:
            P = np.eye(n_taps) / delta
    return y, e, w


class StreamingNLMS:
    """NLMS for a stream of blocks (e.g. echo cancellation):
    the weights w, the input history u and its energy carry
    over between blocks. We update the energy ‖u‖² with the
    incoming and outgoing sample instead of recomputing it.
    adapt = False freezes the weights (e.g. in double talk).
    """

    def __init__(self, n_taps, mu=0.5, eps=1e-6):
        self.w = np.zeros(n_taps)
        self.u = np.zeros(n_taps)        # x[n], x[n-1], ...
        self.power = 0.0                 # ‖u‖²
        self.mu, self.eps = mu, eps
        self.adapt = True

    def process(self, x, d):
        """x: reference (loudspeaker), d: microphone.
        Returns (y - the estimated echo, e = d - y)."""
        y, e = np.empty(len(x)), np.empty(len(x))
        w, u = self.w, self.u
        for n, xn in enumerate(x):
            self.power += xn * xn - u[-1] * u[-1]
            u[1:] = u[:-1]
            u[0] = xn
            y[n] = w @ u
            e[n] = d[n] - y[n]
            if self.adapt:
                norm = self.eps + max(self.power, 0.0)
                w += self.mu * e[n] / norm * u
        return y, e

    def resize(self, n_taps):
        """New filter length; the common part is kept."""
        k = min(n_taps, len(self.w))
        w, u = np.zeros(n_taps), np.zeros(n_taps)
        w[:k], u[:k] = self.w[:k], self.u[:k]
        self.w, self.u = w, u
        self.power = float(u @ u)
