"""Reconstructing a signal from its samples (Chapter 4)."""

import numpy as np


def sinc_interpolate(x, sr, t):
    """Whittaker–Shannon formula: for a signal band-limited
    below f_s/2 the samples determine it completely:
        x(t) = Σ_n x[n] sinc(f_s t - n).
    t: the instants [s] at which we want the value.
    The sum is finite, so an error appears near the
    edges - full reconstruction needs infinitely
    many samples."""
    n = np.arange(len(x))
    t = np.atleast_1d(t)
    return np.sinc(sr * t[:, None] - n[None, :]) @ x
