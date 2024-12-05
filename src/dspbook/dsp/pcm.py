"""Sample formats: PCM integers and interleaving (Chapter 1).

Inside a program, samples are floating-point numbers
in the range [-1, 1). In a WAV file they are usually
N-bit integers in the range [-2^(N-1), 2^(N-1) - 1].
"""

import numpy as np


def full_scale(bits):
    """2^(N-1): the value that corresponds to 1.0."""
    return float(2 ** (bits - 1))


def float_to_int(x, bits=16):
    """[-1, 1) → N-bit integers.

    We multiply and divide by THE SAME constant 2^(N-1),
    so writing and reading are exactly reversible; +1.0
    does not fit in the range and is clipped to
    2^(N-1) - 1.
    """
    fs = full_scale(bits)
    q = np.round(np.asarray(x, float) * fs)
    return np.clip(q, -fs, fs - 1).astype(np.int64)


def int_to_float(q, bits=16):
    """N-bit integers → [-1, 1)."""
    return np.asarray(q, float) / full_scale(bits)


def interleave(frames):
    """Matrix (n, k): n frames of k channels → the stream
    L R L R ... (interleaved), as the samples lie in a WAV
    file. Note: a list of channels [L, R] is a (k, n)
    matrix - transpose it first."""
    return np.asarray(frames).reshape(-1)


def deinterleave(data, n_channels):
    """Interleaved stream → matrix (n, k)."""
    data = np.asarray(data)
    if len(data) % n_channels:  # validation
        raise ValueError("length is not a multiple "
                         "of the number of channels")
    return data.reshape(-1, n_channels)
