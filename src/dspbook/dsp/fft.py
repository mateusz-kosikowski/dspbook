"""The discrete Fourier transform and the FFT (Chapter 5)."""

import numpy as np


def dft(x):
    """DFT from the definition: X[k] = Σ x[n] e^(-j2πkn/N).

    Complexity O(N²): we multiply a vector by an N × N matrix.
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return W @ x


def idft(X):
    """Inverse DFT via conjugation:
    x = conj(DFT(conj X)) / N."""
    X = np.asarray(X, dtype=complex)
    return np.conj(dft(np.conj(X))) / len(X)


def _check_pow2(N):
    if N == 0 or N & (N - 1):
        raise ValueError(f"length {N} is not a power of 2")


def fft_radix2(x):
    """Recursive Cooley–Tukey FFT (decimation in time).

    X[k]       = E[k] + W^k O[k]
    X[k + N/2] = E[k] - W^k O[k],  W = e^(-j2π/N)
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)
    _check_pow2(N)  # validation
    if N == 1:
        return x.copy()
    E = fft_radix2(x[0::2])          # even samples
    O = fft_radix2(x[1::2])          # odd samples
    W = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    return np.concatenate([E + W * O, E - W * O])


def bit_reverse_indices(N):
    """Permutation that reverses the bit order of the index."""
    _check_pow2(N)  # validation
    bits = N.bit_length() - 1
    idx = np.arange(N)
    rev = np.zeros(N, dtype=int)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def fft_iterative(x):
    """Iterative FFT: bit-reversal permutation, then log2(N)
    stages of "butterflies" on blocks of size 2, 4, ..., N."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    X = x[bit_reverse_indices(N)]
    size = 2
    while size <= N:
        half = size // 2
        W = np.exp(-2j * np.pi * np.arange(half) / size)
        blocks = X.reshape(-1, size)
        a = blocks[:, :half].copy()
        b = blocks[:, half:] * W
        blocks[:, :half] = a + b
        blocks[:, half:] = a - b
        X = blocks.reshape(-1)
        size *= 2
    return X


def ifft_radix2(X):
    X = np.asarray(X, dtype=complex)
    return np.conj(fft_radix2(np.conj(X))) / len(X)


def next_pow2(n):
    """The smallest power of 2 not less than n."""
    return 1 << max(0, int(n) - 1).bit_length()


def bin_freqs(n_fft, sr):
    """Bin frequencies of the one-sided spectrum."""
    return np.arange(n_fft // 2 + 1) * sr / n_fft
