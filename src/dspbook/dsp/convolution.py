"""Convolution: direct, fast (FFT) and block-wise (Chapters 3, 9)."""

import numpy as np

from .fft import next_pow2


def convolve_direct(x, h):
    """y[n] = Σ_k h[k] x[n - k].

    A loop over the coefficients of h: each h[k] adds
    a shifted and scaled copy of x.
    """
    x = np.asarray(x, float)   # plain lists too
    y = np.zeros(len(x) + len(h) - 1)
    for k, hk in enumerate(h):
        y[k:k + len(x)] += hk * x
    return y


def fft_convolve(x, h):
    """Linear convolution via the FFT: we zero-pad to
    N ≥ len(x) + len(h) - 1, so that circular convolution
    equals linear convolution."""
    L = len(x) + len(h) - 1
    N = next_pow2(L)
    Y = np.fft.rfft(x, N) * np.fft.rfft(h, N)
    return np.fft.irfft(Y, N)[:L]


def overlap_add(x, h, block=1024):
    """Block convolution by the overlap-add method."""
    M = len(h)
    N = next_pow2(block + M - 1)
    H = np.fft.rfft(h, N)
    y = np.zeros(len(x) + M - 1)
    for s in range(0, len(x), block):
        xb = x[s:s + block]
        yb = np.fft.irfft(np.fft.rfft(xb, N) * H, N)
        n = len(xb) + M - 1
        y[s:s + n] += yb[:n]
    return y


class BlockFIR:
    """FIR filter for a stream of blocks (Chapter 3).

    Computing y[n] needs M - 1 samples from before the block,
    so we keep the tail of the previous block (filter state).
    The result does not depend on how the signal is split
    into blocks.
    """

    def __init__(self, h):
        self.h = np.asarray(h, dtype=float)
        self.history = np.zeros(len(self.h) - 1)

    def process(self, x):
        if len(x) == 0:
            return np.zeros(0)
        buf = np.concatenate([self.history, x])
        y = np.convolve(buf, self.h, mode="valid")
        if len(self.history):
            keep = len(self.history)
            self.history = buf[len(buf) - keep:]
        return y


class PartitionedConvolver:
    """Convolution with the impulse response split into
    blocks (UPOLS: uniformly partitioned overlap-save).

    A long response h (e.g. a 3 s reverb) is split into
    P partitions of B samples. Each input block costs
    one FFT of size 2B and P spectrum products, and the
    latency is only B samples. This is how real-time
    convolution reverb works.

    The spectrum line (FDL) is a ring buffer stored twice:
    fdl[i:i+P] always holds the spectra from the newest
    to the oldest - with no copying at every block.
    """

    def __init__(self, h, block=256):
        B = block
        P = -(-len(h) // B)              # ceiling division
        hp = np.zeros(P * B)
        hp[:len(h)] = h
        self.B, self.P = B, P
        parts = hp.reshape(P, B)
        self.H = np.fft.rfft(parts, 2 * B, axis=1)
        self.fdl = np.zeros((2 * P, B + 1), dtype=complex)
        self.i = 0                   # slot of the newest spectrum
        self.prev = np.zeros(B)

    def process_block(self, xb):
        """Processes exactly B samples."""
        X = np.fft.rfft(np.concatenate([self.prev, xb]))
        self.prev = xb.copy()
        self.i = (self.i - 1) % self.P
        self.fdl[self.i] = self.fdl[self.i + self.P] = X
        spectra = self.fdl[self.i:self.i + self.P]
        Y = np.einsum("pk,pk->k", spectra, self.H)
        y = np.fft.irfft(Y, 2 * self.B)
        return y[self.B:]          # overlap-save
