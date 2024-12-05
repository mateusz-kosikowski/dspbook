"""State variable filter in the TPT topology (Chapters 10, 19).

A virtual analog filter (Zavalishin; in A. Simper's form).
It has the same response as the RBJ biquad, but its
state (two "capacitors" ic1, ic2) has a physical
meaning, so the frequency can be changed at every
sample without clicks and without losing stability.
"""

import numpy as np

from .blocks import TINY

MODES = ("lowpass", "bandpass", "highpass", "notch",
         "peak", "allpass")


class SVF:
    def __init__(self, sr):
        self.sr = sr
        self.ic1 = 0.0
        self.ic2 = 0.0

    def coefficients(self, cutoff, q):
        """g = tan(π f_c / f_s): prewarping as in the
        bilinear transform; k = 1/Q."""
        fc = np.asarray(cutoff, dtype=float)
        if np.any(fc <= 0) or np.any(fc >= self.sr / 2):  # validation
            raise ValueError("cutoff outside (0, f_s/2)")
        g = np.tan(np.pi * fc / self.sr)
        k = 1.0 / q
        a1 = 1.0 / (1.0 + g * (g + k))
        return k, a1, g * a1, g * g * a1

    def process(self, x, cutoff, q=0.7071, mode="lowpass"):
        """cutoff: a number or an array (modulation)."""
        if mode not in MODES:  # validation
            raise ValueError(f"mode: one of {MODES}")
        coeffs = self.coefficients(cutoff, q)
        k, a1, a2, a3 = (np.broadcast_to(c, np.shape(x))
                         for c in coeffs)
        low = np.empty(len(x))
        band = np.empty(len(x))
        ic1, ic2 = self.ic1, self.ic2
        for n, v0 in enumerate(x):
            v3 = v0 - ic2
            v1 = a1[n] * ic1 + a2[n] * v3
            v2 = ic2 + a2[n] * ic1 + a3[n] * v3
            ic1, ic2 = 2 * v1 - ic1, 2 * v2 - ic2
            low[n], band[n] = v2, v1
        # a decaying state must not sink into
        # denormal numbers (Chapter 11)
        self.ic1 = ic1 if abs(ic1) > TINY else 0.0
        self.ic2 = ic2 if abs(ic2) > TINY else 0.0
        k = k[0] if np.ndim(k) else k
        high = x - k * band - low
        return {"lowpass": low, "bandpass": k * band,
                "highpass": high, "notch": low + high,
                "peak": low - high,
                "allpass": low + high - k * band}[mode]
