"""Filter analysis for the response view (no Qt here).

``sections`` reads a filter plugin's own coefficients: ``coeffs`` (one
biquad ``(b, a)``), ``sos`` (rows ``[b0 b1 b2 a0 a1 a2]``) or ``h`` (FIR
taps). Only plugins in the ``filter`` category are read: an effect may keep
something else under the same name (``convolution-reverb``'s ``h`` is a
room response tens of thousands of samples long). With coefficients the
view can draw the group delay and, up to ``MAX_ROOTS`` coefficients per
section, the poles and zeros; for any other processor only the magnitude is
measured from the impulse response.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.plugin import Processor
from ..dsp.response import group_delay, zeros_poles

Section = tuple[np.ndarray, np.ndarray]
MAX_ROOTS = 512               # longer polynomials: roots are slow and meaningless to plot


def sections(proc: Processor) -> list[Section] | None:
    """The plugin's transfer function as second-order (or FIR) sections."""
    if getattr(proc, "category", None) != "filter":
        return None
    coeffs = getattr(proc, "coeffs", None)
    if isinstance(coeffs, tuple) and len(coeffs) == 2:
        b, a = coeffs
        return [(np.asarray(b, float), np.asarray(a, float))]
    sos = getattr(proc, "sos", None)
    if sos is not None:
        sos = np.atleast_2d(np.asarray(sos, float))
        if sos.ndim == 2 and sos.shape[1] == 6:
            return [(row[:3], row[3:]) for row in sos]
    h = getattr(proc, "h", None)
    if isinstance(h, np.ndarray) and h.ndim == 1 and len(h):
        return [(np.asarray(h, float), np.array([1.0]))]
    return None


def poles_zeros(secs: Sequence[Section]) -> tuple[np.ndarray, np.ndarray] | None:
    """All zeros and poles of a cascade of sections (``None`` if a section
    has more than ``MAX_ROOTS`` coefficients)."""
    if any(max(len(b), len(a)) > MAX_ROOTS for b, a in secs):
        return None
    zs, ps = [], []
    for b, a in secs:
        z, p = zeros_poles(b, a)
        zs.append(z)
        ps.append(p)
    return np.concatenate(zs), np.concatenate(ps)


def cascade_group_delay(secs: Sequence[Section], n: int, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Group delay of a cascade in samples (the sum over sections)."""
    total = np.zeros(n)
    f = None
    for b, a in secs:
        f, tau = group_delay(b, a, n, sr)
        total += tau
    return f, total


def chain_impulse_response(procs: Sequence[Processor], n: int) -> np.ndarray:
    """Impulse response of processors in series (mono; the first channel of
    a multichannel result goes on). The processors are reset first, so pass
    copies, not the ones playing."""
    x = np.zeros(n)
    x[0] = 1.0
    for p in procs:
        p.reset()
        y = p.process(x)
        x = y[:, 0] if y.ndim == 2 else y
    return x
