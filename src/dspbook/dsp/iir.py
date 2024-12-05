"""IIR filters: biquads, the bilinear transform, Butterworth (Chapter 10)."""

import numpy as np
from scipy.signal import lfilter

from .blocks import flush_denormals

BIQUAD_KINDS = ("lowpass", "highpass", "bandpass", "notch",
                "allpass", "peak", "lowshelf", "highshelf")


def check_freq(f, sr):
    """The frequency must lie in (0, f_s/2): above Nyquist
    the poles move outside the unit circle."""
    if not 0 < f < sr / 2:
        raise ValueError(f"frequency {f} Hz outside "
                         f"the range (0, {sr / 2} Hz)")


def rbj_filter(kind, cw, al):
    """Filters without gain: (b, a) before normalization.
    cw = cos ω₀, al = sin ω₀ / (2Q)."""
    a = [1 + al, -2 * cw, 1 - al]
    lo, hi = (1 - cw) / 2, (1 + cw) / 2
    b = {"lowpass": [lo, 2 * lo, lo],
         "highpass": [hi, -2 * hi, hi],
         "bandpass": [al, 0.0, -al],          # 0 dB at f0
         "notch": [1.0, -2 * cw, 1.0],
         "allpass": [1 - al, -2 * cw, 1 + al]}[kind]
    return b, a


def rbj_eq(kind, cw, al, A):
    """Equalization (peak, shelves): A = 10^(G/40)."""
    if kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]
        a = [1 + al / A, -2 * cw, 1 - al / A]
        return b, a
    s = 1 if kind == "lowshelf" else -1
    sq = 2 * np.sqrt(A) * al
    b = [A * ((A + 1) - s * (A - 1) * cw + sq),
         s * 2 * A * ((A - 1) - s * (A + 1) * cw),
         A * ((A + 1) - s * (A - 1) * cw - sq)]
    a = [(A + 1) + s * (A - 1) * cw + sq,
         -s * 2 * ((A - 1) + s * (A + 1) * cw),
         (A + 1) + s * (A - 1) * cw - sq]
    return b, a


def rbj_biquad(kind, f0, sr, q=0.7071, gain_db=0.0):
    """Biquad coefficients from R. Bristow-Johnson's
    "Audio EQ Cookbook". Returns (b, a) with a[0] = 1."""
    check_freq(f0, sr)  # validation
    if q <= 0:  # validation
        raise ValueError("the quality factor q must be positive")
    if kind not in BIQUAD_KINDS:  # validation
        raise ValueError(f"unknown biquad kind {kind!r}")
    w0 = 2 * np.pi * f0 / sr
    cw, al = np.cos(w0), np.sin(w0) / (2 * q)
    if kind in ("peak", "lowshelf", "highshelf"):
        b, a = rbj_eq(kind, cw, al, 10 ** (gain_db / 40))
    else:
        b, a = rbj_filter(kind, cw, al)
    b, a = np.array(b), np.array(a)
    return b / a[0], a / a[0]


def difference_equation(x, b, a):
    """General difference equation (direct form I):
    y[n] = Σ b_k x[n-k] - Σ_{k≥1} a_k y[n-k]."""
    b = np.asarray(b) / a[0]
    a = np.asarray(a) / a[0]
    y = np.zeros(len(x))
    for n in range(len(x)):
        acc = 0.0
        for k in range(len(b)):
            if n - k >= 0:
                acc += b[k] * x[n - k]
        for k in range(1, len(a)):
            if n - k >= 0:
                acc -= a[k] * y[n - k]
        y[n] = acc
    return y


def biquad_tdf2(x, b, a, state=None):
    """Biquad in transposed direct form II.
    The state (s1, s2) carries over between blocks - this
    lets us filter a stream in real time."""
    b0, b1, b2 = np.asarray(b, float) / a[0]
    _, a1, a2 = np.asarray(a, float) / a[0]
    s1, s2 = (0.0, 0.0) if state is None else state
    y = np.empty(len(x))
    for n, xn in enumerate(x):
        yn = b0 * xn + s1
        s1 = b1 * xn - a1 * yn + s2
        s2 = b2 * xn - a2 * yn
        y[n] = yn
    return y, (s1, s2)


def bilinear_zpk(z, p, k, sr):
    """Bilinear transform s = 2 f_s (1 - z⁻¹)/(1 + z⁻¹)
    of the zeros, poles and gain."""
    fs2 = 2.0 * sr
    z, p = np.asarray(z, complex), np.asarray(p, complex)
    zd = (fs2 + z) / (fs2 - z)
    pd = (fs2 + p) / (fs2 - p)
    # zeros at infinity map to z = -1
    zd = np.concatenate([zd, -np.ones(len(p) - len(z))])
    kd = k * np.real(np.prod(fs2 - z) / np.prod(fs2 - p))
    return zd, pd, kd


def zpk_to_tf(z, p, k):
    b = k * np.real(np.poly(z)) if len(z) else np.array([k])
    a = np.real(np.poly(p))
    return b, a


def butterworth_prototype(order):
    """Poles of the analog prototype (ω_c = 1)
    on the left half of the unit circle."""
    m = np.arange(order)
    theta = np.pi * (2 * m + order + 1) / (2 * order)
    return np.exp(1j * theta)


def butterworth_zpk(order, cutoff, sr, kind="lowpass"):
    """Zeros, poles and gain of a digital Butterworth
    filter: analog prototype, prewarping of the cutoff
    frequency, bilinear transform."""
    check_freq(cutoff, sr)  # validation
    # prewarping of the cutoff frequency
    wc = 2 * sr * np.tan(np.pi * cutoff / sr)
    p0 = butterworth_prototype(order)
    if kind == "lowpass":
        z, p, k = [], wc * p0, wc ** order
    elif kind == "highpass":
        z, p, k = np.zeros(order), wc / p0, 1.0
    else:
        raise ValueError("kind: 'lowpass' or 'highpass'")
    return bilinear_zpk(z, p, k, sr)


def butterworth(order, cutoff, sr, kind="lowpass"):
    """Butterworth filter as (b, a)."""
    zpk = butterworth_zpk(order, cutoff, sr, kind)
    return zpk_to_tf(*zpk)


def butterworth_sos(order, cutoff, sr, kind="lowpass"):
    """The same filter as a cascade of second-order
    sections: numerically more robust than a single
    high-degree polynomial."""
    zpk = butterworth_zpk(order, cutoff, sr, kind)
    return zpk_to_sos(*zpk)


def zpk_to_sos(z, p, k):
    """Groups conjugate poles into pairs (with any
    two zeros) - enough for Butterworth."""
    p = sorted(p, key=lambda c: (abs(c), c.imag))
    upper = [c for c in p if c.imag > 1e-12]
    real = [c for c in p if abs(c.imag) <= 1e-12]
    pairs = [(c, np.conj(c)) for c in upper]
    pairs += [tuple(real[i:i + 2])
              for i in range(0, len(real), 2)]
    z = list(z)
    sos = []
    for pp in pairs:
        zz = [z.pop() for _ in range(min(len(pp), len(z)))]
        b = np.real(np.poly(zz)) if zz else np.array([1.0])
        a = np.real(np.poly(pp))
        b = np.pad(b, (0, 3 - len(b)))
        a = np.pad(a, (0, 3 - len(a)))
        sos.append(np.concatenate([b, a]))
    sos = np.array(sos)
    sos[0, :3] *= k
    return sos


def sos_filter(x, sos):
    """Cascade of biquads."""
    for s in sos:
        x, _ = biquad_tdf2(x, s[:3], s[3:])
    return x


def is_stable(a):
    """Stable ⇔ all poles inside the circle |z| < 1.
    Note: for high-order filters written as one
    polynomial np.roots can be inaccurate (and so can
    the filter) - check second-order sections then."""
    return bool(np.all(np.abs(np.roots(a)) < 1))


class FilterStream:
    """Filter (b, a) for a stream of blocks (Chapter 11).

    The state zi keeps the "memory" of the filter between
    blocks, so the result does not depend on the block size.
    Changing the coefficients (update) keeps the state, so
    adjusting the filter while playing does not cut the
    signal.
    """

    def __init__(self, b, a=(1.0,)):
        self.zi = np.zeros(0)
        self.update(b, a)

    def update(self, b, a=(1.0,)):
        self.b = np.atleast_1d(np.asarray(b, float))
        self.a = np.atleast_1d(np.asarray(a, float))
        n = max(len(self.a), len(self.b)) - 1
        zi = np.zeros(n)
        k = min(n, len(self.zi))
        zi[:k] = self.zi[:k]
        self.zi = zi

    def process(self, x):
        if len(self.zi) == 0:
            return lfilter(self.b, self.a, x)
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        flush_denormals(self.zi)
        return y
