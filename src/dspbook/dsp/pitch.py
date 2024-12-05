"""Fundamental frequency detection (Chapter 20)."""

import numpy as np

SILENCE = 1e-10      # mean power of a frame taken as silence


def is_silent(frame):
    """A frame with negligible energy has no pitch."""
    return frame @ frame < SILENCE * len(frame)


def lag_range(sr, fmin, fmax, n):
    """The lag range [lo, hi] corresponding to [fmin, fmax].
    We round inward so as not to leave the range."""
    lo = max(2, int(np.ceil(sr / fmax)))
    hi = min(int(sr / fmin), n - 2)
    return lo, hi


def parabolic(y, i):
    """A more accurate position of an extremum: a parabola
    through the points i-1, i, i+1."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    return i + 0.5 * (a - c) / den if den != 0 else float(i)


def autocorr(x):
    """r[ℓ] = Σ x[n] x[n+ℓ] via the FFT."""
    n = len(x)
    N = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(x, N)
    return np.fft.irfft(np.abs(X) ** 2, N)[:n]


def pitch_autocorr(frame, sr, fmin=50.0, fmax=1000.0):
    """f0 = f_s / ℓ*, where ℓ* is the highest LOCAL
    MAXIMUM of the autocorrelation in the lag range ℓ.

    argmax alone is not enough: for low notes the slope
    of the lobe around ℓ = 0 can be higher than the peak
    of the period. Returns NaN for silence or no peak.
    The "biased" autocorrelation falls with ℓ, which
    guards against octave-down errors but shifts the
    peak: the error is < 1% on average from four periods
    per frame, and for every phase from six.
    """
    if is_silent(frame):
        return np.nan
    r = autocorr(frame - np.mean(frame))
    lo, hi = lag_range(sr, fmin, fmax, len(r))
    if lo >= hi:
        return np.nan
    seg = r[lo - 1:hi + 2]
    mid = seg[1:-1]
    peaks = lo + np.nonzero((mid > seg[:-2])
                            & (mid >= seg[2:]))[0]
    if len(peaks) == 0:
        return np.nan
    lag = peaks[np.argmax(r[peaks])]
    return sr / parabolic(r, lag)


def yin_difference(x, W):
    """d(ℓ) = Σ_{i<W} (x[i] - x[i+ℓ])²
            = E₀ + E_ℓ - 2 r(ℓ)."""
    max_lag = len(x) - W
    x2 = np.concatenate([[0], np.cumsum(x * x)])
    E0 = x2[W]
    El = x2[W:W + max_lag] - x2[:max_lag]
    N = 1 << (len(x) + W).bit_length()
    r = np.fft.irfft(np.fft.rfft(x, N)
                     * np.conj(np.fft.rfft(x[:W], N)), N)
    return E0 + El - 2 * r[:max_lag]


def yin(frame, sr, fmin=50.0, fmax=1000.0, threshold=0.1):
    """The YIN algorithm (de Cheveigné, Kawahara 2002).
    Returns (f0 or NaN, aperiodicity)."""
    if is_silent(frame):
        return np.nan, 1.0
    W = len(frame) // 2
    d = yin_difference(frame, W)
    # cumulative mean normalized difference
    cmnd = np.ones_like(d)
    cs = np.cumsum(d[1:])
    lags = np.arange(1, len(d))
    cmnd[1:] = d[1:] * lags / np.maximum(cs, 1e-12)
    lo, hi = lag_range(sr, fmin, fmax, len(d))
    if lo >= hi:
        return np.nan, 1.0
    below = np.nonzero(cmnd[lo:hi] < threshold)[0]
    if len(below):
        lag = lo + below[0]
        while lag + 1 < hi and cmnd[lag + 1] < cmnd[lag]:
            lag += 1
    else:
        lag = lo + int(np.argmin(cmnd[lo:hi]))
    return sr / parabolic(cmnd, lag), float(cmnd[lag])


def track_pitch(x, sr, frame_len=2048, hop=512,
                fmin=50.0, fmax=1000.0, voicing=0.3):
    """The f0 contour frame by frame; NaN for unvoiced
    frames (aperiodicity > voicing)."""
    times, f0 = [], []
    for s in range(0, len(x) - frame_len + 1, hop):
        f, ap = yin(x[s:s + frame_len], sr, fmin, fmax)
        times.append((s + frame_len / 2) / sr)
        f0.append(f if ap <= voicing else np.nan)
    return np.array(times), np.array(f0)
