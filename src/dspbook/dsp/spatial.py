"""Spatial audio: panning, M/S, a head model
(Chapter 18). Channels: column 0 = left, 1 = right.
Azimuth in degrees: 0 = front, +90 = right, -90 = left.
"""

import numpy as np
from scipy.signal import lfilter

from .delay import lagrange_fd

HEAD_RADIUS = 0.0875     # m
SOUND_SPEED = 343.0      # m/s


def pan_constant_power(x, pan):
    """pan ∈ [-1, 1]. L = cos(angle), R = sin(angle),
    angle = (pan+1)π/4: L² + R² = 1, so the loudness does
    not depend on the position (at the center each channel
    is at -3 dB)."""
    angle = (np.asarray(pan, float) + 1) * np.pi / 4
    return np.stack([np.cos(angle) * x, np.sin(angle) * x],
                    axis=-1)


def ms_encode(stereo):
    """(L, R) → (M, S): M = (L+R)/2, S = (L-R)/2."""
    L, R = stereo[:, 0], stereo[:, 1]
    return np.stack([(L + R) / 2, (L - R) / 2], axis=-1)


def ms_decode(ms):
    """(M, S) → (L, R): L = M + S, R = M - S."""
    M, S = ms[:, 0], ms[:, 1]
    return np.stack([M + S, M - S], axis=-1)


def stereo_width(stereo, width):
    """Stereo width: 0 = mono, 1 = unchanged, >1 wider."""
    ms = ms_encode(stereo)
    ms[:, 1] *= width
    return ms_decode(ms)


def itd_woodworth(azimuth_deg, radius=HEAD_RADIUS,
                  c=SOUND_SPEED):
    """Interaural time difference (Woodworth's formula):
    ITD = r/c (θ + sin θ) for |θ| ≤ 90°. Positive when
    the sound reaches the right ear first. A source
    behind has the ITD of its mirror image about the ear
    axis (150° like 30°): a sphere cannot tell front
    from back."""
    az = (np.asarray(azimuth_deg, float) + 180) % 360 - 180
    az = np.where(abs(az) > 90, np.sign(az) * 180 - az, az)
    th = np.radians(az)
    return radius / c * (th + np.sin(th))


def _ear_angle(azimuth_deg, ear_deg):
    """Angle between the source direction and the ear axis [rad]."""
    d = (azimuth_deg - ear_deg + 180) % 360 - 180
    return np.radians(abs(d))


def head_shadow_coeffs(sr, beta, radius=HEAD_RADIUS,
                       c=SOUND_SPEED):
    """Head shadow (Brown, Duda 1998): the shelving filter
    H(s) = (α s + 2Ω₀) / (s + 2Ω₀), Ω₀ = c/r, after
    the bilinear transform. β: angle from the ear axis [rad].
    α = 2 on the side of the ear (+6 dB at high f),
    α → 0.1 in the head shadow."""
    alpha = 1.05 + 0.95 * np.cos(np.radians(
        np.degrees(beta) / 150 * 180))
    w0, k = c / radius, 2 * sr
    b = np.array([alpha * k + 2 * w0, 2 * w0 - alpha * k])
    a = np.array([k + 2 * w0, 2 * w0 - k])
    return b / a[0], a / a[0]


def ear_delay(beta, radius=HEAD_RADIUS, c=SOUND_SPEED):
    """Arrival delay at the ear [s] (Brown, Duda),
    shifted by r/c so that it is non-negative."""
    if beta < np.pi / 2:
        return radius / c * (1 - np.cos(beta))
    return radius / c * (1 + beta - np.pi / 2)


def delay_fir(d):
    """FIR delaying by d ≥ 1 samples: zeros for the integer
    part, a third-order Lagrange filter for the rest."""
    n = int(np.floor(d)) - 1
    return np.concatenate([np.zeros(n),
                           lagrange_fd(d - n, 3)])


def ear_filters(sr, azimuth_deg, ear_deg,
                radius=HEAD_RADIUS, c=SOUND_SPEED):
    """Filters of one ear: (b, a) of the head shadow
    and the delay FIR (ITD)."""
    beta = _ear_angle(azimuth_deg, ear_deg)
    b, a = head_shadow_coeffs(sr, beta, radius, c)
    h = delay_fir(1 + ear_delay(beta, radius, c) * sr)
    return b, a, h


def spherical_head(x, sr, azimuth_deg, radius=HEAD_RADIUS,
                   c=SOUND_SPEED):
    """Mono → binaural stereo with a spherical head model:
    each ear gets its own head shadow and delay
    (ILD and ITD). No pinnae - this is not
    a full HRTF."""
    out = []
    for ear in (-90.0, 90.0):
        b, a, h = ear_filters(sr, azimuth_deg, ear,
                              radius, c)
        y = lfilter(b, a, x)
        out.append(np.convolve(y, h)[:len(x)])
    return np.stack(out, axis=-1)
