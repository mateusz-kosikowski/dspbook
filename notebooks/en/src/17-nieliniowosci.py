# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Lesson 17. Nonlinearities and distortion
#
# **Goal.** See and hear which components distortion adds, measure the
# THD, check how the symmetry of the curve affects the harmonics, and see
# for ourselves that in the digital world distortion needs oversampling.
#
# **In the book:** Chapter 17 (waveshaping, harmonics and THD,
# intermodulation, aliasing and oversampling).
#
# You complete the exercises marked **TODO** yourself; the cell below each
# exercise checks the result. Mind the volume: a distorted signal is loud.

# %%
# In Google Colab this cell installs the dspbook package; on your computer it does nothing.
import sys

if "google.colab" in sys.modules:
    import subprocess

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "dspbook @ git+https://github.com/mateusz-kosikowski/dspbook"], check=True)

from dspbook.notebook.lang import set_language

set_language("en")

# %%
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook.dsp import nonlinear
from dspbook.dsp.response import freq_response
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, panel, plot_spectrum
from dspbook.notebook.checks import lesson17 as check

fs = 48000
t = np.arange(fs) / fs

# %% [markdown]
# ## 1. Waveshaping
#
# A memoryless system $y[n] = f(x[n])$ with a transfer curve $f$: clipping,
# $\tanh(kx)/\tanh k$, the polynomial $v - v^3/3$, an asymmetric curve.
# The drive $k$ multiplies the signal before the curve. Change the curve
# and $k$; on the left the curve, on the right the spectrum of a 1 kHz sine
# with amplitude 0.8 after passing through it.

# %%
CURVES = {
    "hard clip": lambda x, k: nonlinear.hard_clip(k * x),
    "tanh": nonlinear.soft_clip_tanh,
    "polynomial": nonlinear.soft_clip_cubic,
    "asymmetric": lambda x, k: nonlinear.asymmetric(x, k, 0.2),
}


def shaping(curve, drive):
    f = CURVES[curve]
    v = np.linspace(-1, 1, 401)
    y = 0.8 * np.sin(2 * np.pi * 1000 * t)
    out = f(y, drive)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 2]})
    a1.plot(v, v, color="0.7", lw=0.8)
    a1.plot(v, f(v, drive))
    a1.set_aspect("equal")
    a1.set_title("transfer curve")
    plot_spectrum(out, fs, ax=a2, window="blackman", log_freq=False)
    a2.set_xlim(0, 12000)
    a2.set_ylim(-120, 0)
    return 0.5 * out


explore(shaping, curve=w.Dropdown(options=list(CURVES), value="tanh"),
        drive=w.FloatLogSlider(value=4, base=10, min=-1, max=np.log10(30)))

# %% [markdown]
# ## 2. Harmonics and THD
#
# A sine after a nonlinearity has the same period, so it consists of
# harmonics. The measure of distortion is
#
# $$\mathrm{THD} = \frac{\sqrt{A_2^2 + A_3^2 + A_4^2 + \dots}}{A_1}.$$
#
# ### Task 1
# Write a function `thd(y, f0, fs)` for a signal that holds a whole number
# of periods of $f_0$ (then the harmonics lie exactly on FFT bins and no
# window is needed). The amplitudes of the bins are
# `2 * abs(np.fft.rfft(y)) / len(y)`; harmonic $k$ lies in bin
# $k \cdot f_0 \cdot N / f_s$. Include all the harmonics below $f_s/2$.

# %%
def thd(y, f0, fs):
    ...  # TODO
    ### SOLUTION
    A = 2 * np.abs(np.fft.rfft(y)) / len(y)
    k0 = int(round(f0 * len(y) / fs))
    harmonics = A[2 * k0::k0]
    return np.sqrt(np.sum(harmonics**2)) / A[k0]


# %%
check.task1(thd)

# %% [markdown]
# ### Task 2
# Compute the THD of a 1 kHz sine with amplitude 1 (1 s) clipped at 0.5,
# 0.25 and 0.1 (`nonlinear.hard_clip(x, level)`, Exercise 3) and store it
# in the dictionary `thd_clip = {0.5: ..., 0.25: ..., 0.1: ...}`. What
# value does the THD approach as the sine turns into a square wave? Store
# it in `limit`, measured for `np.sign(x)` or computed from the Fourier
# series (the harmonics of a square wave have amplitudes $1/k$ for odd
# $k$). Why does the measurement give slightly less than the theory?

# %%
x = np.sin(2 * np.pi * 1000 * t)
thd_clip = limit = None  # TODO
### SOLUTION
thd_clip = {lv: thd(nonlinear.hard_clip(x, lv), 1000.0, fs) for lv in (0.5, 0.25, 0.1)}
limit = thd(np.sign(x), 1000.0, fs)
print(thd_clip, f"measured {limit:.4f}, theory {np.sqrt(np.pi**2 / 8 - 1):.4f}")

# %%
check.task2(thd_clip, limit)

# %% [markdown]
# ### Task 3
# Compute the THD of a full-scale sine after the curve $\tanh(kx)/\tanh k$
# (`nonlinear.soft_clip_tanh(x, k)`) for $k = 1.5$, 2 and 4. Store the
# results in the dictionary `thd_tanh = {1.5: ..., 2: ..., 4: ...}`. The
# book gives about 17% for $k = 2$.

# %%
thd_tanh = None  # TODO
### SOLUTION
thd_tanh = {k: thd(nonlinear.soft_clip_tanh(x, k), 1000.0, fs) for k in (1.5, 2, 4)}
thd_tanh

# %%
check.task3(thd_tanh)

# %% [markdown]
# ### Task 4
# An odd curve, $f(-x) = -f(x)$, gives only odd harmonics; shifting the
# operating point adds even ones. For a 1 kHz sine with amplitude 0.8,
# measure the level of the second harmonic relative to the fundamental
# (in dB) after the curve `nonlinear.soft_clip_tanh(x, 4)` and after
# `nonlinear.asymmetric(x, 4, 0.2)` (Fig. 17.2). Store them in `h2_sym`
# and `h2_asym`. Take the amplitudes of the harmonics from the FFT bins as
# in Task 1; to avoid the logarithm of zero, add $10^{-300}$ to the
# amplitude.

# %%
x8 = 0.8 * np.sin(2 * np.pi * 1000 * t)
h2_sym = h2_asym = None  # TODO
### SOLUTION
def h2_db(y):
    A = 2 * np.abs(np.fft.rfft(y)) / len(y)
    return 20 * np.log10(A[2000] / A[1000] + 1e-300)


h2_sym = h2_db(nonlinear.soft_clip_tanh(x8, 4))
h2_asym = h2_db(nonlinear.asymmetric(x8, 4, 0.2))
print(f"symmetric {h2_sym:.1f} dB, asymmetric {h2_asym:.2f} dB")

# %%
check.task4(h2_sym, h2_asym)

# %% [markdown]
# ### Intermodulation
# Two tones through a nonlinearity give components at $|m f_1 \pm n f_2|$
# that are harmonics of neither. Compare a just major third (400 and
# 500 Hz, 5:4) with an equal-tempered one (400 Hz and $400 \cdot 2^{4/12}$)
# and a fifth (400 and 600 Hz): which sounds cleaner after distortion?

# %%
def intermod(interval, drive):
    f2 = {"third 5:4": 500.0, "tempered third": 400 * 2 ** (4 / 12),
          "fifth 3:2": 600.0}[interval]
    y = nonlinear.soft_clip_tanh(0.4 * np.sin(2 * np.pi * 400 * t)
                                 + 0.4 * np.sin(2 * np.pi * f2 * t), drive)
    ax = plot_spectrum(y, fs, window="blackman", log_freq=False)
    ax.set_xlim(0, 3000)
    ax.set_ylim(-100, 0)
    return 0.5 * y


explore(intermod, interval=w.Dropdown(options=["third 5:4", "tempered third", "fifth 3:2"]),
        drive=w.FloatSlider(value=3, min=0.5, max=10, step=0.5))

# %% [markdown]
# ## 3. Aliasing and oversampling
#
# Harmonics above $f_s/2$ fold back into the band as components that are
# not harmonically related to the sound. Oversampling by $L$ gives them
# room, and the filter before decimation removes them. Listen to the
# `distortion` plug-in and change `oversample` (Exercise 4).

# %%
panel("distortion", "saw-polyblep-110", drive=8.0, oversample=1)

# %% [markdown]
# ### Task 5
# A 3150 Hz sine with amplitude 0.9 (1 s) after the $\tanh$ curve with
# $k = 8$ (Fig. 17.3). For $L = 1, 2, 4, 8$ compute
# `nonlinear.oversampled(lambda v: nonlinear.soft_clip_tanh(v, 8.0), x, L)`,
# the spectrum with a Blackman window
# (`amplitude_spectrum(y, fs, "blackman")`) and the level of the strongest
# aliased component in dBFS: the largest bin away from the harmonics
# (farther than 10 Hz from $k \cdot 3150$ Hz, $k = 1, \dots, 7$) and away
# from DC (below 10 Hz). Store the results in the dictionary
# `aliases = {1: ..., 2: ..., 4: ..., 8: ...}`.

# %%
x = 0.9 * np.sin(2 * np.pi * 3150 * t)
aliases = None  # TODO
### SOLUTION
aliases = {}
for L in (1, 2, 4, 8):
    y = nonlinear.oversampled(lambda v: nonlinear.soft_clip_tanh(v, 8.0), x, L)
    f, mag = amplitude_spectrum(y, fs, "blackman")
    keep = f >= 10
    for k in range(1, 8):
        keep &= np.abs(f - k * 3150) > 10
    aliases[L] = to_db(mag[keep].max())
aliases

# %%
check.task5(aliases)

# %% [markdown]
# ### Task 6
# An asymmetric curve adds a DC component, which is removed by the filter
# $y[n] = x[n] - x[n-1] + R\,y[n-1]$ (Exercise 5). For $R = 0.995$ and
# $f_s = 48$ kHz, compute its frequency response
# (`freq_response([1, -1], [1, -R], n=65536, sr=fs)`) and find the
# frequency at which it attenuates by 3 dB (the one closest to −3.01 dB);
# store it in `f_3dB`. Store the approximation $(1 - R) f_s / 2\pi$ in
# `approx`.

# %%
R = 0.995
f_3dB = approx = None  # TODO
### SOLUTION
f, H = freq_response([1, -1], [1, -R], n=65536, sr=fs)
f_3dB = f[np.argmin(np.abs(to_db(H) + 3.0103))]
approx = (1 - R) * fs / (2 * np.pi)
print(f"f_3dB = {f_3dB:.2f} Hz, approximation {approx:.2f} Hz")

# %%
check.task6(f_3dB, approx)

# %% [markdown]
# ## Summary
#
# - Waveshaping $y = f(x)$ creates harmonics; a polynomial of degree $K$
#   up to the $K$-th, clipping and $\tanh$ infinitely many.
# - An odd curve gives only odd harmonics; shifting the operating point
#   adds even ones and a DC component (a DC filter removes it).
# - Two tones give intermodulation products $|m f_1 \pm n f_2|$; this is
#   why a distorted chord sounds rough and a fifth sounds clean.
# - Harmonics above $f_s/2$ fold back; oversampling reduces aliasing by
#   tens of dB, but does not remove it.
