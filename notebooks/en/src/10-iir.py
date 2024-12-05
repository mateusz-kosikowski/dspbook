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
# # Lesson 10. IIR filters and equalizers
#
# **Goal.** Get to know the biquad and the RBJ recipes by ear and on a plot,
# see the poles and zeros, check why a high-order filter is built from
# second-order sections, and build an equalizer.
#
# **In the book:** Chapter 10 (the biquad and its forms, the RBJ recipes, the
# bilinear transform, Butterworth filters, second-order sections, the
# parametric equalizer).
#
# You fill in the exercises marked **TODO** yourself; the cell below each
# exercise checks the result.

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

from dspbook import create
from dspbook.dsp import iir
from dspbook.dsp.response import freq_response, sos_response
from dspbook.dsp.spectrum import to_db
from dspbook.notebook import explore, panel, plot_response, plot_zplane
from dspbook.notebook.checks import lesson10 as check

fs = 48000

# %% [markdown]
# ## 1. The biquad by ear
#
# The biquad is a second-order filter: two poles and two zeros,
#
# $$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}.$$
#
# The RBJ recipes give its coefficients for the common filters. Listen to a
# drum loop through the filter and change the filter type, $f_0$, $Q$, and
# the gain (for `peak` and the shelving filters).

# %%
panel("biquad", "drum-loop-120", kind="lowpass", f0=800.0, q=2.0)

# %% [markdown]
# ## 2. Poles and zeros
#
# The poles of the RBJ lowpass filter have the radius
# $r = \sqrt{(1-\alpha)/(1+\alpha)}$, where $\alpha = \sin\omega_0 / (2Q)$:
# the larger $Q$, the closer they lie to the unit circle and the sharper the
# resonance.

# %%
def poles(kind, f0, q):
    b, a = iir.rbj_biquad(kind, f0, fs, q, gain_db=6.0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 2]})
    plot_zplane(b, a, ax=a1)
    plot_response(b, a, fs, ax=a2, ylim=(-40, 30))
    r = np.abs(np.roots(a)).max()
    a2.set_title(f"pole radius r = {r:.4f}")


explore(poles,
        kind=w.Dropdown(options=["lowpass", "highpass", "bandpass", "notch", "peak"],
                        value="lowpass"),
        f0=w.FloatLogSlider(value=2000, base=10, min=np.log10(20), max=np.log10(20000)),
        q=w.FloatLogSlider(value=2, base=10, min=-1, max=np.log10(50)))

# %% [markdown]
# ### Task 1
# A biquad is stable when its poles lie inside the unit circle. The book
# (equation 10.2) derives from this the **stability triangle**: $|a_2| < 1$
# and $|a_1| < 1 + a_2$. Write a function `stable_triangle(a1, a2)` that
# returns `True` for coefficients inside the triangle. The check compares it
# with the function `iir.is_stable` (roots of the polynomial) for random
# $a_1, a_2$ (Exercise 1).

# %%
def stable_triangle(a1, a2):
    ...  # TODO
    ### SOLUTION
    return abs(a2) < 1 and abs(a1) < 1 + a2


# %%
check.task1(stable_triangle)
a1, a2 = np.meshgrid(np.linspace(-2.5, 2.5, 300), np.linspace(-1.5, 1.5, 200))
inside = np.vectorize(stable_triangle)(a1, a2)
plt.figure(figsize=(5, 3), layout="constrained")
plt.contourf(a1, a2, inside, levels=[0.5, 1.5], colors=["C0"], alpha=0.4)
plt.xlabel("$a_1$")
plt.ylabel("$a_2$")
plt.title("stability region of the biquad")
plt.show()

# %% [markdown]
# ### Task 2
# Write the RBJ recipe for the lowpass filter yourself:
#
# $$\omega_0 = 2\pi f_0/f_s,\quad \alpha = \frac{\sin\omega_0}{2Q},\quad
# b = \frac{1-\cos\omega_0}{2}[1,\ 2,\ 1],\quad
# a = [1+\alpha,\ -2\cos\omega_0,\ 1-\alpha],$$
#
# and at the end divide all the coefficients by $a_0 = 1 + \alpha$. The
# function `my_lowpass(f0, fs, q)` should return a pair of arrays `(b, a)`.

# %%
def my_lowpass(f0, fs, q):
    ...  # TODO
    ### SOLUTION
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    b = (1 - np.cos(w0)) / 2 * np.array([1.0, 2.0, 1.0])
    a = np.array([1 + alpha, -2 * np.cos(w0), 1 - alpha])
    return b / a[0], a / a[0]


# %%
check.task2(my_lowpass)

# %% [markdown]
# ### Task 3
# A $+G$ peaking filter and a $-G$ filter with the same $f_0$ and $Q$ cancel
# exactly, because replacing $A$ with $1/A$ swaps the numerator and the
# denominator (Exercise 3). Check it numerically: for $f_0 = 1$ kHz, $Q = 2$,
# $G = 9$ dB, compute the responses of both filters with
# `freq_response(b, a, n=4096, sr=fs)`, multiply them, and store in
# `max_deviation` the largest magnitude of the result in dB (`to_db`).

# %%
max_deviation = None  # TODO
### SOLUTION
b1, a1 = iir.rbj_biquad("peak", 1000.0, fs, 2.0, 9.0)
b2, a2 = iir.rbj_biquad("peak", 1000.0, fs, 2.0, -9.0)
f, H1 = freq_response(b1, a1, 4096, fs)
f, H2 = freq_response(b2, a2, 4096, fs)
max_deviation = np.max(np.abs(to_db(H1 * H2)))
max_deviation

# %%
check.task3(max_deviation)

# %% [markdown]
# ## 3. The bilinear transform
#
# The bilinear transform squeezes the whole analog frequency axis into
# $[0, f_s/2)$: $\Omega = 2 f_s \tan(\omega/2)$. Without prewarping, the
# cutoff frequency of the filter moves down.
#
# ### Task 4
# Where does the 10 kHz cutoff frequency of an analog filter end up when it is
# transformed **without** prewarping at $f_s = 48$ kHz and $f_s = 96$ kHz
# (Exercise 2)? Work it out from the formula, then check it by measurement:
# take the poles of the 2nd-order Butterworth prototype
# (`iir.butterworth_prototype(2)`) scaled by $\omega_c = 2\pi \cdot 10$ kHz,
# map them with the function `iir.bilinear_zpk` with the gain
# $k = \omega_c^2$ (then $|H| = 0$ dB at 0 Hz; otherwise normalize the
# response to its value at 0 Hz), and find the frequency at which $|H|$
# falls to −3.01 dB. Store the results in
# `after_transform = {48000: ..., 96000: ...}`.

# %%
after_transform = None  # TODO
### SOLUTION
after_transform = {}
for fs_ in (48000, 96000):
    wc = 2 * np.pi * 10000
    z, p, k = iir.bilinear_zpk([], wc * iir.butterworth_prototype(2), wc**2, fs_)
    b, a = iir.zpk_to_tf(z, p, k)
    f, H = freq_response(b, a, 2**16, fs_)
    after_transform[fs_] = f[np.argmin(np.abs(to_db(H) + 3.0103))]
    print(f"fs = {fs_}: formula {fs_ / np.pi * np.arctan(np.pi * 10000 / fs_):.1f} Hz, "
          f"measured {after_transform[fs_]:.1f} Hz")

# %%
check.task4(after_transform)

# %% [markdown]
# ## 4. Second-order sections
#
# An 8th-order Butterworth filter at 20 Hz with a 48 kHz sampling rate has
# its poles crowded near $z = 1$. Multiplied out into a single polynomial it
# is numerically unstable; the same transfer function as a cascade of biquads
# works without trouble.

# %%
b, a = iir.butterworth(8, 20.0, fs)
sos = iir.butterworth_sos(8, 20.0, fs)
print("largest pole magnitude, single polynomial:", np.abs(np.roots(a)).max())
print("largest pole magnitude, SOS sections:     ",
      max(np.abs(np.roots(s[3:])).max() for s in sos))
x = np.zeros(fs)
x[0] = 1.0
with np.errstate(all="ignore"):
    h_tf = iir.difference_equation(x, b, a)
h_sos = iir.sos_filter(x, sos)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
ax.plot(np.arange(fs) / fs, h_sos, label="SOS")
ax.plot(np.arange(fs) / fs, np.clip(h_tf, -1e-3, 1e-3), "--", label="polynomial (clipped)")
ax.set_xlabel("Time [s]")
ax.legend()
plt.show()

# %% [markdown]
# ### Task 5
# From what order does a 20 Hz Butterworth filter at 48 kHz written as a
# single polynomial (`iir.butterworth(N, 20.0, fs)`) have poles outside the
# unit circle (Exercise 5)? Check the orders from 2 up with the function
# `iir.is_stable(a)` and store the smallest unstable one in `order`.

# %%
order = None  # TODO
### SOLUTION
order = next(N for N in range(2, 20) if not iir.is_stable(iir.butterworth(N, 20.0, fs)[1]))
order

# %%
check.task5(order)

# %% [markdown]
# ## 5. The parametric equalizer
#
# The magnitude responses in a cascade multiply, so in decibels they add.
# Set the `eq` equalizer by ear:

# %%
panel("eq", "drum-loop-120", low_gain=6.0, mid1_freq=800.0, mid1_gain=-4.0, high_gain=3.0)

# %% [markdown]
# ### Task 6
# Build the cascade from Exercise 4: a low shelf at 120 Hz, +4 dB, and a
# peaking filter at 2500 Hz, $Q = 1.5$, −3 dB (`biquad` plug-ins). Measure
# its response by passing a 1 s impulse through both plug-ins
# (`create(...).apply(signal)`; trim the result to `fs` samples, because
# `apply` appends the filter's tail) and computing `np.fft.rfft`. Compare it
# with the sum of the two filters' responses in dB (`freq_response` with
# `n=fs // 2`, that is, at the same frequencies as the bins of an FFT of
# length `fs` without the last one, the Nyquist bin: `np.fft.rfft(h)` has
# `fs // 2 + 1` bins, so drop the last one, `[:-1]`). Store the largest
# difference in `max_difference`.

# %%
from dspbook.core.signal import Signal

impulse = np.zeros(fs)
impulse[0] = 1.0
max_difference = None  # TODO
### SOLUTION
low = create("biquad", fs, kind="lowshelf", f0=120.0, gain_db=4.0)
peak = create("biquad", fs, kind="peak", f0=2500.0, q=1.5, gain_db=-3.0)
h = peak.apply(low.apply(Signal(impulse, fs))).samples[:fs]   # apply() appends the filter's "tail"
H_measured = np.fft.rfft(h)[:-1]
_, H_low = freq_response(*iir.rbj_biquad("lowshelf", 120.0, fs, 0.7071, 4.0), fs // 2, fs)
_, H_peak = freq_response(*iir.rbj_biquad("peak", 2500.0, fs, 1.5, -3.0), fs // 2, fs)
max_difference = np.max(np.abs(to_db(H_measured) - (to_db(H_low) + to_db(H_peak))))
max_difference

# %%
check.task6(max_difference)

# %% [markdown]
# ## 6. A modulated filter
#
# The SVF in the TPT topology lets us change the cutoff frequency at every
# sample without clicks (Section 10.8). Compare its sound with the biquad at
# a high $Q$.

# %%
panel("svf", "saw-polyblep-110", mode="lowpass", cutoff=600.0, q=4.0)

# %% [markdown]
# ## Summary
#
# - The biquad (two poles, two zeros) is the building block of every IIR
#   filter; the RBJ recipes give its coefficients from $f_0$, $Q$, and $G$.
# - A biquad is stable inside the triangle $|a_2| < 1$, $|a_1| < 1 + a_2$.
# - The bilinear transform needs prewarping, or the frequencies at the top
#   of the band move down.
# - We do not compute a filter of order higher than two with a single
#   difference equation, but as a cascade of second-order sections.
# - In an equalizer the responses of the bands add up in dB.
