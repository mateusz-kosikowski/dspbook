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
# # Lesson 4. Frequency response and the DTFT
#
# **Goal.** See that a sine wave passes through an LTI system without
# changing shape, compute the frequency responses of simple filters, check
# the convolution theorem and Parseval's theorem, and reconstruct a signal
# from its samples with the Whittaker–Shannon formula.
#
# **In the book:** Chapter 4 (complex sinusoids, eigenfunctions of LTI
# systems, the DTFT, the sampling theorem and reconstruction).
#
# You complete the exercises marked **TODO** yourself; the cell below each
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
from dspbook.dsp.iir import difference_equation
from dspbook.dsp.response import dtft, freq_response
from dspbook.dsp.sampling import sinc_interpolate
from dspbook.dsp.spectrum import to_db
from dspbook.plugins.analysis import measure_response
from dspbook.notebook import explore, panel, plot_response
from dspbook.notebook.checks import lesson04 as check

fs = 48000

# %% [markdown]
# ## 1. The sinusoid as an eigenfunction
#
# We feed $e^{j\omega n}$ into an LTI system; at the output we get the same
# sinusoid multiplied by the complex number
# $H(e^{j\omega}) = \sum_k h[k] e^{-j\omega k}$. A real cosine comes out
# scaled by $|H|$ and shifted by $\arg H$ (Figure 4.1). Change the
# frequency and the $a$ of the leaky integrator.

# %%
def eigen(f_rel, a):
    n = np.arange(120)
    w0 = 2 * np.pi * f_rel
    x = np.cos(w0 * n)
    y = difference_equation(x, [1 - a], [1, -a])
    H = (1 - a) / (1 - a * np.exp(-1j * w0))
    plt.figure(figsize=(8, 3), layout="constrained")
    plt.plot(n, x, ".-", lw=0.6, label="input")
    plt.plot(n, y, ".-", lw=0.8, label="output")
    plt.plot(n, abs(H) * np.cos(w0 * n + np.angle(H)), "--", label="|H| cos(ωn + arg H)")
    plt.title(f"|H| = {abs(H):.3f}, arg H = {np.angle(H):.3f} rad")
    plt.xlabel("n")
    plt.legend(loc="upper right")


explore(eigen, f_rel=w.FloatSlider(value=0.03, min=0.0, max=0.5, step=0.005,
                                   description="f / f_s"),
        a=w.FloatSlider(value=0.8, min=0.0, max=0.99, step=0.01))

# %% [markdown]
# ### Task 1
# A moving average of length 3, $h = [\frac13, \frac13, \frac13]$, has
# $H(e^{j\omega}) = \frac13 e^{-j\omega}(1 + 2\cos\omega)$ (Exercise 1).
# Write a function `H_ma3(omega)` using this formula (the result is
# complex), and store in `f_zero` the frequency in hertz (at
# $f_s = 48$ kHz) where the response has a zero. The check compares the
# function with `freq_response`.

# %%
def H_ma3(omega):
    ...  # TODO
    ### SOLUTION
    return np.exp(-1j * omega) * (1 + 2 * np.cos(omega)) / 3


# %%
f_zero = None  # TODO
### SOLUTION
f_zero = fs / 3             # 1 + 2 cos ω = 0  ⇔  ω = 2π/3

# %%
check.task1(H_ma3, f_zero)
plot_response(np.ones(3) / 3, sr=fs, ylim=(-60, 3))
plt.show()

# %% [markdown]
# ### Task 2
# The leaky integrator has $H(e^{j\omega}) = (1-a)/(1 - a e^{-j\omega})$.
# For $a = 0.9$ and $f_s = 48$ kHz, find the frequency at which the gain
# drops by 3 dB (Exercise 2), from the formula or numerically
# (`freq_response` on a dense grid). Store it in `f_3db`.

# %%
f_3db = None  # TODO
### SOLUTION
a = 0.9
f, H = freq_response([1 - a], [1, -a], n=2**16, sr=fs)
f_3db = f[np.argmin(np.abs(to_db(H) + 10 * np.log10(2)))]
f_3db

# %%
check.task2(f_3db)

# %% [markdown]
# ### Task 3
# Measure what the plot in part 1 shows: feed the integrator ($a = 0.8$)
# a cosine of frequency $\omega_0 = 2\pi \cdot 0.03$ (2000 samples),
# discard the transient (the first 200 samples) and find the amplitude and
# phase of the output. Hint: the component
# $\frac{2}{N}\sum_n y[n]\,e^{-j\omega_0 n}$ over a whole number of
# periods is $|H| e^{j \arg H}$. Store the results in `amplitude` and
# `phase` and compare them with the values from the formula.

# %%
amplitude = phase = None  # TODO
### SOLUTION
w0 = 2 * np.pi * 0.03
n = np.arange(2000)
y = difference_equation(np.cos(w0 * n), [0.2], [1, -0.8])
seg = slice(200, 200 + 1800)                  # 1800 samples = 54 whole periods
c = 2 * np.mean(y[seg] * np.exp(-1j * w0 * n[seg]))
amplitude, phase = abs(c), np.angle(c)
amplitude, phase

# %%
check.task3(amplitude, phase)

# %% [markdown]
# ## 2. The DTFT, convolution and Parseval
#
# The DTFT $X(e^{j\omega}) = \sum_n x[n] e^{-j\omega n}$ turns convolution
# into multiplication: $\mathcal{F}\{x * h\} = X \cdot H$. Parseval's
# theorem:
# $\sum_n |x[n]|^2 = \frac{1}{2\pi}\int_{-\pi}^{\pi}|X(e^{j\omega})|^2\,d\omega$.
# A moving average of $M$ samples in the frequency domain (Figure 4.2):

# %%
def moving_average(M):
    plot_response(np.ones(M) / M, sr=fs, ylim=(-60, 3))
    plt.title(f"moving average of {M} samples: zeros every f_s/{M} = {fs / M:.0f} Hz")


explore(moving_average, M=w.IntSlider(value=8, min=2, max=64))

# %% [markdown]
# ### Task 4
# Check both theorems numerically (Exercise 4). For random `x`
# (50 samples) and `h` (20 samples), compute
# `dtft(np.convolve(x, h), f, fs)` and `dtft(x, f, fs) * dtft(h, f, fs)` on
# the grid `f` and store the largest difference in magnitude in
# `conv_error`. For Parseval's theorem, store the energy of `x` in
# `energy_time`, and in `energy_freq` the mean of $|X|^2$ over a dense,
# uniform grid covering **one full period** $[0, f_s)$ (the mean over a
# period is the integral divided by $2\pi$). Use the grid `f` from the cell
# below: it ends just before $f_s$, because the point $f_s$ repeats the
# point 0.

# %%
rng = np.random.default_rng(4)
x = rng.standard_normal(50)
h = rng.standard_normal(20)
f = np.linspace(0, fs, 4096, endpoint=False)
conv_error = energy_time = energy_freq = None  # TODO
### SOLUTION
conv_error = np.max(np.abs(dtft(np.convolve(x, h), f, fs) - dtft(x, f, fs) * dtft(h, f, fs)))
energy_time = np.sum(x**2)
energy_freq = np.mean(np.abs(dtft(x, f, fs)) ** 2)
conv_error, energy_time, energy_freq

# %%
check.task4(conv_error, energy_time, energy_freq)

# %% [markdown]
# ## 3. Reconstruction from samples
#
# A signal whose bandwidth is narrower than $f_s/2$ is fully determined by
# its samples: $x(t) = \sum_n x[n]\,\operatorname{sinc}(f_s t - n)$. Near
# the ends of a finite sequence an error appears (Figure 4.4). Change the
# frequency of the cosine at $f_s = 10$ Hz.

# %%
def reconstruction(f0):
    n = np.arange(40)
    xn = np.cos(2 * np.pi * f0 * n / 10)
    t = np.linspace(0, 4, 2000)
    plt.figure(figsize=(8, 3), layout="constrained")
    plt.plot(t, np.cos(2 * np.pi * f0 * t), lw=0.6, label="original")
    plt.plot(t, sinc_interpolate(xn, 10, t), lw=1.2, label="reconstruction")
    plt.plot(n / 10, xn, "o", label="samples")
    plt.xlim(0, 4)
    plt.legend(loc="upper right")


explore(reconstruction, f0=w.FloatSlider(value=3, min=0.5, max=9.5, step=0.5))

# %% [markdown]
# ### Task 5
# Use `sinc_interpolate` to reconstruct a 3 Hz cosine from 200 samples
# taken at $f_s = 10$ Hz, and measure the largest error in the middle of
# the interval, for $t \in [8, 12]$ s; store it in `error_3hz`. Repeat for
# a 7 Hz cosine (Exercise 5): what frequency does the signal reconstructed
# from its samples have? Store it in `f_reconstructed` (e.g., from the
# spectrum of the reconstruction, or by comparing with cosines of
# different frequencies).

# %%
n = np.arange(200)
t = np.linspace(8, 12, 401)
error_3hz = f_reconstructed = None  # TODO
### SOLUTION
r3 = sinc_interpolate(np.cos(2 * np.pi * 3 * n / 10), 10, t)
error_3hz = np.max(np.abs(r3 - np.cos(2 * np.pi * 3 * t)))
r7 = sinc_interpolate(np.cos(2 * np.pi * 7 * n / 10), 10, t)
candidates = np.arange(0.0, 5.01, 0.05)
errs = [np.max(np.abs(r7 - np.cos(2 * np.pi * fc * t))) for fc in candidates]
f_reconstructed = candidates[np.argmin(errs)]
error_3hz, f_reconstructed

# %%
check.task5(error_3hz, f_reconstructed)

# %% [markdown]
# ## 4. Two definitions of the cutoff frequency
#
# The RBJ lowpass biquad with $Q = 0.707$ and the windowed FIR filter both
# have "1 kHz" in their parameters, but it means different things. Compare
# them by ear:

# %%
panel("fir", "white-noise", cutoff=1000.0)

# %% [markdown]
# ### Task 6
# Measure the gain of both filters at exactly 1 kHz (Exercise 6):
# `measure_response(create("biquad", fs, f0=1000.0), fs)` and the same for
# `create("fir", fs, cutoff=1000.0)`; with `n = fs`, bin `k` lies at
# `k` Hz. Store the results in dB in the dictionary `gain` with the keys
# `"biquad"` and `"fir"`. Where does the difference come from?

# %%
gain = None  # TODO
### SOLUTION
gain = {}
for name, params in (("biquad", {"f0": 1000.0}), ("fir", {"cutoff": 1000.0})):
    _, f, H = measure_response(create(name, fs, **params), fs)
    gain[name] = to_db(abs(H[1000]))
gain

# %%
check.task6(gain)

# %% [markdown]
# ## Summary
#
# - A complex sinusoid is an eigenfunction of an LTI system: the output is
#   the same sinusoid multiplied by $H(e^{j\omega})$.
# - $|H|$ changes the amplitude, $\arg H$ shifts the phase; the moving
#   average and the leaky integrator are simple lowpass filters.
# - The DTFT turns convolution into multiplication and preserves energy
#   (Parseval).
# - A signal with bandwidth narrower than $f_s/2$ is reconstructed from its
#   samples with the sinc formula; components above $f_s/2$ come back as
#   aliases.
# - The "cutoff frequency" is −3 dB for a Butterworth biquad, but about
#   −6 dB for an FIR filter designed by the window method.
