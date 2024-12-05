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
# # Lesson 16. Changing the sampling rate and pitch
#
# **Goal.** Hear and measure why changing $f_s$ needs a good filter,
# compute the parameters of a rational conversion, then separate the tempo
# and the pitch of a sound with the phase vocoder.
#
# **In the book:** Chapter 16 (linear interpolation and its flaws, integer
# interpolation and decimation, rational conversion and polyphase filters,
# the phase vocoder, pitch shifting).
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
from fractions import Fraction
from math import gcd

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook.dsp import pvoc
from dspbook.dsp.resample import resample_linear, resample_poly
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import demo, explore, panel, plot_spectrum
from dspbook.notebook.checks import lesson16 as check

fs = 48000

# %% [markdown]
# ## 1. Linear interpolation and its flaws
#
# The simplest change of $f_s$ computes the values of the signal at the new
# instants by linear interpolation. That is a convolution with a triangle,
# a very weak lowpass filter: components above the new Nyquist frequency
# fold back, and images of the spectrum get through (Fig. 16.1). Compare
# both methods on a sweep up to 23 kHz converted from 48 to 32 kHz.

# %%
t = np.arange(2 * fs) / fs
chirp = 0.5 * np.sin(2 * np.pi * (23000 / 2 / 2) * t**2)     # 0 → 23 kHz in 2 s


def compare_methods(method):
    if method == "linear":
        y = resample_linear(chirp, 32000 / 48000)
    else:
        y = resample_poly(chirp, 2, 3)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.specgram(y, NFFT=1024, Fs=32000, noverlap=768, cmap="magma", vmin=-120)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title(f"{method} interpolation, f_s = 32 kHz")
    return y


explore(compare_methods, sr=32000,
        method=w.Dropdown(options=["linear", "polyphase"], value="linear"))

# %% [markdown]
# ## 2. Rational conversion
#
# A change of $f_s$ by the ratio $L/M$ is made of interpolation by $L$ and
# decimation by $M$. A single filter runs at $L f_s$; its cutoff frequency
# is the lower of the two Nyquist frequencies.
#
# ### Task 1
# Write a function `lm(f_in, f_out)` that returns the pair `(L, M)` in
# lowest terms (`math.gcd`). For 44.1 → 48 kHz it should give 160/147.

# %%
def lm(f_in, f_out):
    ...  # TODO
    ### SOLUTION
    g = gcd(f_in, f_out)
    return f_out // g, f_in // g


# %%
check.task1(lm)

# %% [markdown]
# ### Task 2
# What is the cutoff frequency of the filter (in hertz) for a conversion
# from 48 to 32 kHz and from 96 to 44.1 kHz (Exercise 1)? Store it in the
# dictionary `cutoff = {(48000, 32000): ..., (96000, 44100): ...}`.

# %%
cutoff = None  # TODO
### SOLUTION
cutoff = {(48000, 32000): min(48000, 32000) / 2, (96000, 44100): min(96000, 44100) / 2}

# %%
check.task2(cutoff)

# %% [markdown]
# ### Task 3
# Measure the aliasing of both methods. A 20 kHz sine (amplitude 0.5, 1 s
# at 48 kHz) converted to 32 kHz does not fit in the new band and should
# disappear; if it gets through, it folds back to $32 - 20 = 12$ kHz.
# Compute the spectrum of the result `amplitude_spectrum(y, 32000)` for
# `resample_linear(x, 2/3)` and `resample_poly(x, 2, 3)`, and store the
# level of the 12 kHz component (the largest of the bins at
# 11,998–12,002 Hz) relative to the amplitude 0.5, in dB: `alias_linear`,
# `alias_poly`.

# %%
x = 0.5 * np.sin(2 * np.pi * 20000 * np.arange(fs) / fs)
alias_linear = alias_poly = None  # TODO
### SOLUTION
def alias_level(y):
    f, mag = amplitude_spectrum(y, 32000)
    band = (f >= 11998) & (f <= 12002)
    return to_db(mag[band].max() / 0.5)


alias_linear = alias_level(resample_linear(x, 2 / 3))
alias_poly = alias_level(resample_poly(x, 2, 3))
print(f"linear {alias_linear:.1f} dB, polyphase {alias_poly:.1f} dB")

# %%
check.task3(alias_linear, alias_poly)

# %% [markdown]
# ### Task 4
# The book states that a 1 kHz sine converted from 44.1 kHz to 48 kHz
# differs from the ideal one by less than $2 \cdot 10^{-5}$, apart from a
# few dozen samples at the edges. Check it: convert 1 s of a sine with
# amplitude 1 (`resample_poly(x, 160, 147)`), compare it with a sine
# generated directly at 48 kHz, and store in `max_err` the largest
# magnitude of the difference without the first and last 100 samples.

# %%
x44 = np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100)
max_err = None  # TODO
### SOLUTION
y48 = resample_poly(x44, 160, 147)
ideal = np.sin(2 * np.pi * 1000 * np.arange(len(y48)) / 48000)
max_err = np.abs(y48 - ideal)[100:-100].max()
max_err

# %%
check.task4(max_err)

# %% [markdown]
# ## 3. The phase vocoder and pitch shifting
#
# The phase vocoder reads STFT frames every $\alpha H$ samples and puts
# them together every $H$; it accumulates the phases of the bins so that
# sinusoids pass smoothly from frame to frame. Stretching with
# $\alpha = 1/r$ and changing $f_s$ by $1/r$ give a pitch change of
# $r = 2^{s/12}$.
#
# Listen to the drum loop slowed down by the vocoder; change `rate`,
# `n_fft` and `hop` (Exercise 5). With which window are the hits clearer,
# and with which is the timbre cleaner? What happens when `hop = n_fft`?

# %%
panel("time-stretch", "drum-loop-120", rate=0.5, n_fft=512, hop=128)

# %%
panel("pitch-shift", "chord-c-major", semitones=7.0)

# %% [markdown]
# ### Task 5
# The conversion needs a rational ratio, so we approximate $2^{7/12}$ by a
# fraction with a denominator of at most 200
# (`Fraction(...).limit_denominator(200)`); store it in `r`. Then raise
# 2 s of the 440 Hz sine from the sample set by a fifth
# (`demo("sine-440").samples`, the function `pvoc.pitch_shift(x, 7)`) and
# measure the frequency of the result: the highest bin of the spectrum
# `amplitude_spectrum` with `n_fft = 16 * len(y)`, computed without the
# first and last 4800 samples. Store it in `measured` (Exercise 4).

# %%
r = measured = None  # TODO
### SOLUTION
r = Fraction(2 ** (7 / 12)).limit_denominator(200)
y = pvoc.pitch_shift(demo("sine-440").samples, 7)[4800:-4800]
f, mag = amplitude_spectrum(y, fs, n_fft=16 * len(y))
measured = f[np.argmax(mag)]
print(f"r = {r}, measured {measured:.2f} Hz, exact fifth {440 * 2 ** (7 / 12):.2f} Hz")

# %%
check.task5(r, measured)

# %% [markdown]
# ### Task 6
# Stretch 0.5 s of a 440 Hz sine (amplitude 0.5) to twice its length:
# `pvoc.time_stretch(x, 0.5)`. Store the length of the result in samples
# in `length`, and the frequency of the highest bin of the spectrum (with
# `n_fft = 16 * len(y)`) in `peak`.

# %%
x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(fs // 2) / fs)
length = peak = None  # TODO
### SOLUTION
y = pvoc.time_stretch(x, 0.5)
length = len(y)
f, mag = amplitude_spectrum(y, fs, n_fft=16 * len(y))
peak = f[np.argmax(mag)]
length, peak

# %%
check.task6(length, peak, len(x))

# %% [markdown]
# ## Summary
#
# - Linear interpolation is a weak filter: it lets images of the spectrum
#   through and folds back components above the new Nyquist frequency.
# - Conversion by $L/M$: interpolation by $L$, a single filter with its
#   cutoff at the lower Nyquist frequency, decimation by $M$; the polyphase
#   structure computes only the samples that are needed.
# - The phase vocoder changes the tempo without changing the pitch, at the
#   cost of smeared transients; the window length is a trade-off between
#   the hits and the timbre.
# - Pitch shifting = stretching by $r$ + changing $f_s$ by $1/r$; a
#   fraction approximating $2^{s/12}$ is off by less than a cent.
