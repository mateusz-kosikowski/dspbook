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
# # Lesson 2. Sampling and quantization
#
# **Goal.** Hear and see aliasing, measure quantization noise and find out
# what dither does.
#
# **In the book:** Chapter 2 (sections "Aliasing", "Quantization",
# "Dither"). The lesson does not repeat the derivations; we recall each
# formula in one sentence and check it in practice right away.
#
# You complete the exercises marked **TODO** yourself; the cell below each
# exercise checks the result and tells you what is wrong.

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

from dspbook.dsp.quantization import quantize, quant_step, snr_db, theoretical_snr_db
from dspbook.dsp.spectrum import amplitude_spectrum
from dspbook.notebook import explore, panel, play, plot_spectrum
from dspbook.notebook.checks import lesson02 as check

fs = 48000

# %% [markdown]
# ## 1. Aliasing
#
# A sine wave of frequency $f$ sampled at rate $f_s$ gives the same samples
# as a sine wave of frequency $f - k f_s$. The ear and every measurement
# "see" the one that lies in the interval $[0, f_s/2]$, the apparent
# frequency
#
# $$f_a = \bigl|\,f - f_s \operatorname{round}(f/f_s)\,\bigr|.$$
#
# Below is a 7 Hz sine wave sampled at $f_s = 8$ Hz (Figure 2.1 in the
# book). Change the frequency with the slider and see which sine wave the
# samples lie on.

# %%
def show_samples(f):
    fs_demo = 8
    t = np.linspace(0, 1, 2000)
    n = np.arange(fs_demo + 1)
    fa = abs(f - fs_demo * round(f / fs_demo))
    sign = 1 if (f - fs_demo * round(f / fs_demo)) >= 0 else -1
    fig, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")
    ax.plot(t, np.sin(2 * np.pi * f * t), lw=0.8, label=f"{f:g} Hz")
    ax.plot(t, sign * np.sin(2 * np.pi * fa * t), "--", lw=1.2, label=f"alias {fa:g} Hz")
    ax.plot(n / fs_demo, np.sin(2 * np.pi * f * n / fs_demo), "o", label="samples")
    ax.set_xlabel("Time [s]")
    ax.legend(loc="upper right")


explore(show_samples, f=w.FloatSlider(value=7, min=0, max=16, step=0.5))

# %% [markdown]
# Now the same at $f_s = 48$ kHz with tones we cannot hear. After sampling,
# a 30 kHz tone becomes an audible 18 kHz tone. Mind the volume: start
# listening quietly.

# %%
def tone(f, seconds=1.0, amp=0.2):
    t = np.arange(int(seconds * fs)) / fs
    return amp * np.sin(2 * np.pi * f * t)


def show_alias(f):
    x = tone(f)
    ax = plot_spectrum(x, fs, log_freq=False)
    ax.set_xlim(0, fs / 2)
    ax.set_title(f"A {f:g} Hz tone sampled at fs = {fs} Hz")
    return x                      # explore() adds a player


explore(show_alias, f=w.FloatSlider(value=30000, min=100, max=96000, step=100,
                                    readout_format=".0f"))

# %% [markdown]
# ### Task 1
# Write a function `alias_freq(f, fs)` that returns the apparent frequency
# from the formula above.

# %%
def alias_freq(f, fs):
    ...  # TODO
    ### SOLUTION
    return abs(f - fs * round(f / fs))


# %%
check.task1(alias_freq)

# %% [markdown]
# ### Task 2
# Check the formula by measurement (Exercise 2 of the chapter). For tones
# of 25 kHz, 47 kHz and 90 kHz sampled at $f_s = 48$ kHz, generate 1 s of
# signal (the `tone` function), compute the spectrum with
# `amplitude_spectrum(x, fs)` and read off the frequency of the highest
# peak. Store the results in the dictionary
# `measured = {25000: ..., 47000: ..., 90000: ...}`.

# %%
measured = None  # TODO
### SOLUTION
measured = {}
for f in (25000, 47000, 90000):
    freqs, mag = amplitude_spectrum(tone(f), fs)
    measured[f] = freqs[np.argmax(mag)]
measured

# %%
check.task2(measured)

# %% [markdown]
# ### Aliasing without a converter
# A square wave computed straight from its definition has infinitely many
# harmonics; those above $f_s/2$ fold back (Exercise 1). Compare the
# spectrum and the sound at 1000 Hz and 1100 Hz.
#
# *Question:* where do the peaks that are not harmonics of 1100 Hz come
# from? Why are they not visible at 1000 Hz? (Hint: compute `alias_freq`
# for a few odd harmonics of 1100 Hz.)

# %%
panel("square-naive", freq=1100.0, amp=0.2, duration=1.0)

# %% [markdown]
# ## 2. Quantization
#
# A quantizer with step $\Delta = 2/2^N$ rounds a sample to the nearest
# multiple of $\Delta$. The error has power $\Delta^2/12$, so for a
# full-scale sine wave
#
# $$\mathrm{SNR} = 6.02\,N + 1.76\ \text{dB}.$$
#
# The staircase at 3 bits (Figure 2.3):

# %%
t = np.arange(200) / fs
x = 0.9 * np.sin(2 * np.pi * 480 * t)
y = quantize(x, 3)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True, layout="constrained")
a1.plot(t * 1e3, x, label="signal")
a1.step(t * 1e3, y, where="mid", label="quantized")
a1.legend()
a2.plot(t * 1e3, y - x)
a2.axhline(quant_step(3) / 2, color="0.5", ls="--")
a2.axhline(-quant_step(3) / 2, color="0.5", ls="--")
a2.set_ylabel("error")
a2.set_xlabel("Time [ms]")
plt.show()

# %% [markdown]
# ### Task 3
# Measure the SNR of a 997 Hz sine wave with amplitude 0.99 (2 s,
# $f_s = 48$ kHz) quantized to $N = 4, 5, \dots, 16$ bits. Use the
# functions `quantize(x, N)` and `snr_db(x, y)`. Store the results in the
# dictionary `snr = {4: ..., 5: ..., ..., 16: ...}` and compare them with
# the formula on a plot.
#
# *Question:* for how many bits does the measurement depart from the
# formula, and why? (The book, section "Dither": when does the error stop
# behaving like noise?)

# %%
t = np.arange(2 * fs) / fs
x = 0.99 * np.sin(2 * np.pi * 997 * t)
snr = None  # TODO
### SOLUTION
snr = {N: snr_db(x, quantize(x, N)) for N in range(4, 17)}

# %%
check.task3(snr)
bits = np.arange(4, 17)
plt.figure(figsize=(6, 3), layout="constrained")
plt.plot(bits, theoretical_snr_db(bits), label="6.02 N + 1.76")
plt.plot(bits, [snr[n] for n in bits], "o", label="measured")
plt.xlabel("Number of bits N")
plt.ylabel("SNR [dB]")
plt.legend()
plt.show()

# %% [markdown]
# ### Task 4
# Quantization noise has a fixed level, so a quieter signal has a worse
# SNR. What SNR does a sine wave at −30 dBFS stored in 24 bits have
# (Exercise 3)? Compute it from the formula and store it in `snr_24`.

# %%
snr_24 = None  # TODO
### SOLUTION
snr_24 = theoretical_snr_db(24) - 30

# %%
check.task4(snr_24)

# %% [markdown]
# ## 3. Dither
#
# A quiet, simple signal loses its shape after quantization: the error
# becomes periodic and creates harmonics. Dither, a little noise added
# *before* quantization, turns this distortion into even noise.
#
# Listen to a 440 Hz sine wave quantized to 6 bits with and without dither
# (Exercise 4); change `bits` and `dither`.

# %%
panel("quantizer", "sine-440", bits=6, dither="none")

# %% [markdown]
# A sine wave with an amplitude of 1.5 steps at 8 bits (Figure 2.5):
# without dither we see harmonics; with TPDF dither only noise is left.

# %%
t = np.arange(fs) / fs
x = 1.5 * quant_step(8) * np.sin(2 * np.pi * 997 * t)
ax = plot_spectrum(quantize(x, 8), fs, label="no dither")
plot_spectrum(quantize(x, 8, "tpdf", rng=1), fs, ax=ax, label="TPDF")
ax.set_ylim(-140, -40)
plt.show()

# %% [markdown]
# ### Task 5
# Dither has a cost: RPDF noise doubles the error power (−3.01 dB of SNR),
# TPDF triples it (−4.77 dB). Measure the SNR of the sine wave from Task 3
# (amplitude 0.99, 997 Hz, 2 s) quantized to 12 bits with
# `dither="none"`, `"rpdf"` and `"tpdf"` (Exercise 5). Pass `rng=0` to
# `quantize` so the result is repeatable.

# %%
t = np.arange(2 * fs) / fs
x = 0.99 * np.sin(2 * np.pi * 997 * t)
snr_none = snr_rpdf = snr_tpdf = None  # TODO
### SOLUTION
snr_none = snr_db(x, quantize(x, 12, "none", rng=0))
snr_rpdf = snr_db(x, quantize(x, 12, "rpdf", rng=0))
snr_tpdf = snr_db(x, quantize(x, 12, "tpdf", rng=0))
print(f"no dither {snr_none:.2f} dB, RPDF {snr_rpdf:.2f} dB, TPDF {snr_tpdf:.2f} dB")

# %%
check.task5(snr_none, snr_rpdf, snr_tpdf)

# %% [markdown]
# ## Summary
#
# - Frequencies above $f_s/2$ do not vanish: they fold into $[0, f_s/2]$
#   and after sampling cannot be told apart from real ones.
# - Aliasing is also created by computations on samples (a square wave,
#   distortion), not only by the converter.
# - Each bit is about 6 dB of SNR, but the formula holds for a full-scale
#   signal; a quieter signal has a proportionally worse SNR.
# - With few bits the error stops being noise; TPDF dither restores noise
#   at a cost of 4.77 dB.
