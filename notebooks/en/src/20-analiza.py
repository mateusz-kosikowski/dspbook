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
# # Lesson 20. Analysis of music and speech signals
#
# **Goal.** Find the pitch of a sound with three methods (also with a
# missing fundamental), find onsets and the tempo, read the formants of a
# vowel from linear prediction, and compare chromagrams.
#
# **In the book:** Chapter 20 (pitch: autocorrelation, YIN, the cepstrum;
# onsets and tempo; linear prediction and formants; the mel scale, MFCCs
# and the chromagram).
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
import math

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import create
from dspbook.dsp import cepstrum, lpc, mel, onset, pitch
from dspbook.dsp.spectrum import amplitude_spectrum
from dspbook.notebook import demo, explore, panel
from dspbook.notebook.checks import lesson20 as check
from dspbook.notebook.checks.lesson20 import vowel

fs = 48000

# %% [markdown]
# ## 1. Pitch
#
# We look for the pitch as the **period** of the signal, not as the highest
# bin of the spectrum. Three functions in which we look for the period
# (Fig. 20.1): the autocorrelation $r[\ell]$ (a maximum at the period), the
# YIN normalized difference function $d'(\ell)$ (the first minimum below a
# threshold) and the cepstrum $c[q] = \mathrm{DFT}^{-1}\{\log|X|\}$ (a peak
# at $q = P$). Change the fundamental frequency of the synthetic vowel.

# %%
def pitch_functions(f0):
    x = vowel(f0, 2048, fs)
    lags = np.arange(1, 1024)
    r = pitch.autocorr(x - x.mean())[lags]
    d = pitch.yin_difference(x, 1024)
    cmnd = np.ones_like(d)
    cmnd[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(np.cumsum(d[1:]), 1e-12)
    c = cepstrum.real_cepstrum(x * np.hanning(len(x)))
    fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True, layout="constrained")
    axes[0].plot(lags / fs * 1e3, r / r.max())
    axes[0].set_title(f"autocorrelation: {pitch.pitch_autocorr(x, fs):.1f} Hz")
    axes[1].plot(np.arange(len(cmnd)) / fs * 1e3, cmnd)
    axes[1].axhline(0.1, color="0.6", ls="--")
    axes[1].set_title(f"YIN: {pitch.yin(x, fs)[0]:.1f} Hz")
    axes[2].plot(lags / fs * 1e3, c[lags])
    axes[2].set_title(f"cepstrum: {cepstrum.cepstral_pitch(x, fs):.1f} Hz")
    for ax in axes:
        ax.axvline(1e3 / f0, color="k", ls=":", lw=0.8)
    axes[2].set_xlabel("lag [ms]")
    axes[2].set_xlim(0, 15)
    return vowel(f0, fs, fs) * 0.3


explore(pitch_functions, f0=w.FloatSlider(value=220, min=60, max=800, step=1))

# %% [markdown]
# ### Task 1
# The period is rarely a whole number of samples, so we refine the peak by
# parabolic interpolation: we fit a parabola through the points $(-1, a)$,
# $(0, b)$, $(1, c)$ and take its vertex (Exercise 1). Write a function
# `vertex(a, b, c)` that returns the position of the vertex $u^*$.
# Hint: the parabola is $y = \alpha u^2 + \beta u + b$; find $\alpha$ and
# $\beta$ from two points, and the vertex lies at $-\beta/(2\alpha)$.

# %%
def vertex(a, b, c):
    ...  # TODO
    ### SOLUTION
    return (a - c) / (2 * (a - 2 * b + c))


# %%
check.task1(vertex)
print("parabolic([1, 3, 2], 1) =", pitch.parabolic(np.array([1.0, 3.0, 2.0]), 1))

# %% [markdown]
# ### Task 2
# The missing fundamental (Exercise 2): build a frame of 2048 samples from
# the 2nd to the 6th harmonic of a 200 Hz tone, each with amplitude $1/k$,
# without the fundamental. Find the pitch with the functions
# `pitch.pitch_autocorr(x, fs)`, `pitch.yin(x, fs)[0]` and
# `cepstrum.cepstral_pitch(x, fs)`, and also the frequency of the highest
# bin of the spectrum (`amplitude_spectrum` with `n_fft=8 * 2048`). Store
# them in the dictionary `pitch_hz` with the keys `"autocorrelation"`,
# `"yin"`, `"cepstrum"`, `"highest_peak"`.

# %%
t = np.arange(2048) / fs
x = sum(np.sin(2 * np.pi * 200 * k * t) / k for k in range(2, 7))
pitch_hz = None  # TODO
### SOLUTION
f, mag = amplitude_spectrum(x, fs, n_fft=8 * 2048)
pitch_hz = {
    "autocorrelation": pitch.pitch_autocorr(x, fs),
    "yin": pitch.yin(x, fs)[0],
    "cepstrum": cepstrum.cepstral_pitch(x, fs),
    "highest_peak": f[np.argmax(mag)],
}
pitch_hz

# %%
check.task2(pitch_hz)

# %% [markdown]
# ### Task 3
# The `pitch` plug-in tracks the pitch with YIN frame by frame and reports
# the median. For a guitar chord (G major from G2 = 98 Hz) the result makes
# sense; for an FM bell (carrier 200 Hz, ratio 1.4, so $f_m = 280$ Hz) it is
# none of the component frequencies (Exercise 3). The components of the
# bell lie at $|200 + k \cdot 280|$ Hz. Compute their greatest common
# divisor (`math.gcd`) for $k = -3, \dots, 3$ and store it in `gcd`. Then
# measure the median pitch of the bell with the plug-in at its default
# parameters (`pitch_default`) and with `fmin=30.0, frame=4096`
# (`pitch_low`).

# %%
for name in ("guitar-strum", "fm-bell"):
    print(name, round(create("pitch", fs).analyze(demo(name))["median_hz"], 2), "Hz")
gcd = pitch_default = pitch_low = None  # TODO
### SOLUTION
gcd = math.gcd(*[abs(200 + k * 280) for k in range(-3, 4)])
bell = demo("fm-bell")
pitch_default = create("pitch", fs).analyze(bell)["median_hz"]
pitch_low = create("pitch", fs, fmin=30.0, frame=4096).analyze(bell)["median_hz"]
gcd, pitch_default, pitch_low

# %%
check.task3(gcd, pitch_default, pitch_low)

# %% [markdown]
# ## 2. Onsets and tempo
#
# The spectral flux sums the positive increments of the (logarithmic)
# magnitude spectrum between frames; its peaks are the onsets. The tempo is
# the period of the detection function: $\mathrm{BPM} = 60 f_r / \ell$,
# where $f_r = f_s/H$ frames per second. Change the threshold $\lambda$
# (`delta`).

# %%
drums = demo("drum-loop-120").samples


def show_onsets(delta):
    odf = onset.spectral_flux(drums, 1024, 256)
    t_odf = np.arange(len(odf)) * 256 / fs
    found = onset.onsets(drums, fs, delta=delta)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True, layout="constrained")
    a1.plot(np.arange(len(drums)) / fs, drums, lw=0.5)
    a2.plot(t_odf, odf / odf.max())
    for t0 in found:
        a1.axvline(t0, color="C3", ls="--", lw=0.8)
    a2.set_xlabel("Time [s]")
    a1.set_title(f"onsets found: {len(found)}")


explore(show_onsets, delta=w.FloatSlider(value=0.1, min=0.0, max=0.6, step=0.02))

# %% [markdown]
# ### Task 4
# Compute the tempo of the drum loop with the function
# `onset.tempo(x, fs)` (default range 60–200 BPM) and with
# `bpm_range=(130, 260)`, and also the number of onsets found,
# `len(onset.onsets(x, fs))` (Exercise 4). Store them in `tempo_60_200`,
# `tempo_130_260` and `n_onsets`.
#
# *Questions:* why is the result not exactly 120 BPM? (Compute the lag
# $\ell$ that corresponds to 120 BPM with $H = 256$.) What happens in the
# range 130–260 BPM?

# %%
tempo_60_200 = tempo_130_260 = n_onsets = None  # TODO
### SOLUTION
tempo_60_200 = onset.tempo(drums, fs)
tempo_130_260 = onset.tempo(drums, fs, bpm_range=(130, 260))
n_onsets = len(onset.onsets(drums, fs))
tempo_60_200, tempo_130_260, n_onsets

# %%
check.task4(tempo_60_200, tempo_130_260, n_onsets)

# %% [markdown]
# ## 3. Linear prediction and formants
#
# We approximate the vocal tract by a filter $1/A(z)$; linear prediction
# gives the coefficients $A$ (the Yule–Walker equations, the
# Levinson–Durbin algorithm). A pole $\rho e^{j\theta}$ is a formant with
# frequency $F = \theta f_s / 2\pi$ and bandwidth
# $B_w \approx -\frac{f_s}{\pi}\ln\rho$.
#
# ### Task 5
# A pole has radius $\rho = 0.98$. Compute the bandwidth of the formant at
# $f_s = 11{,}025$ Hz and at 48 kHz (Exercise 5) and store it in
# `bandwidths = {11025: ..., 48000: ...}`.
#
# Then find the formants of a synthetic vowel (formants at 700, 1220 and
# 2600 Hz) the way the `formants` plug-in does: a 30 ms frame at
# $f_s = 11{,}025$ Hz (`vowel(110.0, int(0.03 * 11025), 11025)`),
# pre-emphasis $x[n] - 0.97\,x[n-1]$, `lpc.lpc(x, 13)` and
# `lpc.formants(a, 11025)`. Store the first three frequencies in
# `formants`.

# %%
bandwidths = formants = None  # TODO
### SOLUTION
bandwidths = {f: -f / np.pi * np.log(0.98) for f in (11025, 48000)}
sr_lpc = 11025
xv = vowel(110.0, int(0.03 * sr_lpc), sr_lpc)
xv = np.append(xv[0], xv[1:] - 0.97 * xv[:-1])
a, err = lpc.lpc(xv, 13)
formants = lpc.formants(a, sr_lpc)[0][:3]
bandwidths, formants

# %%
check.task5(bandwidths, formants)

# %% [markdown]
# ## 4. The chromagram
#
# A chromagram sums the energy of the bins in 12 pitch classes, whatever
# the octave. Listen to the chord and look at its chromagram; change
# `n_fft`.

# %%
panel("chroma", "chord-c-major", n_fft=4096, hop=1024)

# %% [markdown]
# ### Task 6
# Compute the mean (over the frames) chroma vector of the C major chord
# (`demo("chord-c-major")`) with the function
# `mel.chroma(x, fs, n_fft, hop)` for a window of 4096 / hop of 1024
# (`chroma_short`) and 16384 / 4096 (`chroma_long`); the mean is
# `.mean(axis=0)` (Exercise 6).
#
# *Question:* why are C and E weaker than G with the shorter window,
# although all three notes have the same amplitude, and where does the
# energy in C# and F come from? (Compare the bin spacing $f_s/N$ with the
# spacing of semitones around C4.)

# %%
c_major = demo("chord-c-major").samples
chroma_short = chroma_long = None  # TODO
### SOLUTION
chroma_short = mel.chroma(c_major, fs, 4096, 1024).mean(axis=0)
chroma_long = mel.chroma(c_major, fs, 16384, 4096).mean(axis=0)

# %%
check.task6(chroma_short, chroma_long)
names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
ax.bar(np.arange(12) - 0.2, chroma_short, 0.4, label="4096")
ax.bar(np.arange(12) + 0.2, chroma_long, 0.4, label="16384")
ax.set_xticks(range(12), names)
ax.legend()
plt.show()

# %% [markdown]
# ## Summary
#
# - Pitch is the period of the signal: autocorrelation, YIN and the
#   cepstrum find it even with a missing fundamental; the highest bin of
#   the spectrum does not.
# - Parabolic interpolation refines the period to a fraction of a sample.
# - The spectral flux marks the onsets, and its autocorrelation gives the
#   tempo, with octave errors as for pitch.
# - LPC models the vocal tract with an all-pole filter; the formants are
#   the poles of $1/A(z)$, and analysis at 11 kHz gives narrow bands that
#   are easy to read.
# - A chromagram with a short window leaks into neighboring semitones in
#   low registers; a longer window improves this at the cost of time
#   resolution.
