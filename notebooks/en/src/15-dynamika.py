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
# # Lesson 15. Dynamics and loudness measurement
#
# **Goal.** Get to know level detectors, the compressor curve, the effect
# of attack and release, the limiter and the gate, then measure loudness
# in LUFS and the true peak.
#
# **In the book:** Chapter 15 (level detectors, the static curve of a
# compressor, attack and release, the lookahead limiter, the expander and
# the gate, LUFS, the true peak).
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

from dspbook import Signal, create
from dspbook.dsp import dynamics
from dspbook.dsp.loudness import integrated_loudness, true_peak
from dspbook.notebook import demo, explore, panel
from dspbook.notebook.checks import lesson15 as check

fs = 48000

# %% [markdown]
# ## 1. Level detectors
#
# A peak detector is a one-pole filter that rises with the attack time
# constant and falls with the release time constant:
# $e[n] = a\,e[n-1] + (1-a)\,|x[n]|$, $a = e^{-1000/(\text{ms} \cdot f_s)}$.
# An RMS detector smooths the power. Two 120 Hz hits, a short one and a
# long one (Fig. 15.1):

# %%
t = np.arange(int(0.6 * fs)) / fs
hits = np.sin(2 * np.pi * 120 * t) * (np.exp(-t / 0.02) * (t < 0.3)
                                      + np.exp(-(t - 0.3) / 0.15) * (t >= 0.3))


def detectors(attack_ms, release_ms, rms_ms):
    peak = dynamics.envelope_peak(hits, fs, attack_ms, release_ms)
    rms = dynamics.envelope_rms(hits, fs, rms_ms)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.plot(t, hits, color="0.75", lw=0.5, label="signal")
    ax.plot(t, peak, label="peak")
    ax.plot(t, rms, label="RMS")
    ax.set_xlabel("Time [s]")
    ax.legend()


explore(detectors, attack_ms=w.FloatLogSlider(value=1, base=10, min=-1, max=2),
        release_ms=w.FloatLogSlider(value=100, base=10, min=0, max=3),
        rms_ms=w.FloatLogSlider(value=50, base=10, min=0, max=3))

# %% [markdown]
# ### Task 1
# How many samples does a peak detector with a 10 ms attack at 44.1 kHz
# need to reach 90% of the final value after a step in the signal
# (Exercise 2)? After $n$ samples, $a^n$ of the final value is still
# missing. Store the number in `samples` (you may round it up).

# %%
samples = None  # TODO
### SOLUTION
a = dynamics.time_constant(10, 44100)
samples = np.log(0.1) / np.log(a)
print(f"{samples:.1f} samples, or {samples / 44100 * 1000:.1f} ms")

# %%
check.task1(samples)

# %% [markdown]
# ## 2. The static curve of a compressor
#
# Above the threshold $T$, every $R$ dB of excess at the input gives 1 dB
# at the output: $y = T + (x - T)/R$. A soft knee of width $W$ smooths the
# transition around the threshold (equation 15.2). The function
# `dynamics.compressor_gain(x, T, R, W)` returns the gain change
# $g = y - x$ in dB.

# %%
def curve(threshold_db, ratio, knee_db):
    x = np.linspace(-60, 0, 601)
    y = x + dynamics.compressor_gain(x, threshold_db, ratio, knee_db)
    fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
    ax.plot(x, x, color="0.7", ls="--")
    ax.plot(x, y)
    ax.set_xlabel("input [dBFS]")
    ax.set_ylabel("output [dBFS]")
    ax.set_aspect("equal")


explore(curve, threshold_db=w.FloatSlider(value=-24, min=-60, max=0, step=1),
        ratio=w.FloatLogSlider(value=4, base=10, min=0, max=2),
        knee_db=w.FloatSlider(value=6, min=0, max=24, step=1))

# %% [markdown]
# ### Task 2
# A compressor with a threshold of −18 dBFS, a ratio of 3:1 and a hard knee
# (Exercise 1): find the output level for an input of −30, −18 and
# −6 dBFS, and store it in the dictionary
# `out_levels = {-30: ..., -18: ..., -6: ...}`. By how much does a 6 dB
# soft knee turn down a level equal to the threshold? Store the gain change
# in dB (a negative number) in `knee`.

# %%
out_levels = knee = None  # TODO
### SOLUTION
T, R = -18.0, 3.0
out_levels = {x: (x if x <= T else T + (x - T) / R) for x in (-30, -18, -6)}
knee = dynamics.compressor_gain(np.array([T]), T, R, 6.0)[0]
print(out_levels, knee)

# %%
check.task2(out_levels, knee)

# %% [markdown]
# ## 3. Attack and release
#
# The gain changes with the attack and release times. Listen to the drum
# loop through the compressor and change `attack_ms`:

# %%
panel("compressor", "drum-loop-120", threshold_db=-30.0, ratio=8.0, attack_ms=1.0)

# %% [markdown]
# ### Task 3
# Compress the loop `drum-loop-120` with the `compressor` plug-in with
# `threshold_db=-30`, `ratio=8` and an attack of 1 ms and of 30 ms (other
# parameters at their defaults; Exercise 3). Store the peaks of the results
# in dBFS in `peak_1ms` and `peak_30ms`. *Question:* why are the peaks much
# higher with a long attack? Compare the waveforms below the task.

# %%
drums = demo("drum-loop-120")
peak_1ms = peak_30ms = None  # TODO
### SOLUTION
results = {}
for at in (1, 30):
    results[at] = create("compressor", fs, threshold_db=-30, ratio=8, attack_ms=at).apply(drums)
peak_1ms = 20 * np.log10(np.max(np.abs(results[1].samples)))
peak_30ms = 20 * np.log10(np.max(np.abs(results[30].samples)))
print(f"attack 1 ms: {peak_1ms:.2f} dBFS, attack 30 ms: {peak_30ms:.2f} dBFS")

# %%
check.task3(peak_1ms, peak_30ms)
check.plot_task3()

# %% [markdown]
# ## 4. The limiter and the gate
#
# A lookahead limiter sees a peak before it reaches the output, and never
# exceeds the ceiling; it pays for this with latency. A gate (a downward
# expander) turns down whatever lies below the threshold.

# %%
panel("limiter", "drum-loop-120", ceiling_db=-12.0)

# %%
panel("gate", "noisy-chord", threshold_db=-30.0)

# %% [markdown]
# ### Task 4
# A downward expander: below the threshold $T$ the gain is
# $g = \max\bigl((R - 1)(x - T),\ g_{\min}\bigr)$; above it, $g = 0$.
# For a gate with a threshold of −45 dBFS, $R = 10$ and a range of −60 dB,
# compute the gain change for levels of −40, −50 and −60 dBFS and store it
# in the list `gate` (in this order).

# %%
gate = None  # TODO
### SOLUTION
gate = [max((10 - 1) * (x + 45), -60.0) if x < -45 else 0.0 for x in (-40, -50, -60)]
gate

# %%
check.task4(gate)

# %% [markdown]
# ## 5. Loudness in LUFS
#
# Loudness according to ITU-R BS.1770 is the power of the signal after a
# K-weighting filter, computed in 400 ms blocks with gating; in LUFS.
# Television and radio normalize recordings to −23 LUFS (EBU R 128).
#
# ### Task 5
# Measure the integrated loudness (`integrated_loudness(x, fs)`) of the
# sounds `guitar-strum`, `fm-bell` and `drum-loop-120`, bring each one to
# −23 LUFS with the `gain` plug-in (parameter `db`, `ramp_ms=0`) and
# measure again (Exercise 4). Store the results after normalization in the
# dictionary `normalized` (keys: the names of the sounds).

# %%
normalized = None  # TODO
### SOLUTION
normalized = {}
for name in ("guitar-strum", "fm-bell", "drum-loop-120"):
    s = demo(name)
    before = integrated_loudness(s.samples, fs)
    y = create("gain", fs, db=-23 - before, ramp_ms=0.0).apply(s)
    normalized[name] = integrated_loudness(y.samples, fs)
    print(f"{name:15s} {before:7.2f} LUFS → {normalized[name]:.2f} LUFS")

# %%
check.task5(normalized)

# %% [markdown]
# ## 6. The true peak
#
# The peak of the continuous signal may lie between the samples. A sine at
# $f_s/4$ with amplitude 1 and phase $\pi/4$ has all its samples equal to
# $\pm 0.707$, so its sample peak is −3.01 dBFS, although after the
# converter its amplitude is 1. The function `true_peak` measures the peak
# after oversampling.
#
# ### Task 6
# Pass this sine (1 s) through the `limiter` plug-in with a ceiling of
# −1 dBFS and measure the sample peak of the result in dBFS
# (`sample_peak_db`) and its true peak in dBTP (`true_peak_db`;
# Exercise 5). *Question:* why was the ceiling not kept, and how should
# the limiter's detector change?

# %%
x = np.sin(np.pi / 2 * np.arange(fs) + np.pi / 4)
sample_peak_db = true_peak_db = None  # TODO
### SOLUTION
y = create("limiter", fs, ceiling_db=-1).apply(Signal(x, fs)).samples
sample_peak_db = 20 * np.log10(np.max(np.abs(y)))
true_peak_db = true_peak(y, fs)
print(f"sample peak {sample_peak_db:.2f} dBFS, true peak {true_peak_db:.2f} dBTP")

# %%
check.task6(sample_peak_db, true_peak_db)

# %% [markdown]
# ## Summary
#
# - A peak detector reacts fast and falls slowly; an RMS detector measures
#   power, which is closer to perceived loudness.
# - Above the threshold a compressor turns every $R$ dB of excess into
#   1 dB; a soft knee smooths the transition.
# - A long attack lets the start of a hit through; a short one cuts the
#   peaks, but may distort the bass.
# - A lookahead limiter guarantees the sample ceiling at the cost of
#   latency; a peak between samples needs a detector on the oversampled
#   signal.
# - We measure loudness in LUFS and normalize to it, not to the peak.
