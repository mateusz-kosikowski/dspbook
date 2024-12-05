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
# # Lesson 18. Spatial audio
#
# **Goal.** Compare panning laws, use M/S stereo to adjust the stereo
# width, compute the interaural differences (ITD, ILD), and hear direction
# in the spherical head model.
#
# **In the book:** Chapter 18 (panning, M/S stereo, ITD and ILD, the
# Brown–Duda spherical head model, HRTF).
#
# **Headphones.** The binaural examples work only on headphones: from
# loudspeakers both channels reach each ear and the interaural differences
# disappear. A stereo signal is a matrix with two columns: 0 = left,
# 1 = right; azimuth 0° is the front, +90° the right, −90° the left.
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
from dspbook.dsp import spatial
from dspbook.dsp.spectrum import welch_psd
from dspbook.notebook import demo, explore, panel
from dspbook.notebook.checks import lesson18 as check

fs = 48000

# %% [markdown]
# ## 1. Panning
#
# The linear law $L = (1-p)/2$, $R = (1+p)/2$ has 3 dB less power in the
# center than at the extremes. The constant-power law
# $L = \cos\frac{(p+1)\pi}{4}$, $R = \sin\frac{(p+1)\pi}{4}$ keeps
# $L^2 + R^2 = 1$, but when summed to mono it gives +3 dB in the center.

# %%
def pan_laws(p):
    pp = np.linspace(-1, 1, 201)
    lin = np.stack([(1 - pp) / 2, (1 + pp) / 2])
    ang = (pp + 1) * np.pi / 4
    cp = np.stack([np.cos(ang), np.sin(ang)])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    for g, name in ((lin, "linear"), (cp, "constant power")):
        a1.plot(pp, 10 * np.log10(np.maximum((g**2).sum(axis=0), 1e-12)), label=name)
        a2.plot(pp, 20 * np.log10(np.maximum(g.sum(axis=0), 1e-12)), label=name)
    for ax, title in ((a1, "power L² + R² [dB]"), (a2, "mono sum L + R [dB]")):
        ax.axvline(p, color="0.6", ls="--")
        ax.set_title(title)
        ax.set_xlabel("position p")
        ax.set_ylim(-7, 4)
        ax.legend()
    return spatial.pan_constant_power(0.5 * demo("chord-c-major").samples, p)


explore(pan_laws, p=w.FloatSlider(value=0, min=-1, max=1, step=0.05))

# %% [markdown]
# ### Task 1
# Compute from Woodworth's formula $\mathrm{ITD} = \frac{a}{c}(\theta + \sin\theta)$
# the ITD for an azimuth of 45° (`spatial.itd_woodworth(45)`, Exercise 1)
# and store it in `itd_45` (in seconds). How many samples is that at
# 48 kHz (`samples_45`)? What is the phase difference between the ears
# for a 1 kHz tone, in degrees (`phase_1k`)? Does it exceed half a period?

# %%
itd_45 = samples_45 = phase_1k = None  # TODO
### SOLUTION
itd_45 = spatial.itd_woodworth(45)
samples_45 = itd_45 * fs
phase_1k = 360 * 1000 * itd_45
print(f"ITD = {itd_45 * 1e6:.0f} µs = {samples_45:.1f} samples, phase {phase_1k:.0f}°")

# %%
check.task1(itd_45, samples_45, phase_1k)

# %% [markdown]
# ### Task 2
# Mixing consoles use compromise laws with a drop of 4.5 dB per channel in
# the center (Exercise 2). Raise both gains of the constant-power law to a
# power $\gamma$ chosen so that each channel is at −4.5 dB in the center.
# Write a function `pan_45(p)` that returns the pair `(L, R)` for the
# position $p$.

# %%
def pan_45(p):
    ...  # TODO
    ### SOLUTION
    gamma = np.log(10 ** (-4.5 / 20)) / np.log(np.cos(np.pi / 4))
    ang = (p + 1) * np.pi / 4
    return np.cos(ang) ** gamma, np.sin(ang) ** gamma


# %%
check.task2(pan_45)

# %% [markdown]
# ## 2. M/S stereo
#
# $M = (L + R)/2$, $S = (L - R)/2$; decoding: $L = M + S$, $R = M - S$.
# Multiplying $S$ by $w$ adjusts the stereo width: $w = 0$ is mono,
# $w = 1$ unchanged, $w > 1$ wider.
#
# ### Task 3
# Write a function `ms_width(stereo, w)` (an $n \times 2$ matrix at the
# input and the output) directly from the formulas, without the functions
# in `spatial`.

# %%
def ms_width(stereo, w):
    ...  # TODO
    ### SOLUTION
    L, R = stereo[:, 0], stereo[:, 1]
    M, S = (L + R) / 2, w * (L - R) / 2
    return np.stack([M + S, M - S], axis=-1)


# %%
check.task3(ms_width)

# %% [markdown]
# Stereo width on headphones: first pink noise from a direction of 60°
# (the head model), then the width control (Exercise 3). With `width = 0`
# the image becomes mono.

# %%
pink = create("pink-noise", fs, seed=0).generate(2.0)
binaural_pink = create("binaural", fs, azimuth=60.0).apply(pink)
panel("stereo-width", binaural_pink, width=1.5)

# %% [markdown]
# ## 3. The spherical head model
#
# The Brown–Duda model gives each ear a first-order head-shadow filter and
# a delay. Listen on headphones to the drum loop from different
# directions.

# %%
panel("binaural", "drum-loop-120", azimuth=60.0)

# %% [markdown]
# ### Task 4
# Measure the ILD in the 6–12 kHz band for azimuths of 30°, 60° and 90°
# (Exercise 4). Use 2 s of pink noise `create("pink-noise", fs, seed=0)`,
# the function `spatial.spherical_head(x, fs, azimuth)` and the power
# spectral density `welch_psd(channel, fs, 4096)`: the ILD is
# $10 \log_{10}$ of the ratio of the sum of the PSD of the right channel to
# the sum of the PSD of the left one, over the bins from 6 to 12 kHz
# inclusive. Store the results in the dictionary
# `ild = {30: ..., 60: ..., 90: ...}`.
# Why does 60° give a larger difference than 90°?

# %%
x = create("pink-noise", fs, seed=0).generate(2.0).samples
ild = None  # TODO
### SOLUTION
ild = {}
for az in (30, 60, 90):
    y = spatial.spherical_head(x, fs, az)
    f, PL = welch_psd(y[:, 0], fs, 4096)
    f, PR = welch_psd(y[:, 1], fs, 4096)
    band = (f >= 6000) & (f <= 12000)
    ild[az] = 10 * np.log10(PR[band].sum() / PL[band].sum())
ild

# %%
check.task4(ild)

# %% [markdown]
# ### Task 5
# Check that `spatial.spherical_head` gives exactly the same signal for
# azimuths of 30° and 150° (Exercise 5): store in `max_diff` the largest
# magnitude of the difference between both results for the noise `x`.
# What would the model have to include for these directions to be told
# apart?

# %%
max_diff = None  # TODO
### SOLUTION
max_diff = np.max(np.abs(spatial.spherical_head(x, fs, 30)
                         - spatial.spherical_head(x, fs, 150)))
max_diff

# %%
check.task5(max_diff)

# %% [markdown]
# ## Summary
#
# - The constant-power law keeps the loudness as the source moves, but in
#   the mono sum it gives +3 dB in the center; compromise laws drop 4.5 dB.
# - M/S separates what is common from what differs; everything that is
#   only in $S$ disappears in mono.
# - The ITD works mainly at low frequencies, the ILD at high ones (the
#   duplex theory).
# - The spherical head model reproduces the ITD and ILD, but cannot tell
#   front from back; that needs the pinnae (HRTF) or head movements.
