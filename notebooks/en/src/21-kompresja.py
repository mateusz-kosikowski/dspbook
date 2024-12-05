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
# # Lesson 21. Audio compression
#
# **Goal.** Check why the MDCT reconstructs the signal exactly despite
# critical sampling, hear how many coefficients can be thrown away, compute
# the bands of hearing, and see the pre-echo.
#
# **In the book:** Chapter 21 (masking and critical bands, the MDCT, the
# perceptual encoder).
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

from dspbook.dsp import mdct, mel
from dspbook.dsp.quantization import snr_db
from dspbook.notebook import explore
from dspbook.notebook.checks import lesson21 as check
from dspbook.notebook.checks.lesson21 import chord_with_noise

fs = 48000

# %% [markdown]
# ## 1. The MDCT and aliasing cancellation
#
# A frame has $2M$ samples and the hop is $M$, yet the MDCT gives only $M$
# coefficients from it. The IMDCT therefore returns a frame with time-domain
# aliasing $[a - b_r,\; b - a_r,\; c + d_r,\; d + c_r]$, which cancels when
# the overlapping frames are summed (TDAC, Fig. 21.2), provided the window
# is symmetric and satisfies the Princen–Bradley condition
# $w[n]^2 + w[n+M]^2 = 1$.

# %%
M = 16
n = np.arange(4 * M)
x_demo = np.sin(2 * np.pi * n / 23) + 0.3
win = mdct.sine_window(2 * M)
fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True, layout="constrained")
total = np.zeros(4 * M)
for i, s in enumerate((0, M, 2 * M)):
    y = mdct.imdct(mdct.mdct(x_demo[s:s + 2 * M] * win)) * win
    axes[0].plot(n[s:s + 2 * M], y, label=f"frame {i} after the IMDCT")
    total[s:s + 2 * M] += y
axes[0].legend(fontsize=7)
axes[1].plot(n[M:3 * M], total[M:3 * M], "o-", ms=3, label="sum of the frames")
axes[1].plot(n, x_demo, "k--", lw=0.8, label="signal")
axes[1].legend(fontsize=7)
axes[2].plot(n[M:3 * M], total[M:3 * M] - x_demo[M:3 * M])
axes[2].set_title("reconstruction error (the part covered by two frames)")
plt.show()

# %% [markdown]
# ### Task 1
# Write a function `pb_error(w)` that, for a window of length $2M$, returns
# the largest deviation from the Princen–Bradley condition,
# $\max_n |w[n]^2 + w[n+M]^2 - 1|$ (Exercise 1). The check uses it for the
# sine window, the Hann window (`np.hanning`) and the square root of the
# periodic Hann window, $w[n] = \sin\frac{\pi n}{2M}$.
#
# *Question:* the square root of the periodic Hann window satisfies the
# condition, but is not symmetric; by how much must it be shifted to become
# the sine window?

# %%
def pb_error(w):
    ...  # TODO
    ### SOLUTION
    M = len(w) // 2
    return np.max(np.abs(w[:M] ** 2 + w[M:] ** 2 - 1))


# %%
check.task1(pb_error)

# %% [markdown]
# ## 2. How many coefficients must be stored?
#
# A chord has its energy concentrated in a few bands, so most of the MDCT
# coefficients are nearly zero. Set the coefficients below a threshold
# (relative to the largest one) to zero and listen to the result.

# %%
x_chord = chord_with_noise()
C_chord = mdct.mdct_analysis(x_chord, 1024)


def zeroing(threshold_db):
    keep = np.abs(C_chord) >= 10 ** (threshold_db / 20) * np.abs(C_chord).max()
    y = mdct.mdct_synthesis(np.where(keep, C_chord, 0.0), 1024, len(x_chord))
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    ax.imshow(20 * np.log10(np.abs(C_chord.T[:200]) + 1e-9), origin="lower", aspect="auto",
              cmap="magma", vmin=-120)
    ax.contour(keep.T[:200], levels=[0.5], colors="w", linewidths=0.5)
    ax.set_xlabel("frame")
    ax.set_ylabel("coefficient k")
    ax.set_title(f"{keep.mean() * 100:.1f}% of the coefficients left, "
                 f"SNR {snr_db(x_chord, y):.1f} dB")
    return 0.5 * y


explore(zeroing, threshold_db=w.FloatSlider(value=-60, min=-120, max=-10, step=1))

# %% [markdown]
# ### Task 2
# For the signal `x_chord` (a chord of 220, 330 and 440 Hz with quiet
# noise) and $M = 1024$, set to zero the coefficients smaller than
# $10^{-3}$ of the largest one (−60 dB; Exercise 2). Store the number of
# nonzero coefficients in `kept`, and the SNR after reconstruction
# (`mdct.mdct_synthesis`, `snr_db`) in `snr_after`.

# %%
kept = snr_after = None  # TODO
### SOLUTION
Cz = np.where(np.abs(C_chord) >= 1e-3 * np.abs(C_chord).max(), C_chord, 0.0)
kept = np.count_nonzero(Cz)
snr_after = snr_db(x_chord, mdct.mdct_synthesis(Cz, 1024, len(x_chord)))
kept, C_chord.size, snr_after

# %%
check.task2(kept, snr_after)

# %% [markdown]
# ## 3. Critical bands
#
# Hearing works like a filter bank, narrow at low frequencies and wide at
# high ones. The Bark scale numbers the critical bands (`mel.hz_to_bark`),
# and the ERB describes the width of the auditory filters:
# $\mathrm{ERB}(f) = 24.7\,(4.37 f / 1000 + 1)$ (`mel.erb`).

# %%
f = np.linspace(20, 16000, 2000)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for name, v in (("linear", f), ("mel", mel.hz_to_mel(f)), ("Bark", mel.hz_to_bark(f)),
                ("ERB (number of bands)", np.cumsum(1 / mel.erb(f)) * (f[1] - f[0]))):
    ax.plot(f, v / v[-1], label=name)
ax.set_xlabel("Frequency [Hz]")
ax.legend()
plt.show()

# %% [markdown]
# ### Task 3
# How many ERB bands fit between 100 Hz and 10 kHz (Exercise 3)? It is the
# integral of $1/\mathrm{ERB}(f)$; compute it from the formula (the
# integral of $1/(af + b)$ is $\frac{1}{a}\ln(af + b)$) or numerically, and
# store it in `n_erb`. How many Bark lie between these frequencies? Store
# it in `n_bark`.

# %%
n_erb = n_bark = None  # TODO
### SOLUTION
a, b = 24.7 * 4.37 / 1000, 24.7
n_erb = (np.log(a * 10000 + b) - np.log(a * 100 + b)) / a
n_bark = mel.hz_to_bark(10000) - mel.hz_to_bark(100)
n_erb, n_bark

# %%
check.task3(n_erb, n_bark)

# %% [markdown]
# ## 4. Pre-echo
#
# The encoder quantizes the MDCT coefficients, and the quantization error
# spreads over the whole frame, including before a sudden attack, where
# nothing masks it.
#
# ### Task 4
# Encode with the function `mdct.mdct_analysis` an impulse in the middle
# of 1 s of silence (`x[fs // 2] = 1`) with $M = 1024$ and $M = 128$
# (Exercise 4). Multiply each coefficient by $(1 + 0.01\,\varepsilon)$,
# where `eps = np.random.default_rng(0).standard_normal(C.shape)`, and
# reconstruct (`mdct.mdct_synthesis`). Count how many samples before the
# impulse the error starts: the first sample at which $|y - x| > 10^{-6}$.
# Store the results in `reach = {1024: ..., 128: ...}` and compare them
# with the frame length $2M$.
#
# *Question:* why would noise of constant variance added to all the
# coefficients not show the pre-echo?

# %%
reach = None  # TODO
### SOLUTION
reach = {}
for M in (1024, 128):
    x = np.zeros(fs)
    x[fs // 2] = 1.0
    C = mdct.mdct_analysis(x, M)
    eps = np.random.default_rng(0).standard_normal(C.shape)
    y = mdct.mdct_synthesis(C * (1 + 0.01 * eps), M, len(x))
    reach[M] = fs // 2 - np.nonzero(np.abs(y - x) > 1e-6)[0].min()
reach

# %%
check.task4(reach)
check.plot_task4()

# %% [markdown]
# ## Summary
#
# - A perceptual encoder throws away what cannot be heard: it keeps the
#   quantization noise in every band below the masking threshold.
# - The MDCT gives $M$ coefficients from a frame of $2M$, yet the
#   reconstruction is exact: the time-domain aliasing cancels when the
#   frames overlap, provided the window is symmetric and satisfies the
#   Princen–Bradley condition.
# - A small fraction of the coefficients describes a tonal signal.
# - The critical bands (Bark, ERB) are narrow at the bottom and wide at the
#   top.
# - A long frame smears the error before an attack (pre-echo); hence
#   switching to short windows.
