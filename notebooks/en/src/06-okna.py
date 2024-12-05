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
# # Lesson 6. Windows and spectral analysis
#
# **Goal.** See spectral leakage and how a window limits it; read the
# correct amplitude of a sinusoid and the noise level from a spectrum;
# estimate the power spectral density with Welch's method.
#
# **In the book:** Chapter 6 (spectral leakage, windows, spectrum scaling
# and ENBW, Welch's method), Table 6.1 with the properties of windows.
#
# You fill in the exercises marked **TODO** yourself; the cell below each
# exercise checks the result.

# %%
# In Google Colab this cell installs the dspbook package; on your own computer it does nothing.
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

from dspbook.dsp.spectrum import amplitude_spectrum, to_db, welch_psd
from dspbook.dsp.windows import get_window, kaiser
from dspbook.notebook import demo, explore, plot_spectrum
from dspbook.notebook.checks import lesson06 as check
from dspbook.notebook.checks.lesson06 import highest_sidelobe_db

fs = 48000

# %% [markdown]
# ## 1. Spectral leakage
#
# The DFT treats the frame as one period of a periodic signal. When a whole
# number of periods fits into the frame, the spectrum is a single bin; when
# it does not, a jump appears where the copies of the frame meet, and the
# energy "leaks" into all bins (Figure 6.1). Change the number of periods
# in a frame of 32 samples.

# %%
def leakage(periods):
    N = 32
    n = np.arange(N)
    x = np.sin(2 * np.pi * periods * n / N)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 2.8), layout="constrained")
    a1.plot(np.arange(3 * N), np.tile(x, 3), ".-", lw=0.8)
    for k in (N, 2 * N):
        a1.axvline(k - 0.5, color="0.6", ls="--")
    a1.set_title("frame repeated three times")
    a2.stem(np.abs(np.fft.rfft(x)), basefmt=" ")
    a2.set_title("|DFT| of the frame")
    a2.set_xlabel("bin k")


explore(leakage, periods=w.FloatSlider(value=4.5, min=1, max=8, step=0.1))

# %% [markdown]
# ## 2. Windows
#
# A window smooths the edges of the frame: the side lobes fall off faster,
# but the main lobe gets wider. Spectra of windows with zero-padding (to
# see the shape between the bins):

# %%
N = 64
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
for name in ("rectangular", "hann", "hamming", "blackman"):
    wv = get_window(name, N)
    W = np.abs(np.fft.rfft(wv, 64 * N))
    ax.plot(np.arange(len(W)) / 64, to_db(W / W[0]), label=name, lw=0.9)
ax.set_xlim(0, 12)
ax.set_ylim(-100, 3)
ax.set_xlabel("distance from the center [bins]")
ax.set_ylabel("dB")
ax.legend()
plt.show()

# %% [markdown]
# ### Exercise 1
# Noise behaves differently from a sinusoid: the noise power in a bin
# depends on $\sum w^2$, not on $\sum w$. Write a function `enbw(w)` that
# computes the equivalent noise bandwidth in bins:
#
# $$\text{ENBW} = N\,\frac{\sum_n w^2[n]}{\left(\sum_n w[n]\right)^2}.$$
#
# Compare the results for $N = 1024$ with the ENBW column of Table 6.1.

# %%
def enbw(w):
    ...  # TODO
    ### SOLUTION
    return len(w) * np.sum(w**2) / np.sum(w) ** 2


# %%
check.task1(enbw)
for name in ("rectangular", "hann", "hamming", "blackman"):
    print(f"{name:12s} ENBW = {enbw(get_window(name, 1024)):.3f} bins")

# %% [markdown]
# ## 3. Reading the amplitude: scalloping loss
#
# A 1005 Hz sinusoid with amplitude 0.5 (−6.02 dBFS), a frame of 4800
# samples at 48 kHz: the bins lie every 10 Hz, and the sinusoid falls
# exactly halfway between two of them.
#
# ### Exercise 2
# For the windows `"rectangular"`, `"hann"`, and `"blackman"`, compute the
# spectrum `amplitude_spectrum(x, fs, window)` and store the level of the
# highest bin in dBFS (`to_db`) in the dictionary `levels`. Compare the
# loss relative to −6.02 dBFS with the last column of Table 6.1.

# %%
x = 0.5 * np.sin(2 * np.pi * 1005 * np.arange(4800) / fs)
levels = None  # TODO
### SOLUTION
levels = {}
for name in ("rectangular", "hann", "blackman"):
    f, mag = amplitude_spectrum(x, fs, name)
    levels[name] = to_db(mag.max())
levels

# %%
check.task2(levels)

# %% [markdown]
# ### Exercise 3
# Zero-padding adds no information, but it samples the same spectrum more
# densely. Compute the rectangular-window spectrum with `n_fft = 8 * 4800`
# (the `n_fft` parameter of `amplitude_spectrum`) and store the level of
# the highest bin in `level_padded`. Where does the peak lie now?

# %%
level_padded = None  # TODO
### SOLUTION
f, mag = amplitude_spectrum(x, fs, "rectangular", n_fft=8 * 4800)
level_padded = to_db(mag.max())
print(f"peak {f[np.argmax(mag)]:.2f} Hz, {level_padded:.3f} dBFS")

# %%
check.task3(level_padded)

# %% [markdown]
# ## 4. A quiet component next to a loud one
#
# A full-scale 1000 Hz sinusoid and a second one, at 2500 Hz, 70 dB
# quieter. With which window can you see the weaker one? Try the Kaiser
# window with different $\beta$.

# %%
x2 = (np.sin(2 * np.pi * 1000.5 * np.arange(4096) / fs)
      + 10 ** (-70 / 20) * np.sin(2 * np.pi * 2500 * np.arange(4096) / fs))


def weak(window, beta):
    wv = kaiser(4096, beta, periodic=True) if window == "kaiser" else window
    ax = plot_spectrum(x2, fs, window=wv, log_freq=False)
    ax.set_xlim(0, 5000)
    ax.set_ylim(-140, 5)
    ax.axhline(-70, color="0.6", ls="--")


explore(weak, window=w.Dropdown(options=["rectangular", "hann", "blackman", "kaiser"],
                                value="rectangular"),
        beta=w.FloatSlider(value=8.6, min=0, max=16, step=0.1))

# %% [markdown]
# ### Exercise 4
# Find the smallest $\beta$ of the Kaiser window (to within 0.1) for which
# the highest side lobe lies below −80 dB (Exercise 4). You can measure the
# side-lobe level with `highest_sidelobe_db(kaiser(1024, beta))`. How wide
# is the main lobe then compared with the Blackman window?

# %%
beta = None  # TODO
### SOLUTION
beta = next(b for b in np.arange(0, 20, 0.1).round(1)
            if highest_sidelobe_db(kaiser(1024, b)) < -80)
beta

# %%
check.task4(beta)

# %% [markdown]
# ## 5. Power spectral density
#
# The spectrum of a single frame of noise is "jittery", and a longer frame
# does not change that. Welch's method averages the periodograms of $K$
# frames; the standard deviation of the estimate falls as $1/\sqrt{K}$.
#
# ### Exercise 5
# Generate 10 s of white noise (`rng.standard_normal(10 * fs)`) and compute
# `welch_psd` with segments of 256, 1024, and 8192 samples without overlap
# (`hop=n_fft`). For each length, store in the dictionary `deviation` the
# relative deviation of the estimate, `P.std() / P.mean()`, leaving out
# bin 0 and the Nyquist bin (`P[1:-1]`). Compare with $1/\sqrt{K}$.

# %%
rng = np.random.default_rng(0)
noise = rng.standard_normal(10 * fs)
deviation = None  # TODO
### SOLUTION
deviation = {}
for n_fft in (256, 1024, 8192):
    f, P = welch_psd(noise, fs, n_fft, hop=n_fft)
    deviation[n_fft] = P[1:-1].std() / P[1:-1].mean()
deviation

# %%
check.task5(deviation, len(noise))

# %% [markdown]
# ### Exercise 6
# Pink noise has a spectral density that falls by 3 dB per octave. Check
# it: generate 20 s of pink noise with the `pink-noise` plug-in, compute
# `welch_psd` with `n_fft=8192`, and fit a straight line to the PSD in dB
# as a function of $\log_2 f$ in the range 100 Hz – 10 kHz (`np.polyfit`).
# Store the slope in dB per octave in `slope`.

# %%
from dspbook import create

pink = create("pink-noise", fs).generate(20.0).samples
slope = None  # TODO
### SOLUTION
f, P = welch_psd(pink, fs, 8192)
sel = (f > 100) & (f < 10000)
slope = np.polyfit(np.log2(f[sel]), 10 * np.log10(P[sel]), 1)[0]
slope

# %%
check.task6(slope)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
f, P = welch_psd(pink, fs, 8192)
ax.semilogx(f[1:], 10 * np.log10(P[1:]))
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("PSD [dB/Hz]")
plt.show()

# %% [markdown]
# ## Summary
#
# - Spectral leakage comes from cutting out the frame; a window trades a
#   narrow main lobe for lower side lobes.
# - Hann is a sensible compromise; for finding quiet components next to
#   loud ones, use Blackman or Kaiser with a large $\beta$.
# - We read the amplitude of a sinusoid from the spectrum divided by
#   $\tfrac12\sum w$; the scalloping loss depends on the window, and
#   zero-padding reduces it.
# - The noise level in a bin depends on the window's ENBW and the frame
#   length.
# - A Welch PSD estimate has a deviation of about $1/\sqrt{K}$.
