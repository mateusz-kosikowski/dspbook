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
# # Lesson 7. STFT, spectrograms, and noise reduction
#
# **Goal.** See the trade-off between time and frequency resolution, check
# the COLA condition and write WOLA synthesis, recover the phase with the
# Griffin–Lim algorithm, and denoise a recording.
#
# **In the book:** Chapter 7 (the STFT, time and frequency resolution,
# OLA/WOLA synthesis, the Griffin–Lim algorithm, spectral subtraction, and
# the Wiener filter).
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
from IPython.display import display

from dspbook.dsp import denoise
from dspbook.dsp.quantization import snr_db
from dspbook.dsp.stft import griffin_lim, istft, stft
from dspbook.dsp.windows import hann
from dspbook.notebook import explore, panel, play
from dspbook.notebook.checks import lesson07 as check

fs = 48000

# %% [markdown]
# ## 1. The spectrogram and resolution
#
# The STFT splits the signal into frames of length $N$ every $H$ samples,
# multiplies them by a window, and takes the DFT of each:
#
# $$S[m, k] = \sum_{n=0}^{N-1} x[n + mH]\,w[n]\,e^{-j2\pi kn/N}.$$
#
# A frame lasts $N/f_s$, and the bins lie every $f_s/N$, so
# $\Delta t \cdot \Delta f \approx 1$: a long window gives a sharp
# frequency and a blurred time, a short one the opposite (Figure 7.1).
# An exponential sweep with an impulse at 1 s (Exercise 2):

# %%
t = np.arange(2 * fs) / fs
sweep = 0.5 * np.sin(2 * np.pi * 50 * 2 / np.log(400) * (400 ** (t / 2) - 1))
sweep[fs] += 1.0


def spectrogram(n_fft):
    hop = n_fft // 4
    Sx = stft(sweep, n_fft, hop)
    db = 20 * np.log10(np.abs(Sx) + 1e-9)
    times = np.arange(len(Sx)) * hop / fs
    freqs = np.arange(Sx.shape[1]) * fs / n_fft
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.pcolormesh(times, freqs, db.T, shading="auto", vmin=db.max() - 70, vmax=db.max())
    ax.set_yscale("log")
    ax.set_ylim(50, fs / 2)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title(f"N = {n_fft}: frame {1e3 * n_fft / fs:.1f} ms, bins every {fs / n_fft:.1f} Hz")


explore(spectrogram, n_fft=w.Dropdown(options=[128, 256, 512, 1024, 2048, 4096, 8192],
                                      value=256))

# %% [markdown]
# The same spectrogram for sounds from the set of examples (the
# `spectrogram` plug-in; change `n_fft`):

# %%
panel("spectrogram", "guitar-strum", n_fft=2048, hop=512)

# %% [markdown]
# ### Exercise 1
# The hop $H$ does not change the resolution: it only decides how densely
# we sample the spectrogram in time (Exercise 3). Compute
# `stft(x, 1024, 128)` and `stft(x, 1024, 512)` of the signal `x` below.
# Frame $4m$ at hop 128 is centered on the same sample as frame $m$ at
# hop 512. Store in `difference` the largest difference of the magnitudes
# (`np.abs`) between these two frames for $m = 10$.

# %%
x = check.demo_signal(fs)
difference = None  # TODO
### SOLUTION
S128 = stft(x, 1024, 128)
S512 = stft(x, 1024, 512)
difference = np.max(np.abs(np.abs(S128[40]) - np.abs(S512[10])))
difference

# %%
check.task1(difference)

# %% [markdown]
# ## 2. Back to the signal: COLA and WOLA
#
# The inverse DFT of the frames, overlapped every $H$ and added, gives the
# original times a constant $C$ if the shifted windows sum to a constant
# (the COLA condition):
#
# $$\sum_m w[n - mH] = C.$$
#
# ### Exercise 2
# Write `ola_sum(w, hop, count)`, which overlaps `count` copies of the
# window `w` shifted by `hop` samples and returns their sum (an array of
# length $N + H(\text{count} - 1)$). Then check the COLA condition for the
# periodic and the symmetric Hann window, $N = 1536$, hops $N/2$, $N/3$,
# $N/4$ (Exercise 1): the table below the check shows how much the sum
# departs from a constant in the middle part.

# %%
def ola_sum(w, hop, count):
    ...  # TODO
    ### SOLUTION
    N = len(w)
    total = np.zeros(N + hop * (count - 1))
    for m in range(count):
        total[m * hop:m * hop + N] += w
    return total


# %%
check.task2(ola_sum)
N = 1536
for periodic in (True, False):
    for R in (2, 3, 4):
        wv = hann(N, periodic)
        mid = ola_sum(wv, N // R, 20)[N:-N]
        mid2 = ola_sum(wv**2, N // R, 20)[N:-N]
        print(f"{'periodic ' if periodic else 'symmetric'} H = N/{R}: "
              f"Σw from {mid.min():.6f} to {mid.max():.6f},  Σw² from {mid2.min():.6f} to {mid2.max():.6f}")

# %% [markdown]
# *Question:* what changes for $N = 1024$ and $H = 341$, and why?
#
# ### Exercise 3
# WOLA synthesis uses the window twice and divides by the sum of the
# squared windows:
#
# $$y[n] = \frac{\sum_m w[n - mH]\, y_m[n - mH]}{\sum_m w^2[n - mH]},$$
#
# where $y_m$ is `np.fft.irfft(S[m], n=n_fft)`. Write
# `wola(S, n_fft, hop)` with a Hann window (`hann(n_fft)`), without
# centering the frames. The result has $N + H(M - 1)$ samples ($M$ is the
# number of frames). Do not divide where the denominator is smaller than
# $10^{-3}$ of its maximum (the edges).

# %%
def wola(S, n_fft, hop):
    ...  # TODO
    ### SOLUTION
    win = hann(n_fft)
    frames = np.fft.irfft(S, n=n_fft, axis=1) * win
    y = np.zeros(n_fft + hop * (len(frames) - 1))
    wsum = np.zeros_like(y)
    for m, f in enumerate(frames):
        y[m * hop:m * hop + n_fft] += f
        wsum[m * hop:m * hop + n_fft] += win**2
    ok = wsum > 1e-3 * wsum.max()
    y[ok] /= wsum[ok]
    return y


# %%
check.task3(wola)

# %% [markdown]
# ## 3. Phase from nothing: Griffin–Lim
#
# A spectrogram has only the magnitude. The Griffin–Lim algorithm starts
# from a random phase and alternates the ISTFT and the STFT, keeping the
# known magnitude.
#
# ### Exercise 4
# Reconstruct the signal `x` (a chord with a sweep, as in Figure 7.3) from
# the magnitude alone, `M = np.abs(stft(x, 512, 128))`, with
# `griffin_lim(M, 512, 128, n_iter=..., length=len(x), rng=0)` after 10, 50,
# and 200 iterations (Exercise 4). For each number of iterations, store in
# the dictionary `errors` the relative magnitude error in dB:
# $20\log_{10}\bigl(\|\,|\mathrm{STFT}(y)| - M\,\| / \|M\|\bigr)$
# (`np.linalg.norm`). Listen to the results.

# %%
sr16 = 16000
x = check.gl_signal(sr16)
M = np.abs(stft(x, 512, 128))
errors = None  # TODO
### SOLUTION
errors = {}
for it in (10, 50, 200):
    y = griffin_lim(M, 512, 128, n_iter=it, length=len(x), rng=0)
    errors[it] = 20 * np.log10(np.linalg.norm(np.abs(stft(y, 512, 128)) - M) / np.linalg.norm(M))
errors

# %%
check.task4(errors)
players = [w.VBox([w.Label(f"{it} iterations"),
                   play(griffin_lim(M, 512, 128, n_iter=it, length=len(x), rng=0), sr16)])
           for it in (10, 50, 200)]
display(w.HBox(players + [w.VBox([w.Label("original"), play(x, sr16)])]))

# %% [markdown]
# *Question:* what changes when you start from zero phase instead of a
# random phase? (Copy `griffin_lim` from `dspbook.dsp.stft` and replace the
# random phase with an array of ones.)
#
# ## 4. Noise reduction
#
# Broadband noise spreads over all bins, while music concentrates in a few.
# Spectral subtraction subtracts an estimate of the noise power ($\alpha$ is
# the oversubtraction, $\beta$ the floor); the Wiener filter multiplies a
# bin by
#
# $$G = \frac{\xi}{1 + \xi},$$
#
# where $\xi$ is the ratio of signal power to noise power in the bin.
#
# ### Exercise 5
# Write `wiener_gain(xi)`. How many dB does it attenuate a bin with
# $\xi = 0.1$, and how many one with $\xi = 10$? (The derivation of the
# formula is Exercise 5.)

# %%
def wiener_gain(xi):
    ...  # TODO
    ### SOLUTION
    return xi / (1 + xi)


# %%
check.task5(wiener_gain)
xi = np.logspace(-2, 2, 200)
plt.figure(figsize=(6, 3), layout="constrained")
plt.semilogx(xi, 20 * np.log10(wiener_gain(xi)))
plt.xlabel("ξ (a priori SNR)")
plt.ylabel("G [dB]")
plt.show()

# %% [markdown]
# Listen to both methods on the noisy chord (Exercise 6); change `alpha`
# of the spectral subtraction. When is the "musical noise" (chirping) most
# audible?

# %%
panel("spectral-subtraction", "noisy-chord", alpha=1.0)

# %%
panel("wiener", "noisy-chord")

# %% [markdown]
# ### Exercise 6
# For the signals `clean` and `noisy` (a chord with white noise, as in
# Figure 7.4), compute the SNR relative to the clean signal
# (`snr_db(clean, y)`): of the recording itself, of the result of
# `denoise.spectral_subtraction(noisy, sr16)`, and of the result of
# `denoise.wiener(noisy, sr16)`. Store them in the dictionary
# `snr = {"noisy": ..., "subtraction": ..., "wiener": ...}`.

# %%
clean, noisy = check.denoise_signals(sr16)
snr = None  # TODO
### SOLUTION
snr = {
    "noisy": snr_db(clean, noisy),
    "subtraction": snr_db(clean, denoise.spectral_subtraction(noisy, sr16)),
    "wiener": snr_db(clean, denoise.wiener(noisy, sr16)),
}
snr

# %%
check.task6(snr)

# %% [markdown]
# ## Summary
#
# - The STFT is the spectra of short, overlapping frames;
#   $\Delta t \cdot \Delta f \approx 1$, and the hop decides only how
#   densely the frames lie in time.
# - The periodic Hann window satisfies COLA for $H = N/R$; WOLA synthesis
#   divides by $\sum w^2$ and reconstructs the signal to arithmetic
#   precision.
# - From the magnitude alone, the Griffin–Lim algorithm recovers the phase
#   (not uniquely).
# - Spectral subtraction leaves musical noise; the Wiener filter with the
#   "decision-directed" estimate gives a smoother background and a higher
#   SNR.
