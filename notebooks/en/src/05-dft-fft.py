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
# # Lesson 5. DFT and FFT
#
# **Goal.** Compute the DFT from its definition and understand what a bin
# measures; write your own FFT; see how circular convolution differs from
# linear convolution and what zero-padding really gives.
#
# **In the book:** Chapter 5 (the DFT as sampling of the DTFT, properties
# of the DFT, recursive and iterative FFT, zero-padding and resolution).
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
import timeit

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook.dsp.convolution import convolve_direct
from dspbook.dsp.fft import bit_reverse_indices, dft, fft_iterative, fft_radix2
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, panel
from dspbook.notebook.checks import lesson05 as check

fs = 48000

# %% [markdown]
# ## 1. The DFT from its definition
#
# The DFT of a frame of $N$ samples is the DTFT sampled at $N$ points
# $\omega_k = 2\pi k/N$:
#
# $$X[k] = \sum_{n=0}^{N-1} x[n]\,e^{-j 2\pi k n / N}, \qquad
# f_k = k\,\frac{f_s}{N}.$$
#
# A sinusoid that fits a whole number $k_0$ of periods into the frame gives
# a single bin with magnitude $AN/2$. Change the number of periods and the
# amplitude:

# %%
def bins(k0, amp):
    N = 32
    n = np.arange(N)
    x = amp * np.cos(2 * np.pi * k0 * n / N + 0.3)
    X = dft(x)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 2.8), layout="constrained")
    a1.stem(n, x, basefmt=" ")
    a1.set_title("frame of 32 samples")
    a2.stem(n, np.abs(X), basefmt=" ")
    a2.axhline(amp * N / 2, color="0.6", ls="--")
    a2.set_title("|X[k]| (line: A·N/2)")
    a2.set_xlabel("bin k")


explore(bins, k0=w.IntSlider(value=3, min=0, max=16), amp=w.FloatSlider(value=1, min=0, max=2))

# %% [markdown]
# ### Exercise 1
# Compute **by hand** the DFT of the signal $x = [1, 0, -1, 0]$ ($N = 4$)
# and put the result in the list `X_hand` (Exercise 1). Which bins does
# this signal correspond to, and why are their magnitudes equal?

# %%
X_hand = None  # TODO
### SOLUTION
X_hand = [0, 2, 0, 2]

# %%
check.task1(X_hand)

# %% [markdown]
# ### Exercise 2
# For a real signal $X[N-k] = \overline{X[k]}$, so the second half of the
# spectrum carries no new information (Exercise 2). Write a function
# `real_count(N)` that returns how many independent real numbers an
# $N$-point spectrum carries (the bins $X[0]$ and, for even $N$, $X[N/2]$
# are real; the others in the first half have a real and an imaginary
# part). Does it match the number of samples?

# %%
def real_count(N):
    ...  # TODO
    ### SOLUTION
    if N % 2 == 0:
        return 2 + 2 * (N // 2 - 1)      # X[0], X[N/2] and N/2 - 1 complex bins
    return 1 + 2 * ((N - 1) // 2)


# %%
check.task2(real_count)

# %% [markdown]
# ## 2. The FFT
#
# Splitting the sum into even and odd samples gives two DFTs of length
# $N/2$ and a "butterfly":
#
# $$X[k] = E[k] + W_N^k\,O[k], \qquad X[k + N/2] = E[k] - W_N^k\,O[k],
# \qquad W_N = e^{-j2\pi/N}.$$
#
# ### Exercise 3
# The iterative version starts by reordering the samples in bit-reversed
# index order (Exercise 3). Write `my_bit_reverse(N)` (for $N$ a power of
# two) that returns an array whose position $n$ holds the number with the
# $\log_2 N$ bits of $n$ reversed. For $N = 8$: `[0, 4, 2, 6, 1, 5, 3, 7]`.

# %%
def my_bit_reverse(N):
    ...  # TODO
    ### SOLUTION
    bits = N.bit_length() - 1
    return np.array([int(format(n, f"0{bits}b")[::-1], 2) if bits else 0 for n in range(N)])


# %%
check.task3(my_bit_reverse)
print(my_bit_reverse(16))

# %% [markdown]
# ### Exercise 4
# Write a recursive FFT `my_fft(x)` following the butterfly formula: for
# $N = 1$ return a copy of `x`; otherwise compute `my_fft` of the even
# samples (`x[0::2]`) and of the odd samples (`x[1::2]`), multiply the
# second by the twiddle factors $W_N^k$ for $k = 0, \dots, N/2 - 1$, and
# combine. The check compares the result with `np.fft.fft`.

# %%
def my_fft(x):
    x = np.asarray(x, dtype=complex)
    ...  # TODO
    ### SOLUTION
    N = len(x)
    if N == 1:
        return x.copy()
    E = my_fft(x[0::2])
    O = my_fft(x[1::2])
    W = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    return np.concatenate([E + W * O, E - W * O])


# %%
check.task4(my_fft)

# %% [markdown]
# ### How much does it save?
# The FFT performs $\tfrac{N}{2}\log_2 N$ multiplications instead of $N^2$.
# Measure the time (Exercise 4). From what $N$ does the recursive FFT beat
# the matrix DFT, and why is it the other way round for small $N$, when it
# multiplies less?

# %%
sizes = [2**k for k in range(6, 12)]
funcs = {"dft": dft, "fft_radix2": fft_radix2, "fft_iterative": fft_iterative,
         "np.fft.fft": np.fft.fft}
times = {name: [] for name in funcs}
for N in sizes:
    x = np.random.default_rng(0).standard_normal(N)
    for name, fn in funcs.items():
        times[name].append(min(timeit.repeat(lambda: fn(x), number=3, repeat=3)) / 3)
plt.figure(figsize=(7, 3.5), layout="constrained")
for name, t in times.items():
    plt.loglog(sizes, np.array(t) * 1e3, "o-", label=name)
plt.xlabel("N")
plt.ylabel("time [ms]")
plt.legend()
plt.show()

# %% [markdown]
# ## 3. Circular convolution
#
# The product of DFT spectra is a **circular** convolution: the tail of the
# result wraps around to the beginning. To get the ordinary convolution of
# signals of lengths $N_1$ and $N_2$, we zero-pad both to
# $N \ge N_1 + N_2 - 1$.
#
# ### Exercise 5
# For `x` and `h` of 8 samples each (below), compute (Exercise 5):
# - `circular`: `np.fft.ifft` of the product of the `np.fft.fft` of both
#   signals without padding (8 samples);
# - `linear`: the same with both signals zero-padded to 16 (`fft_radix2`
#   accepts only powers of two; `np.fft.fft(x, 16)` pads by itself),
#   trimmed to 15 samples.
#
# Compare both with `convolve_direct(x, h)`.

# %%
rng = np.random.default_rng(1)
x = rng.standard_normal(8)
h = rng.standard_normal(8)
circular = linear = None  # TODO
### SOLUTION
circular = np.fft.ifft(np.fft.fft(x) * np.fft.fft(h))
linear = np.fft.ifft(fft_radix2(np.pad(x, (0, 8))) * fft_radix2(np.pad(h, (0, 8))))[:15]
print("difference circular - convolution:", np.round((circular - convolve_direct(x, h)[:8]).real, 3))
print("difference linear - convolution:", np.max(np.abs(linear - convolve_direct(x, h))))

# %%
check.task5(circular, linear, x, h)

# %% [markdown]
# ## 4. Zero-padding and resolution
#
# Zeros add no information: they sample the same DTFT more densely. The
# ability to tell two frequencies apart depends only on the number of real
# samples, $\Delta f \approx f_s/N$. Two sinusoids of 1000 Hz and 1040 Hz
# at $f_s = 8$ kHz (Figure 5.3): change the frame length and the padding.

# %%
def resolution(N, pad):
    fs8 = 8000
    n = np.arange(N)
    x = np.sin(2 * np.pi * 1000 * n / fs8) + np.sin(2 * np.pi * 1040 * n / fs8)
    f, mag = amplitude_spectrum(x, fs8, "rectangular", n_fft=N * pad)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.plot(f, mag, ".-" if pad == 1 else "-", lw=0.8)
    for f0 in (1000, 1040):
        ax.axvline(f0, color="0.6", ls="--")
    ax.set_xlim(700, 1350)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_title(f"N = {N} (bins every {fs8 / N:.1f} Hz), padding ×{pad}")


explore(resolution, N=w.Dropdown(options=[64, 128, 256, 512, 1024], value=128),
        pad=w.Dropdown(options=[1, 2, 4, 8, 32], value=1))

# %% [markdown]
# ### Exercise 6
# A spectrum analyzer reads the frequency of a 1234 Hz sinusoid as 1200 Hz
# with 480 samples and as 1230 Hz with 4800 (Exercise 6). Why? How many
# samples **at least** are needed at $f_s = 48$ kHz for some bin to fall
# exactly on 1234 Hz? Put the answer in `n_samples` and check it with the
# panel below (the `max_samples` parameter).

# %%
n_samples = None  # TODO
### SOLUTION
from math import gcd

n_samples = fs // gcd(1234, fs)     # f_k = k fs / N = 1234  =>  N a multiple of fs / GCD
n_samples

# %%
check.task6(n_samples)
panel("spectrum", np.sin(2 * np.pi * 1234 * np.arange(fs) / fs), max_samples=4800)

# %% [markdown]
# ## Summary
#
# - The DFT is $N$ samples of the DTFT of a frame; bin $k$ corresponds to
#   the frequency $k f_s/N$, and for a real signal the first half of the
#   spectrum is enough.
# - The FFT computes the same numbers with $\tfrac{N}{2}\log_2 N$
#   multiplications instead of $N^2$; in Python the call overhead also
#   counts, so the gain shows only for larger $N$.
# - The product of spectra is a circular convolution; zero-padding to
#   $N_1 + N_2 - 1$ turns it into an ordinary convolution.
# - Zero-padding makes the spectrum samples denser but does not improve
#   the resolution; only a longer frame does that.
