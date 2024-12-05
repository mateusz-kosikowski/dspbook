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
# # Lesson 9. FIR filters
#
# **Goal.** Design an FIR filter with the window method and the Kaiser
# formulas, check linear phase and its cost, find the envelope with the
# analytic signal, measure an impulse response with a sweep, and work out the
# cost of partitioned convolution.
#
# **In the book:** Chapter 9 (the window method, the Kaiser window and design
# formulas, linear phase, the Hilbert transformer, fast convolution, impulse
# response measurement, partitioned convolution, multirate processing).
#
# You fill in the exercises marked **TODO** yourself; the cell below each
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
import time

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import create
from dspbook.core.signal import Signal
from dspbook.dsp import fir
from dspbook.dsp.analytic import envelope
from dspbook.dsp.convolution import convolve_direct, fft_convolve
from dspbook.dsp.generators import exp_sweep, exp_sweep_inverse
from dspbook.dsp.response import freq_response
from dspbook.dsp.spectrum import to_db
from dspbook.notebook import explore, panel, plot_response, plot_spectrum
from dspbook.notebook.checks import lesson09 as check

fs = 48000

# %% [markdown]
# ## 1. The window method
#
# The ideal lowpass filter has an infinite response
# $h[n] = 2f_c \operatorname{sinc}(2 f_c n)$; the window method truncates it
# to $M$ coefficients and multiplies it by a window. The length sets the width
# of the transition band, the window sets the attenuation. Change both:

# %%
def design(numtaps, window):
    h = fir.sinc_lowpass(numtaps, 2000.0, fs, window)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    a1.stem(h, basefmt=" ")
    a1.set_title(f"h[n], M = {numtaps}")
    plot_response(h, sr=fs, ax=a2, ylim=(-120, 5))
    a2.set_xlim(100, fs / 2)


explore(design, numtaps=w.IntSlider(value=101, min=11, max=401, step=2),
        window=w.Dropdown(options=["rectangular", "hann", "hamming", "blackman"],
                          value="hamming"))

# %% [markdown]
# The same filter as a plug-in, by ear (`numtaps`, `window`, `kind`):

# %%
panel("fir", "drum-loop-120", cutoff=1500.0, numtaps=201)

# %% [markdown]
# ## 2. The Kaiser formulas
#
# A design starts from the requirements: the attenuation $A$ [dB] and the
# width of the transition band $\Delta f$. The Kaiser formulas give the number
# of coefficients and the window parameter:
#
# $$M \approx \frac{A - 7.95}{2.285\,\Delta\omega} + 1,\quad
# \Delta\omega = 2\pi\frac{\Delta f}{f_s},\qquad
# \beta = \begin{cases}
# 0.1102\,(A - 8.7) & A > 50\\
# 0.5842\,(A-21)^{0.4} + 0.07886\,(A-21) & 21 < A \le 50\\
# 0 & A \le 21.\end{cases}$$
#
# ### Task 1
# Write a function `kaiser_params(A, df, fs)` that returns the pair
# `(M, beta)`; round $M$ up to an integer (`int(np.ceil(...))`). How many
# coefficients does a 2 kHz filter with 60 dB attenuation and a 500 Hz
# transition band need at 48 kHz (Exercise 1)?

# %%
def kaiser_params(A, df, fs):
    ...  # TODO
    ### SOLUTION
    dw = 2 * np.pi * df / fs
    M = int(np.ceil((A - 7.95) / (2.285 * dw) + 1))
    if A > 50:
        beta = 0.1102 * (A - 8.7)
    elif A > 21:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21)
    else:
        beta = 0.0
    return M, beta


# %%
check.task1(kaiser_params)
print(kaiser_params(60, 500, fs))

# %% [markdown]
# ### Task 2
# Design this filter with `fir.kaiser_lowpass(2000, 500, 60, fs)` (it raises
# $M$ to an odd number, here 351) and a filter of the same length with the
# Hamming window: `fir.sinc_lowpass(351, 2000, fs, "hamming")`. For both,
# compute the response `freq_response(h, [1.0], 2**15, fs)` and store in the
# dictionary `attenuation` the highest level (in dB) in the stopband, that is,
# from 2250 Hz up. Which filter meets the 60 dB requirement?

# %%
attenuation = None  # TODO
### SOLUTION
h_kaiser = fir.kaiser_lowpass(2000, 500, 60, fs)
h_hamming = fir.sinc_lowpass(len(h_kaiser), 2000, fs, "hamming")
attenuation = {}
for name, h in (("kaiser", h_kaiser), ("hamming", h_hamming)):
    f, H = freq_response(h, [1.0], 2**15, fs)
    attenuation[name] = to_db(np.abs(H[f >= 2250])).max()
attenuation

# %%
check.task2(attenuation)
ax = plot_response(fir.kaiser_lowpass(2000, 500, 60, fs), sr=fs, label="Kaiser", ylim=(-120, 5))
plot_response(fir.sinc_lowpass(351, 2000, fs, "hamming"), sr=fs, ax=ax, label="Hamming")
ax.axhline(-60, color="0.5", ls="--")
plt.show()

# %% [markdown]
# ## 3. Linear phase
#
# A filter with symmetric coefficients, $h[n] = h[M-1-n]$, has linear phase:
# it delays all frequencies by $D = (M-1)/2$ samples. A symmetric filter with
# **even** $M$ (type II) always has a zero at the Nyquist frequency.
#
# ### Task 3
# Compute $|H(e^{j\pi})| = \left|\sum_n h[n](-1)^n\right|$ for
# `fir.sinc_lowpass(100, 2000, fs)` (100 coefficients) and store it in
# `H_nyquist` (Exercise 2). Why does `fir.sinc_highpass` refuse to work with
# an even $M$?

# %%
H_nyquist = None  # TODO
### SOLUTION
h = fir.sinc_lowpass(100, 2000, fs)
H_nyquist = abs(np.sum(h * (-1.0) ** np.arange(len(h))))
H_nyquist

# %%
check.task3(H_nyquist)

# %% [markdown]
# ### Task 4
# Linear phase is paid for with delay. By how many milliseconds does a filter
# with 1001 coefficients delay the sound at 48 kHz? Store the result in
# `delay_ms`.

# %%
delay_ms = None  # TODO
### SOLUTION
delay_ms = (1001 - 1) / 2 / fs * 1000
delay_ms

# %%
check.task4(delay_ms)

# %% [markdown]
# ## 4. The analytic signal and the envelope
#
# The analytic signal $z = x + j\,\mathcal{H}\{x\}$ has only positive
# frequencies; its magnitude is the envelope. A 1 kHz tone with amplitude
# modulation:

# %%
def am(rate, depth):
    t = np.arange(fs // 2) / fs
    x = (1 - depth * (0.5 + 0.5 * np.cos(2 * np.pi * rate * t))) * np.sin(2 * np.pi * 1000 * t)
    fig, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")
    ax.plot(t, x, lw=0.5, label="signal")
    ax.plot(t, envelope(x), lw=1.5, label="envelope |z|")
    ax.set_xlabel("Time [s]")
    ax.legend(loc="upper right")
    return 0.3 * x


explore(am, rate=w.FloatSlider(value=4, min=0.5, max=40, step=0.5),
        depth=w.FloatSlider(value=0.8, min=0, max=1, step=0.05))

# %% [markdown]
# ## 5. Fast convolution
#
# Direct convolution costs $L_x M$ multiplications, convolution through the
# FFT about $N \log N$. Measure it on your computer (Exercise 3). The results
# depend on the machine, so we do not check them; just see from what filter
# length the FFT starts to win.

# %%
x = np.random.default_rng(0).standard_normal(fs)
print(f"{'M':>6} {'direct [ms]':>12} {'np.convolve':>12} {'FFT':>8}")
for M in (8, 64, 512, 4096):
    h = np.random.default_rng(1).standard_normal(M)
    times = []
    for fn in (convolve_direct, np.convolve, fft_convolve):
        t0 = time.perf_counter()
        fn(x, h)
        times.append(1000 * (time.perf_counter() - t0))
    print(f"{M:>6} {times[0]:>12.2f} {times[1]:>12.2f} {times[2]:>8.2f}")

# %% [markdown]
# ## 6. Measuring an impulse response with a sweep
#
# An exponential sweep passed through a system and convolved with the inverse
# filter `exp_sweep_inverse` gives the system's impulse response. The impulse
# lies at the sample with index `len(sweep) - 1`.
#
# ### Task 5
# Measure the impulse response of the `fdn-reverb` plug-in with `mix=1.0`
# (Exercise 4): a sweep from 20 Hz to 20 kHz, 3 s long, amplitude 0.25;
# pass it through the plug-in (`create(...).apply(Signal(sweep, fs))`),
# convolve the recording with the inverse filter using `fft_convolve`, and
# cut the response from sample `len(sweep) - 1`. After how many milliseconds
# does the first reflection appear? Take it to be the first sample whose
# magnitude exceeds 10% of the maximum. Store the result in
# `first_reflection_ms`.

# %%
sweep = exp_sweep(20, 20000, 3.0, fs, amp=0.25)
inverse = exp_sweep_inverse(20, 20000, 3.0, fs)
reverb = create("fdn-reverb", fs, mix=1.0)
first_reflection_ms = None  # TODO
### SOLUTION
recording = reverb.apply(Signal(sweep, fs)).samples
ir = fft_convolve(recording, inverse)[len(sweep) - 1:]
a = np.abs(ir[:fs // 10])
first_reflection_ms = np.argmax(a > 0.1 * a.max()) / fs * 1000
first_reflection_ms

# %%
check.task5(first_reflection_ms, reverb.fdn.D)
print("FDN delay lines [ms]:", [round(1000 * d / fs, 2) for d in reverb.fdn.D])

# %% [markdown]
# ## 7. Partitioned convolution
#
# A convolution reverb splits the impulse response into $P$ partitions of
# $B_p$ samples. Each block takes one FFT and one inverse FFT of length
# $2B_p$ and $P$ spectrum multiplications of $B_p + 1$ bins, and the latency
# is $B_p$ samples.
#
# ### Task 6
# Write a function `partition(Bp)` for a response 3 s long at 48 kHz
# (Exercise 5) that returns a triple: the number of partitions $P$ (rounded
# up), the number of complex spectrum multiplications per input sample,
# $P(B_p+1)/B_p$, and the latency in milliseconds.

# %%
def partition(Bp):
    ...  # TODO
    ### SOLUTION
    P = -(-3 * fs // Bp)
    return P, P * (Bp + 1) / Bp, 1000 * Bp / fs


# %%
check.task6(partition)
for Bp in (64, 256, 1024):
    P, cost, lat = partition(Bp)
    print(f"B_p = {Bp:5d}: P = {P:5d}, {cost:7.1f} multiplications per sample, latency {lat:5.2f} ms")

# %% [markdown]
# ## 8. Decimation without a filter
#
# Keeping every fourth sample of a sweep (Exercise 6) aliases everything above
# the new Nyquist frequency of 6 kHz; the `resample` plug-in filters first.
# Compare the spectra of the two results:

# %%
chirp = create("chirp", fs, f0=20.0, f1=20000.0).generate(3.0)
naive = Signal(chirp.samples[::4], fs // 4)
proper = create("resample", fs, target_sr=fs // 4).apply(chirp)
ax = plot_spectrum(naive, label="x[::4]", log_freq=False)
plot_spectrum(proper, ax=ax, label="resample", log_freq=False)
ax.set_ylim(-100, 0)
plt.show()

# %% [markdown]
# ## Summary
#
# - The window method: the filter length sets the width of the transition
#   band, the window sets the attenuation; the Kaiser formulas turn the
#   requirements into $M$ and $\beta$.
# - A symmetric filter has linear phase and a delay of $(M-1)/2$ samples;
#   type II (even $M$) has a zero at the Nyquist frequency.
# - The magnitude of the analytic signal is the envelope.
# - Convolution through the FFT wins for long filters; partitioned convolution
#   gives a latency of $B_p$ instead of the length of the whole response.
# - We must filter before decimation, or the signal aliases.
