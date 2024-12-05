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
# # Lesson 3. Discrete-time signals and systems
#
# **Goal.** Recognize linear and time-invariant systems, compute a
# convolution by hand and in code, look at the impulse response of filters
# and see that block processing needs to remember state.
#
# **In the book:** Chapter 3 (discrete-time signals, systems and their
# properties, impulse response and convolution, the difference equation,
# block processing and state), Table 3.1 with the properties of systems.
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
from dspbook.dsp.convolution import BlockFIR, convolve_direct
from dspbook.dsp.fir import sinc_lowpass
from dspbook.dsp.iir import difference_equation
from dspbook.notebook import explore, panel, plot_signal
from dspbook.notebook.checks import lesson03 as check

fs = 48000

# %% [markdown]
# ## 1. Properties of systems
#
# A system is **linear** when its response to $a x_1 + b x_2$ is
# $a y_1 + b y_2$, and **time-invariant** when a delayed input gives an
# equally delayed output. Both properties can be checked numerically: feed
# in random signals and compare the results. The functions below do this
# for any system `system(x)` (with probability close to 1: one random test
# is not a proof, but it easily catches systems that lack the property).

# %%
rng = np.random.default_rng(0)


def looks_linear(system, n=64):
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    a, b = 2.5, -0.7
    return np.allclose(system(a * x1 + b * x2), a * system(x1) + b * system(x2))


def looks_time_invariant(system, n=64, d=5):
    x = np.concatenate([rng.standard_normal(n), np.zeros(d)])
    x_delayed = np.roll(x, d)                     # x[n - d] (there were zeros at the end)
    return np.allclose(system(x_delayed), np.roll(system(x), d))


square = lambda x: x**2
modulation = lambda x: x * np.cos(0.3 * np.arange(len(x)))
print("x²:            linear", looks_linear(square), "time-invariant", looks_time_invariant(square))
print("x·cos(ω₀n):    linear", looks_linear(modulation), "time-invariant",
      looks_time_invariant(modulation))

# %% [markdown]
# ### Task 1
# Examine the systems from Exercise 1: the median of three samples
# $y[n] = \operatorname{med}(x[n], x[n-1], x[n-2])$, $y[n] = n\,x[n]$
# and $y[n] = x[-n]$ (for a finite signal: reversing the order of the
# samples). Write each one as a function, check its properties with the
# functions above and consider whether the result agrees with the
# definition. Store the results in the dictionary `properties` as pairs
# `(linear, time_invariant)` with the keys `"median"`, `"n*x"`, `"x[-n]"`.

# %%
def median(x):
    xp = np.concatenate([[0.0, 0.0], x])
    return np.median(np.stack([xp[2:], xp[1:-1], xp[:-2]]), axis=0)


properties = None  # TODO
### SOLUTION
n_times_x = lambda x: np.arange(len(x)) * x
reversal = lambda x: x[::-1]
properties = {
    "median": (looks_linear(median), looks_time_invariant(median)),
    "n*x": (looks_linear(n_times_x), looks_time_invariant(n_times_x)),
    "x[-n]": (looks_linear(reversal), looks_time_invariant(reversal)),
}
properties

# %%
check.task1(properties)

# %% [markdown]
# ## 2. Convolution
#
# Every signal is a sum of shifted impulses, so the output of an LTI system
# is a sum of shifted and scaled impulse responses:
#
# $$y[n] = \sum_k h[k]\, x[n-k] = (x * h)[n].$$
#
# Move $n$ and see which products make up one output sample (Figure 3.3).

# %%
xs = np.array([1.0, 2.0, 3.0, 1.0, -1.0])
hs = np.array([1.0, 0.5, 0.25])


def convolution_step(n):
    ys = convolve_direct(xs, hs)
    k = np.arange(len(hs))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4), layout="constrained", sharex=True)
    a1.stem(np.arange(len(xs)), xs, basefmt=" ", label="x[m]")
    m = n - k
    valid = (m >= 0) & (m < len(xs))
    a1.stem(m, hs, linefmt="C1-", markerfmt="C1s", basefmt=" ", label="h[n − m]")
    a1.legend(loc="upper right")
    a1.set_title(f"y[{n}] = " + " + ".join(f"{hs[i]:g}·{xs[m[i]]:g}" for i in k[valid]))
    a2.stem(np.arange(len(ys)), ys, basefmt=" ")
    a2.plot(n, ys[n], "o", ms=12, mfc="none", color="C3")
    a2.set_xlabel("n")
    a2.set_ylabel("y[n]")


explore(convolution_step, n=w.IntSlider(value=2, min=0, max=len(xs) + len(hs) - 2))

# %% [markdown]
# ### Task 2
# Write a function `convolution(x, h)` that computes the convolution
# straight from the formula (two loops, or a loop over $h[k]$ that adds
# shifted copies of $x$). The result has length `len(x) + len(h) - 1`.
# Also compute by hand the convolution of $x = [1, 2, 3]$ and
# $h = [1, -1]$ and store it in `y_by_hand` (Exercise 2). What system does
# $h = [1, -1]$ implement?

# %%
def convolution(x, h):
    ...  # TODO
    ### SOLUTION
    y = np.zeros(len(x) + len(h) - 1)
    for k in range(len(h)):
        for n in range(len(x)):
            y[n + k] += h[k] * x[n]
    return y


# %%
y_by_hand = None  # TODO
### SOLUTION
y_by_hand = [1, 1, 1, -3]

# %%
check.task2(convolution, y_by_hand)

# %% [markdown]
# ## 3. The difference equation: a leaky integrator
#
# $y[n] = a\,y[n-1] + (1-a)\,x[n]$ has the impulse response
# $h[n] = (1-a)\,a^n u[n]$. The time constant $\tau$ (63% of the step
# response) corresponds to $a = e^{-1/(\tau f_s)}$. Change $\tau$:

# %%
def integrator(tau_ms):
    a = np.exp(-1 / (tau_ms * 1e-3 * fs))
    x = np.ones(int(0.2 * fs))
    y = difference_equation(x, [1 - a], [1, -a])
    t = np.arange(len(x)) / fs * 1e3
    plt.figure(figsize=(8, 3), layout="constrained")
    plt.plot(t, y, label="step response")
    plt.axvline(tau_ms, color="0.5", ls="--")
    plt.axhline(1 - 1 / np.e, color="0.5", ls=":")
    plt.xlabel("Time [ms]")
    plt.title(f"a = {a:.6f}")
    plt.legend()


explore(integrator, tau_ms=w.FloatSlider(value=10, min=1, max=100, step=1))

# %% [markdown]
# ### Task 3
# For $f_s = 48$ kHz, find $a$ for a time constant of 10 ms. After how
# many samples does the impulse response fall below 1% of its initial
# value (Exercise 4)? Compute it from the formula, then check by passing an
# impulse through `difference_equation(x, [1 - a], [1, -a])`. Store `a`
# and `n_1_percent` (the index of the first sample below 1%).

# %%
a = n_1_percent = None  # TODO
### SOLUTION
a = np.exp(-1 / (0.01 * fs))
n_1_percent = int(np.ceil(np.log(0.01) / np.log(a)))
impulse = np.zeros(5000)
impulse[0] = 1.0
h = difference_equation(impulse, [1 - a], [1, -a])
print(a, n_1_percent, np.argmax(h < 0.01 * h[0]))

# %%
check.task3(a, n_1_percent)

# %% [markdown]
# ## 4. The impulse response of a resonant filter
#
# Listen to white noise through a resonant biquad and increase `q`: the
# resonance gets narrower and the filter "rings" longer and longer.

# %%
panel("biquad", "white-noise", kind="lowpass", f0=1000.0, q=8.0)

# %% [markdown]
# ### Task 4
# Measure the impulse response of the `biquad` plug-in (a 1 kHz lowpass
# filter) for $Q = 0.7071$, 2, 8 and 32 (Exercise 5): pass an impulse
# 0.1 s long through it (`create("biquad", fs, q=q).apply(Signal(x, fs))`)
# and find after how many samples $|h[n]|$ falls below 1% of the maximum
# for good (the index of the last sample ≥ 1%, plus one). Store the
# results in the dictionary
# `length = {0.7071: ..., 2.0: ..., 8.0: ..., 32.0: ...}`. How does the
# decay time depend on $Q$?

# %%
length = None  # TODO
### SOLUTION
length = {}
for q in (0.7071, 2.0, 8.0, 32.0):
    x = np.zeros(int(0.1 * fs))
    x[0] = 1.0
    h = create("biquad", fs, q=q).apply(Signal(x, fs)).samples
    length[q] = int(np.nonzero(np.abs(h) >= 0.01 * np.abs(h).max())[0][-1] + 1)
length

# %%
check.task4(length)

# %% [markdown]
# ## 5. Block processing and state
#
# A sound card delivers the signal in blocks. An FIR filter needs $M-1$
# samples from before the block, so it must remember them between calls:
# that is its state. `BlockFIR` (Listing 3.5) prepends the remembered
# history to each new block.
#
# ### Task 5
# Filter 0.1 s of a 440 Hz sine wave with a 31-coefficient FIR filter
# (`h` below) using the `BlockFIR` class in blocks of 1, 64 and 1000
# samples, and compare with `np.convolve(x, h)[:len(x)]` (Exercise 6).
# Store the largest differences in the dictionary
# `errors = {1: ..., 64: ..., 1000: ...}`. Then filter the same signal in
# blocks of 80 samples **without** carrying the history over (each block
# separately, `np.convolve(block, h)[:len(block)]`) and store the largest
# error in `error_no_state`. The plot shows where the jumps appear
# (Figure 3.4).

# %%
h = sinc_lowpass(31, 2000.0, fs)
x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(0.1 * fs)) / fs)
y_ref = np.convolve(x, h)[:len(x)]
errors = error_no_state = None  # TODO
### SOLUTION
errors = {}
for B in (1, 64, 1000):
    f = BlockFIR(h)
    y = np.concatenate([f.process(x[i:i + B]) for i in range(0, len(x), B)])
    errors[B] = np.max(np.abs(y - y_ref))
y_no_state = np.concatenate([np.convolve(x[i:i + 80], h)[:len(x[i:i + 80])]
                             for i in range(0, len(x), 80)])
error_no_state = np.max(np.abs(y_no_state - y_ref))
plt.figure(figsize=(8, 3), layout="constrained")
plt.plot(y_ref[:400], label="with state")
plt.plot(y_no_state[:400], "--", label="without state")
for k in range(80, 400, 80):
    plt.axvline(k, color="0.7", lw=0.6)
plt.legend()
plt.show()
print(errors, error_no_state)

# %%
check.task5(errors, error_no_state)

# %% [markdown]
# ## Summary
#
# - An LTI system is fully described by its impulse response $h[n]$, and
#   its output is the convolution $x * h$.
# - Linearity and time invariance are easy to check numerically; the
#   median is not linear, modulation and $n\,x[n]$ are not time-invariant.
# - The leaky integrator is the simplest recursive filter;
#   $a = e^{-1/(\tau f_s)}$ links it to the time constant.
# - The higher the $Q$ of a resonance, the longer its impulse response
#   rings.
# - Block processing gives the same result as processing the whole signal
#   only if the filter remembers its state between blocks.
