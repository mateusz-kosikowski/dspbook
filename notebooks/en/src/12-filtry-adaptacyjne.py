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
# # Lesson 12. Adaptive filters
#
# **Goal.** Identify an unknown system with the Wiener filter, LMS, NLMS
# and RLS, see how the step size and the forgetting factor affect speed
# and accuracy, and cancel an acoustic echo.
#
# **In the book:** Chapter 12 (the optimal filter and the mean squared
# error, LMS, NLMS and the choice of step size, RLS, acoustic echo
# cancellation).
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
from dspbook.core.signal import Signal
from dspbook.dsp.adaptive import lms, nlms, rls
from dspbook.notebook import explore, panel
from dspbook.notebook.checks import lesson12 as check
from dspbook.notebook.checks.lesson12 import changing_system, echo_scene, identification

M = 16

# %% [markdown]
# ## 1. The optimal filter
#
# An FIR filter with weights $\mathbf{w}$ gets the same input $x[n]$ as the
# unknown system and has to imitate its output $d[n]$. The vector is
# $\mathbf{u}[n] = [x[n], x[n-1], \dots, x[n-M+1]]^{\mathsf T}$,
# the output $y[n] = \mathbf{w}^{\mathsf T}\mathbf{u}[n]$, the error
# $e[n] = d[n] - y[n]$. The weights that minimize the mean squared error
# satisfy the normal equations $\mathbf{R}\,\mathbf{w}_{\mathrm{opt}} = \mathbf{p}$,
# where $\mathbf{R} = \mathrm{E}\{\mathbf{u}\mathbf{u}^{\mathsf T}\}$,
# $\mathbf{p} = \mathrm{E}\{d\,\mathbf{u}\}$.
#
# ### Task 1
# For the data `x, d, h = identification()` (4000 samples, 16 coefficients,
# no noise), build the matrix whose row $n$ is $\mathbf{u}[n]$ (samples
# before the start of the signal are zeros), estimate $\mathbf{R}$ and
# $\mathbf{p}$ as averages over the rows, and solve the system with
# `np.linalg.solve`. Store the result in `w_opt` and compare it with `h`.

# %%
x, d, h = identification()
w_opt = None  # TODO
### SOLUTION
xp = np.concatenate([np.zeros(M - 1), x])
U = np.array([xp[n + M - 1::-1][:M] for n in range(len(x))])
R = U.T @ U / len(x)
p = U.T @ d / len(x)
w_opt = np.linalg.solve(R, p)
np.round(w_opt - h, 10)

# %%
check.task1(w_opt)

# %% [markdown]
# ## 2. LMS
#
# LMS replaces the expected values with instantaneous ones and, at every
# sample, takes a small step down the error bowl:
# $\mathbf{w} \leftarrow \mathbf{w} + \mu\,e[n]\,\mathbf{u}[n]$.
# The step size must satisfy $0 < \mu < 2/(M\sigma_x^2)$. Learning curves
# (the squared error smoothed by a 50-sample mean) for LMS, NLMS and RLS:

# %%
def learning(mu_lms, mu_nlms, lam):
    xs, ds, _ = identification(3000, noise_db=-40.0)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for label, (_, e, _) in (("LMS", lms(xs, ds, M, mu_lms)), ("NLMS", nlms(xs, ds, M, mu_nlms)),
                             ("RLS", rls(xs, ds, M, lam))):
        with np.errstate(all="ignore"):
            curve = 10 * np.log10(np.convolve(e**2, np.ones(50) / 50, "same") + 1e-12)
        ax.plot(curve, lw=0.8, label=label)
    ax.set_ylim(-60, 20)
    ax.set_xlabel("sample")
    ax.set_ylabel("error [dB]")
    ax.legend()


explore(learning, mu_lms=w.FloatSlider(value=0.02, min=0.001, max=0.15, step=0.001,
                                       readout_format=".3f"),
        mu_nlms=w.FloatSlider(value=0.5, min=0.05, max=1.9, step=0.05),
        lam=w.FloatSlider(value=0.999, min=0.99, max=0.9999, step=0.0001, readout_format=".4f"))

# %% [markdown]
# ### Task 2
# Find by experiment the largest step size $\mu$ at which LMS is still
# stable for white noise with variance 1 and $M = 16$ (Exercise 1). Use the
# data `identification()` and the step sizes
# `np.arange(0.005, 0.2, 0.005).round(3)`; count a run as stable if the
# last 500 samples of the error are finite and their mean square is less
# than 1. Store the largest stable step size in `mu_max`, and the bound
# from the formula $2/(M\sigma_x^2)$ in `bound`.
# Hint: a diverging run gives overflow warnings; you can silence them by
# computing inside `with np.errstate(all="ignore"):`.

# %%
mu_max = bound = None  # TODO
### SOLUTION
x, d, h = identification()
bound = 2 / (M * 1.0)
stable = []
for mu in np.arange(0.005, 0.2, 0.005).round(3):
    with np.errstate(all="ignore"):
        _, e, _ = lms(x, d, M, mu)
    tail = e[-500:]
    if np.all(np.isfinite(tail)) and np.mean(tail**2) < 1:
        stable.append(mu)
mu_max = max(stable)
print(f"mu_max = {mu_max}, bound from the formula {bound}")

# %%
check.task2(mu_max, bound)

# %% [markdown]
# ## 3. NLMS and misadjustment
#
# NLMS divides the step size by the energy of the input vector:
# $\mathbf{w} \leftarrow \mathbf{w} + \frac{\mu}{\varepsilon + \lVert\mathbf{u}\rVert^2}\,e[n]\,\mathbf{u}[n]$;
# it is stable for $0 < \mu < 2$ whatever the level. When $d[n]$ contains
# noise, a large step size makes the weights jitter around the optimum and
# the final error grows.
#
# ### Task 3
# For the data `identification(20000, noise_db=-30.0)` (noise at −30 dB
# relative to the input power; Exercise 2) run NLMS with $\mu = 0.1$, 0.5
# and 1, and store in the dictionary
# `errors_db = {0.1: ..., 0.5: ..., 1.0: ...}` the mean squared error of
# the last 5000 samples in dB.
# Compare it with the noise level, −30 dB. Which step size gives the lowest
# final error, and which the fastest convergence (look at the plot)?

# %%
x, d, h = identification(20000, noise_db=-30.0)
errors_db = None  # TODO
### SOLUTION
errors_db = {}
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for mu in (0.1, 0.5, 1.0):
    _, e, _ = nlms(x, d, M, mu)
    errors_db[mu] = 10 * np.log10(np.mean(e[-5000:] ** 2))
    ax.plot(10 * np.log10(np.convolve(e**2, np.ones(200) / 200, "same")), lw=0.8, label=f"μ = {mu}")
ax.axhline(-30, color="0.5", ls="--")
ax.set_xlim(0, 3000)
ax.legend()
plt.show()
errors_db

# %%
check.task3(errors_db)

# %% [markdown]
# ## 4. RLS: the forgetting factor
#
# RLS minimizes a weighted sum of all past errors
# $\sum_k \lambda^{n-k} e^2[k]$; its memory is about $1/(1-\lambda)$
# samples. A short memory quickly tracks a change in the system.
#
# ### Task 4
# Data `x, d = changing_system()`: the system changes its impulse response
# at sample 2000 (Exercise 3). Run RLS with $\lambda = 0.99$
# and $\lambda = 0.9999$, and store in the dictionary
# `after_change = {0.99: ..., 0.9999: ...}` the mean squared error of the
# last 1000 samples in dB. Plot the learning curves.

# %%
x, d = changing_system()
after_change = None  # TODO
### SOLUTION
after_change = {}
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for lam in (0.99, 0.9999):
    _, e, _ = rls(x, d, M, lam)
    after_change[lam] = 10 * np.log10(np.mean(e[-1000:] ** 2))
    ax.plot(10 * np.log10(np.convolve(e**2, np.ones(100) / 100, "same") + 1e-12), lw=0.8,
            label=f"λ = {lam}")
ax.axvline(2000, color="0.5", ls="--")
ax.set_xlabel("sample")
ax.set_ylabel("error [dB]")
ax.legend()
plt.show()
after_change

# %%
check.task4(after_change)

# %% [markdown]
# ## 5. Echo cancellation
#
# The microphone picks up the echo (the far-end talker's voice filtered by
# the room) and the near-end talker's voice. The adaptive filter learns the
# room and subtracts the estimated echo. Its effectiveness is measured by
# the ERLE:
#
# $$\mathrm{ERLE} = 10\log_{10}\frac{\mathrm{E}\{d^2\}}{\mathrm{E}\{e^2\}}.$$
#
# ### Task 5
# Write a function `erle(d, e)` that returns the ERLE in dB (replace the
# expected values with means).

# %%
def erle(d, e):
    ...  # TODO
    ### SOLUTION
    return 10 * np.log10(np.mean(d**2) / np.mean(e**2))


# %%
check.task5(erle)

# %% [markdown]
# ### Task 6
# The scene `x, mic, room = echo_scene()` (16 kHz, 3 s): the far-end voice
# is noise, and the room has an impulse response 1000 samples long. The
# `echo-canceller` plug-in takes a two-channel signal `[x, mic]` and
# returns the microphone without the echo. Process the scene with
# `taps=512` and `taps=2048` (Exercise 4), and store in the dictionary
# `erle_plugin = {512: ..., 2048: ...}` the ERLE of the last second
# (16,000 samples) for both lengths. A filter with 512 coefficients does
# not cover the tail of the room: compute in `bound_512` how many dB of
# ERLE it can reach, that is, $-10\log_{10}$ of the fraction of the energy
# of `room` that lies beyond the first 512 samples.

# %%
fs_echo = 16000
x, mic, room = echo_scene()
scene = Signal(np.stack([x, mic], axis=1), fs_echo)
erle_plugin = bound_512 = None  # TODO
### SOLUTION
erle_plugin = {}
for taps in (512, 2048):
    e = create("echo-canceller", fs_echo, taps=taps, mu=0.5).apply(scene).samples
    erle_plugin[taps] = erle(mic[-fs_echo:], e[-fs_echo:])
bound_512 = -10 * np.log10(np.sum(room[512:] ** 2) / np.sum(room**2))
print(erle_plugin, f"bound for 512: {bound_512:.1f} dB")

# %%
check.task6(erle_plugin, bound_512)

# %% [markdown]
# ### Double talk
#
# When the near-end talker speaks too, their voice is a huge disturbance
# for the filter; adaptation detunes the filter and the echo comes back.
# Freezing the adaptation (`adapt=False`) during double talk prevents
# this. A 300 Hz tone plays the near-end talker between 1.2 s and 2 s:

# %%
near = np.zeros_like(mic)
t = np.arange(int(0.8 * fs_echo)) / fs_echo
near[int(1.2 * fs_echo):int(2.0 * fs_echo)] = 0.2 * np.sin(2 * np.pi * 300 * t)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for adapt_during in (True, False):
    aec = create("echo-canceller", fs_echo, taps=2048, mu=0.5)
    blocks = []
    for start in range(0, len(x), 256):
        talking = np.any(near[start:start + 256] != 0)
        aec.set_param("adapt", adapt_during or not talking)
        blk = np.stack([x[start:start + 256], mic[start:start + 256] + near[start:start + 256]], 1)
        blocks.append(aec.process(blk)[:, 0])
    residual = np.concatenate(blocks) - near           # residual echo
    level = 10 * np.log10(np.convolve(residual**2, np.ones(400) / 400, "same") + 1e-12)
    ax.plot(np.arange(len(level)) / fs_echo, level, lw=0.8,
            label="adapting all the time" if adapt_during else "frozen during double talk")
ax.axvspan(1.2, 2.0, color="0.9")
ax.set_xlabel("Time [s]")
ax.set_ylabel("residual echo [dB]")
ax.legend()
plt.show()

# %% [markdown]
# The plug-in by ear (left channel: the far-end voice, right: the
# microphone with the echo and the near-end tone). Toggle `adapt` and
# change `taps`:

# %%
panel("echo-canceller", Signal(np.stack([x, mic + near], 1), fs_echo), sr=fs_echo, taps=1024)

# %% [markdown]
# ## Summary
#
# - The Wiener filter solves the normal equations $\mathbf{R}\mathbf{w} = \mathbf{p}$;
#   adaptive filters reach it step by step.
# - LMS: step size $\mu < 2/(M\sigma_x^2)$; a wide eigenvalue spread slows
#   convergence. NLMS normalizes the step size by the input energy
#   ($0 < \mu < 2$).
# - A larger step size means faster convergence, but a higher final error.
# - RLS converges after about $2M$ samples; its memory is $1/(1-\lambda)$
#   samples.
# - In echo cancellation the filter must cover the room response, and
#   adaptation must be frozen during double talk.
