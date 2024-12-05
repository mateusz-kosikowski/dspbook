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
# # Lesson 13. Delay-based effects
#
# **Goal.** Hear and measure the comb filter, echo, fractional delay,
# chorus, flanger and phaser.
#
# **In the book:** Chapter 13 (the delay line, comb filters, echo,
# fractional delay, chorus and flanger, phaser).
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
from dspbook.dsp import delay
from dspbook.dsp.analytic import instantaneous_frequency
from dspbook.dsp.response import freq_response, group_delay
from dspbook.dsp.spectrum import to_db
from dspbook.notebook import explore, panel, plot_response
from dspbook.notebook.checks import lesson13 as check

fs = 48000

# %% [markdown]
# ## 1. Comb filters
#
# The sum of a signal and its copy delayed by $D$ samples,
# $y[n] = x[n] + g\,x[n-D]$, has notches at
#
# $$f_k = \frac{(2k+1)\,f_s}{2D},$$
#
# and with feedback, $y[n] = x[n] + g\,y[n-D]$, sharp peaks every $f_s/D$
# with a height of $1/(1-g)$. Change $D$ and $g$:

# %%
def comb(D, g, feedback):
    if feedback:
        a = np.zeros(D + 1)
        a[0], a[D] = 1.0, -g
        b = [1.0]
    else:
        b = np.zeros(D + 1)
        b[0], b[D] = 1.0, g
        a = [1.0]
    ax = plot_response(b, a, fs, ylim=(-40, 25))
    ax.set_xscale("linear")
    ax.set_xlim(0, 5000)
    ax.set_title("with feedback" if feedback else "without feedback")


explore(comb, D=w.IntSlider(value=48, min=1, max=200),
        g=w.FloatSlider(value=0.9, min=-0.99, max=0.99, step=0.01),
        feedback=w.Checkbox(value=False, description="feedback"))

# %% [markdown]
# ### Task 1
# Find the first three notches of the filter $y[n] = \tfrac12(x[n] + x[n-72])$
# at 48 kHz (Exercise 1) and store them in the list `notches`. The plot
# below the task shows the response measured on the `echo` plug-in with
# `delay=0.0015`, `feedback=0`, `mix=0.5`, which is exactly this filter.
# *Question:* why is there a deep notch at 1000 Hz, but 0 dB at 2000 Hz?

# %%
notches = None  # TODO
### SOLUTION
D = 72
notches = [(2 * k + 1) * fs / (2 * D) for k in range(3)]
notches

# %%
check.task1(notches)
ax = plot_response(create("echo", fs, delay=0.0015, feedback=0.0, mix=0.5), sr=fs,
                   ylim=(-40, 3))
ax.set_xscale("linear")
ax.set_xlim(0, 4000)
for f in notches:
    ax.axvline(f, color="0.6", ls="--")
plt.show()

# %% [markdown]
# ## 2. Echo
#
# An echo with feedback $g$ gives repeats with amplitudes $1, g, g^2, \dots$;
# it has fallen by 60 dB after $k = \ln 10^{-3} / \ln g$ repeats.
# Listen:

# %%
panel("echo", "drum-loop-120", delay=0.25, feedback=0.6, mix=0.4)

# %% [markdown]
# ### Task 2
# How many repeats do we hear before an echo with $g = 0.6$ falls by
# 60 dB, and how many seconds is that with a 350 ms delay (Exercise 2)?
# Store the number from the formula (without rounding) in `repeats`, and
# the time in seconds in `seconds`.

# %%
repeats = seconds = None  # TODO
### SOLUTION
repeats = np.log(1e-3) / np.log(0.6)
seconds = repeats * 0.35
print(f"{repeats:.2f} repeats, {seconds:.2f} s")

# %%
check.task2(repeats, seconds)

# %% [markdown]
# ## 3. Fractional delay
#
# Linear interpolation between two samples is an FIR filter which, at
# $d = 1/2$, attenuates half the band ($|H| = \cos(\omega/2)$). The Thiran
# allpass filter has $|H| = 1$, but its group delay depends on frequency.
#
# ### Task 3
# Compare both filters at a delay of 2.5 samples (Exercise 3): linear
# interpolation (an integer delay of 2 samples, then
# `delay.lagrange_fd(0.5, 1)`) and a third-order Thiran filter
# (`delay.thiran_allpass(2.5, 3)` returns `(b, a)`). Store:
# `lin_12k_db`, the magnitude of linear interpolation at 12 kHz in dB
# (`freq_response` with `n=4096, sr=fs`), and `thiran_gd_0`, the group
# delay of the Thiran filter at 0 Hz in samples (`group_delay`). The plot
# below the task compares both filters over the whole band.

# %%
lin_12k_db = thiran_gd_0 = None  # TODO
### SOLUTION
h_lin = np.concatenate([[0.0, 0.0], delay.lagrange_fd(0.5, 1)])
f, H = freq_response(h_lin, [1.0], 4096, fs)
lin_12k_db = to_db(H[np.argmin(np.abs(f - 12000))])
b_t, a_t = delay.thiran_allpass(2.5, 3)
f, gd = group_delay(b_t, a_t, 4096, fs)
thiran_gd_0 = gd[0]
print(f"linear at 12 kHz: {lin_12k_db:.2f} dB, Thiran at 0 Hz: {thiran_gd_0:.3f} samples")

# %%
check.task3(lin_12k_db, thiran_gd_0)
check.plot_task3()

# %% [markdown]
# ## 4. Chorus and flanger
#
# A delay changed by an LFO, $d(t) = d_0 + \tfrac{\Delta}{2}(1 + \sin 2\pi f_r t)$,
# changes the pitch, like the Doppler effect, by
#
# $$\frac{\Delta f}{f} = \pi f_r \Delta.$$
#
# A chorus uses a delay of about 20 ms; a flanger, a few milliseconds with
# feedback. Listen to the guitar through both effects (Exercise 5); change
# the sign of the flanger's feedback.

# %%
panel("chorus", "guitar-strum")

# %%
panel("flanger", "guitar-strum", feedback=0.8, rate=0.2)

# %% [markdown]
# ### Task 4
# Check the Doppler formula (Exercise 4): pass 3 s of a 1 kHz sine through
# `delay.modulated_delay(x, fs, 20, 5, 0.8, 0.0, 1.0)` (chorus settings,
# `mix=1`), compute the instantaneous frequency
# `instantaneous_frequency(y, fs)`, cut 0.1 s off both ends and smooth it
# with a 48-sample moving average (one period of 1 kHz;
# `np.convolve(f, np.ones(48) / 48, "valid")`). Store the largest relative
# deviation from 1000 Hz in `deviation`.
# *Question:* where do the small jumps of the instantaneous frequency
# before smoothing come from?

# %%
x = np.sin(2 * np.pi * 1000 * np.arange(3 * fs) / fs)
deviation = None  # TODO
### SOLUTION
y = delay.modulated_delay(x, fs, 20, 5, 0.8, 0.0, 1.0)
fi = instantaneous_frequency(y, fs)[int(0.1 * fs):-int(0.1 * fs)]
fi = np.convolve(fi, np.ones(48) / 48, "valid")
deviation = np.max(np.abs(fi - 1000)) / 1000
print(f"measured {deviation:.5f}, formula {np.pi * 0.8 * 0.005:.5f}")

# %%
check.task4(deviation)

# %% [markdown]
# ## 5. Phaser
#
# A chain of $K$ first-order allpass filters mixed with the dry signal has
# notches where the phase of the chain is an odd multiple of $\pi$;
# approximately at $f_k \approx f_c \tan\frac{(2k+1)\pi}{2K}$.

# %%
panel("phaser", "guitar-strum", stages=6, feedback=0.5)

# %% [markdown]
# ### Task 5
# The approximation assumes $\tan x \approx x$. One stage has the phase
# $-2\arctan\bigl(\tan(\omega/2)/\tan(\pi f_c/f_s)\bigr)$.
# Derive the exact formula for the notches from it and write a function
# `phaser_notches(fc, fs, K)` that returns a list of the $K/2$ notch
# frequencies (Exercise 6). The plot below the task compares it with the
# approximation and with the response measured on the `phaser` plug-in.

# %%
def phaser_notches(fc, fs, K):
    ...  # TODO
    ### SOLUTION
    t = np.tan(np.pi * fc / fs)
    return [fs / np.pi * np.arctan(t * np.tan((2 * k + 1) * np.pi / (2 * K)))
            for k in range(K // 2)]


# %%
check.task5(phaser_notches)
ph = create("phaser", fs, stages=6, rate=0.0, fmin=1000.0, fmax=1000.0, mix=0.5)
ax = plot_response(ph, sr=fs, ylim=(-50, 3), label="measured")
for k, f in enumerate(phaser_notches(1000.0, fs, 6)):
    ax.axvline(f, color="C1", ls="--", label="exact formula" if k == 0 else None)
    ax.axvline(1000 * np.tan((2 * k + 1) * np.pi / 12), color="C2", ls=":",
               label="approximation" if k == 0 else None)
ax.legend()
plt.show()

# %% [markdown]
# ## Summary
#
# - The sum of a signal and its delayed copy is a comb filter: without
#   feedback it has notches; with feedback, sharp peaks every $f_s/D$.
# - An echo with feedback $g$ decays by 60 dB after $\ln 10^{-3}/\ln g$
#   repeats.
# - Linear interpolation attenuates high frequencies; the Thiran filter
#   leaves the magnitude unchanged, but its delay depends on frequency.
# - A varying delay changes the pitch by $\pi f_r \Delta$; a chorus is a
#   gentle detuning, a flanger a sweeping comb.
# - The phaser's notches are not harmonically spaced.
