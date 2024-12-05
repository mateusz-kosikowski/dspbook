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
# # Lesson 14. Reverb
#
# **Goal.** Estimate and measure the reverberation time, understand why the
# gain of a feedback loop depends on its delay, and compare the Schroeder
# reverb, the FDN and convolution reverb.
#
# **In the book:** Chapter 14 (the impulse response of a room, the
# reverberation time and the energy decay curve, the Schroeder reverb,
# FDNs, convolution reverb).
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
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display

from dspbook import Signal, create, write_wav
from dspbook.dsp import reverb
from dspbook.dsp.delay import schroeder_allpass
from dspbook.notebook import demo, explore, panel, play
from dspbook.notebook.checks import lesson14 as check

fs = 48000

# %% [markdown]
# ## 1. The reverberation time of a room
#
# Sabine's formula estimates the time in which the energy of the reverb
# falls by 60 dB:
#
# $$\mathrm{RT}_{60} \approx 0.161\,\frac{V}{A},$$
#
# where $V$ is the volume [m³] and $A = \alpha S$ is the absorption: the
# mean absorption coefficient times the area of the walls, ceiling and
# floor [m²].
#
# ### Task 1
# Estimate the reverberation time of a $12 \times 8 \times 3.5$ m classroom
# with a mean absorption coefficient of 0.15 (`rt60_room`, in seconds).
# How many times must the absorption grow for the reverberation time to
# fall to 0.6 s (`factor`)? (Exercise 1)

# %%
rt60_room = factor = None  # TODO
### SOLUTION
V = 12 * 8 * 3.5
S = 2 * (12 * 8 + 12 * 3.5 + 8 * 3.5)
rt60_room = 0.161 * V / (0.15 * S)
factor = rt60_room / 0.6
print(f"RT60 = {rt60_room:.2f} s, absorption × {factor:.2f}")

# %%
check.task1(rt60_room, factor)

# %% [markdown]
# ## 2. A feedback loop
#
# A signal circulating in a loop with a delay of $D$ samples and a gain $g$
# loses $20\log_{10} g$ dB on every pass. For it to fall by 60 dB within
# $\mathrm{RT}_{60}$,
#
# $$g = 10^{-3D/(\mathrm{RT}_{60} f_s)}.$$
#
# ### Task 2
# Find the gain of a loop with a delay of 2000 samples at $f_s = 44.1$ kHz
# and $\mathrm{RT}_{60} = 1$ s (`g`). How many passes of the loop fit in
# that time (`passes`)? (Exercise 2)

# %%
g = passes = None  # TODO
### SOLUTION
g = 10 ** (-3 * 2000 / (1.0 * 44100))
passes = 1.0 * 44100 / 2000
print(f"g = {g:.4f}, {passes:.2f} passes")

# %%
check.task2(g, passes)

# %% [markdown]
# ## 3. The Schroeder reverb
#
# Four parallel comb filters and two allpass filters in series. The combs
# give the decay; the allpass filters make the reflections denser without
# changing the timbre. Listen and compare with the FDN below.

# %%
panel("schroeder-reverb", "drum-loop-120", rt60=1.5, mix=0.3)

# %% [markdown]
# ### Task 3
# The Schroeder allpass filter,
# $y[n] = -g\,x[n] + x[n-D] + g\,y[n-D]$, preserves energy: the sum of
# squares of its impulse response is 1 (Exercise 3). Check this
# numerically: pass an impulse 1 s long through
# `schroeder_allpass(x, 240, 0.7)` and store the sum of squares in
# `energy`.

# %%
energy = None  # TODO
### SOLUTION
x = np.zeros(fs)
x[0] = 1.0
energy = np.sum(schroeder_allpass(x, 240, 0.7) ** 2)
energy

# %%
check.task3(energy)

# %% [markdown]
# ## 4. The energy decay curve and T30
#
# The energy decay curve (EDC) sums the energy of the response "from the
# end": $\mathrm{EDC}[n] = \sum_{k \ge n} h[k]^2$. For an exponential decay
# it is a straight line in dB. T30 is the time found from the slope of the
# line between −5 dB and −35 dB, extended to −60 dB (`reverb.decay_time`).

# %%
def edc(rt60, damping):
    imp = np.zeros(int(0.1 * fs))
    imp[0] = 1.0
    h = create("fdn-reverb", fs, rt60=rt60, damping=damping, mix=1.0).apply(Signal(imp, fs))
    curve = reverb.energy_decay_curve(h.samples)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    t = np.arange(h.n) / fs
    a1.plot(t, h.samples, lw=0.5)
    a1.set_xlabel("Time [s]")
    a1.set_title("impulse response")
    a2.plot(t, curve)
    a2.axhline(-60, color="0.6", ls="--")
    a2.set_ylim(-80, 2)
    a2.set_xlabel("Time [s]")
    a2.set_title(f"EDC, T30 = {reverb.decay_time(h.samples, fs):.2f} s")
    return h


explore(edc, rt60=w.FloatSlider(value=1.5, min=0.2, max=4, step=0.1),
        damping=w.FloatSlider(value=0.3, min=0, max=0.9, step=0.05))

# %% [markdown]
# ### Task 4
# Measure T30 of the `fdn-reverb` plug-in for the settings
# $\mathrm{RT}_{60}$ = 1 s and 3 s, with damping 0 and 0.3 (Exercise 4).
# You get the impulse response by passing an impulse 0.1 s long through
# the plug-in with `mix=1.0` (`apply` appends the tail). Store the results
# in the dictionary
# `t30 = {(1, 0.0): ..., (1, 0.3): ..., (3, 0.0): ..., (3, 0.3): ...}`.
# *Question:* why does the time come out shorter than the setting with
# damping?

# %%
t30 = None  # TODO
### SOLUTION
t30 = {}
imp = np.zeros(int(0.1 * fs))
imp[0] = 1.0
for rt in (1, 3):
    for d in (0.0, 0.3):
        h = create("fdn-reverb", fs, rt60=rt, damping=d, mix=1.0).apply(Signal(imp, fs))
        t30[(rt, d)] = reverb.decay_time(h.samples, fs)
t30

# %%
check.task4(t30)

# %% [markdown]
# ## 5. The FDN: why a matrix?
#
# Eight delay lines connected by a Hadamard matrix: every output feeds all
# the inputs, so the number of reflections grows like an avalanche over
# time. Listen:

# %%
panel("fdn-reverb", "guitar-strum", rt60=2.0, damping=0.3, mix=0.35)

# %% [markdown]
# ### Task 5
# In the class `reverb.FDN`, replace the Hadamard matrix by the identity
# matrix (after creating it: `fdn.A = np.eye(8)`); the network becomes eight
# independent combs (Exercise 5). For both versions
# (`reverb.FDN(fs, 1.5, 0.0)`) pass an impulse 0.3 s long
# (`fdn.process(x)`) and count how many samples of the response have a
# magnitude greater than $10^{-9}$. Store the results in the dictionary
# `nonzero = {"hadamard": ..., "eye": ...}`. Listen to both responses below
# the task.

# %%
x = np.zeros(int(0.3 * fs))
x[0] = 1.0
nonzero = None  # TODO
### SOLUTION
nonzero = {}
responses = {}
for key in ("hadamard", "eye"):
    fdn = reverb.FDN(fs, 1.5, 0.0)
    if key == "eye":
        fdn.A = np.eye(8)
    responses[key] = fdn.process(x)
    nonzero[key] = int(np.sum(np.abs(responses[key]) > 1e-9))
nonzero

# %%
check.task5(nonzero)
for key in ("hadamard", "eye"):
    print(key)
    display(play(check.fdn_impulse(key, 2.0), fs, normalize=True))

# %% [markdown]
# ## 6. Convolution reverb
#
# Convolution with a measured (or generated) impulse response gives
# exactly the reverb in that response. The `convolution-reverb` plug-in
# computes it by block convolution (partitions of `block` samples).
#
# ### Task 6
# Save the impulse response of `fdn-reverb` (`rt60=1`, `damping=0`,
# `mix=1`, a 0.1 s impulse) to a WAV file and pass the guitar through
# `convolution-reverb` with this response and `mix=0.4`, then through
# `fdn-reverb` with the same settings (Exercise 6). Listen to both results:
# the convolution reverb is clearly louder. The `convolution-reverb`
# plug-in normalizes the response to energy 1. Compute the energy of the
# FDN response, $\sqrt{\sum h^2}$, and store it in `energy_ir`. How many
# times louder (and by how many decibels) is the convolution reverb?

# %%
folder = Path(tempfile.mkdtemp())
imp = np.zeros(int(0.1 * fs))
imp[0] = 1.0
guitar = demo("guitar-strum")
energy_ir = None  # TODO
### SOLUTION
ir = create("fdn-reverb", fs, rt60=1.0, damping=0.0, mix=1.0).apply(Signal(imp, fs))
write_wav(folder / "ir.wav", ir, "float32")
convolved = create("convolution-reverb", fs, ir=str(folder / "ir.wav"), mix=0.4).apply(guitar)
network = create("fdn-reverb", fs, rt60=1.0, damping=0.0, mix=0.4).apply(guitar)
energy_ir = np.sqrt(np.sum(ir.samples ** 2))
print(f"energy of the FDN response: {energy_ir:.3f}")
display(w.HBox([w.VBox([w.Label("convolution-reverb"), play(convolved)]),
                w.VBox([w.Label("fdn-reverb"), play(network)])]))

# %%
check.task6(energy_ir)

# %% [markdown]
# ## Summary
#
# - Sabine's formula estimates the reverberation time of a room; it is
#   measured from the slope of the energy decay curve (T30).
# - The gain of a loop depends on its delay: a longer loop makes fewer
#   passes per second, so it may lose less on each.
# - An allpass filter makes the reflections denser without changing the
#   energy.
# - In an FDN an orthogonal matrix mixes the lines without changing the
#   energy, and the number of reflections grows like an avalanche; damping
#   shortens the reverb of high frequencies.
# - Convolution reverb reproduces exactly the given impulse response; its
#   level depends on how that response is scaled.
