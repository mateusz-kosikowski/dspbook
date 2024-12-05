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
# # Lesson 11. Real-time processing
#
# **Goal.** Work out the time budget and the latency, write a ring buffer,
# hear and measure "zipper noise" when a parameter changes, see denormal
# numbers, and check that block processing gives the same result as
# processing the whole file.
#
# **In the book:** Chapter 11 (the callback and the time budget, state
# between blocks, the ring buffer, latency and lookahead, parameter
# smoothing, parameters from another thread, denormal numbers).
#
# The notebook does not open the sound card: we compute everything block by
# block, as the callback would, and listen to the result. Live:
# `dspbook live gain --block 256`.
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
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import create
from dspbook.core.engine import BufferSource, LiveEngine, LiveStage
from dspbook.core.realtime import bench
from dspbook.core.signal import Signal
from dspbook.dsp.blocks import RingBuffer
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, plot_spectrum
from dspbook.notebook.checks import lesson11 as check

fs = 48000

# %% [markdown]
# ## 1. The time budget
#
# The sound card calls our code every $T = B/f_s$ seconds; that is how long
# we have to compute a block. With double buffering, the sound comes out at
# least $2T$ after it went in.
#
# ### Task 1
# Write a function `budget(B, fs)` that returns a pair: the budget $T$ and the
# buffering latency $2T$, both in milliseconds. Print a table for blocks of
# 32, 128, and 512 samples at 44.1 kHz and 96 kHz (Exercise 1). Which
# combination gives the lowest latency, and which the largest budget?

# %%
def budget(B, fs):
    ...  # TODO
    ### SOLUTION
    T = 1000 * B / fs
    return T, 2 * T


# %%
check.task1(budget)
for fs_ in (44100, 96000):
    for B in (32, 128, 512):
        T, T2 = budget(B, fs_)
        print(f"fs = {fs_:6d}, B = {B:4d}: T = {T:6.2f} ms, 2T = {T2:6.2f} ms")

# %% [markdown]
# How much of the budget does a plug-in use? `bench` measures the time of
# every block (Exercise 2). What counts is the worst case, not the average:
# compare the "max" columns with the budget. The results depend on the
# computer.

# %%
for name in ("fdn-reverb", "flanger", "phaser"):
    for B in (64, 256, 1024):
        r = bench(create(name, fs), B, seconds=1.0)
        print(f"{name:12s} B = {B:5d}: average {100 * r.load:5.1f}% of the budget, "
              f"max {r.max_ms:6.3f} ms of {r.budget_ms:6.3f} ms")

# %% [markdown]
# ## 2. The ring buffer
#
# An echo with a 10 s delay remembers 480,000 samples. Instead of shifting
# the array at every block, we move the write pointer `head` and compute the
# indices modulo the capacity $C$: $i_k = (\mathit{head} + k) \bmod C$.
#
# ### Task 2
# Write a class `MyRingBuffer(capacity)` with the methods `write(x)` (appends
# a block) and `read(delay, n)` (returns `n` samples delayed by `delay`
# relative to the `n` most recently written samples), without copying the
# whole array. The check compares it with the book's `RingBuffer` class for
# random blocks.

# %%
class MyRingBuffer:
    def __init__(self, capacity): ...  # TODO
    def write(self, x): ...  # TODO
    def read(self, delay, n): ...  # TODO
    ### SOLUTION
    def __init__(self, capacity):
        self.buf = np.zeros(int(capacity))
        self.head = 0

    def write(self, x):
        idx = (self.head + np.arange(len(x))) % len(self.buf)
        self.buf[idx] = x
        self.head = (self.head + len(x)) % len(self.buf)

    def read(self, delay, n):
        idx = (self.head - n - delay + np.arange(n)) % len(self.buf)
        return self.buf[idx]


# %%
check.task2(MyRingBuffer)

# %% [markdown]
# Why it pays off (Exercise 3): a buffer that joins the array with
# `np.concatenate` at every block versus a ring buffer, a 10 s delay, blocks
# of 64 samples.

# %%
class ShiftBuffer:
    def __init__(self, capacity):
        self.buf = np.zeros(capacity)

    def write(self, x):
        self.buf = np.concatenate([self.buf[len(x):], x])


x = np.zeros(64)
for cls in (ShiftBuffer, RingBuffer):
    b = cls(10 * fs)
    t0 = time.perf_counter()
    for _ in range(750):                       # 1 s of sound
        b.write(x)
    print(f"{cls.__name__:12s}: {1000 * (time.perf_counter() - t0):7.1f} ms per second of sound")

# %% [markdown]
# ## 3. Latency and lookahead
#
# The total latency is the buffering plus the algorithmic latency:
# $t_{\mathrm{lat}} \approx (2B + D_{\mathrm{alg}})/f_s$. Every plug-in reports
# $D_{\mathrm{alg}}$ with its `latency()` method.
#
# ### Task 3
# Compute $t_{\mathrm{lat}}$ in milliseconds for blocks of 256 samples and
# the `limiter` plug-in with the default lookahead (`create("limiter", fs)`),
# taking $D_{\mathrm{alg}}$ from `latency()`. Store the result in `t_lat_ms`.

# %%
t_lat_ms = None  # TODO
### SOLUTION
t_lat_ms = (2 * 256 + create("limiter", fs).latency()) / fs * 1000
t_lat_ms

# %%
check.task3(t_lat_ms)

# %% [markdown]
# ## 4. Parameter smoothing
#
# A slider sends a new value before every block. Without smoothing, the gain
# changes in steps every $B$ samples: "zipper noise". When the gain changes a
# little in every block (a smooth transition, `random` off), sidebands appear
# next to the tone at multiples of $f_s/B$ (187.5 Hz for $B = 256$). When it
# jumps at random (`random` on), the steps give a continuous band around the
# tone, with minima every $f_s/B$. Listen to both variants, with and without a
# ramp (start with the volume low).

# %%
def slider_moves(ramp_ms, random=False, B=256):
    """A 440 Hz sine through `gain`, with a new `db` value before every block."""
    g = create("gain", fs, db=0.0, ramp_ms=ramp_ms)
    x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(2 * fs) / fs)
    n_blocks = len(x) // B
    rng = np.random.default_rng(0)
    out = []
    for k in range(n_blocks):
        g.set_param("db", rng.uniform(-6, 0) if random else -6 * k / (n_blocks - 1))
        out.append(g.process(x[k * B:(k + 1) * B]))
    return np.concatenate(out)


def zipper(ramp_ms, random):
    y = slider_moves(ramp_ms, random)
    ax = plot_spectrum(y, fs, window="blackman", log_freq=False)
    ax.set_xlim(0, 2000)
    ax.set_ylim(-140, 0)
    return y


explore(zipper, ramp_ms=w.FloatSlider(value=0, min=0, max=50, step=1),
        random=w.Checkbox(value=True, description="random values"))

# %% [markdown]
# ### Task 4
# Measure the zipper sideband (Exercise 4). The function
# `slider_moves(ramp_ms)` changes the gain smoothly from 0 to −6 dB over 2 s.
# For `ramp_ms = 0` and `ramp_ms = 20`, compute the spectrum
# `amplitude_spectrum(y, fs, "blackman")` and store in the dictionary
# `sideband` (the keys are `ramp_ms`: `{0: ..., 20: ...}`) the level of the
# sideband at 440 + 187.5 Hz relative to the 440 Hz tone, in dB. For the level
# of each, take the largest value of the five neighboring FFT bins around the
# given frequency.

# %%
sideband = None  # TODO
### SOLUTION
def level(f, mag, hz):
    i = np.argmin(np.abs(f - hz))
    return to_db(mag[i - 2:i + 3].max())


sideband = {}
for ramp in (0, 20):
    f, mag = amplitude_spectrum(slider_moves(ramp), fs, "blackman")
    sideband[ramp] = level(f, mag, 440 + 187.5) - level(f, mag, 440)
sideband

# %%
check.task4(sideband)

# %% [markdown]
# ## 5. Denormal numbers
#
# The state of a decaying filter falls as $a^n$, and after
# $n = \ln x_{\min} / \ln a$ samples it drops below the smallest normal
# number $x_{\min}$ (for `float32` that is `np.finfo(np.float32).tiny`,
# about 1.18·10⁻³⁸). On denormal numbers many processors compute tens of
# times more slowly.
#
# ### Task 5
# For $a = 0.9999$ (Exercise 5): compute $n$ from the formula (`n_formula`),
# then check it with a loop in the `np.float32` type: starting from the state
# 1, multiply it by $a$ until it drops below $x_{\min}$, and store the number
# of multiplications in `n_loop`. Then do another 200,000 multiplications and
# store the state in `final_state`. Did it reach zero? Why?

# %%
a = np.float32(0.9999)
x_min = np.finfo(np.float32).tiny
n_formula = n_loop = final_state = None  # TODO
### SOLUTION
n_formula = np.log(x_min) / np.log(0.9999)
s, n_loop = np.float32(1.0), 0
while s >= x_min:
    s = np.float32(s * a)
    n_loop += 1
for _ in range(200_000):
    s = np.float32(s * a)
final_state = s
print(f"formula: {n_formula:.0f} samples ({n_formula / fs:.1f} s), loop: {n_loop}, final state: {s:.3g}")

# %%
check.task5(n_formula, n_loop, final_state)

# %% [markdown]
# ## 6. Parameters from another thread
#
# The user-interface thread puts changes into a queue and the audio thread
# applies them at the start of a block, so a block is always computed with a
# single set of coefficients (Exercise 6). A thousand changes of `f0` per
# second during processing:

# %%
bq = create("biquad", fs, kind="peak", q=4.0, gain_db=9.0)
stop = threading.Event()


def ui_thread():
    rng = np.random.default_rng(1)
    while not stop.is_set():
        bq.set_param("f0", float(rng.uniform(50, 15000)))
        time.sleep(0.001)


t = threading.Thread(target=ui_thread)
t.start()
noise = 0.1 * np.random.default_rng(2).standard_normal(2 * fs)
y = np.concatenate([bq.process(noise[i:i + 64]) for i in range(0, len(noise), 64)])
stop.set()
t.join()
print("finite result:", bool(np.all(np.isfinite(y))), f"| peak {np.max(np.abs(y)):.2f}")

# %% [markdown]
# ## 7. The real-time engine without a sound card
#
# `LiveEngine` is the engine of `dspbook live` and of the apps: a source
# through a chain of plug-ins, block by block. The method `render_block(n)` is
# the whole body of the callback, so we can call it ourselves.
#
# ### Task 6
# Pass 1 s of noise (below) through the chain: `biquad` (`kind="peak"`,
# `f0=2000`, `gain_db=6`), then `echo` (`delay=0.01`, `feedback=0.5`), with
# the engine `LiveEngine(fs, 100, out_channels=1)`, the source
# `BufferSource(sig, loop=False)`, and the stages `LiveStage(create(...))`,
# calling `render_block(100)` until you have `len(sig.samples)` samples.
# Compare it with processing the whole signal with the same plug-ins
# (`apply`) and store the largest difference in `max_difference`.

# %%
sig = Signal(0.1 * np.random.default_rng(3).standard_normal(fs), fs)
specs = [("biquad", dict(kind="peak", f0=2000.0, gain_db=6.0)),
         ("echo", dict(delay=0.01, feedback=0.5))]
max_difference = None  # TODO
### SOLUTION
engine = LiveEngine(fs, 100, out_channels=1)
engine.configure(BufferSource(sig, loop=False), [LiveStage(create(n, fs, **p)) for n, p in specs])
live = np.concatenate([engine.render_block(100)[:, 0] for _ in range(len(sig.samples) // 100)])
offline = sig
for n, p in specs:
    offline = create(n, fs, **p).apply(offline)
max_difference = np.max(np.abs(live - offline.samples[:len(live)]))
print(f"max difference {max_difference:.2e}, engine load {100 * engine.meters.load:.1f}% of the budget")

# %%
check.task6(max_difference)

# %% [markdown]
# ## Summary
#
# - The budget of a block is $B/f_s$; the latency is at least $2B/f_s$ plus
#   the algorithmic latency (`latency()`).
# - What counts is the worst block, not the average.
# - A ring buffer costs as much as the block, whatever the delay.
# - A parameter changed before every block without smoothing gives
#   sidebands every $f_s/B$; a ramp of 5–50 ms removes them.
# - A decaying state drops into denormal numbers and can get stuck there;
#   it has to be zeroed explicitly.
# - State kept between blocks makes the result independent of how the
#   signal is split into blocks.
