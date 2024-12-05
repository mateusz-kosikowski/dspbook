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
# # Lesson 19. Sound synthesis
#
# **Goal.** Hear and measure four classic synthesis methods: additive,
# subtractive, FM and the Karplus–Strong string; see where the aliases of
# an oscillator come from and how PolyBLEP removes them; write an envelope
# whose output does not depend on how it is split into blocks.
#
# **In the book:** Chapter 19 (additive synthesis, band-limited
# oscillators, subtractive synthesis, FM, the ADSR envelope, the
# Karplus–Strong algorithm, voices and polyphony).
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
from dspbook.dsp import synth
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.dsp.svf import SVF
from dspbook.notebook import explore, panel, plot_spectrum
from dspbook.notebook.checks import lesson19 as check

fs = 48000

# %% [markdown]
# ## 1. Additive synthesis
#
# A periodic sound is a sum of harmonics,
# $x[n] = \sum_k a_k \sin(2\pi k f_0 n / f_s)$. A square wave has only odd
# harmonics, with amplitudes $\frac{4}{\pi}\frac{1}{k}$. A finite sum
# overshoots at the step (the Gibbs phenomenon); the overshoot does not
# disappear as we add harmonics, it only gets narrower. Change the number
# of harmonics.

# %%
def square_sum(K):
    f0 = 50.0
    amps = [4 / np.pi / k if k % 2 else 0.0 for k in range(1, K + 1)]
    y = synth.additive(f0, fs, int(fs / f0), amps)
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    ax.plot(np.arange(len(y)) / fs * 1e3, y, lw=0.9)
    ax.axhline(1, color="0.6", ls="--")
    ax.set_xlabel("Time [ms]")
    ax.set_title(f"{(K + 1) // 2} odd harmonics, maximum {y.max():.3f}")


explore(square_sum, K=w.IntSlider(value=29, min=1, max=199, step=2))

# %% [markdown]
# ### Task 1
# Measure the overshoot at the step (Exercise 1). For a highest harmonic
# of $K = 9, 29, 99$, synthesize one period of a 50 Hz square wave with
# `synth.additive` (as in the cell above) and compute the overshoot as a
# fraction of the step height: the step is 2 high (from −1 to 1), so the
# overshoot is `(y.max() - 1) / 2`. Store the results in
# `overshoot = {9: ..., 29: ..., 99: ...}`.

# %%
overshoot = None  # TODO
### SOLUTION
overshoot = {}
for K in (9, 29, 99):
    amps = [4 / np.pi / k if k % 2 else 0.0 for k in range(1, K + 1)]
    y = synth.additive(50.0, fs, fs // 50, amps)
    overshoot[K] = (y.max() - 1) / 2
overshoot

# %%
check.task1(overshoot)

# %% [markdown]
# ## 2. Oscillator aliases and PolyBLEP
#
# The naive sawtooth $2p - 1$ has a step, and so infinitely many
# harmonics. Those above $f_s/2$ fold back into the band. Harmonic $k$
# lands at $|k f_0 - m f_s|$, where $m$ is the integer nearest to
# $k f_0 / f_s$. Compare the naive sawtooth (`saw-naive`) with PolyBLEP
# (`saw`) for E6 = 1318.5 Hz (Fig. 19.1); the aliases are easiest to see
# below the fundamental, where there is no harmonic at all.

# %%
panel("polyblep", wave="saw-naive", freq=1318.5, amp=0.3, duration=1.0)

# %% [markdown]
# ### Task 2
# Write a function `harmonic_alias(k, f0, fs)` that returns the frequency
# at which the $k$-th harmonic lands (Exercise 2).

# %%
def harmonic_alias(k, f0, fs):
    ...  # TODO
    ### SOLUTION
    return abs(k * f0 - round(k * f0 / fs) * fs)


# %%
check.task2(harmonic_alias)
print([harmonic_alias(k, 1318.5, fs) for k in range(30, 40)])

# %% [markdown]
# ### Task 3
# Compute the spectrum of 1 s of the naive sawtooth
# (`synth.saw_naive(synth.phase_ramp(f0, fs, fs))`) and of the PolyBLEP
# sawtooth (`synth.saw_polyblep(f0, fs, fs)`) for $f_0 = 1318.5$ Hz with
# the function `amplitude_spectrum(x, fs)`. Store the level of the
# strongest component between 20 Hz and 1200 Hz (below the fundamental and
# its main lobe, so aliases only) in dBFS in `level_naive` and
# `level_polyblep`.

# %%
f0 = 1318.5
level_naive = level_polyblep = None  # TODO
### SOLUTION
def alias_level(x):
    f, mag = amplitude_spectrum(x, fs)
    sel = (f > 20) & (f < 1200)
    return to_db(mag[sel].max())


level_naive = alias_level(synth.saw_naive(synth.phase_ramp(f0, fs, fs)))
level_polyblep = alias_level(synth.saw_polyblep(f0, fs, fs))
print(f"naive {level_naive:.1f} dBFS, PolyBLEP {level_polyblep:.1f} dBFS")

# %%
check.task3(level_naive, level_polyblep)

# %% [markdown]
# ## 3. Subtractive synthesis
#
# A sawtooth through a resonant lowpass SVF filter; the cutoff frequency
# follows the envelope exponentially,
# $f_c = f_{\min} (f_{\max}/f_{\min})^{e[n]}$ (Fig. 19.2). Change $Q$ and
# the range $f_{\min}$–$f_{\max}$ (Exercise 5).

# %%
def subtractive_demo(q, f_min, f_max):
    n = int(1.6 * fs)
    env = synth.adsr(n, fs, attack=0.2, decay=0.5, sustain=0.35, release=0.4, note_off=1.0)
    y = 0.5 * synth.subtractive(110.0, fs, n, env, f_min, f_max, q)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.specgram(y, NFFT=2048, Fs=fs, noverlap=1536, cmap="magma", vmin=-120)
    ax.plot(np.arange(n) / fs, f_min * (f_max / f_min) ** env, "w--", lw=1)
    ax.set_ylim(0, 6000)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    return y


explore(subtractive_demo,
        q=w.FloatSlider(value=3, min=0.5, max=10, step=0.1),
        f_min=w.FloatLogSlider(value=150, base=10, min=1.5, max=3),
        f_max=w.FloatLogSlider(value=5000, base=10, min=3, max=4.2))

# %% [markdown]
# ## 4. FM synthesis
#
# $y = \sin(2\pi f_n t + I \sin(2\pi f_m t))$: the sidebands lie every
# $f_m$ around the carrier $f_n$, and their amplitudes are $|J_k(I)|$
# (Bessel functions). Carson's rule estimates the bandwidth:
# $\approx 2(I + 1) f_m$. Compare `ratio=1.4` (a bell) with `ratio=1`
# (a wind instrument).

# %%
panel("fm", freq=220.0, ratio=1.4, index=5.0, sustain=0.0, decay=1.5, duration=3.0)

# %% [markdown]
# ### Task 4
# Use Carson's rule to compute the bandwidth of an FM sound with
# $f_n = 220$ Hz, a ratio $f_m/f_n = 1.4$ and an index of 5 (Exercise 3);
# store it in `bandwidth`. Then synthesize 1 s of an FM signal with
# $f_n = 2$ kHz, $f_m = 200$ Hz, $I = 2$
# (`synth.fm(2000, 200, 2.0, fs, fs)`), compute `amplitude_spectrum` and
# read the amplitudes of the sidebands $f_n + k f_m$ for $k = 0, \dots, 4$
# (with 1 s of signal, the bin at $f$ Hz has index $f$). Store them in the
# dictionary `amplitudes` and compare with `scipy.special.jv(k, 2)`.

# %%
bandwidth = amplitudes = None  # TODO
### SOLUTION
bandwidth = 2 * (5 + 1) * 1.4 * 220
f, mag = amplitude_spectrum(synth.fm(2000, 200, 2.0, fs, fs), fs)
amplitudes = {k: mag[2000 + 200 * k] for k in range(5)}
print(bandwidth, amplitudes)

# %%
check.task4(bandwidth, amplitudes)

# %% [markdown]
# ## 5. The Karplus–Strong string
#
# Noise circulates in a delay loop, and averaging two samples damps the
# high harmonics: a harmonic at $f$ loses a factor of
# $\rho\,|\cos(\pi f/f_s)|$ on every pass. The averaging delays by half a
# sample, so the period of the loop is $N + \tfrac12$; an allpass filter
# supplies the missing fraction.

# %%
panel("karplus-strong", freq=196.0, duration=3.0)

# %% [markdown]
# ### Task 5
# An 880 Hz string at 48 kHz, $\rho = 0.996$ (Exercise 4). The listing
# `karplus_strong` takes $N = \lfloor f_s/f - 0.6 \rfloor = 53$.
# Compute the frequency the loop would give **without** the allpass filter
# with this $N$ and with the best integer $N = 54$ (period $N + \tfrac12$);
# store them in `frequencies = {"no_filter": ..., "best_N": ...}`.
# Then compute the time to decay by 60 dB for the fundamental and the
# fifth harmonic: in $t$ seconds the signal goes around the loop $f t$
# times, so $T_{60} = 3 / (-f \log_{10} g)$, where
# $g = \rho|\cos(\pi h f / f_s)|$ for harmonic $h$. Store them in
# `t60 = {1: ..., 5: ...}`.

# %%
frequencies = t60 = None  # TODO
### SOLUTION
frequencies = {"no_filter": fs / 53.5, "best_N": fs / 54.5}
t60 = {}
for h in (1, 5):
    g = 0.996 * abs(np.cos(np.pi * h * 880 / fs))
    t60[h] = 3 / (-880 * np.log10(g))
frequencies, t60

# %%
check.task5(frequencies, t60)
s = create("karplus-strong", fs, freq=880.0).generate(2.0)
print("measured pitch of the string with the filter:",
      round(create("pitch", fs, fmax=2000.0).analyze(s)["median_hz"], 2), "Hz")

# %% [markdown]
# ## 6. A live envelope
#
# An instrument played live computes its envelope in blocks, as a state
# machine (`ADSREnvelope`). The level of a stage is computed from the
# sample number $p$ within the stage, not by summing increments; this is
# why the result does not depend on the block size. The method
# `_levels(p)` gets an array of sample numbers and returns the levels for
# the current stage (`self.stage`); `self.start` is the level at the start
# of the stage, and `self.n[self.stage]` the length of the stage in
# samples.
#
# ### Task 6
# Write a class `ExpEnvelope` whose release is exponential (Exercise 6):
# in the stage `"release"` the level should fall from `self.start` by
# 60 dB over the whole stage,
# $\text{level} = \text{start} \cdot 10^{-3 (p+1)/n}$. The book speaks of
# a time constant rather than a duration: here the `release` time is the
# time to fall by 60 dB, so the time constant (a fall by a factor of $e$)
# is $\tau = n / (3 \ln 10) \approx n / 6.9$ samples. Leave the other
# stages unchanged (`super()._levels(p)`). The check compares envelopes
# computed in blocks of 7, 64 and 1000 samples.

# %%
class ExpEnvelope(synth.ADSREnvelope):
    def _levels(self, p):
        ...  # TODO
        ### SOLUTION
        if self.stage == "release":
            return self.start * 10 ** (-3 * (p + 1) / self.n["release"])
        return super()._levels(p)


# %%
check.task6(ExpEnvelope)
env = ExpEnvelope(fs, attack=0.01, decay=0.05, sustain=0.6, release=0.2)
env.note_on()
on = env.render(int(0.15 * fs))
env.note_off()
y = np.concatenate([on, env.render(int(0.3 * fs))])
plt.figure(figsize=(8, 2.5), layout="constrained")
plt.plot(np.arange(len(y)) / fs, y)
plt.xlabel("Time [s]")
plt.title("ADSR with an exponential release")
plt.show()

# %% [markdown]
# ## 7. Polyphony
#
# The `polysynth` plug-in has a pool of voices (a PolyBLEP oscillator and
# an envelope per voice); when all of them are busy, it steals the oldest.
# Change the number of voices and the notes (`+` joins notes played
# together).

# %%
panel("polysynth", notes="C4 E4 G4 C5+E5 G4+B4+D5", voices=4, duration=3.0)

# %% [markdown]
# ## Summary
#
# - Additive synthesis gives full control over the harmonics; the Gibbs
#   overshoot (about 9% of the step) remains for any number of harmonics.
# - A naive oscillator aliases; PolyBLEP smooths the step with two pieces
#   of a parabola and lowers the aliases by several tens of dB.
# - In subtractive synthesis the timbre comes alive when the cutoff
#   frequency follows an envelope (exponentially, because hearing judges
#   pitch logarithmically).
# - FM: sidebands every $f_m$ with amplitudes $|J_k(I)|$, bandwidth
#   $\approx 2(I+1)f_m$; the ratio $f_m:f_n$ decides the pitch.
# - The Karplus–Strong string needs a fractional delay, or it is out of
#   tune; the high harmonics decay faster.
# - An envelope computed from the sample number does not depend on how it
#   is split into blocks.
