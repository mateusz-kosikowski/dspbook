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
# # Lesson 1. Sound and its digital representation
#
# **Goal.** Get comfortable with decibels, peak and RMS levels, pitch and
# timbre, and finally see how samples are laid out in memory and in a file.
#
# **In the book:** Chapter 1 (the acoustic wave and decibels, energy and
# power, loudness, pitch and timbre, the spectrum as a measuring tool,
# samples in memory and in files).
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
import os
import tempfile

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import Signal, create, write_wav
from dspbook.dsp.generators import note_to_hz
from dspbook.dsp.pcm import float_to_int, int_to_float, interleave, deinterleave
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, panel, play, plot_signal, plot_spectrum
from dspbook.notebook.checks import lesson01 as check

fs = 48000

# %% [markdown]
# ## 1. Decibels
#
# The ear judges changes in loudness proportionally, so we give levels on
# a logarithmic scale:
#
# $$L = 10 \log_{10} \frac{P}{P_0} = 20 \log_{10} \frac{A}{A_0}\ \text{dB}.$$
#
# Doubling the amplitude is +6.02 dB, doubling the power +3.01 dB. In the
# digital world the reference is full scale (dBFS).
#
# ### Task 1
# Write a function `amp_to_db(r)` that converts an amplitude ratio to
# decibels (Exercise 1). Also compute which amplitude ratio gives −1 dB
# (`amplitude_ratio_minus_1db`) and which power ratio gives +3 dB
# (`power_ratio_plus_3db`).

# %%
def amp_to_db(r):
    ...  # TODO
    ### SOLUTION
    return 20 * np.log10(r)


# %%
amplitude_ratio_minus_1db = None  # TODO
power_ratio_plus_3db = None  # TODO
### SOLUTION
amplitude_ratio_minus_1db = 10 ** (-1 / 20)
power_ratio_plus_3db = 10 ** (3 / 10)

# %%
check.task1(amp_to_db, amplitude_ratio_minus_1db, power_ratio_plus_3db)
for r in (0.5, 0.1, 1 / 3):
    print(f"{r:.3f} → {amp_to_db(r):.2f} dB")

# %% [markdown]
# Two identical signals in phase give twice the amplitude (+6 dB); two
# independent noises give twice the power (+3 dB). Listen and measure: the
# second signal is either the same sine wave shifted in phase or a second,
# independent noise.

# %%
def total(kind, phase_deg):
    t = np.arange(fs) / fs
    rng = np.random.default_rng(1)
    if kind == "sines":
        a = 0.25 * np.sin(2 * np.pi * 440 * t)
        b = 0.25 * np.sin(2 * np.pi * 440 * t + np.radians(phase_deg))
    else:
        a = 0.1 * rng.standard_normal(fs)
        b = 0.1 * rng.standard_normal(fs)
    rms = lambda x: 20 * np.log10(np.sqrt(np.mean(x**2)))
    plot_signal(a + b, fs, length=0.01)
    plt.title(f"RMS level: one signal {rms(a):.2f} dBFS, sum {rms(a + b):.2f} dBFS "
              f"(difference {rms(a + b) - rms(a):+.2f} dB)")
    return a + b


explore(total, kind=w.Dropdown(options=["sines", "noises"], value="sines"),
        phase_deg=w.FloatSlider(value=0, min=0, max=180, step=5))

# %% [markdown]
# ## 2. Peak level, RMS level and crest factor
#
# Power $P = \frac1N\sum x^2[n]$, RMS value $x_\text{RMS} = \sqrt{P}$.
# The peak level comes from the largest absolute sample value, the RMS
# level from $x_\text{RMS}$; their difference in dB is the crest factor.
#
# ### Task 2
# Write a function `levels(x)` that returns a triple: the peak level in
# dBFS, the RMS level in dBFS and the crest factor in dB (Exercise 2). The
# check compares it with the `levels` analyzer for a sine wave, a square
# wave and white noise.
#
# *Question:* why is the crest factor 3.01 dB for a sine wave and 0 dB for
# a square wave?

# %%
def levels(x):
    ...  # TODO
    ### SOLUTION
    peak = 20 * np.log10(np.max(np.abs(x)))
    rms = 20 * np.log10(np.sqrt(np.mean(x**2)))
    return peak, rms, peak - rms


# %%
check.task2(levels)

# %% [markdown]
# The `levels` analyzer on sounds from the sample set. Compare the drums
# (a large crest factor) with the chord.

# %%
panel("levels", "drum-loop-120")

# %% [markdown]
# ## 3. Pitch and timbre
#
# The ear hears pitch in ratios: an octave is a doubling of frequency. In
# equal temperament, MIDI note $m$ has
#
# $$f = 440 \cdot 2^{(m - 69)/12}\ \text{Hz}.$$
#
# The distance between two frequencies in cents (hundredths of a semitone)
# is $1200 \log_2 (f_2/f_1)$.
#
# ### Task 3
# Write a function `note_hz(m)` using the formula above, and compute in
# `cents` how many cents higher the tuning A4 = 442 Hz is than 440 Hz
# (Exercise 3). Check your function for A0 ($m = 21$) and C8 ($m = 108$)
# against `note_to_hz("A0")`.

# %%
def note_hz(m):
    ...  # TODO
    ### SOLUTION
    return 440.0 * 2 ** ((m - 69) / 12)


# %%
cents = None  # TODO
### SOLUTION
cents = 1200 * np.log2(442 / 440)
print(f"A0 = {note_hz(21):.2f} Hz, C8 = {note_hz(108):.2f} Hz, 442/440 Hz = {cents:.2f} cents")

# %%
check.task3(note_hz, cents)

# %% [markdown]
# Timbre is set mainly by the amplitudes of the harmonics (Figure 1.2).
# Additive synthesis sums harmonics with amplitudes $1/k^{\text{slope}}$;
# change the slope and switch on odd harmonics only.

# %%
panel("additive", freq=220.0, harmonics=20, slope=2.0, duration=1.5)

# %% [markdown]
# ## 4. The spectrum as a measuring instrument
#
# In time, a chord looks like an irregular zigzag, but its spectrum shows
# its components at once (Figure 1.3).
#
# ### Task 4
# Generate 2 s of an A major chord (the `chord` plug-in,
# `notes="A3+C#4+E4"`) and measure its spectrum from one second of the
# signal, zero-padded to $8 f_s$
# (`amplitude_spectrum(x[:fs], fs, n_fft=8 * fs)`). Read off the
# frequencies of the three highest peaks (note: next to the maximum lie
# samples of the same peak, so look for local maxima or take the highest
# value near each note) and store them in the list `freqs`, and the peak
# height in `amplitude` (Exercise 5). Why is the amplitude what it is?

# %%
x = create("chord", fs, notes="A3+C#4+E4").generate(2.0).samples
freqs = None  # TODO
amplitude = None  # TODO
### SOLUTION
f, mag = amplitude_spectrum(x[:fs], fs, n_fft=8 * fs)
freqs = []
for note in ("A3", "C#4", "E4"):
    sel = np.abs(f - note_to_hz(note)) < 10
    freqs.append(f[sel][np.argmax(mag[sel])])
amplitude = mag.max()
print(freqs, amplitude)

# %%
check.task4(freqs, amplitude)
ax = plot_spectrum(x[:fs], fs)
ax.set_xlim(100, 2000)
plt.show()

# %% [markdown]
# ## 5. Samples in memory and in a file
#
# In a WAV file, samples are usually signed integers. A program divides
# them by $2^{N-1}$ when reading and multiplies by the same constant when
# writing, so reading and writing without processing is lossless. The
# channels alternate in the file (interleaving).

# %%
stereo = np.array([[0.1, -0.1], [0.2, -0.2], [0.3, -0.3]])   # (samples, channels)
stream = interleave(stereo)
print("interleaved:", stream)
print("back again:\n", deinterleave(stream, 2))

# %% [markdown]
# ### Task 5
# How many bytes of data do 2 s of a 48 kHz mono signal take in `int16`
# format, and how many in `float32`? Store them in the dictionary
# `data_size = {"int16": ..., "float32": ...}`. Then write a sine wave of
# that length with `write_wav(path, Signal(x, fs), subtype)` to a temporary
# file and store the file size (`os.path.getsize`) in the dictionary
# `file_size` with the same keys (Exercise 4). Where do the extra bytes
# come from?

# %%
x = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(2 * fs) / fs)
folder = tempfile.mkdtemp()
data_size = None  # TODO
file_size = None  # TODO
### SOLUTION
data_size = {"int16": 2 * fs * 2, "float32": 2 * fs * 4}
file_size = {}
for subtype in ("int16", "float32"):
    path = os.path.join(folder, f"s-{subtype}.wav")
    write_wav(path, Signal(x, fs), subtype)
    file_size[subtype] = os.path.getsize(path)
print(data_size, file_size)

# %%
check.task5(data_size, file_size)

# %% [markdown]
# ### Task 6
# Check that for all 65,536 `int16` values the composition
# `float_to_int(int_to_float(q))` returns `q`; store the result
# (`True`/`False`) in `roundtrip_ok` (Exercise 6). Then count how many
# values change if reading divides by 32,768 and writing multiplies by
# 32,767 (rounding, as `float_to_int` does); store it in `wrong`.

# %%
q = np.arange(-32768, 32768)
roundtrip_ok = None  # TODO
wrong = None  # TODO
### SOLUTION
roundtrip_ok = bool(np.array_equal(float_to_int(int_to_float(q)), q))
other_constant = np.clip(np.round(q / 32768 * 32767), -32768, 32767)
wrong = int(np.sum(other_constant != q))
print(roundtrip_ok, wrong)

# %%
check.task6(roundtrip_ok, wrong)

# %% [markdown]
# ## Summary
#
# - A decibel is a ratio: ×2 amplitude = +6.02 dB, ×2 power = +3.01 dB;
#   in digital audio the reference is full scale (dBFS).
# - The RMS level reflects loudness better; the peak level tells how much
#   room is left to full scale; their difference is the crest factor.
# - We hear pitch in ratios: $f = 440 \cdot 2^{(m-69)/12}$.
# - The spectrum shows the components of a sound that the waveform hides.
# - PCM reading and writing must use the same constant $2^{N-1}$.
