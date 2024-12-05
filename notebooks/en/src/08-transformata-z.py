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
# # Lesson 8. The z-transform
#
# **Goal.** Read a filter's frequency response from the positions of its
# zeros and poles, design a resonator, compute the group delay, and move
# the quantization noise to where it disturbs less.
#
# **In the book:** Chapter 8 (definition and region of convergence,
# transfer function, zeros and poles, the resonator, stability, group
# delay, quantization noise shaping).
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

from dspbook.dsp.iir import difference_equation
from dspbook.dsp.quantization import noise_shaped_quantize, quantize
from dspbook.dsp.response import freq_response, group_delay, zeros_poles
from dspbook.notebook import explore, panel, plot_response, plot_spectrum, plot_zplane
from dspbook.notebook.checks import lesson08 as check

fs = 48000

# %% [markdown]
# ## 1. Zeros, poles, and the frequency response
#
# The transfer function of a filter is a ratio of polynomials in $z^{-1}$:
#
# $$H(z) = \frac{B(z)}{A(z)} = b_0\,
# \frac{\prod_k (1 - z_k z^{-1})}{\prod_k (1 - p_k z^{-1})}.$$
#
# On the unit circle, $|H|$ is the product of the distances from the point
# $e^{j\omega}$ to the zeros divided by the product of the distances to the
# poles. Move the pole pair $r e^{\pm j\theta}$ and the zero pair on the
# circle:

# %%
def geometry(r, theta_hz, zero_hz):
    th = 2 * np.pi * theta_hz / fs
    ph = 2 * np.pi * zero_hz / fs
    b = np.real(np.poly([np.exp(1j * ph), np.exp(-1j * ph)]))
    a = np.real(np.poly([r * np.exp(1j * th), r * np.exp(-1j * th)]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 2]})
    plot_zplane(b, a, ax=a1)
    plot_response(b, a, fs, ax=a2, ylim=(-60, 40))


explore(geometry, r=w.FloatSlider(value=0.95, min=0, max=0.999, step=0.001, readout_format=".3f"),
        theta_hz=w.FloatSlider(value=15000, min=0, max=24000, step=100),
        zero_hz=w.FloatSlider(value=6000, min=0, max=24000, step=100))

# %% [markdown]
# ### Exercise 1
# Find the zeros and poles of the transfer function
#
# $$H(z) = \frac{1 - z^{-2}}{1 - 0.9z^{-1} + 0.81z^{-2}}$$
#
# (Exercise 1): first on paper, then store them in the lists `zeros` and
# `poles`. Where does the peak of the frequency response lie? Store its
# frequency as a fraction of $f_s$ in `peak` (e.g. `0.25` for $f_s/4$):
# read it from the plot of `freq_response(b, a, 2**16, 1.0)` or estimate it
# from the angle of the poles.

# %%
b, a = [1.0, 0.0, -1.0], [1.0, -0.9, 0.81]
zeros = poles = peak = None  # TODO
### SOLUTION
zeros, poles = zeros_poles(b, a)
f, H = freq_response(b, a, 2**16, 1.0)
peak = f[np.argmax(np.abs(H))]
print("zeros:", zeros, " poles:", poles, " |p| =", np.abs(poles),
      " angle/π =", np.angle(poles) / np.pi)

# %%
check.task1(zeros, poles, peak)
plot_zplane(b, a)
plt.show()

# %% [markdown]
# ### Exercise 2
# A moving average of $M$ samples satisfies
# $y[n] = y[n-1] + \bigl(x[n] - x[n-M]\bigr)/M$ (Exercise 2). Its transfer
# function $\frac{1}{M}\frac{1 - z^{-M}}{1 - z^{-1}}$ has a pole at $z = 1$
# that cancels one of the zeros. Write `recursive_average(x, M)`, which
# computes the average with this recursion (samples before the start of
# the signal are zeros).

# %%
def recursive_average(x, M):
    ...  # TODO
    ### SOLUTION
    y = np.zeros(len(x))
    acc = 0.0
    for n in range(len(x)):
        acc += (x[n] - (x[n - M] if n >= M else 0.0)) / M
        y[n] = acc
    return y


# %%
check.task2(recursive_average)

# %% [markdown]
# *Question:* why can such an implementation slowly "drift" in
# floating-point arithmetic, even though the pole cancels the zero? Check
# it: compute the average with $M = 32$ for 200,000 samples of noise in
# `np.float32` and compare with `np.convolve`.

# %%
x32 = np.random.default_rng(0).standard_normal(200_000).astype(np.float32)
M = 32
acc = np.float32(0)
y = np.empty_like(x32)
for n in range(len(x32)):
    acc += (x32[n] - (x32[n - M] if n >= M else np.float32(0))) / np.float32(M)
    y[n] = acc
ref = np.convolve(x32.astype(float), np.ones(M) / M)[:len(x32)]
plt.figure(figsize=(8, 2.8), layout="constrained")
plt.plot(np.abs(y - ref))
plt.xlabel("n")
plt.ylabel("|error|")
plt.title("recursive moving average in float32: the error grows")
plt.show()

# %% [markdown]
# ## 2. The resonator
#
# A pole pair $r e^{\pm j\theta}$ gives a resonator with bandwidth
#
# $$B_w \approx \frac{(1 - r)\, f_s}{\pi}.$$
#
# ### Exercise 3
# Choose $r$ for a 440 Hz resonator with a bandwidth of 20 Hz at
# $f_s = 48$ kHz (Exercise 3) and store it in `r`. Then measure the −3 dB
# bandwidth of the response $1/A(e^{j\omega})$
# (`freq_response([1], a, 2**20, fs)`; the band is the range of frequencies
# in which $|H|$ is no less than the maximum divided by $\sqrt2$) and store
# it in `bandwidth`.

# %%
r = bandwidth = None  # TODO
### SOLUTION
r = 1 - np.pi * 20 / fs
th = 2 * np.pi * 440 / fs
a = [1.0, -2 * r * np.cos(th), r * r]
f, H = freq_response([1.0], a, 2**20, fs)
mag = np.abs(H)
band = f[mag >= mag.max() / np.sqrt(2)]
bandwidth = band.max() - band.min()
print(f"r = {r:.6f}, bandwidth = {bandwidth:.2f} Hz")

# %%
check.task3(r, bandwidth)

# %% [markdown]
# A pole close to the circle means a long, slowly decaying response: after
# $n$ samples it falls as $r^n$. Listen to the impulse response of the
# resonator:

# %%
def ring(f0, r):
    th = 2 * np.pi * f0 / fs
    a = [1.0, -2 * r * np.cos(th), r * r]
    x = np.zeros(fs)
    x[0] = 1.0
    h = difference_equation(x, [1 - r], a)
    h = 0.5 * h / np.max(np.abs(h))
    plt.figure(figsize=(8, 2.5), layout="constrained")
    plt.plot(np.arange(fs) / fs, h, lw=0.6)
    plt.xlabel("Time [s]")
    plt.title(f"r = {r:.4f}: the response falls to 0.1% after {np.log(0.001) / np.log(r) / fs:.2f} s")
    return h


explore(ring, f0=w.FloatLogSlider(value=440, base=10, min=2, max=4),
        r=w.FloatSlider(value=0.999, min=0.9, max=0.9999, step=0.0001, readout_format=".4f"))

# %% [markdown]
# ## 3. Group delay
#
# We compute the group delay $\tau_g = -\mathrm{d}\varphi/\mathrm{d}\omega$
# with an exact formula. For a polynomial
# $C(e^{j\omega}) = \sum_k c_k e^{-j\omega k}$
#
# $$\tau_C(\omega) = \operatorname{Re}
# \frac{\sum_k k\,c_k\,e^{-j\omega k}}{\sum_k c_k\,e^{-j\omega k}},
# \qquad \tau_g = \tau_B - \tau_A.$$
#
# ### Exercise 4
# Write `tau_poly(c, w)`: the group delay of the polynomial with
# coefficients `c` at the frequencies `w` (an array, in radians per
# sample). Then compute the delay of the filter $h = [1, 2, 1]$
# (Exercise 4) and compare with the plot.

# %%
def tau_poly(c, w):
    ...  # TODO
    ### SOLUTION
    k = np.arange(len(c))
    E = np.exp(-1j * np.outer(w, k))
    return np.real((E @ (k * np.asarray(c))) / (E @ np.asarray(c)))


# %%
check.task4(tau_poly)
wgrid = np.pi * np.arange(512) / 512
print("delay of [1, 2, 1]:", np.round(tau_poly(np.array([1.0, 2.0, 1.0]), wgrid[:5]), 6), "…")

# %% [markdown]
# A linear-phase FIR filter delays everything equally; a Butterworth filter
# delays less, but unevenly (Figure 8.2):

# %%
from dspbook.dsp import fir, iir

h_fir = fir.sinc_lowpass(101, 1000.0, fs)
bb, aa = iir.butterworth(4, 1000.0, fs)
f, tau = group_delay(bb, aa, 4096, fs)
plt.figure(figsize=(7, 3), layout="constrained")
plt.plot(f, 1e3 * tau / fs, label="4th-order Butterworth")
f, tau_f = group_delay(h_fir, (1.0,), 4096, fs)
plt.plot(f, 1e3 * tau_f / fs, label="FIR, 101 coefficients")
plt.xlim(0, 1500)
plt.xlabel("Frequency [Hz]")
plt.ylabel("group delay [ms]")
plt.legend()
plt.show()

# %% [markdown]
# ## 4. Quantization noise shaping
#
# The loop $v[n] = x[n] - \sum h_k e[n-k]$, $y[n] = Q(v[n])$ passes the
# signal unchanged and filters the error through
# $\mathrm{NTF}(z) = 1 - \sum h_k z^{-k}$. For $h = (1)$:
# $|\mathrm{NTF}| = 2|\sin(\omega/2)|$, a zero at 0 Hz and +6 dB at
# $f_s/2$. Listen (Exercise 5): which file sounds quieter?

# %%
panel("quantizer", "sine-440", bits=8, noise_shaping=True)

# %% [markdown]
# ### Exercise 5
# For the sinusoid `x` (997 Hz, amplitude 0.5, 2 s), compute the error of
# quantizing to 8 bits without shaping (`quantize(x, 8) - x`) and with
# shaping (`noise_shaped_quantize(x, 8, (1.0,))[0] - x`). From the power
# spectra of the errors (`np.abs(np.fft.rfft(e))**2`), compute in dB:
# - `total_change`: how much the total noise power changes;
# - `low_change`: how much the noise power below 2 kHz changes
#   (the bin frequencies: `np.fft.rfftfreq(len(x), 1 / fs)`).

# %%
x = check.shaping_signal(fs)
total_change = low_change = None  # TODO
### SOLUTION
e0 = quantize(x, 8) - x
e1 = noise_shaped_quantize(x, 8, (1.0,))[0] - x
P0, P1 = np.abs(np.fft.rfft(e0)) ** 2, np.abs(np.fft.rfft(e1)) ** 2
low = np.fft.rfftfreq(len(x), 1 / fs) < 2000
total_change = 10 * np.log10(P1.sum() / P0.sum())
low_change = 10 * np.log10(P1[low].sum() / P0[low].sum())
print(f"total: {total_change:+.2f} dB, below 2 kHz: {low_change:+.2f} dB")

# %%
check.task5(total_change, low_change)
ax = plot_spectrum(quantize(x, 8) - x, fs, label="without shaping")
plot_spectrum(noise_shaped_quantize(x, 8, (1.0,))[0] - x, fs, ax=ax, label="NTF = 1 − z⁻¹")
ax.set_ylim(-110, -50)
plt.show()

# %% [markdown]
# ## Summary
#
# - The transfer function is $H(z) = B(z)/A(z)$; on the unit circle it is
#   the frequency response.
# - A zero on the circle nulls the response; a pole close to the circle
#   gives a resonance about $(1-r) f_s/\pi$ wide and a long tail in the
#   response.
# - A causal filter is stable when all its poles lie inside the unit
#   circle.
# - We compute the group delay with an exact formula; linear phase means a
#   constant delay.
# - Noise shaping does not reduce the noise power; it only moves it in
#   frequency.
