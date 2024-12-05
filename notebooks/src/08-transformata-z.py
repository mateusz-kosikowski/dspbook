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
# # Zajęcia 8. Transformata Z
#
# **Cel zajęć.** Odczytać charakterystykę filtru z położenia zer
# i biegunów, zaprojektować rezonator, policzyć opóźnienie grupowe
# i przesunąć szum kwantyzacji tam, gdzie mniej przeszkadza.
#
# **W książce:** rozdział 8 (definicja i obszar zbieżności, transmitancja,
# zera i bieguny, rezonator, stabilność, opóźnienie grupowe, kształtowanie
# szumu kwantyzacji).
#
# Zadania oznaczone **TODO** uzupełniasz sam; komórka pod zadaniem sprawdza
# wynik.

# %%
# W Google Colab ta komórka instaluje pakiet dspbook; na komputerze nic nie robi.
import sys

if "google.colab" in sys.modules:
    import subprocess

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "dspbook @ git+https://github.com/mateusz-kosikowski/dspbook"], check=True)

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
# ## 1. Zera, bieguny i charakterystyka
#
# Transmitancja filtru to iloraz wielomianów zmiennej $z^{-1}$:
#
# $$H(z) = \frac{B(z)}{A(z)} = b_0\,
# \frac{\prod_k (1 - z_k z^{-1})}{\prod_k (1 - p_k z^{-1})}.$$
#
# Na okręgu jednostkowym $|H|$ to iloczyn odległości punktu $e^{j\omega}$
# od zer podzielony przez iloczyn odległości od biegunów. Przesuwaj parę
# biegunów $r e^{\pm j\theta}$ i parę zer na okręgu:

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
# ### Zadanie 1
# Wyznacz zera i bieguny transmitancji
#
# $$H(z) = \frac{1 - z^{-2}}{1 - 0{,}9z^{-1} + 0{,}81z^{-2}}$$
#
# (ćwiczenie 1): najpierw na kartce, potem zapisz je w listach `zera`
# i `bieguny`. Gdzie leży szczyt charakterystyki? Zapisz jego
# częstotliwość jako ułamek $f_s$ w `szczyt` (np. `0.25` dla $f_s/4$) —
# odczytaj ją z wykresu `freq_response(b, a, 2**16, 1.0)` lub oszacuj
# z kąta biegunów.

# %%
b, a = [1.0, 0.0, -1.0], [1.0, -0.9, 0.81]
zera = bieguny = szczyt = None  # TODO
### ROZWIĄZANIE
zera, bieguny = zeros_poles(b, a)
f, H = freq_response(b, a, 2**16, 1.0)
szczyt = f[np.argmax(np.abs(H))]
print("zera:", zera, " bieguny:", bieguny, " |p| =", np.abs(bieguny),
      " kąt/π =", np.angle(bieguny) / np.pi)

# %%
check.task1(zera, bieguny, szczyt)
plot_zplane(b, a)
plt.show()

# %% [markdown]
# ### Zadanie 2
# Średnia ruchoma z $M$ próbek spełnia
# $y[n] = y[n-1] + \bigl(x[n] - x[n-M]\bigr)/M$ (ćwiczenie 2). Jej
# transmitancja $\frac{1}{M}\frac{1 - z^{-M}}{1 - z^{-1}}$ ma biegun w $z = 1$,
# który skraca się z jednym z zer. Napisz `srednia_rekurencyjna(x, M)`
# liczącą średnią tą rekurencją (próbki sprzed początku sygnału są zerami).

# %%
def srednia_rekurencyjna(x, M):
    ...  # TODO
    ### ROZWIĄZANIE
    y = np.zeros(len(x))
    acc = 0.0
    for n in range(len(x)):
        acc += (x[n] - (x[n - M] if n >= M else 0.0)) / M
        y[n] = acc
    return y


# %%
check.task2(srednia_rekurencyjna)

# %% [markdown]
# *Pytanie:* dlaczego mimo skrócenia bieguna z zerem taka realizacja może
# w arytmetyce zmiennoprzecinkowej powoli „dryfować”? Sprawdź: policz
# średnią z $M = 32$ dla 200 000 próbek szumu w `np.float32` i porównaj
# z `np.convolve`.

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
plt.ylabel("|błąd|")
plt.title("rekurencyjna średnia ruchoma w float32: błąd narasta")
plt.show()

# %% [markdown]
# ## 2. Rezonator
#
# Para biegunów $r e^{\pm j\theta}$ daje rezonator o szerokości pasma
#
# $$B_w \approx \frac{(1 - r)\, f_s}{\pi}.$$
#
# ### Zadanie 3
# Dobierz $r$ rezonatora 440 Hz o szerokości pasma 20 Hz przy
# $f_s = 48$ kHz (ćwiczenie 3) i zapisz w `r`. Potem zmierz szerokość pasma
# −3 dB charakterystyki $1/A(e^{j\omega})$ (`freq_response([1], a, 2**20, fs)`;
# pasmo to zakres częstotliwości, w którym $|H|$ jest nie mniejsze niż
# maksimum podzielone przez $\sqrt2$) i zapisz w `pasmo`.

# %%
r = pasmo = None  # TODO
### ROZWIĄZANIE
r = 1 - np.pi * 20 / fs
th = 2 * np.pi * 440 / fs
a = [1.0, -2 * r * np.cos(th), r * r]
f, H = freq_response([1.0], a, 2**20, fs)
mag = np.abs(H)
band = f[mag >= mag.max() / np.sqrt(2)]
pasmo = band.max() - band.min()
print(f"r = {r:.6f}, pasmo = {pasmo:.2f} Hz")

# %%
check.task3(r, pasmo)

# %% [markdown]
# Biegun blisko okręgu oznacza długą, wolno gasnącą odpowiedź: po $n$
# próbkach maleje jak $r^n$. Posłuchaj odpowiedzi impulsowej rezonatora:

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
    plt.xlabel("Czas [s]")
    plt.title(f"r = {r:.4f}: odpowiedź spada do 0,1 % po {np.log(0.001) / np.log(r) / fs:.2f} s")
    return h


explore(ring, f0=w.FloatLogSlider(value=440, base=10, min=2, max=4),
        r=w.FloatSlider(value=0.999, min=0.9, max=0.9999, step=0.0001, readout_format=".4f"))

# %% [markdown]
# ## 3. Opóźnienie grupowe
#
# Opóźnienie grupowe $\tau_g = -\mathrm{d}\varphi/\mathrm{d}\omega$ liczymy
# wzorem dokładnym. Dla wielomianu $C(e^{j\omega}) = \sum_k c_k e^{-j\omega k}$
#
# $$\tau_C(\omega) = \operatorname{Re}
# \frac{\sum_k k\,c_k\,e^{-j\omega k}}{\sum_k c_k\,e^{-j\omega k}},
# \qquad \tau_g = \tau_B - \tau_A.$$
#
# ### Zadanie 4
# Napisz `tau_poly(c, w)`: opóźnienie grupowe wielomianu o współczynnikach
# `c` w częstotliwościach `w` (tablica, radiany na próbkę). Potem policz
# opóźnienie filtru $h = [1, 2, 1]$ (ćwiczenie 4) i porównaj z wykresem.

# %%
def tau_poly(c, w):
    ...  # TODO
    ### ROZWIĄZANIE
    k = np.arange(len(c))
    E = np.exp(-1j * np.outer(w, k))
    return np.real((E @ (k * np.asarray(c))) / (E @ np.asarray(c)))


# %%
check.task4(tau_poly)
wgrid = np.pi * np.arange(512) / 512
print("opóźnienie [1, 2, 1]:", np.round(tau_poly(np.array([1.0, 2.0, 1.0]), wgrid[:5]), 6), "…")

# %% [markdown]
# Filtr FIR o liniowej fazie opóźnia wszystko jednakowo; Butterworth
# opóźnia mniej, ale nierówno (rys. 8.2):

# %%
from dspbook.dsp import fir, iir

h_fir = fir.sinc_lowpass(101, 1000.0, fs)
bb, aa = iir.butterworth(4, 1000.0, fs)
f, tau = group_delay(bb, aa, 4096, fs)
plt.figure(figsize=(7, 3), layout="constrained")
plt.plot(f, 1e3 * tau / fs, label="Butterworth 4. rzędu")
f, tau_f = group_delay(h_fir, (1.0,), 4096, fs)
plt.plot(f, 1e3 * tau_f / fs, label="FIR, 101 współczynników")
plt.xlim(0, 1500)
plt.xlabel("Częstotliwość [Hz]")
plt.ylabel("opóźnienie grupowe [ms]")
plt.legend()
plt.show()

# %% [markdown]
# ## 4. Kształtowanie szumu kwantyzacji
#
# Pętla $v[n] = x[n] - \sum h_k e[n-k]$, $y[n] = Q(v[n])$ przepuszcza sygnał
# bez zmian, a błąd filtruje przez $\mathrm{NTF}(z) = 1 - \sum h_k z^{-k}$.
# Dla $h = (1)$: $|\mathrm{NTF}| = 2|\sin(\omega/2)|$ — zero przy 0 Hz,
# +6 dB przy $f_s/2$. Posłuchaj (ćwiczenie 5): który plik brzmi ciszej?

# %%
panel("quantizer", "sine-440", bits=8, noise_shaping=True)

# %% [markdown]
# ### Zadanie 5
# Dla sinusoidy `x` (997 Hz, amplituda 0,5, 2 s) policz błąd kwantyzacji
# do 8 bitów bez kształtowania (`quantize(x, 8) - x`) i z kształtowaniem
# (`noise_shaped_quantize(x, 8, (1.0,))[0] - x`). Z widm mocy błędów
# (`np.abs(np.fft.rfft(e))**2`) policz w dB:
# - `zmiana_calkowita` — o ile zmienia się całkowita moc szumu,
# - `zmiana_dol` — o ile zmienia się moc szumu poniżej 2 kHz
#   (częstotliwości prążków: `np.fft.rfftfreq(len(x), 1 / fs)`).

# %%
x = check.shaping_signal(fs)
zmiana_calkowita = zmiana_dol = None  # TODO
### ROZWIĄZANIE
e0 = quantize(x, 8) - x
e1 = noise_shaped_quantize(x, 8, (1.0,))[0] - x
P0, P1 = np.abs(np.fft.rfft(e0)) ** 2, np.abs(np.fft.rfft(e1)) ** 2
low = np.fft.rfftfreq(len(x), 1 / fs) < 2000
zmiana_calkowita = 10 * np.log10(P1.sum() / P0.sum())
zmiana_dol = 10 * np.log10(P1[low].sum() / P0[low].sum())
print(f"całkowita: {zmiana_calkowita:+.2f} dB, poniżej 2 kHz: {zmiana_dol:+.2f} dB")

# %%
check.task5(zmiana_calkowita, zmiana_dol)
ax = plot_spectrum(quantize(x, 8) - x, fs, label="bez kształtowania")
plot_spectrum(noise_shaped_quantize(x, 8, (1.0,))[0] - x, fs, ax=ax, label="NTF = 1 − z⁻¹")
ax.set_ylim(-110, -50)
plt.show()

# %% [markdown]
# ## Podsumowanie
#
# - Transmitancja $H(z) = B(z)/A(z)$; na okręgu jednostkowym to
#   charakterystyka częstotliwościowa.
# - Zero na okręgu zeruje charakterystykę, biegun blisko okręgu daje
#   rezonans o szerokości ok. $(1-r) f_s/\pi$ i długi ogon odpowiedzi.
# - Filtr przyczynowy jest stabilny, gdy wszystkie bieguny leżą wewnątrz
#   okręgu jednostkowego.
# - Opóźnienie grupowe liczymy wzorem dokładnym; liniowa faza oznacza stałe
#   opóźnienie.
# - Kształtowanie szumu nie zmniejsza jego mocy, tylko ją przesuwa
#   w częstotliwości.
