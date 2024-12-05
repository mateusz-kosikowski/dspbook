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
# # Zajęcia 10. Filtry IIR i korektory
#
# **Cel zajęć.** Poznać biquad i przepisy RBJ „na ucho” i na wykresie,
# zobaczyć bieguny i zera, sprawdzić, dlaczego filtr wysokiego rzędu
# składa się z sekcji drugiego rzędu, i zbudować korektor.
#
# **W książce:** rozdział 10 (biquad i jego postaci, przepisy RBJ,
# transformacja biliniowa, filtry Butterwortha, sekcje drugiego rzędu,
# korektor parametryczny).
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

from dspbook import create
from dspbook.dsp import iir
from dspbook.dsp.response import freq_response, sos_response
from dspbook.dsp.spectrum import to_db
from dspbook.notebook import explore, panel, plot_response, plot_zplane
from dspbook.notebook.checks import lesson10 as check

fs = 48000

# %% [markdown]
# ## 1. Biquad na ucho
#
# Biquad to filtr drugiego rzędu: dwa bieguny i dwa zera,
#
# $$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}.$$
#
# Przepisy RBJ podają jego współczynniki dla typowych filtrów. Posłuchaj
# pętli perkusyjnej przez filtr i zmieniaj rodzaj filtru, $f_0$, $Q$
# i wzmocnienie (dla `peak` i filtrów półkowych).

# %%
panel("biquad", "drum-loop-120", kind="lowpass", f0=800.0, q=2.0)

# %% [markdown]
# ## 2. Bieguny i zera
#
# Bieguny filtru dolnoprzepustowego RBJ mają promień
# $r = \sqrt{(1-\alpha)/(1+\alpha)}$, gdzie $\alpha = \sin\omega_0 / (2Q)$:
# im większe $Q$, tym bliżej okręgu leżą i tym ostrzejszy rezonans.

# %%
def poles(kind, f0, q):
    b, a = iir.rbj_biquad(kind, f0, fs, q, gain_db=6.0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 2]})
    plot_zplane(b, a, ax=a1)
    plot_response(b, a, fs, ax=a2, ylim=(-40, 30))
    r = np.abs(np.roots(a)).max()
    a2.set_title(f"promień biegunów r = {r:.4f}")


explore(poles,
        kind=w.Dropdown(options=["lowpass", "highpass", "bandpass", "notch", "peak"],
                        value="lowpass"),
        f0=w.FloatLogSlider(value=2000, base=10, min=np.log10(20), max=np.log10(20000)),
        q=w.FloatLogSlider(value=2, base=10, min=-1, max=np.log10(50)))

# %% [markdown]
# ### Zadanie 1
# Biquad jest stabilny, gdy jego bieguny leżą wewnątrz okręgu
# jednostkowego. Książka (wzór 10.2) wyprowadza z tego **trójkąt
# stabilności**: $|a_2| < 1$ i $|a_1| < 1 + a_2$. Napisz funkcję
# `stable_triangle(a1, a2)`, która zwraca `True` dla współczynników
# wewnątrz trójkąta. Sprawdzenie porówna ją z funkcją `iir.is_stable`
# (pierwiastki wielomianu) dla losowych $a_1, a_2$ (ćwiczenie 1).

# %%
def stable_triangle(a1, a2):
    ...  # TODO
    ### ROZWIĄZANIE
    return abs(a2) < 1 and abs(a1) < 1 + a2


# %%
check.task1(stable_triangle)
a1, a2 = np.meshgrid(np.linspace(-2.5, 2.5, 300), np.linspace(-1.5, 1.5, 200))
inside = np.vectorize(stable_triangle)(a1, a2)
plt.figure(figsize=(5, 3), layout="constrained")
plt.contourf(a1, a2, inside, levels=[0.5, 1.5], colors=["C0"], alpha=0.4)
plt.xlabel("$a_1$")
plt.ylabel("$a_2$")
plt.title("obszar stabilności biquada")
plt.show()

# %% [markdown]
# ### Zadanie 2
# Napisz sam przepis RBJ na filtr dolnoprzepustowy:
#
# $$\omega_0 = 2\pi f_0/f_s,\quad \alpha = \frac{\sin\omega_0}{2Q},\quad
# b = \frac{1-\cos\omega_0}{2}[1,\ 2,\ 1],\quad
# a = [1+\alpha,\ -2\cos\omega_0,\ 1-\alpha],$$
#
# a na końcu podziel wszystkie współczynniki przez $a_0 = 1 + \alpha$.
# Funkcja `my_lowpass(f0, fs, q)` ma zwracać parę tablic `(b, a)`.

# %%
def my_lowpass(f0, fs, q):
    ...  # TODO
    ### ROZWIĄZANIE
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    b = (1 - np.cos(w0)) / 2 * np.array([1.0, 2.0, 1.0])
    a = np.array([1 + alpha, -2 * np.cos(w0), 1 - alpha])
    return b / a[0], a / a[0]


# %%
check.task2(my_lowpass)

# %% [markdown]
# ### Zadanie 3
# Filtr szczytowy $+G$ i filtr $-G$ o tych samych $f_0$ i $Q$ znoszą się
# dokładnie, bo zamiana $A$ na $1/A$ zamienia licznik z mianownikiem
# (ćwiczenie 3). Sprawdź to numerycznie: dla $f_0 = 1$ kHz, $Q = 2$,
# $G = 9$ dB policz charakterystyki obu filtrów funkcją
# `freq_response(b, a, n=4096, sr=fs)`, pomnóż je i zapisz w
# `max_odchylenie` największy moduł wyniku w dB (`to_db`).

# %%
max_odchylenie = None  # TODO
### ROZWIĄZANIE
b1, a1 = iir.rbj_biquad("peak", 1000.0, fs, 2.0, 9.0)
b2, a2 = iir.rbj_biquad("peak", 1000.0, fs, 2.0, -9.0)
f, H1 = freq_response(b1, a1, 4096, fs)
f, H2 = freq_response(b2, a2, 4096, fs)
max_odchylenie = np.max(np.abs(to_db(H1 * H2)))
max_odchylenie

# %%
check.task3(max_odchylenie)

# %% [markdown]
# ## 3. Transformacja biliniowa
#
# Transformacja biliniowa ściska całą oś częstotliwości analogowych do
# $[0, f_s/2)$: $\Omega = 2 f_s \tan(\omega/2)$. Bez predystorsji
# częstotliwość graniczna filtru przesuwa się w dół.
#
# ### Zadanie 4
# Gdzie trafi częstotliwość graniczna 10 kHz filtru analogowego przeniesionego
# **bez** predystorsji przy $f_s = 48$ kHz i $f_s = 96$ kHz (ćwiczenie 2)?
# Policz ze wzoru, a potem sprawdź pomiarem: weź bieguny prototypu
# Butterwortha 2. rzędu (`iir.butterworth_prototype(2)`) przeskalowane
# przez $\omega_c = 2\pi \cdot 10$ kHz, przenieś je funkcją `iir.bilinear_zpk`
# ze wzmocnieniem $k = \omega_c^2$ (wtedy $|H| = 0$ dB przy 0 Hz; inaczej
# znormalizuj charakterystykę do jej wartości przy 0 Hz) i znajdź
# częstotliwość, przy której $|H|$ spada do −3,01 dB. Wyniki zapisz
# w `po_transformacji = {48000: ..., 96000: ...}`.

# %%
po_transformacji = None  # TODO
### ROZWIĄZANIE
po_transformacji = {}
for fs_ in (48000, 96000):
    wc = 2 * np.pi * 10000
    z, p, k = iir.bilinear_zpk([], wc * iir.butterworth_prototype(2), wc**2, fs_)
    b, a = iir.zpk_to_tf(z, p, k)
    f, H = freq_response(b, a, 2**16, fs_)
    po_transformacji[fs_] = f[np.argmin(np.abs(to_db(H) + 3.0103))]
    print(f"fs = {fs_}: wzór {fs_ / np.pi * np.arctan(np.pi * 10000 / fs_):.1f} Hz, "
          f"pomiar {po_transformacji[fs_]:.1f} Hz")

# %%
check.task4(po_transformacji)

# %% [markdown]
# ## 4. Sekcje drugiego rzędu
#
# Filtr Butterwortha 8. rzędu o częstotliwości 20 Hz przy 48 kHz ma bieguny
# stłoczone przy $z = 1$. Wymnożony do jednego wielomianu jest numerycznie
# niestabilny; ta sama transmitancja jako kaskada biquadów działa bez
# kłopotu.

# %%
b, a = iir.butterworth(8, 20.0, fs)
sos = iir.butterworth_sos(8, 20.0, fs)
print("największy moduł bieguna, jeden wielomian:", np.abs(np.roots(a)).max())
print("największy moduł bieguna, sekcje SOS:   ",
      max(np.abs(np.roots(s[3:])).max() for s in sos))
x = np.zeros(fs)
x[0] = 1.0
with np.errstate(all="ignore"):
    h_tf = iir.difference_equation(x, b, a)
h_sos = iir.sos_filter(x, sos)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
ax.plot(np.arange(fs) / fs, h_sos, label="SOS")
ax.plot(np.arange(fs) / fs, np.clip(h_tf, -1e-3, 1e-3), "--", label="wielomian (obcięty)")
ax.set_xlabel("Czas [s]")
ax.legend()
plt.show()

# %% [markdown]
# ### Zadanie 5
# Od jakiego rzędu filtr Butterwortha 20 Hz przy 48 kHz zapisany jako jeden
# wielomian (`iir.butterworth(N, 20.0, fs)`) ma bieguny poza okręgiem
# jednostkowym (ćwiczenie 5)? Sprawdź rzędy od 2 w górę funkcją
# `iir.is_stable(a)` i zapisz najmniejszy niestabilny w `rzad`.

# %%
rzad = None  # TODO
### ROZWIĄZANIE
rzad = next(N for N in range(2, 20) if not iir.is_stable(iir.butterworth(N, 20.0, fs)[1]))
rzad

# %%
check.task5(rzad)

# %% [markdown]
# ## 5. Korektor parametryczny
#
# Moduły charakterystyk w kaskadzie się mnożą, więc w decybelach się
# dodają. Ustaw korektor `eq` na ucho:

# %%
panel("eq", "drum-loop-120", low_gain=6.0, mid1_freq=800.0, mid1_gain=-4.0, high_gain=3.0)

# %% [markdown]
# ### Zadanie 6
# Zbuduj kaskadę z ćwiczenia 4: półka dolna 120 Hz +4 dB i filtr szczytowy
# 2500 Hz, $Q = 1{,}5$, −3 dB (wtyczki `biquad`). Zmierz jej charakterystykę,
# przepuszczając przez obie wtyczki impuls o długości 1 s
# (`create(...).apply(sygnał)`; wynik przytnij do `fs` próbek, bo `apply`
# dokłada wybrzmienie filtru) i licząc `np.fft.rfft`. Porównaj z sumą
# charakterystyk obu filtrów w dB (`freq_response` z `n=fs // 2`, czyli
# w tych samych częstotliwościach co prążki FFT długości `fs` bez ostatniego,
# prążka Nyquista: `np.fft.rfft(h)` ma `fs // 2 + 1` prążków, więc pomiń
# ostatni, `[:-1]`). Największą różnicę zapisz w `max_roznica`.

# %%
from dspbook.core.signal import Signal

impuls = np.zeros(fs)
impuls[0] = 1.0
max_roznica = None  # TODO
### ROZWIĄZANIE
low = create("biquad", fs, kind="lowshelf", f0=120.0, gain_db=4.0)
peak = create("biquad", fs, kind="peak", f0=2500.0, q=1.5, gain_db=-3.0)
h = peak.apply(low.apply(Signal(impuls, fs))).samples[:fs]   # apply() dokłada „ogon” filtru
H_measured = np.fft.rfft(h)[:-1]
_, H_low = freq_response(*iir.rbj_biquad("lowshelf", 120.0, fs, 0.7071, 4.0), fs // 2, fs)
_, H_peak = freq_response(*iir.rbj_biquad("peak", 2500.0, fs, 1.5, -3.0), fs // 2, fs)
max_roznica = np.max(np.abs(to_db(H_measured) - (to_db(H_low) + to_db(H_peak))))
max_roznica

# %%
check.task6(max_roznica)

# %% [markdown]
# ## 6. Filtr modulowany
#
# Filtr SVF w topologii TPT pozwala zmieniać częstotliwość graniczną
# w każdej próbce bez trzasków (podrozdział 10.8). Porównaj brzmienie
# z biquadem przy dużym $Q$.

# %%
panel("svf", "saw-polyblep-110", mode="lowpass", cutoff=600.0, q=4.0)

# %% [markdown]
# ## Podsumowanie
#
# - Biquad (dwa bieguny, dwa zera) to klocek, z którego składa się każdy
#   filtr IIR; przepisy RBJ dają jego współczynniki z $f_0$, $Q$ i $G$.
# - Biquad jest stabilny w trójkącie $|a_2| < 1$, $|a_1| < 1 + a_2$.
# - Transformacja biliniowa wymaga predystorsji, inaczej częstotliwości
#   w górze pasma przesuwają się w dół.
# - Filtru wyższego niż drugi rząd nie liczymy jednym równaniem
#   różnicowym, tylko kaskadą sekcji drugiego rzędu.
# - W korektorze charakterystyki pasm w dB się sumują.
