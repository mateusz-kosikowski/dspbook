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
# # Zajęcia 16. Zmiana częstotliwości próbkowania i wysokości
#
# **Cel zajęć.** Usłyszeć i zmierzyć, dlaczego zmiana $f_s$ wymaga dobrego
# filtru, policzyć parametry konwersji wymiernej, a potem rozdzielić tempo
# i wysokość dźwięku wokoderem fazowym.
#
# **W książce:** rozdział 16 (interpolacja liniowa i jej wady, interpolacja
# i decymacja całkowita, konwersja wymierna i filtry polifazowe, wokoder
# fazowy, zmiana wysokości).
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
from fractions import Fraction
from math import gcd

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook.dsp import pvoc
from dspbook.dsp.resample import resample_linear, resample_poly
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import demo, explore, panel, plot_spectrum
from dspbook.notebook.checks import lesson16 as check

fs = 48000

# %% [markdown]
# ## 1. Interpolacja liniowa i jej wady
#
# Najprostsza zmiana $f_s$ liczy wartości sygnału w nowych chwilach przez
# interpolację liniową. To splot z trójkątem, czyli bardzo słaby filtr
# dolnoprzepustowy: składowe powyżej nowej częstotliwości Nyquista się
# zawijają, a obrazy widma przechodzą (rys. 16.1). Porównaj obie metody
# dla przemiatania do 23 kHz przy zmianie 48 → 32 kHz.

# %%
t = np.arange(2 * fs) / fs
chirp = 0.5 * np.sin(2 * np.pi * (23000 / 2 / 2) * t**2)     # 0 → 23 kHz w 2 s


def compare_methods(method):
    if method == "liniowa":
        y = resample_linear(chirp, 32000 / 48000)
    else:
        y = resample_poly(chirp, 2, 3)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.specgram(y, NFFT=1024, Fs=32000, noverlap=768, cmap="magma", vmin=-120)
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Częstotliwość [Hz]")
    ax.set_title(f"interpolacja {method}, f_s = 32 kHz")
    return y


explore(compare_methods, sr=32000,
        method=w.Dropdown(options=["liniowa", "polifazowa"], value="liniowa"))

# %% [markdown]
# ## 2. Konwersja wymierna
#
# Zmianę $f_s$ w stosunku $L/M$ składamy z interpolacji $\times L$
# i decymacji $\div M$. Jeden filtr pracuje przy $L f_s$; jego częstotliwość
# graniczna to mniejsza z dwóch częstotliwości Nyquista.
#
# ### Zadanie 1
# Napisz funkcję `lm(f_in, f_out)`, która zwraca parę `(L, M)` w postaci
# nieskracalnej (`math.gcd`). Dla 44,1 → 48 kHz powinno wyjść 160/147.

# %%
def lm(f_in, f_out):
    ...  # TODO
    ### ROZWIĄZANIE
    g = gcd(f_in, f_out)
    return f_out // g, f_in // g


# %%
check.task1(lm)

# %% [markdown]
# ### Zadanie 2
# Jaka jest częstotliwość graniczna filtru (w hercach) przy zmianie
# 48 → 32 kHz oraz 96 → 44,1 kHz (ćwiczenie 1)? Zapisz w słowniku
# `granica = {(48000, 32000): ..., (96000, 44100): ...}`.

# %%
granica = None  # TODO
### ROZWIĄZANIE
granica = {(48000, 32000): min(48000, 32000) / 2, (96000, 44100): min(96000, 44100) / 2}

# %%
check.task2(granica)

# %% [markdown]
# ### Zadanie 3
# Zmierz aliasing obu metod. Sinusoida 20 kHz (amplituda 0,5, 1 s przy
# 48 kHz) po zmianie na 32 kHz nie mieści się w nowym paśmie i powinna
# zniknąć; jeśli przejdzie, zawinie się do $32 - 20 = 12$ kHz. Policz widmo
# wyniku `amplitude_spectrum(y, 32000)` dla `resample_linear(x, 2/3)`
# i `resample_poly(x, 2, 3)` i zapisz poziom składowej 12 kHz (największy
# z prążków 11 998 – 12 002 Hz) względem amplitudy 0,5, w dB:
# `alias_liniowa`, `alias_polifazowa`.

# %%
x = 0.5 * np.sin(2 * np.pi * 20000 * np.arange(fs) / fs)
alias_liniowa = alias_polifazowa = None  # TODO
### ROZWIĄZANIE
def alias_level(y):
    f, mag = amplitude_spectrum(y, 32000)
    band = (f >= 11998) & (f <= 12002)
    return to_db(mag[band].max() / 0.5)


alias_liniowa = alias_level(resample_linear(x, 2 / 3))
alias_polifazowa = alias_level(resample_poly(x, 2, 3))
print(f"liniowa {alias_liniowa:.1f} dB, polifazowa {alias_polifazowa:.1f} dB")

# %%
check.task3(alias_liniowa, alias_polifazowa)

# %% [markdown]
# ### Zadanie 4
# Książka podaje, że sinusoida 1 kHz przeniesiona z 44,1 kHz na 48 kHz
# różni się od idealnej o mniej niż $2 \cdot 10^{-5}$, poza kilkudziesięcioma
# próbkami na brzegach. Sprawdź: przekonwertuj 1 s sinusoidy o amplitudzie 1
# (`resample_poly(x, 160, 147)`), porównaj z sinusoidą wygenerowaną od razu
# przy 48 kHz i zapisz w `max_blad` największy moduł różnicy bez pierwszych
# i ostatnich 100 próbek.

# %%
x44 = np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100)
max_blad = None  # TODO
### ROZWIĄZANIE
y48 = resample_poly(x44, 160, 147)
ideal = np.sin(2 * np.pi * 1000 * np.arange(len(y48)) / 48000)
max_blad = np.abs(y48 - ideal)[100:-100].max()
max_blad

# %%
check.task4(max_blad)

# %% [markdown]
# ## 3. Wokoder fazowy i zmiana wysokości
#
# Wokoder fazowy czyta ramki STFT co $\alpha H$ próbek, a składa co $H$;
# fazy prążków sumuje, żeby sinusoidy płynnie przechodziły z ramki do
# ramki. Rozciąganie z $\alpha = 1/r$ i zmiana $f_s$ o $1/r$ dają zmianę
# wysokości o $r = 2^{s/12}$.
#
# Posłuchaj pętli perkusyjnej zwolnionej wokoderem; zmieniaj `rate`,
# `n_fft` i `hop` (ćwiczenie 5). Przy jakim oknie uderzenia są wyraźniejsze,
# a przy jakim barwa czystsza? Co się dzieje, gdy `hop = n_fft`?

# %%
panel("time-stretch", "drum-loop-120", rate=0.5, n_fft=512, hop=128)

# %%
panel("pitch-shift", "chord-c-major", semitones=7.0)

# %% [markdown]
# ### Zadanie 5
# Konwersja wymaga stosunku wymiernego, więc $2^{7/12}$ przybliżamy
# ułamkiem o mianowniku nie większym niż 200
# (`Fraction(...).limit_denominator(200)`); zapisz go w `r`. Potem podnieś
# o kwintę 2 s sinusoidy 440 Hz z zestawu przykładów
# (`demo("sine-440").samples`, funkcja `pvoc.pitch_shift(x, 7)`) i zmierz
# częstotliwość wyniku: najwyższy prążek widma `amplitude_spectrum` z
# `n_fft = 16 * len(y)` liczonego bez pierwszych i ostatnich 4800 próbek.
# Zapisz ją w `zmierzona` (ćwiczenie 4).

# %%
r = zmierzona = None  # TODO
### ROZWIĄZANIE
r = Fraction(2 ** (7 / 12)).limit_denominator(200)
y = pvoc.pitch_shift(demo("sine-440").samples, 7)[4800:-4800]
f, mag = amplitude_spectrum(y, fs, n_fft=16 * len(y))
zmierzona = f[np.argmax(mag)]
print(f"r = {r}, zmierzona {zmierzona:.2f} Hz, dokładna kwinta {440 * 2 ** (7 / 12):.2f} Hz")

# %%
check.task5(r, zmierzona)

# %% [markdown]
# ### Zadanie 6
# Rozciągnij 0,5 s sinusoidy 440 Hz (amplituda 0,5) dwukrotnie:
# `pvoc.time_stretch(x, 0.5)`. Zapisz długość wyniku w próbkach w `dlugosc`
# i częstotliwość najwyższego prążka widma (z `n_fft = 16 * len(y)`)
# w `szczyt`.

# %%
x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(fs // 2) / fs)
dlugosc = szczyt = None  # TODO
### ROZWIĄZANIE
y = pvoc.time_stretch(x, 0.5)
dlugosc = len(y)
f, mag = amplitude_spectrum(y, fs, n_fft=16 * len(y))
szczyt = f[np.argmax(mag)]
dlugosc, szczyt

# %%
check.task6(dlugosc, szczyt, len(x))

# %% [markdown]
# ## Podsumowanie
#
# - Interpolacja liniowa to słaby filtr: przepuszcza obrazy widma
#   i zawija składowe powyżej nowej częstotliwości Nyquista.
# - Konwersja $L/M$: interpolacja $\times L$, jeden filtr o granicy równej
#   mniejszej częstotliwości Nyquista, decymacja $\div M$; struktura
#   polifazowa liczy tylko potrzebne próbki.
# - Wokoder fazowy zmienia tempo bez zmiany wysokości, za cenę rozmytych
#   stanów przejściowych; długość okna to kompromis między uderzeniami
#   a barwą.
# - Zmiana wysokości = rozciągnięcie o $r$ + zmiana $f_s$ o $1/r$; ułamek
#   przybliżający $2^{s/12}$ myli się o mniej niż cent.
