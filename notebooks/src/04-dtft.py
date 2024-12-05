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
# # Zajęcia 4. Charakterystyka częstotliwościowa i DTFT
#
# **Cel zajęć.** Zobaczyć, że sinusoida przechodzi przez układ LTI bez
# zmiany kształtu, policzyć charakterystyki prostych filtrów, sprawdzić
# twierdzenie o splocie i Parsevala oraz odtworzyć sygnał z próbek wzorem
# Whittakera–Shannona.
#
# **W książce:** rozdział 4 (sinusoidy zespolone, funkcje własne układów
# LTI, DTFT, twierdzenie o próbkowaniu i rekonstrukcja).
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
from dspbook.dsp.iir import difference_equation
from dspbook.dsp.response import dtft, freq_response
from dspbook.dsp.sampling import sinc_interpolate
from dspbook.dsp.spectrum import to_db
from dspbook.plugins.analysis import measure_response
from dspbook.notebook import explore, panel, plot_response
from dspbook.notebook.checks import lesson04 as check

fs = 48000

# %% [markdown]
# ## 1. Sinusoida jako funkcja własna
#
# Na wejście układu LTI podajemy $e^{j\omega n}$; na wyjściu dostajemy tę
# samą sinusoidę pomnożoną przez liczbę zespoloną
# $H(e^{j\omega}) = \sum_k h[k] e^{-j\omega k}$. Rzeczywisty kosinus
# wychodzi przeskalowany o $|H|$ i przesunięty o $\arg H$ (rys. 4.1).
# Zmieniaj częstotliwość i $a$ integratora cieknącego.

# %%
def wlasna(f_wzgl, a):
    n = np.arange(120)
    w0 = 2 * np.pi * f_wzgl
    x = np.cos(w0 * n)
    y = difference_equation(x, [1 - a], [1, -a])
    H = (1 - a) / (1 - a * np.exp(-1j * w0))
    plt.figure(figsize=(8, 3), layout="constrained")
    plt.plot(n, x, ".-", lw=0.6, label="wejście")
    plt.plot(n, y, ".-", lw=0.8, label="wyjście")
    plt.plot(n, abs(H) * np.cos(w0 * n + np.angle(H)), "--", label="|H| cos(ωn + arg H)")
    plt.title(f"|H| = {abs(H):.3f}, arg H = {np.angle(H):.3f} rad")
    plt.xlabel("n")
    plt.legend(loc="upper right")


explore(wlasna, f_wzgl=w.FloatSlider(value=0.03, min=0.0, max=0.5, step=0.005,
                                     description="f / f_s"),
        a=w.FloatSlider(value=0.8, min=0.0, max=0.99, step=0.01))

# %% [markdown]
# ### Zadanie 1
# Średnia ruchoma długości 3, $h = [\frac13, \frac13, \frac13]$, ma
# $H(e^{j\omega}) = \frac13 e^{-j\omega}(1 + 2\cos\omega)$ (ćwiczenie 1).
# Napisz funkcję `H_ma3(omega)` według tego wzoru (wynik zespolony),
# a w `f_zero` zapisz częstotliwość w hercach (przy $f_s = 48$ kHz), dla
# której charakterystyka ma zero. Sprawdzenie porówna funkcję
# z `freq_response`.

# %%
def H_ma3(omega):
    ...  # TODO
    ### ROZWIĄZANIE
    return np.exp(-1j * omega) * (1 + 2 * np.cos(omega)) / 3


# %%
f_zero = None  # TODO
### ROZWIĄZANIE
f_zero = fs / 3             # 1 + 2 cos ω = 0  ⇔  ω = 2π/3

# %%
check.task1(H_ma3, f_zero)
plot_response(np.ones(3) / 3, sr=fs, ylim=(-60, 3))
plt.show()

# %% [markdown]
# ### Zadanie 2
# Integrator cieknący ma $H(e^{j\omega}) = (1-a)/(1 - a e^{-j\omega})$.
# Dla $a = 0{,}9$ i $f_s = 48$ kHz znajdź częstotliwość, przy której
# wzmocnienie spada o 3 dB (ćwiczenie 2) — ze wzoru albo numerycznie
# (`freq_response` na gęstej siatce). Zapisz ją w `f_3db`.

# %%
f_3db = None  # TODO
### ROZWIĄZANIE
a = 0.9
f, H = freq_response([1 - a], [1, -a], n=2**16, sr=fs)
f_3db = f[np.argmin(np.abs(to_db(H) + 10 * np.log10(2)))]
f_3db

# %%
check.task2(f_3db)

# %% [markdown]
# ### Zadanie 3
# Zmierz to, co widać na wykresie z części 1: podaj na wejście integratora
# ($a = 0{,}8$) kosinus o częstotliwości $\omega_0 = 2\pi \cdot 0{,}03$
# (2000 próbek), odrzuć stan przejściowy (pierwsze 200 próbek) i znajdź
# amplitudę i fazę wyjścia. Wskazówka: składowa
# $\frac{2}{N}\sum_n y[n]\,e^{-j\omega_0 n}$ po całkowitej liczbie
# okresów to $|H| e^{j \arg H}$. Wyniki zapisz w `amplituda` i `faza`
# i porównaj z wartościami ze wzoru.

# %%
amplituda = faza = None  # TODO
### ROZWIĄZANIE
w0 = 2 * np.pi * 0.03
n = np.arange(2000)
y = difference_equation(np.cos(w0 * n), [0.2], [1, -0.8])
seg = slice(200, 200 + 1800)                  # 1800 próbek = 54 pełne okresy
c = 2 * np.mean(y[seg] * np.exp(-1j * w0 * n[seg]))
amplituda, faza = abs(c), np.angle(c)
amplituda, faza

# %%
check.task3(amplituda, faza)

# %% [markdown]
# ## 2. DTFT, splot i Parseval
#
# DTFT $X(e^{j\omega}) = \sum_n x[n] e^{-j\omega n}$ zamienia splot
# w iloczyn: $\mathcal{F}\{x * h\} = X \cdot H$. Twierdzenie Parsevala:
# $\sum_n |x[n]|^2 = \frac{1}{2\pi}\int_{-\pi}^{\pi}|X(e^{j\omega})|^2\,d\omega$.
# Średnia ruchoma z $M$ próbek w dziedzinie częstotliwości (rys. 4.2):

# %%
def srednia(M):
    plot_response(np.ones(M) / M, sr=fs, ylim=(-60, 3))
    plt.title(f"średnia ruchoma z {M} próbek: zera co f_s/{M} = {fs / M:.0f} Hz")


explore(srednia, M=w.IntSlider(value=8, min=2, max=64))

# %% [markdown]
# ### Zadanie 4
# Sprawdź numerycznie oba twierdzenia (ćwiczenie 4). Dla losowych `x`
# (50 próbek) i `h` (20 próbek) policz `dtft(np.convolve(x, h), f, fs)`
# i `dtft(x, f, fs) * dtft(h, f, fs)` na siatce `f` i zapisz największą
# różnicę modułów w `blad_splotu`. Dla twierdzenia Parsevala zapisz energię
# `x` w `energia_czas`, a w `energia_czestotliwosc` średnią $|X|^2$ po
# gęstej, równomiernej siatce **pełnego okresu** $[0, f_s)$ (średnia po
# okresie to całka podzielona przez $2\pi$). Użyj siatki `f` z komórki
# poniżej: kończy się tuż przed $f_s$, bo punkt $f_s$ powtarza punkt 0.

# %%
rng = np.random.default_rng(4)
x = rng.standard_normal(50)
h = rng.standard_normal(20)
f = np.linspace(0, fs, 4096, endpoint=False)
blad_splotu = energia_czas = energia_czestotliwosc = None  # TODO
### ROZWIĄZANIE
blad_splotu = np.max(np.abs(dtft(np.convolve(x, h), f, fs) - dtft(x, f, fs) * dtft(h, f, fs)))
energia_czas = np.sum(x**2)
energia_czestotliwosc = np.mean(np.abs(dtft(x, f, fs)) ** 2)
blad_splotu, energia_czas, energia_czestotliwosc

# %%
check.task4(blad_splotu, energia_czas, energia_czestotliwosc)

# %% [markdown]
# ## 3. Rekonstrukcja z próbek
#
# Sygnał o paśmie węższym niż $f_s/2$ jest w pełni wyznaczony przez próbki:
# $x(t) = \sum_n x[n]\,\operatorname{sinc}(f_s t - n)$. Przy brzegach
# skończonego ciągu pojawia się błąd (rys. 4.4). Zmieniaj częstotliwość
# kosinusa przy $f_s = 10$ Hz.

# %%
def rekonstrukcja(f0):
    n = np.arange(40)
    xn = np.cos(2 * np.pi * f0 * n / 10)
    t = np.linspace(0, 4, 2000)
    plt.figure(figsize=(8, 3), layout="constrained")
    plt.plot(t, np.cos(2 * np.pi * f0 * t), lw=0.6, label="oryginał")
    plt.plot(t, sinc_interpolate(xn, 10, t), lw=1.2, label="rekonstrukcja")
    plt.plot(n / 10, xn, "o", label="próbki")
    plt.xlim(0, 4)
    plt.legend(loc="upper right")


explore(rekonstrukcja, f0=w.FloatSlider(value=3, min=0.5, max=9.5, step=0.5))

# %% [markdown]
# ### Zadanie 5
# Zrekonstruuj funkcją `sinc_interpolate` kosinus 3 Hz z 200 próbek
# pobranych z $f_s = 10$ Hz i zmierz największy błąd w środku przedziału,
# dla $t \in [8, 12]$ s — zapisz w `blad_3hz`. Powtórz dla kosinusa 7 Hz
# (ćwiczenie 5): jaką częstotliwość ma sygnał odtworzony z jego próbek?
# Zapisz ją w `f_odtworzona` (np. z widma rekonstrukcji albo porównując
# z kosinusami o różnych częstotliwościach).

# %%
n = np.arange(200)
t = np.linspace(8, 12, 401)
blad_3hz = f_odtworzona = None  # TODO
### ROZWIĄZANIE
r3 = sinc_interpolate(np.cos(2 * np.pi * 3 * n / 10), 10, t)
blad_3hz = np.max(np.abs(r3 - np.cos(2 * np.pi * 3 * t)))
r7 = sinc_interpolate(np.cos(2 * np.pi * 7 * n / 10), 10, t)
kandydaci = np.arange(0.0, 5.01, 0.05)
bledy = [np.max(np.abs(r7 - np.cos(2 * np.pi * fc * t))) for fc in kandydaci]
f_odtworzona = kandydaci[np.argmin(bledy)]
blad_3hz, f_odtworzona

# %%
check.task5(blad_3hz, f_odtworzona)

# %% [markdown]
# ## 4. Dwie definicje częstotliwości granicznej
#
# Biquad dolnoprzepustowy RBJ z $Q = 0{,}707$ i filtr FIR z oknem mają
# „1 kHz” w parametrach, ale znaczy to co innego. Porównaj je na ucho:

# %%
panel("fir", "white-noise", cutoff=1000.0)

# %% [markdown]
# ### Zadanie 6
# Zmierz wzmocnienie obu filtrów dokładnie przy 1 kHz (ćwiczenie 6):
# `measure_response(create("biquad", fs, f0=1000.0), fs)` i to samo dla
# `create("fir", fs, cutoff=1000.0)`; przy `n = fs` prążek `k` leży
# w `k` Hz. Wyniki w dB zapisz w słowniku `wzmocnienie` z kluczami
# `"biquad"` i `"fir"`. Skąd ta różnica?

# %%
wzmocnienie = None  # TODO
### ROZWIĄZANIE
wzmocnienie = {}
for name, params in (("biquad", {"f0": 1000.0}), ("fir", {"cutoff": 1000.0})):
    _, f, H = measure_response(create(name, fs, **params), fs)
    wzmocnienie[name] = to_db(abs(H[1000]))
wzmocnienie

# %%
check.task6(wzmocnienie)

# %% [markdown]
# ## Podsumowanie
#
# - Sinusoida zespolona to funkcja własna układu LTI: na wyjściu jest ta
#   sama sinusoida pomnożona przez $H(e^{j\omega})$.
# - $|H|$ zmienia amplitudę, $\arg H$ przesuwa fazę; średnia ruchoma
#   i integrator cieknący to proste filtry dolnoprzepustowe.
# - DTFT zamienia splot w iloczyn i zachowuje energię (Parseval).
# - Sygnał o paśmie węższym niż $f_s/2$ odtwarzamy z próbek wzorem
#   z funkcją sinc; składowe powyżej $f_s/2$ wracają jako aliasy.
# - „Częstotliwość graniczna” to −3 dB dla biquada Butterwortha, ale
#   ok. −6 dB dla filtru FIR projektowanego metodą okna.
