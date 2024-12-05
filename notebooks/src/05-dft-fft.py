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
# # Zajęcia 5. DFT i FFT
#
# **Cel zajęć.** Policzyć DFT z definicji i zrozumieć, co mierzy prążek;
# napisać własną FFT; zobaczyć, czym różni się splot kołowy od liniowego
# i co naprawdę daje dopełnianie zerami.
#
# **W książce:** rozdział 5 (DFT jako próbkowanie DTFT, własności DFT, FFT
# rekurencyjna i iteracyjna, dopełnianie zerami i rozdzielczość).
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
import timeit

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook.dsp.convolution import convolve_direct
from dspbook.dsp.fft import bit_reverse_indices, dft, fft_iterative, fft_radix2
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, panel
from dspbook.notebook.checks import lesson05 as check

fs = 48000

# %% [markdown]
# ## 1. DFT z definicji
#
# DFT ramki $N$ próbek to DTFT spróbkowana w $N$ punktach
# $\omega_k = 2\pi k/N$:
#
# $$X[k] = \sum_{n=0}^{N-1} x[n]\,e^{-j 2\pi k n / N}, \qquad
# f_k = k\,\frac{f_s}{N}.$$
#
# Sinusoida, która w ramce mieści całkowitą liczbę $k_0$ okresów, daje
# jeden prążek o module $AN/2$. Zmień liczbę okresów i amplitudę:

# %%
def bins(k0, amp):
    N = 32
    n = np.arange(N)
    x = amp * np.cos(2 * np.pi * k0 * n / N + 0.3)
    X = dft(x)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 2.8), layout="constrained")
    a1.stem(n, x, basefmt=" ")
    a1.set_title("ramka 32 próbek")
    a2.stem(n, np.abs(X), basefmt=" ")
    a2.axhline(amp * N / 2, color="0.6", ls="--")
    a2.set_title("|X[k]| (linia: A·N/2)")
    a2.set_xlabel("prążek k")


explore(bins, k0=w.IntSlider(value=3, min=0, max=16), amp=w.FloatSlider(value=1, min=0, max=2))

# %% [markdown]
# ### Zadanie 1
# Policz **ręcznie** DFT sygnału $x = [1, 0, -1, 0]$ ($N = 4$) i wpisz
# wynik do listy `X_reka` (ćwiczenie 1). Którym prążkom odpowiada ten
# sygnał i dlaczego mają równe moduły?

# %%
X_reka = None  # TODO
### ROZWIĄZANIE
X_reka = [0, 2, 0, 2]

# %%
check.task1(X_reka)

# %% [markdown]
# ### Zadanie 2
# Dla sygnału rzeczywistego $X[N-k] = \overline{X[k]}$, więc druga połowa
# widma nie niesie nowej informacji (ćwiczenie 2). Napisz funkcję
# `liczby_rzeczywiste(N)`, która zwraca, ile niezależnych liczb
# rzeczywistych niesie widmo $N$-punktowe (prążki $X[0]$ i — dla
# parzystego $N$ — $X[N/2]$ są rzeczywiste, pozostałe z pierwszej połowy
# mają część rzeczywistą i urojoną). Czy zgadza się to z liczbą próbek?

# %%
def liczby_rzeczywiste(N):
    ...  # TODO
    ### ROZWIĄZANIE
    if N % 2 == 0:
        return 2 + 2 * (N // 2 - 1)      # X[0], X[N/2] i N/2 - 1 prążków zespolonych
    return 1 + 2 * ((N - 1) // 2)


# %%
check.task2(liczby_rzeczywiste)

# %% [markdown]
# ## 2. FFT
#
# Dzieląc sumę na próbki parzyste i nieparzyste, dostajemy dwie DFT
# długości $N/2$ i „motylek”:
#
# $$X[k] = E[k] + W_N^k\,O[k], \qquad X[k + N/2] = E[k] - W_N^k\,O[k],
# \qquad W_N = e^{-j2\pi/N}.$$
#
# ### Zadanie 3
# Wersja iteracyjna zaczyna od przestawienia próbek w kolejności
# odwróconych bitów indeksu (ćwiczenie 3). Napisz `my_bit_reverse(N)`
# (dla $N$ będącego potęgą dwójki), zwracającą tablicę, w której na
# pozycji $n$ stoi liczba o odwróconych $\log_2 N$ bitach $n$. Dla
# $N = 8$: `[0, 4, 2, 6, 1, 5, 3, 7]`.

# %%
def my_bit_reverse(N):
    ...  # TODO
    ### ROZWIĄZANIE
    bits = N.bit_length() - 1
    return np.array([int(format(n, f"0{bits}b")[::-1], 2) if bits else 0 for n in range(N)])


# %%
check.task3(my_bit_reverse)
print(my_bit_reverse(16))

# %% [markdown]
# ### Zadanie 4
# Napisz rekurencyjną FFT `my_fft(x)` według wzoru na motylek: dla
# $N = 1$ zwróć kopię `x`, w przeciwnym razie policz `my_fft` próbek
# parzystych (`x[0::2]`) i nieparzystych (`x[1::2]`), pomnóż drugą przez
# czynniki obrotu $W_N^k$ dla $k = 0, \dots, N/2 - 1$ i połącz. Sprawdzenie
# porówna wynik z `np.fft.fft`.

# %%
def my_fft(x):
    x = np.asarray(x, dtype=complex)
    ...  # TODO
    ### ROZWIĄZANIE
    N = len(x)
    if N == 1:
        return x.copy()
    E = my_fft(x[0::2])
    O = my_fft(x[1::2])
    W = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    return np.concatenate([E + W * O, E - W * O])


# %%
check.task4(my_fft)

# %% [markdown]
# ### Ile to oszczędza?
# FFT wykonuje $\tfrac{N}{2}\log_2 N$ mnożeń zamiast $N^2$. Zmierz czas
# (ćwiczenie 4). Od jakiego $N$ rekurencyjna FFT wygrywa z macierzową DFT
# i dlaczego dla małych $N$ jest odwrotnie, skoro mnoży mniej?

# %%
sizes = [2**k for k in range(6, 12)]
funcs = {"dft": dft, "fft_radix2": fft_radix2, "fft_iterative": fft_iterative,
         "np.fft.fft": np.fft.fft}
times = {name: [] for name in funcs}
for N in sizes:
    x = np.random.default_rng(0).standard_normal(N)
    for name, fn in funcs.items():
        times[name].append(min(timeit.repeat(lambda: fn(x), number=3, repeat=3)) / 3)
plt.figure(figsize=(7, 3.5), layout="constrained")
for name, t in times.items():
    plt.loglog(sizes, np.array(t) * 1e3, "o-", label=name)
plt.xlabel("N")
plt.ylabel("czas [ms]")
plt.legend()
plt.show()

# %% [markdown]
# ## 3. Splot kołowy
#
# Iloczyn widm DFT to splot **kołowy**: ogon wyniku zawija się na początek.
# Żeby dostać zwykły splot sygnałów o długościach $N_1$ i $N_2$, dopełniamy
# oba zerami do $N \ge N_1 + N_2 - 1$.
#
# ### Zadanie 5
# Dla `x` i `h` po 8 próbek (poniżej) policz (ćwiczenie 5):
# - `kolowy` — `np.fft.ifft` iloczynu `np.fft.fft` obu sygnałów bez
#   dopełniania (8 próbek),
# - `liniowy` — to samo z oboma sygnałami dopełnionymi zerami do 16
#   (`fft_radix2` przyjmuje tylko potęgi dwójki; `np.fft.fft(x, 16)`
#   dopełnia sama), przycięte do 15 próbek.
#
# Porównaj oba z `convolve_direct(x, h)`.

# %%
rng = np.random.default_rng(1)
x = rng.standard_normal(8)
h = rng.standard_normal(8)
kolowy = liniowy = None  # TODO
### ROZWIĄZANIE
kolowy = np.fft.ifft(np.fft.fft(x) * np.fft.fft(h))
liniowy = np.fft.ifft(fft_radix2(np.pad(x, (0, 8))) * fft_radix2(np.pad(h, (0, 8))))[:15]
print("różnica kołowy - splot:", np.round((kolowy - convolve_direct(x, h)[:8]).real, 3))
print("różnica liniowy - splot:", np.max(np.abs(liniowy - convolve_direct(x, h))))

# %%
check.task5(kolowy, liniowy, x, h)

# %% [markdown]
# ## 4. Dopełnianie zerami i rozdzielczość
#
# Zera nie dodają informacji: gęściej próbkują tę samą DTFT. Zdolność
# rozróżnienia dwóch częstotliwości zależy tylko od liczby prawdziwych
# próbek, $\Delta f \approx f_s/N$. Dwie sinusoidy 1000 Hz i 1040 Hz przy
# $f_s = 8$ kHz (rys. 5.3): zmieniaj długość ramki i dopełnienie.

# %%
def resolution(N, pad):
    fs8 = 8000
    n = np.arange(N)
    x = np.sin(2 * np.pi * 1000 * n / fs8) + np.sin(2 * np.pi * 1040 * n / fs8)
    f, mag = amplitude_spectrum(x, fs8, "rectangular", n_fft=N * pad)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.plot(f, mag, ".-" if pad == 1 else "-", lw=0.8)
    for f0 in (1000, 1040):
        ax.axvline(f0, color="0.6", ls="--")
    ax.set_xlim(700, 1350)
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_title(f"N = {N} (prążki co {fs8 / N:.1f} Hz), dopełnienie ×{pad}")


explore(resolution, N=w.Dropdown(options=[64, 128, 256, 512, 1024], value=128),
        pad=w.Dropdown(options=[1, 2, 4, 8, 32], value=1))

# %% [markdown]
# ### Zadanie 6
# Analizator widma odczytuje częstotliwość sinusoidy 1234 Hz jako 1200 Hz
# przy 480 próbkach i 1230 Hz przy 4800 (ćwiczenie 6). Dlaczego? Ile
# próbek **co najmniej** potrzeba przy $f_s = 48$ kHz, żeby któryś prążek
# wypadł dokładnie w 1234 Hz? Zapisz odpowiedź w `n_probek` i sprawdź ją
# panelem poniżej (parametr `max_samples`).

# %%
n_probek = None  # TODO
### ROZWIĄZANIE
from math import gcd

n_probek = fs // gcd(1234, fs)     # f_k = k fs / N = 1234  =>  N wielokrotnością fs / NWD
n_probek

# %%
check.task6(n_probek)
panel("spectrum", np.sin(2 * np.pi * 1234 * np.arange(fs) / fs), max_samples=4800)

# %% [markdown]
# ## Podsumowanie
#
# - DFT to $N$ próbek DTFT ramki; prążek $k$ odpowiada częstotliwości
#   $k f_s/N$, a dla sygnału rzeczywistego wystarcza pierwsza połowa widma.
# - FFT liczy te same liczby kosztem $\tfrac{N}{2}\log_2 N$ mnożeń zamiast
#   $N^2$; w Pythonie liczy się też narzut wywołań, więc zysk widać
#   dopiero dla większych $N$.
# - Iloczyn widm to splot kołowy; dopełnienie zerami do $N_1 + N_2 - 1$
#   zamienia go w zwykły splot.
# - Dopełnianie zerami zagęszcza próbki widma, ale nie poprawia
#   rozdzielczości — tę daje tylko dłuższa ramka.
