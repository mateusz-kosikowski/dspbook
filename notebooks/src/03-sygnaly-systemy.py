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
# # Zajęcia 3. Sygnały i układy dyskretne
#
# **Cel zajęć.** Rozpoznawać układy liniowe i niezmienne w czasie, policzyć
# splot ręcznie i w kodzie, zobaczyć odpowiedź impulsową filtrów
# i przekonać się, że przetwarzanie blokami wymaga pamiętania stanu.
#
# **W książce:** rozdział 3 (sygnały dyskretne, układy i ich własności,
# odpowiedź impulsowa i splot, równanie różnicowe, przetwarzanie blokowe
# i stan), tabela 3.1 z własnościami układów.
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

from dspbook import Signal, create
from dspbook.dsp.convolution import BlockFIR, convolve_direct
from dspbook.dsp.fir import sinc_lowpass
from dspbook.dsp.iir import difference_equation
from dspbook.notebook import explore, panel, plot_signal
from dspbook.notebook.checks import lesson03 as check

fs = 48000

# %% [markdown]
# ## 1. Własności układów
#
# Układ jest **liniowy**, gdy odpowiedź na $a x_1 + b x_2$ to
# $a y_1 + b y_2$, i **niezmienny w czasie**, gdy opóźnione wejście daje
# tak samo opóźnione wyjście. Obie własności da się sprawdzić numerycznie:
# podać losowe sygnały i porównać wyniki. Funkcje poniżej robią to dla
# dowolnego układu `system(x)` (z prawdopodobieństwem bliskim 1 — jeden
# losowy test nie jest dowodem, ale łatwo wyłapuje układy, które własności
# nie mają).

# %%
rng = np.random.default_rng(0)


def looks_linear(system, n=64):
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    a, b = 2.5, -0.7
    return np.allclose(system(a * x1 + b * x2), a * system(x1) + b * system(x2))


def looks_time_invariant(system, n=64, d=5):
    x = np.concatenate([rng.standard_normal(n), np.zeros(d)])
    x_delayed = np.roll(x, d)                     # x[n - d] (na końcu były zera)
    return np.allclose(system(x_delayed), np.roll(system(x), d))


kwadrat = lambda x: x**2
modulacja = lambda x: x * np.cos(0.3 * np.arange(len(x)))
print("x²:            liniowy", looks_linear(kwadrat), "niezmienny", looks_time_invariant(kwadrat))
print("x·cos(ω₀n):    liniowy", looks_linear(modulacja), "niezmienny",
      looks_time_invariant(modulacja))

# %% [markdown]
# ### Zadanie 1
# Zbadaj układy z ćwiczenia 1: mediana z trzech próbek
# $y[n] = \operatorname{med}(x[n], x[n-1], x[n-2])$, $y[n] = n\,x[n]$
# oraz $y[n] = x[-n]$ (dla sygnału skończonego: odwrócenie kolejności
# próbek). Napisz każdy jako funkcję, sprawdź własności funkcjami powyżej
# i zastanów się, czy wynik zgadza się z definicją. Wyniki zapisz
# w słowniku `wlasnosci` jako pary `(liniowy, niezmienny_w_czasie)`
# z kluczami `"mediana"`, `"n*x"`, `"x[-n]"`.

# %%
def mediana(x):
    xp = np.concatenate([[0.0, 0.0], x])
    return np.median(np.stack([xp[2:], xp[1:-1], xp[:-2]]), axis=0)


wlasnosci = None  # TODO
### ROZWIĄZANIE
n_razy_x = lambda x: np.arange(len(x)) * x
odwrocenie = lambda x: x[::-1]
wlasnosci = {
    "mediana": (looks_linear(mediana), looks_time_invariant(mediana)),
    "n*x": (looks_linear(n_razy_x), looks_time_invariant(n_razy_x)),
    "x[-n]": (looks_linear(odwrocenie), looks_time_invariant(odwrocenie)),
}
wlasnosci

# %%
check.task1(wlasnosci)

# %% [markdown]
# ## 2. Splot
#
# Każdy sygnał to suma przesuniętych impulsów, więc wyjście układu LTI to
# suma przesuniętych i przeskalowanych odpowiedzi impulsowych:
#
# $$y[n] = \sum_k h[k]\, x[n-k] = (x * h)[n].$$
#
# Przesuwaj $n$ i zobacz, które iloczyny składają się na jedną próbkę
# wyjścia (rys. 3.3).

# %%
xs = np.array([1.0, 2.0, 3.0, 1.0, -1.0])
hs = np.array([1.0, 0.5, 0.25])


def splot_krok(n):
    ys = convolve_direct(xs, hs)
    k = np.arange(len(hs))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4), layout="constrained", sharex=True)
    a1.stem(np.arange(len(xs)), xs, basefmt=" ", label="x[m]")
    m = n - k
    valid = (m >= 0) & (m < len(xs))
    a1.stem(m, hs, linefmt="C1-", markerfmt="C1s", basefmt=" ", label="h[n − m]")
    a1.legend(loc="upper right")
    a1.set_title(f"y[{n}] = " + " + ".join(f"{hs[i]:g}·{xs[m[i]]:g}" for i in k[valid]))
    a2.stem(np.arange(len(ys)), ys, basefmt=" ")
    a2.plot(n, ys[n], "o", ms=12, mfc="none", color="C3")
    a2.set_xlabel("n")
    a2.set_ylabel("y[n]")


explore(splot_krok, n=w.IntSlider(value=2, min=0, max=len(xs) + len(hs) - 2))

# %% [markdown]
# ### Zadanie 2
# Napisz funkcję `splot(x, h)`, która liczy splot wprost ze wzoru (dwie
# pętle albo pętla po $h[k]$ dodająca przesunięte kopie $x$). Wynik ma
# długość `len(x) + len(h) - 1`. Policz też ręcznie splot $x = [1, 2, 3]$
# i $h = [1, -1]$ i zapisz w `y_recznie` (ćwiczenie 2). Jaki układ realizuje
# $h = [1, -1]$?

# %%
def splot(x, h):
    ...  # TODO
    ### ROZWIĄZANIE
    y = np.zeros(len(x) + len(h) - 1)
    for k in range(len(h)):
        for n in range(len(x)):
            y[n + k] += h[k] * x[n]
    return y


# %%
y_recznie = None  # TODO
### ROZWIĄZANIE
y_recznie = [1, 1, 1, -3]

# %%
check.task2(splot, y_recznie)

# %% [markdown]
# ## 3. Równanie różnicowe: integrator cieknący
#
# $y[n] = a\,y[n-1] + (1-a)\,x[n]$ ma odpowiedź impulsową
# $h[n] = (1-a)\,a^n u[n]$. Stała czasowa $\tau$ (63 % odpowiedzi na skok)
# odpowiada $a = e^{-1/(\tau f_s)}$. Zmieniaj $\tau$:

# %%
def integrator(tau_ms):
    a = np.exp(-1 / (tau_ms * 1e-3 * fs))
    x = np.ones(int(0.2 * fs))
    y = difference_equation(x, [1 - a], [1, -a])
    t = np.arange(len(x)) / fs * 1e3
    plt.figure(figsize=(8, 3), layout="constrained")
    plt.plot(t, y, label="odpowiedź na skok")
    plt.axvline(tau_ms, color="0.5", ls="--")
    plt.axhline(1 - 1 / np.e, color="0.5", ls=":")
    plt.xlabel("Czas [ms]")
    plt.title(f"a = {a:.6f}")
    plt.legend()


explore(integrator, tau_ms=w.FloatSlider(value=10, min=1, max=100, step=1))

# %% [markdown]
# ### Zadanie 3
# Dla $f_s = 48$ kHz wyznacz $a$ dla stałej czasowej 10 ms. Po ilu
# próbkach odpowiedź impulsowa spada poniżej 1 % wartości początkowej
# (ćwiczenie 4)? Policz ze wzoru, a potem sprawdź, przepuszczając impuls
# przez `difference_equation(x, [1 - a], [1, -a])`. Zapisz `a`
# i `n_1_procent` (numer pierwszej próbki poniżej 1 %).

# %%
a = n_1_procent = None  # TODO
### ROZWIĄZANIE
a = np.exp(-1 / (0.01 * fs))
n_1_procent = int(np.ceil(np.log(0.01) / np.log(a)))
impuls = np.zeros(5000)
impuls[0] = 1.0
h = difference_equation(impuls, [1 - a], [1, -a])
print(a, n_1_procent, np.argmax(h < 0.01 * h[0]))

# %%
check.task3(a, n_1_procent)

# %% [markdown]
# ## 4. Odpowiedź impulsowa filtru rezonansowego
#
# Posłuchaj szumu białego przez rezonansowy biquad i zwiększaj `q`:
# rezonans staje się węższy, a filtr „dzwoni” coraz dłużej.

# %%
panel("biquad", "white-noise", kind="lowpass", f0=1000.0, q=8.0)

# %% [markdown]
# ### Zadanie 4
# Zmierz odpowiedź impulsową wtyczki `biquad` (filtr dolnoprzepustowy
# 1 kHz) dla $Q = 0{,}7071$; 2; 8 i 32 (ćwiczenie 5): przepuść przez nią
# impuls o długości 0,1 s (`create("biquad", fs, q=q).apply(Signal(x, fs))`)
# i znajdź, po ilu próbkach $|h[n]|$ już na stałe spada poniżej 1 %
# maksimum (indeks ostatniej próbki ≥ 1 % plus jeden). Wyniki zapisz
# w słowniku `dlugosc = {0.7071: ..., 2.0: ..., 8.0: ..., 32.0: ...}`.
# Jak czas zaniku zależy od $Q$?

# %%
dlugosc = None  # TODO
### ROZWIĄZANIE
dlugosc = {}
for q in (0.7071, 2.0, 8.0, 32.0):
    x = np.zeros(int(0.1 * fs))
    x[0] = 1.0
    h = create("biquad", fs, q=q).apply(Signal(x, fs)).samples
    dlugosc[q] = int(np.nonzero(np.abs(h) >= 0.01 * np.abs(h).max())[0][-1] + 1)
dlugosc

# %%
check.task4(dlugosc)

# %% [markdown]
# ## 5. Przetwarzanie blokowe i stan
#
# Karta dźwiękowa podaje sygnał blokami. Filtr FIR potrzebuje $M-1$
# próbek sprzed bloku, więc musi je pamiętać między wywołaniami — to jego
# stan. `BlockFIR` (listing 3.5) dokleja zapamiętaną historię przed nowy
# blok.
#
# ### Zadanie 5
# Przefiltruj 0,1 s sinusoidy 440 Hz filtrem FIR o 31 współczynnikach
# (`h` poniżej) klasą `BlockFIR` w blokach po 1, 64 i 1000 próbek
# i porównaj z `np.convolve(x, h)[:len(x)]` (ćwiczenie 6). Największe
# różnice zapisz w słowniku `roznice = {1: ..., 64: ..., 1000: ...}`.
# Potem przefiltruj ten sam sygnał w blokach po 80 próbek **bez**
# przenoszenia historii (każdy blok osobno, `np.convolve(blok, h)[:len(blok)]`)
# i zapisz największy błąd w `blad_bez_stanu`. Wykres pokazuje, gdzie
# powstają skoki (rys. 3.4).

# %%
h = sinc_lowpass(31, 2000.0, fs)
x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(0.1 * fs)) / fs)
y_ref = np.convolve(x, h)[:len(x)]
roznice = blad_bez_stanu = None  # TODO
### ROZWIĄZANIE
roznice = {}
for B in (1, 64, 1000):
    f = BlockFIR(h)
    y = np.concatenate([f.process(x[i:i + B]) for i in range(0, len(x), B)])
    roznice[B] = np.max(np.abs(y - y_ref))
y_bez = np.concatenate([np.convolve(x[i:i + 80], h)[:len(x[i:i + 80])]
                        for i in range(0, len(x), 80)])
blad_bez_stanu = np.max(np.abs(y_bez - y_ref))
plt.figure(figsize=(8, 3), layout="constrained")
plt.plot(y_ref[:400], label="ze stanem")
plt.plot(y_bez[:400], "--", label="bez stanu")
for k in range(80, 400, 80):
    plt.axvline(k, color="0.7", lw=0.6)
plt.legend()
plt.show()
print(roznice, blad_bez_stanu)

# %%
check.task5(roznice, blad_bez_stanu)

# %% [markdown]
# ## Podsumowanie
#
# - Układ LTI jest w całości opisany odpowiedzią impulsową $h[n]$, a jego
#   wyjście to splot $x * h$.
# - Liniowość i niezmienność w czasie łatwo sprawdzić numerycznie; mediana
#   nie jest liniowa, modulacja i $n\,x[n]$ nie są niezmienne w czasie.
# - Integrator cieknący to najprostszy filtr rekurencyjny;
#   $a = e^{-1/(\tau f_s)}$ wiąże go ze stałą czasową.
# - Im większe $Q$ rezonansu, tym dłużej dzwoni jego odpowiedź impulsowa.
# - Przetwarzanie blokowe daje ten sam wynik co przetwarzanie całości tylko
#   wtedy, gdy filtr pamięta stan między blokami.
