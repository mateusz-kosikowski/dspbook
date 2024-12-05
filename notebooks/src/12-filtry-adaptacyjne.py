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
# # Zajęcia 12. Filtry adaptacyjne
#
# **Cel zajęć.** Zidentyfikować nieznany układ filtrem Wienera, LMS, NLMS
# i RLS, zobaczyć, jak krok i współczynnik zapominania wpływają na szybkość
# i dokładność, i usunąć echo akustyczne.
#
# **W książce:** rozdział 12 (filtr optymalny i błąd średniokwadratowy,
# LMS, NLMS i dobór kroku, RLS, usuwanie echa akustycznego).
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
from dspbook.core.signal import Signal
from dspbook.dsp.adaptive import lms, nlms, rls
from dspbook.notebook import explore, panel
from dspbook.notebook.checks import lesson12 as check
from dspbook.notebook.checks.lesson12 import changing_system, echo_scene, identification

M = 16

# %% [markdown]
# ## 1. Filtr optymalny
#
# Filtr FIR o wagach $\mathbf{w}$ dostaje to samo wejście $x[n]$ co nieznany
# układ i ma naśladować jego wyjście $d[n]$. Wektor
# $\mathbf{u}[n] = [x[n], x[n-1], \dots, x[n-M+1]]^{\mathsf T}$,
# wyjście $y[n] = \mathbf{w}^{\mathsf T}\mathbf{u}[n]$, błąd
# $e[n] = d[n] - y[n]$. Wagi minimalizujące błąd średniokwadratowy spełniają
# równania normalne $\mathbf{R}\,\mathbf{w}_{\mathrm{opt}} = \mathbf{p}$,
# gdzie $\mathbf{R} = \mathrm{E}\{\mathbf{u}\mathbf{u}^{\mathsf T}\}$,
# $\mathbf{p} = \mathrm{E}\{d\,\mathbf{u}\}$.
#
# ### Zadanie 1
# Dla danych `x, d, h = identification()` (4000 próbek, 16 współczynników,
# bez szumu) zbuduj macierz, której wiersz $n$ to $\mathbf{u}[n]$ (próbki
# sprzed początku sygnału to zera), oszacuj $\mathbf{R}$ i $\mathbf{p}$
# średnimi po wierszach i rozwiąż układ `np.linalg.solve`. Wynik zapisz
# w `w_opt` i porównaj z `h`.

# %%
x, d, h = identification()
w_opt = None  # TODO
### ROZWIĄZANIE
xp = np.concatenate([np.zeros(M - 1), x])
U = np.array([xp[n + M - 1::-1][:M] for n in range(len(x))])
R = U.T @ U / len(x)
p = U.T @ d / len(x)
w_opt = np.linalg.solve(R, p)
np.round(w_opt - h, 10)

# %%
check.task1(w_opt)

# %% [markdown]
# ## 2. LMS
#
# LMS zastępuje wartości oczekiwane chwilowymi i robi w każdej próbce mały
# krok w dół misy błędu: $\mathbf{w} \leftarrow \mathbf{w} + \mu\,e[n]\,\mathbf{u}[n]$.
# Krok musi spełniać $0 < \mu < 2/(M\sigma_x^2)$. Krzywe uczenia (kwadrat
# błędu wygładzony średnią z 50 próbek) dla LMS, NLMS i RLS:

# %%
def learning(mu_lms, mu_nlms, lam):
    xs, ds, _ = identification(3000, noise_db=-40.0)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for label, (_, e, _) in (("LMS", lms(xs, ds, M, mu_lms)), ("NLMS", nlms(xs, ds, M, mu_nlms)),
                             ("RLS", rls(xs, ds, M, lam))):
        with np.errstate(all="ignore"):
            curve = 10 * np.log10(np.convolve(e**2, np.ones(50) / 50, "same") + 1e-12)
        ax.plot(curve, lw=0.8, label=label)
    ax.set_ylim(-60, 20)
    ax.set_xlabel("próbka")
    ax.set_ylabel("błąd [dB]")
    ax.legend()


explore(learning, mu_lms=w.FloatSlider(value=0.02, min=0.001, max=0.15, step=0.001,
                                       readout_format=".3f"),
        mu_nlms=w.FloatSlider(value=0.5, min=0.05, max=1.9, step=0.05),
        lam=w.FloatSlider(value=0.999, min=0.99, max=0.9999, step=0.0001, readout_format=".4f"))

# %% [markdown]
# ### Zadanie 2
# Wyznacz doświadczalnie największy krok $\mu$, przy którym LMS jest jeszcze
# stabilny dla szumu białego o wariancji 1 i $M = 16$ (ćwiczenie 1). Użyj
# danych `identification()` i kroków `np.arange(0.005, 0.2, 0.005).round(3)`;
# za stabilny uznaj przebieg, w którym ostatnie 500 próbek błędu jest
# skończone i ma średni kwadrat mniejszy niż 1. Największy stabilny krok
# zapisz w `mu_max`, a granicę ze wzoru $2/(M\sigma_x^2)$ w `granica`.
# Wskazówka: przebieg rozbieżny daje ostrzeżenia o przepełnieniu; wyłączysz
# je, licząc wewnątrz `with np.errstate(all="ignore"):`.

# %%
mu_max = granica = None  # TODO
### ROZWIĄZANIE
x, d, h = identification()
granica = 2 / (M * 1.0)
stable = []
for mu in np.arange(0.005, 0.2, 0.005).round(3):
    with np.errstate(all="ignore"):
        _, e, _ = lms(x, d, M, mu)
    tail = e[-500:]
    if np.all(np.isfinite(tail)) and np.mean(tail**2) < 1:
        stable.append(mu)
mu_max = max(stable)
print(f"mu_max = {mu_max}, granica ze wzoru {granica}")

# %%
check.task2(mu_max, granica)

# %% [markdown]
# ## 3. NLMS i niedopasowanie
#
# NLMS dzieli krok przez energię wektora wejściowego:
# $\mathbf{w} \leftarrow \mathbf{w} + \frac{\mu}{\varepsilon + \lVert\mathbf{u}\rVert^2}\,e[n]\,\mathbf{u}[n]$;
# stabilny dla $0 < \mu < 2$ niezależnie od głośności. Gdy $d[n]$ zawiera
# szum, duży krok sprawia, że wagi drżą wokół optimum i błąd końcowy rośnie.
#
# ### Zadanie 3
# Dla danych `identification(20000, noise_db=-30.0)` (szum −30 dB względem
# mocy wejścia; ćwiczenie 2) policz NLMS z $\mu = 0{,}1$; 0,5 i 1 i zapisz
# w słowniku `bledy = {0.1: ..., 0.5: ..., 1.0: ...}` średni kwadrat błędu
# z ostatnich 5000 próbek w dB.
# Porównaj z poziomem szumu, −30 dB. Który krok daje najmniejszy błąd
# końcowy, a który najszybszą zbieżność (spójrz na wykres)?

# %%
x, d, h = identification(20000, noise_db=-30.0)
bledy = None  # TODO
### ROZWIĄZANIE
bledy = {}
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for mu in (0.1, 0.5, 1.0):
    _, e, _ = nlms(x, d, M, mu)
    bledy[mu] = 10 * np.log10(np.mean(e[-5000:] ** 2))
    ax.plot(10 * np.log10(np.convolve(e**2, np.ones(200) / 200, "same")), lw=0.8, label=f"μ = {mu}")
ax.axhline(-30, color="0.5", ls="--")
ax.set_xlim(0, 3000)
ax.legend()
plt.show()
bledy

# %%
check.task3(bledy)

# %% [markdown]
# ## 4. RLS: współczynnik zapominania
#
# RLS minimalizuje ważoną sumę wszystkich dotychczasowych błędów
# $\sum_k \lambda^{n-k} e^2[k]$; jego pamięć to około $1/(1-\lambda)$
# próbek. Krótka pamięć szybko nadąża za zmianą układu.
#
# ### Zadanie 4
# Dane `x, d = changing_system()`: układ zmienia odpowiedź impulsową
# w próbce 2000 (ćwiczenie 3). Policz RLS z $\lambda = 0{,}99$
# i $\lambda = 0{,}9999$ i zapisz w słowniku
# `po_zmianie = {0.99: ..., 0.9999: ...}` średni kwadrat błędu z ostatnich
# 1000 próbek w dB. Narysuj krzywe uczenia.

# %%
x, d = changing_system()
po_zmianie = None  # TODO
### ROZWIĄZANIE
po_zmianie = {}
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for lam in (0.99, 0.9999):
    _, e, _ = rls(x, d, M, lam)
    po_zmianie[lam] = 10 * np.log10(np.mean(e[-1000:] ** 2))
    ax.plot(10 * np.log10(np.convolve(e**2, np.ones(100) / 100, "same") + 1e-12), lw=0.8,
            label=f"λ = {lam}")
ax.axvline(2000, color="0.5", ls="--")
ax.set_xlabel("próbka")
ax.set_ylabel("błąd [dB]")
ax.legend()
plt.show()
po_zmianie

# %%
check.task4(po_zmianie)

# %% [markdown]
# ## 5. Usuwanie echa
#
# Mikrofon zbiera echo — głos odległego rozmówcy przefiltrowany pokojem —
# i głos bliskiego rozmówcy. Filtr adaptacyjny uczy się pokoju i odejmuje
# oszacowane echo. Skuteczność mierzy ERLE:
#
# $$\mathrm{ERLE} = 10\log_{10}\frac{\mathrm{E}\{d^2\}}{\mathrm{E}\{e^2\}}.$$
#
# ### Zadanie 5
# Napisz funkcję `erle(d, e)`, która zwraca ERLE w dB (wartości oczekiwane
# zastąp średnimi).

# %%
def erle(d, e):
    ...  # TODO
    ### ROZWIĄZANIE
    return 10 * np.log10(np.mean(d**2) / np.mean(e**2))


# %%
check.task5(erle)

# %% [markdown]
# ### Zadanie 6
# Scena `x, mic, room = echo_scene()` (16 kHz, 3 s): głos odległy to szum,
# pokój ma odpowiedź o długości 1000 próbek. Wtyczka `echo-canceller`
# dostaje sygnał dwukanałowy `[x, mic]` i zwraca mikrofon bez echa.
# Przetwórz scenę z `taps=512` i `taps=2048` (ćwiczenie 4) i zapisz
# w słowniku `erle_wtyczki = {512: ..., 2048: ...}` ERLE z ostatniej
# sekundy (16 000 próbek) dla obu długości. Filtr o 512 współczynnikach nie obejmuje ogona pokoju:
# policz w `granica_512`, ile dB ERLE pozwala osiągnąć, czyli
# $-10\log_{10}$ ułamka energii `room` leżącej poza pierwszymi 512 próbkami.

# %%
fs_echo = 16000
x, mic, room = echo_scene()
scene = Signal(np.stack([x, mic], axis=1), fs_echo)
erle_wtyczki = granica_512 = None  # TODO
### ROZWIĄZANIE
erle_wtyczki = {}
for taps in (512, 2048):
    e = create("echo-canceller", fs_echo, taps=taps, mu=0.5).apply(scene).samples
    erle_wtyczki[taps] = erle(mic[-fs_echo:], e[-fs_echo:])
granica_512 = -10 * np.log10(np.sum(room[512:] ** 2) / np.sum(room**2))
print(erle_wtyczki, f"granica dla 512: {granica_512:.1f} dB")

# %%
check.task6(erle_wtyczki, granica_512)

# %% [markdown]
# ### Mowa obustronna
#
# Gdy mówi także bliski rozmówca, jego głos jest dla filtru ogromnym
# zakłóceniem; adaptacja rozstraja filtr i echo wraca. Zamrożenie
# adaptacji (`adapt=False`) na czas mowy obustronnej temu zapobiega.
# Ton 300 Hz udaje bliskiego rozmówcę między 1,2 s a 2 s:

# %%
near = np.zeros_like(mic)
t = np.arange(int(0.8 * fs_echo)) / fs_echo
near[int(1.2 * fs_echo):int(2.0 * fs_echo)] = 0.2 * np.sin(2 * np.pi * 300 * t)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for adapt_during in (True, False):
    aec = create("echo-canceller", fs_echo, taps=2048, mu=0.5)
    blocks = []
    for start in range(0, len(x), 256):
        talking = np.any(near[start:start + 256] != 0)
        aec.set_param("adapt", adapt_during or not talking)
        blk = np.stack([x[start:start + 256], mic[start:start + 256] + near[start:start + 256]], 1)
        blocks.append(aec.process(blk)[:, 0])
    residual = np.concatenate(blocks) - near           # echo resztkowe
    level = 10 * np.log10(np.convolve(residual**2, np.ones(400) / 400, "same") + 1e-12)
    ax.plot(np.arange(len(level)) / fs_echo, level, lw=0.8,
            label="adaptacja cały czas" if adapt_during else "zamrożona w czasie mowy")
ax.axvspan(1.2, 2.0, color="0.9")
ax.set_xlabel("Czas [s]")
ax.set_ylabel("echo resztkowe [dB]")
ax.legend()
plt.show()

# %% [markdown]
# Wtyczka na ucho (lewy kanał: głos odległy, prawy: mikrofon z echem
# i tonem bliskiego rozmówcy). Przełącz `adapt` i zmieniaj `taps`:

# %%
panel("echo-canceller", Signal(np.stack([x, mic + near], 1), fs_echo), sr=fs_echo, taps=1024)

# %% [markdown]
# ## Podsumowanie
#
# - Filtr Wienera rozwiązuje równania normalne $\mathbf{R}\mathbf{w} = \mathbf{p}$;
#   filtry adaptacyjne dochodzą do niego krok po kroku.
# - LMS: krok $\mu < 2/(M\sigma_x^2)$, zbieżność spowalnia rozrzut wartości
#   własnych; NLMS normalizuje krok energią wejścia ($0 < \mu < 2$).
# - Większy krok to szybsza zbieżność, ale wyższy błąd końcowy.
# - RLS zbiega po ok. $2M$ próbkach; jego pamięć to $1/(1-\lambda)$ próbek.
# - W usuwaniu echa filtr musi objąć odpowiedź pokoju, a w czasie mowy
#   obustronnej adaptację trzeba zamrozić.
