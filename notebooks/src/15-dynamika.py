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
# # Zajęcia 15. Dynamika i pomiar głośności
#
# **Cel zajęć.** Poznać detektory poziomu, charakterystykę kompresora,
# wpływ ataku i zwolnienia, limiter i bramkę, a potem zmierzyć głośność
# w LUFS i wartość szczytową rzeczywistą.
#
# **W książce:** rozdział 15 (detektory poziomu, charakterystyka statyczna
# kompresora, atak i zwolnienie, limiter z wyprzedzeniem, ekspander
# i bramka, LUFS, wartość szczytowa rzeczywista).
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
from dspbook.dsp import dynamics
from dspbook.dsp.loudness import integrated_loudness, true_peak
from dspbook.notebook import demo, explore, panel
from dspbook.notebook.checks import lesson15 as check

fs = 48000

# %% [markdown]
# ## 1. Detektory poziomu
#
# Detektor szczytowy to filtr jednobiegunowy, który rośnie ze stałą ataku,
# a opada ze stałą zwolnienia:
# $e[n] = a\,e[n-1] + (1-a)\,|x[n]|$, $a = e^{-1000/(\text{ms} \cdot f_s)}$.
# Detektor RMS wygładza moc. Dwa uderzenia 120 Hz, krótkie i długie
# (rys. 15.1):

# %%
t = np.arange(int(0.6 * fs)) / fs
hits = np.sin(2 * np.pi * 120 * t) * (np.exp(-t / 0.02) * (t < 0.3)
                                      + np.exp(-(t - 0.3) / 0.15) * (t >= 0.3))


def detectors(attack_ms, release_ms, rms_ms):
    peak = dynamics.envelope_peak(hits, fs, attack_ms, release_ms)
    rms = dynamics.envelope_rms(hits, fs, rms_ms)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.plot(t, hits, color="0.75", lw=0.5, label="sygnał")
    ax.plot(t, peak, label="szczytowy")
    ax.plot(t, rms, label="RMS")
    ax.set_xlabel("Czas [s]")
    ax.legend()


explore(detectors, attack_ms=w.FloatLogSlider(value=1, base=10, min=-1, max=2),
        release_ms=w.FloatLogSlider(value=100, base=10, min=0, max=3),
        rms_ms=w.FloatLogSlider(value=50, base=10, min=0, max=3))

# %% [markdown]
# ### Zadanie 1
# Ile próbek potrzebuje detektor szczytowy o ataku 10 ms przy 44,1 kHz,
# żeby po skoku sygnału osiągnąć 90 % wartości końcowej (ćwiczenie 2)?
# Po $n$ próbkach brakuje $a^n$ wartości końcowej. Zapisz liczbę
# w `probki` (możesz zaokrąglić w górę).

# %%
probki = None  # TODO
### ROZWIĄZANIE
a = dynamics.time_constant(10, 44100)
probki = np.log(0.1) / np.log(a)
print(f"{probki:.1f} próbki, czyli {probki / 44100 * 1000:.1f} ms")

# %%
check.task1(probki)

# %% [markdown]
# ## 2. Charakterystyka statyczna kompresora
#
# Powyżej progu $T$ każde $R$ dB nadmiaru na wejściu daje 1 dB na wyjściu:
# $y = T + (x - T)/R$. Miękkie kolano o szerokości $W$ łagodzi przejście
# wokół progu (wzór 15.2). Funkcja `dynamics.compressor_gain(x, T, R, W)`
# zwraca zmianę wzmocnienia $g = y - x$ w dB.

# %%
def curve(threshold_db, ratio, knee_db):
    x = np.linspace(-60, 0, 601)
    y = x + dynamics.compressor_gain(x, threshold_db, ratio, knee_db)
    fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
    ax.plot(x, x, color="0.7", ls="--")
    ax.plot(x, y)
    ax.set_xlabel("wejście [dBFS]")
    ax.set_ylabel("wyjście [dBFS]")
    ax.set_aspect("equal")


explore(curve, threshold_db=w.FloatSlider(value=-24, min=-60, max=0, step=1),
        ratio=w.FloatLogSlider(value=4, base=10, min=0, max=2),
        knee_db=w.FloatSlider(value=6, min=0, max=24, step=1))

# %% [markdown]
# ### Zadanie 2
# Kompresor o progu −18 dBFS, stopniu 3:1 i twardym kolanie (ćwiczenie 1):
# wyznacz poziom wyjściowy dla wejścia −30, −18 i −6 dBFS i zapisz go
# w słowniku `wyjscie = {-30: ..., -18: ..., -6: ...}`. O ile ściszy
# poziom równy progowi miękkie kolano 6 dB? Zmianę wzmocnienia w dB
# (liczbę ujemną) zapisz w `kolano`.

# %%
wyjscie = kolano = None  # TODO
### ROZWIĄZANIE
T, R = -18.0, 3.0
wyjscie = {x: (x if x <= T else T + (x - T) / R) for x in (-30, -18, -6)}
kolano = dynamics.compressor_gain(np.array([T]), T, R, 6.0)[0]
print(wyjscie, kolano)

# %%
check.task2(wyjscie, kolano)

# %% [markdown]
# ## 3. Atak i zwolnienie
#
# Wzmocnienie zmienia się z czasem ataku i zwolnienia. Posłuchaj pętli
# perkusyjnej przez kompresor i zmieniaj `attack_ms`:

# %%
panel("compressor", "drum-loop-120", threshold_db=-30.0, ratio=8.0, attack_ms=1.0)

# %% [markdown]
# ### Zadanie 3
# Skompresuj pętlę `drum-loop-120` wtyczką `compressor` z `threshold_db=-30`,
# `ratio=8` i atakiem 1 ms oraz 30 ms (pozostałe parametry domyślne;
# ćwiczenie 3). Szczyty wyników w dBFS zapisz w `szczyt_1ms`
# i `szczyt_30ms`. *Pytanie:* dlaczego przy długim ataku szczyty są
# znacznie wyższe? Porównaj przebiegi pod zadaniem.

# %%
perkusja = demo("drum-loop-120")
szczyt_1ms = szczyt_30ms = None  # TODO
### ROZWIĄZANIE
wyniki = {}
for at in (1, 30):
    wyniki[at] = create("compressor", fs, threshold_db=-30, ratio=8, attack_ms=at).apply(perkusja)
szczyt_1ms = 20 * np.log10(np.max(np.abs(wyniki[1].samples)))
szczyt_30ms = 20 * np.log10(np.max(np.abs(wyniki[30].samples)))
print(f"atak 1 ms: {szczyt_1ms:.2f} dBFS, atak 30 ms: {szczyt_30ms:.2f} dBFS")

# %%
check.task3(szczyt_1ms, szczyt_30ms)
check.plot_task3()

# %% [markdown]
# ## 4. Limiter i bramka
#
# Limiter z wyprzedzeniem widzi szczyt, zanim ten dotrze do wyjścia, i nigdy
# nie przekracza pułapu; płaci za to opóźnieniem. Bramka (ekspander w dół)
# ścisza to, co leży poniżej progu.

# %%
panel("limiter", "drum-loop-120", ceiling_db=-12.0)

# %%
panel("gate", "noisy-chord", threshold_db=-30.0)

# %% [markdown]
# ### Zadanie 4
# Ekspander w dół: poniżej progu $T$ wzmocnienie wynosi
# $g = \max\bigl((R - 1)(x - T),\ g_{\min}\bigr)$, powyżej $g = 0$.
# Dla bramki o progu −45 dBFS, $R = 10$ i zakresie −60 dB policz zmianę
# wzmocnienia dla poziomów −40, −50 i −60 dBFS i zapisz ją w liście
# `bramka` (w tej kolejności).

# %%
bramka = None  # TODO
### ROZWIĄZANIE
bramka = [max((10 - 1) * (x + 45), -60.0) if x < -45 else 0.0 for x in (-40, -50, -60)]
bramka

# %%
check.task4(bramka)

# %% [markdown]
# ## 5. Głośność w LUFS
#
# Głośność według ITU-R BS.1770 to moc sygnału po filtrze ważącym K,
# liczona w blokach 400 ms z bramkowaniem; w LUFS. Telewizja i radio
# normalizują nagrania do −23 LUFS (EBU R 128).
#
# ### Zadanie 5
# Zmierz głośność zintegrowaną (`integrated_loudness(x, fs)`) dźwięków
# `guitar-strum`, `fm-bell` i `drum-loop-120`, wyrównaj każdy do −23 LUFS
# wtyczką `gain` (parametr `db`, `ramp_ms=0`) i zmierz ponownie
# (ćwiczenie 4). Wyniki po normalizacji zapisz w słowniku
# `po_normalizacji` (klucze: nazwy dźwięków).

# %%
po_normalizacji = None  # TODO
### ROZWIĄZANIE
po_normalizacji = {}
for name in ("guitar-strum", "fm-bell", "drum-loop-120"):
    s = demo(name)
    przed = integrated_loudness(s.samples, fs)
    y = create("gain", fs, db=-23 - przed, ramp_ms=0.0).apply(s)
    po_normalizacji[name] = integrated_loudness(y.samples, fs)
    print(f"{name:15s} {przed:7.2f} LUFS → {po_normalizacji[name]:.2f} LUFS")

# %%
check.task5(po_normalizacji)

# %% [markdown]
# ## 6. Wartość szczytowa rzeczywista
#
# Szczyt sygnału ciągłego może leżeć między próbkami. Sinusoida $f_s/4$
# o amplitudzie 1 i fazie $\pi/4$ ma wszystkie próbki równe $\pm 0{,}707$,
# czyli szczyt próbek −3,01 dBFS, choć po przetworniku ma amplitudę 1.
# Funkcja `true_peak` mierzy szczyt po nadpróbkowaniu.
#
# ### Zadanie 6
# Przepuść tę sinusoidę (1 s) przez wtyczkę `limiter` z pułapem −1 dBFS
# i zmierz szczyt próbek wyniku w dBFS (`szczyt_probek`) oraz jego
# wartość szczytową rzeczywistą w dBTP (`szczyt_rzeczywisty`;
# ćwiczenie 5). *Pytanie:* dlaczego pułap nie został zachowany i jak
# zmienić detektor limitera?

# %%
x = np.sin(np.pi / 2 * np.arange(fs) + np.pi / 4)
szczyt_probek = szczyt_rzeczywisty = None  # TODO
### ROZWIĄZANIE
y = create("limiter", fs, ceiling_db=-1).apply(Signal(x, fs)).samples
szczyt_probek = 20 * np.log10(np.max(np.abs(y)))
szczyt_rzeczywisty = true_peak(y, fs)
print(f"szczyt próbek {szczyt_probek:.2f} dBFS, rzeczywisty {szczyt_rzeczywisty:.2f} dBTP")

# %%
check.task6(szczyt_probek, szczyt_rzeczywisty)

# %% [markdown]
# ## Podsumowanie
#
# - Detektor szczytowy reaguje szybko i wolno opada; detektor RMS mierzy
#   moc, bliższą odczuciu głośności.
# - Powyżej progu kompresor zamienia każde $R$ dB nadmiaru w 1 dB; miękkie
#   kolano łagodzi przejście.
# - Długi atak przepuszcza początek uderzenia; krótki ścina szczyty, ale
#   może zniekształcać bas.
# - Limiter z wyprzedzeniem gwarantuje pułap próbek kosztem opóźnienia;
#   szczyt między próbkami wymaga detektora na sygnale nadpróbkowanym.
# - Głośność mierzymy w LUFS i normalizujemy do niej, a nie do szczytu.
