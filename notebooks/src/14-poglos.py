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
# # Zajęcia 14. Pogłos
#
# **Cel zajęć.** Oszacować i zmierzyć czas pogłosu, zrozumieć, dlaczego
# pętla sprzężenia ma wzmocnienie zależne od opóźnienia, i porównać pogłos
# Schroedera, sieć FDN i pogłos splotowy.
#
# **W książce:** rozdział 14 (odpowiedź impulsowa sali, czas pogłosu
# i krzywa zaniku energii, pogłos Schroedera, sieci FDN, pogłos splotowy).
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
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display

from dspbook import Signal, create, write_wav
from dspbook.dsp import reverb
from dspbook.dsp.delay import schroeder_allpass
from dspbook.notebook import demo, explore, panel, play
from dspbook.notebook.checks import lesson14 as check

fs = 48000

# %% [markdown]
# ## 1. Czas pogłosu sali
#
# Wzór Sabine'a szacuje czas, w którym energia pogłosu spada o 60 dB:
#
# $$\mathrm{RT}_{60} \approx 0{,}161\,\frac{V}{A},$$
#
# gdzie $V$ to objętość [m³], a $A = \alpha S$ to chłonność: średni
# współczynnik pochłaniania razy powierzchnia ścian, sufitu i podłogi [m²].
#
# ### Zadanie 1
# Oszacuj czas pogłosu sali lekcyjnej $12 \times 8 \times 3{,}5$ m o średnim
# współczynniku pochłaniania 0,15 (`rt60_sali`, w sekundach). Ile razy
# trzeba zwiększyć chłonność, żeby czas pogłosu spadł do 0,6 s
# (`ile_razy`)? (ćwiczenie 1)

# %%
rt60_sali = ile_razy = None  # TODO
### ROZWIĄZANIE
V = 12 * 8 * 3.5
S = 2 * (12 * 8 + 12 * 3.5 + 8 * 3.5)
rt60_sali = 0.161 * V / (0.15 * S)
ile_razy = rt60_sali / 0.6
print(f"RT60 = {rt60_sali:.2f} s, chłonność × {ile_razy:.2f}")

# %%
check.task1(rt60_sali, ile_razy)

# %% [markdown]
# ## 2. Pętla ze sprzężeniem
#
# Sygnał krążący w pętli o opóźnieniu $D$ próbek i wzmocnieniu $g$ traci
# przy każdym obiegu $20\log_{10} g$ dB. Żeby spadł o 60 dB w czasie
# $\mathrm{RT}_{60}$,
#
# $$g = 10^{-3D/(\mathrm{RT}_{60} f_s)}.$$
#
# ### Zadanie 2
# Wyznacz wzmocnienie pętli o opóźnieniu 2000 próbek przy $f_s = 44{,}1$ kHz
# i $\mathrm{RT}_{60} = 1$ s (`g`). Ile obiegów pętli mieści się w tym czasie
# (`obiegi`)? (ćwiczenie 2)

# %%
g = obiegi = None  # TODO
### ROZWIĄZANIE
g = 10 ** (-3 * 2000 / (1.0 * 44100))
obiegi = 1.0 * 44100 / 2000
print(f"g = {g:.4f}, {obiegi:.2f} obiegu")

# %%
check.task2(g, obiegi)

# %% [markdown]
# ## 3. Pogłos Schroedera
#
# Cztery równoległe filtry grzebieniowe i dwa szeregowe filtry
# wszechprzepustowe. Grzebienie dają zanik, filtry wszechprzepustowe
# zagęszczają odbicia, nie zmieniając barwy. Posłuchaj i porównaj
# z siecią FDN poniżej.

# %%
panel("schroeder-reverb", "drum-loop-120", rt60=1.5, mix=0.3)

# %% [markdown]
# ### Zadanie 3
# Filtr wszechprzepustowy Schroedera,
# $y[n] = -g\,x[n] + x[n-D] + g\,y[n-D]$, zachowuje energię: suma kwadratów
# jego odpowiedzi impulsowej wynosi 1 (ćwiczenie 3). Sprawdź to
# numerycznie: przepuść impuls o długości 1 s przez
# `schroeder_allpass(x, 240, 0.7)` i zapisz sumę kwadratów w `energia`.

# %%
energia = None  # TODO
### ROZWIĄZANIE
x = np.zeros(fs)
x[0] = 1.0
energia = np.sum(schroeder_allpass(x, 240, 0.7) ** 2)
energia

# %%
check.task3(energia)

# %% [markdown]
# ## 4. Krzywa zaniku energii i T30
#
# Krzywa zaniku energii (EDC) sumuje energię odpowiedzi „od końca”:
# $\mathrm{EDC}[n] = \sum_{k \ge n} h[k]^2$. Dla zaniku wykładniczego jest
# w dB prostą. T30 to czas wyznaczony z nachylenia prostej między −5 dB
# a −35 dB, przedłużonej do −60 dB (`reverb.decay_time`).

# %%
def edc(rt60, damping):
    imp = np.zeros(int(0.1 * fs))
    imp[0] = 1.0
    h = create("fdn-reverb", fs, rt60=rt60, damping=damping, mix=1.0).apply(Signal(imp, fs))
    curve = reverb.energy_decay_curve(h.samples)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    t = np.arange(h.n) / fs
    a1.plot(t, h.samples, lw=0.5)
    a1.set_xlabel("Czas [s]")
    a1.set_title("odpowiedź impulsowa")
    a2.plot(t, curve)
    a2.axhline(-60, color="0.6", ls="--")
    a2.set_ylim(-80, 2)
    a2.set_xlabel("Czas [s]")
    a2.set_title(f"EDC, T30 = {reverb.decay_time(h.samples, fs):.2f} s")
    return h


explore(edc, rt60=w.FloatSlider(value=1.5, min=0.2, max=4, step=0.1),
        damping=w.FloatSlider(value=0.3, min=0, max=0.9, step=0.05))

# %% [markdown]
# ### Zadanie 4
# Zmierz T30 wtyczki `fdn-reverb` dla nastaw $\mathrm{RT}_{60}$ = 1 s i 3 s,
# z tłumieniem 0 i 0,3 (ćwiczenie 4). Odpowiedź impulsową dostaniesz,
# przepuszczając przez wtyczkę z `mix=1.0` impuls o długości 0,1 s
# (`apply` dokłada wybrzmienie). Wyniki zapisz w słowniku
# `t30 = {(1, 0.0): ..., (1, 0.3): ..., (3, 0.0): ..., (3, 0.3): ...}`.
# *Pytanie:* dlaczego z tłumieniem czas wychodzi krótszy niż nastawa?

# %%
t30 = None  # TODO
### ROZWIĄZANIE
t30 = {}
imp = np.zeros(int(0.1 * fs))
imp[0] = 1.0
for rt in (1, 3):
    for d in (0.0, 0.3):
        h = create("fdn-reverb", fs, rt60=rt, damping=d, mix=1.0).apply(Signal(imp, fs))
        t30[(rt, d)] = reverb.decay_time(h.samples, fs)
t30

# %%
check.task4(t30)

# %% [markdown]
# ## 5. Sieć FDN: dlaczego macierz?
#
# Osiem linii opóźniających połączonych macierzą Hadamarda: każde wyjście
# trafia do wszystkich wejść, więc liczba odbić rośnie z czasem
# lawinowo. Posłuchaj:

# %%
panel("fdn-reverb", "guitar-strum", rt60=2.0, damping=0.3, mix=0.35)

# %% [markdown]
# ### Zadanie 5
# Zastąp w klasie `reverb.FDN` macierz Hadamarda macierzą jednostkową
# (po utworzeniu: `fdn.A = np.eye(8)`); sieć staje się ośmioma niezależnymi
# grzebieniami (ćwiczenie 5). Dla obu wersji (`reverb.FDN(fs, 1.5, 0.0)`)
# przepuść impuls o długości 0,3 s (`fdn.process(x)`) i policz, ile próbek
# odpowiedzi ma moduł większy niż $10^{-9}$. Wyniki zapisz w słowniku
# `niezerowe = {"hadamard": ..., "eye": ...}`. Posłuchaj obu odpowiedzi
# pod zadaniem.

# %%
x = np.zeros(int(0.3 * fs))
x[0] = 1.0
niezerowe = None  # TODO
### ROZWIĄZANIE
niezerowe = {}
odpowiedzi = {}
for key in ("hadamard", "eye"):
    fdn = reverb.FDN(fs, 1.5, 0.0)
    if key == "eye":
        fdn.A = np.eye(8)
    odpowiedzi[key] = fdn.process(x)
    niezerowe[key] = int(np.sum(np.abs(odpowiedzi[key]) > 1e-9))
niezerowe

# %%
check.task5(niezerowe)
for key in ("hadamard", "eye"):
    print(key)
    display(play(check.fdn_impulse(key, 2.0), fs, normalize=True))

# %% [markdown]
# ## 6. Pogłos splotowy
#
# Splot z odpowiedzią impulsową zmierzoną (albo wygenerowaną) daje
# dokładnie taki pogłos jak w tej odpowiedzi. Wtyczka `convolution-reverb`
# liczy go splotem blokowym (podział na fragmenty po `block` próbek).
#
# ### Zadanie 6
# Zapisz odpowiedź impulsową `fdn-reverb` (`rt60=1`, `damping=0`, `mix=1`,
# impuls 0,1 s) do pliku WAV i przepuść gitarę przez `convolution-reverb`
# z tą odpowiedzią i `mix=0.4`, a potem przez `fdn-reverb` z tymi samymi
# nastawami (ćwiczenie 6). Posłuchaj obu wyników: pogłos splotowy jest
# wyraźnie głośniejszy. Wtyczka `convolution-reverb` normalizuje odpowiedź
# do energii 1. Policz energię odpowiedzi FDN, $\sqrt{\sum h^2}$, i zapisz
# ją w `energia_ir`. Ile razy głośniej (i o ile decybeli) brzmi pogłos
# splotowy?

# %%
katalog = Path(tempfile.mkdtemp())
imp = np.zeros(int(0.1 * fs))
imp[0] = 1.0
gitara = demo("guitar-strum")
energia_ir = None  # TODO
### ROZWIĄZANIE
ir = create("fdn-reverb", fs, rt60=1.0, damping=0.0, mix=1.0).apply(Signal(imp, fs))
write_wav(katalog / "ir.wav", ir, "float32")
splot = create("convolution-reverb", fs, ir=str(katalog / "ir.wav"), mix=0.4).apply(gitara)
siec = create("fdn-reverb", fs, rt60=1.0, damping=0.0, mix=0.4).apply(gitara)
energia_ir = np.sqrt(np.sum(ir.samples ** 2))
print(f"energia odpowiedzi FDN: {energia_ir:.3f}")
display(w.HBox([w.VBox([w.Label("convolution-reverb"), play(splot)]),
                w.VBox([w.Label("fdn-reverb"), play(siec)])]))

# %%
check.task6(energia_ir)

# %% [markdown]
# ## Podsumowanie
#
# - Czas pogłosu sali szacuje wzór Sabine'a; mierzy się go z nachylenia
#   krzywej zaniku energii (T30).
# - Wzmocnienie pętli zależy od jej opóźnienia: dłuższa pętla robi mniej
#   obiegów na sekundę, więc może tracić mniej przy każdym.
# - Filtr wszechprzepustowy zagęszcza odbicia, nie zmieniając energii.
# - W sieci FDN macierz ortogonalna miesza linie bez zmiany energii, a liczba
#   odbić rośnie lawinowo; tłumienie skraca pogłos wysokich częstotliwości.
# - Pogłos splotowy odtwarza dokładnie daną odpowiedź impulsową; jego poziom
#   zależy od skalowania tej odpowiedzi.
