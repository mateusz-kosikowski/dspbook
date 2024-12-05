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
# # Zajęcia 17. Nieliniowości i przesterowanie
#
# **Cel zajęć.** Zobaczyć i usłyszeć, jakie składowe dodaje przesterowanie,
# zmierzyć THD, sprawdzić wpływ symetrii krzywej na harmoniczne i przekonać
# się, że w świecie cyfrowym przesterowanie wymaga nadpróbkowania.
#
# **W książce:** rozdział 17 (kształtowanie fali, harmoniczne i THD,
# intermodulacja, aliasing i nadpróbkowanie).
#
# Zadania oznaczone **TODO** uzupełniasz sam; komórka pod zadaniem sprawdza
# wynik. Uwaga na głośność: przesterowany sygnał jest głośny.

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

from dspbook.dsp import nonlinear
from dspbook.dsp.response import freq_response
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, panel, plot_spectrum
from dspbook.notebook.checks import lesson17 as check

fs = 48000
t = np.arange(fs) / fs

# %% [markdown]
# ## 1. Kształtowanie fali
#
# Układ bez pamięci $y[n] = f(x[n])$ z krzywą przenoszenia $f$: obcięcie,
# $\tanh(kx)/\tanh k$, wielomian $v - v^3/3$, krzywa niesymetryczna.
# Wysterowanie $k$ mnoży sygnał przed krzywą. Zmieniaj krzywą i $k$;
# po lewej krzywa, po prawej widmo sinusoidy 1 kHz o amplitudzie 0,8
# po przejściu przez nią.

# %%
CURVES = {
    "obcięcie": lambda x, k: nonlinear.hard_clip(k * x),
    "tanh": nonlinear.soft_clip_tanh,
    "wielomian": nonlinear.soft_clip_cubic,
    "niesymetryczna": lambda x, k: nonlinear.asymmetric(x, k, 0.2),
}


def shaping(curve, drive):
    f = CURVES[curve]
    v = np.linspace(-1, 1, 401)
    y = 0.8 * np.sin(2 * np.pi * 1000 * t)
    out = f(y, drive)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 2]})
    a1.plot(v, v, color="0.7", lw=0.8)
    a1.plot(v, f(v, drive))
    a1.set_aspect("equal")
    a1.set_title("krzywa przenoszenia")
    plot_spectrum(out, fs, ax=a2, window="blackman", log_freq=False)
    a2.set_xlim(0, 12000)
    a2.set_ylim(-120, 0)
    return 0.5 * out


explore(shaping, curve=w.Dropdown(options=list(CURVES), value="tanh"),
        drive=w.FloatLogSlider(value=4, base=10, min=-1, max=np.log10(30)))

# %% [markdown]
# ## 2. Harmoniczne i THD
#
# Sinusoida po nieliniowości ma ten sam okres, więc składa się
# z harmonicznych. Miarą zniekształceń jest
#
# $$\mathrm{THD} = \frac{\sqrt{A_2^2 + A_3^2 + A_4^2 + \dots}}{A_1}.$$
#
# ### Zadanie 1
# Napisz funkcję `thd(y, f0, fs)` dla sygnału, w którym mieści się
# całkowita liczba okresów $f_0$ (wtedy harmoniczne leżą dokładnie na
# prążkach FFT i okno nie jest potrzebne). Amplitudy prążków to
# `2 * abs(np.fft.rfft(y)) / len(y)`; harmoniczna $k$ leży w prążku
# $k \cdot f_0 \cdot N / f_s$. Uwzględnij wszystkie harmoniczne poniżej
# $f_s/2$.

# %%
def thd(y, f0, fs):
    ...  # TODO
    ### ROZWIĄZANIE
    A = 2 * np.abs(np.fft.rfft(y)) / len(y)
    k0 = int(round(f0 * len(y) / fs))
    harmonics = A[2 * k0::k0]
    return np.sqrt(np.sum(harmonics**2)) / A[k0]


# %%
check.task1(thd)

# %% [markdown]
# ### Zadanie 2
# Policz THD obcięcia sinusoidy 1 kHz o amplitudzie 1 (1 s) na poziomie
# 0,5, 0,25 i 0,1 (`nonlinear.hard_clip(x, poziom)`, ćwiczenie 3) i zapisz
# w słowniku `thd_obciecie = {0.5: ..., 0.25: ..., 0.1: ...}`. Do jakiej wartości dąży THD, gdy sinusoida
# zamienia się w falę prostokątną? Zapisz ją w `granica` — zmierzoną dla
# `np.sign(x)` albo policzoną z szeregu Fouriera (harmoniczne fali
# prostokątnej mają amplitudy $1/k$ dla nieparzystych $k$). Dlaczego
# pomiar daje trochę mniej niż teoria?

# %%
x = np.sin(2 * np.pi * 1000 * t)
thd_obciecie = granica = None  # TODO
### ROZWIĄZANIE
thd_obciecie = {lv: thd(nonlinear.hard_clip(x, lv), 1000.0, fs) for lv in (0.5, 0.25, 0.1)}
granica = thd(np.sign(x), 1000.0, fs)
print(thd_obciecie, f"pomiar {granica:.4f}, teoria {np.sqrt(np.pi**2 / 8 - 1):.4f}")

# %%
check.task2(thd_obciecie, granica)

# %% [markdown]
# ### Zadanie 3
# Policz THD pełnoskalowej sinusoidy po krzywej $\tanh(kx)/\tanh k$
# (`nonlinear.soft_clip_tanh(x, k)`) dla $k = 1{,}5$, 2 i 4. Wyniki zapisz
# w słowniku `thd_tanh = {1.5: ..., 2: ..., 4: ...}`. Książka podaje dla
# $k = 2$ ok. 17 %.

# %%
thd_tanh = None  # TODO
### ROZWIĄZANIE
thd_tanh = {k: thd(nonlinear.soft_clip_tanh(x, k), 1000.0, fs) for k in (1.5, 2, 4)}
thd_tanh

# %%
check.task3(thd_tanh)

# %% [markdown]
# ### Zadanie 4
# Krzywa nieparzysta, $f(-x) = -f(x)$, daje tylko nieparzyste harmoniczne;
# przesunięcie punktu pracy dodaje parzyste. Dla sinusoidy 1 kHz
# o amplitudzie 0,8 zmierz poziom drugiej harmonicznej względem
# podstawowej (w dB) po krzywej `nonlinear.soft_clip_tanh(x, 4)` i po
# `nonlinear.asymmetric(x, 4, 0.2)` (rys. 17.2). Zapisz w `h2_sym`
# i `h2_asym`. Amplitudy harmonicznych bierz z prążków FFT jak w zadaniu 1;
# żeby uniknąć logarytmu z zera, dodaj do amplitudy $10^{-300}$.

# %%
x8 = 0.8 * np.sin(2 * np.pi * 1000 * t)
h2_sym = h2_asym = None  # TODO
### ROZWIĄZANIE
def h2_db(y):
    A = 2 * np.abs(np.fft.rfft(y)) / len(y)
    return 20 * np.log10(A[2000] / A[1000] + 1e-300)


h2_sym = h2_db(nonlinear.soft_clip_tanh(x8, 4))
h2_asym = h2_db(nonlinear.asymmetric(x8, 4, 0.2))
print(f"symetryczna {h2_sym:.1f} dB, niesymetryczna {h2_asym:.2f} dB")

# %%
check.task4(h2_sym, h2_asym)

# %% [markdown]
# ### Intermodulacja
# Dwa tony przez nieliniowość dają składowe $|m f_1 \pm n f_2|$, które nie
# są harmonicznymi żadnego z nich. Porównaj tercję wielką w stroju
# naturalnym (400 i 500 Hz, 5:4) z temperowaną (400 Hz i $400 \cdot 2^{4/12}$)
# oraz kwintę (400 i 600 Hz): które brzmi czyściej po przesterowaniu?

# %%
def intermod(interval, drive):
    f2 = {"tercja 5:4": 500.0, "tercja temperowana": 400 * 2 ** (4 / 12),
          "kwinta 3:2": 600.0}[interval]
    y = nonlinear.soft_clip_tanh(0.4 * np.sin(2 * np.pi * 400 * t)
                                 + 0.4 * np.sin(2 * np.pi * f2 * t), drive)
    ax = plot_spectrum(y, fs, window="blackman", log_freq=False)
    ax.set_xlim(0, 3000)
    ax.set_ylim(-100, 0)
    return 0.5 * y


explore(intermod, interval=w.Dropdown(options=["tercja 5:4", "tercja temperowana", "kwinta 3:2"]),
        drive=w.FloatSlider(value=3, min=0.5, max=10, step=0.5))

# %% [markdown]
# ## 3. Aliasing i nadpróbkowanie
#
# Harmoniczne powyżej $f_s/2$ zawijają się w pasmo jako składowe
# niezwiązane harmonicznie z dźwiękiem. Nadpróbkowanie $\times L$ daje im
# miejsce, a filtr przed decymacją je usuwa. Posłuchaj wtyczki
# `distortion` i zmieniaj `oversample` (ćwiczenie 4).

# %%
panel("distortion", "saw-polyblep-110", drive=8.0, oversample=1)

# %% [markdown]
# ### Zadanie 5
# Sinusoida 3150 Hz o amplitudzie 0,9 (1 s) po krzywej $\tanh$ z $k = 8$
# (rys. 17.3). Dla $L = 1, 2, 4, 8$ policz
# `nonlinear.oversampled(lambda v: nonlinear.soft_clip_tanh(v, 8.0), x, L)`,
# widmo z oknem Blackmana (`amplitude_spectrum(y, fs, "blackman")`)
# i poziom najsilniejszej składowej zawiniętej w dBFS: największy prążek
# poza okolicami harmonicznych (dalej niż 10 Hz od $k \cdot 3150$ Hz,
# $k = 1, \dots, 7$) i poza składową stałą (poniżej 10 Hz). Wyniki zapisz
# w słowniku `aliasy = {1: ..., 2: ..., 4: ..., 8: ...}`.

# %%
x = 0.9 * np.sin(2 * np.pi * 3150 * t)
aliasy = None  # TODO
### ROZWIĄZANIE
aliasy = {}
for L in (1, 2, 4, 8):
    y = nonlinear.oversampled(lambda v: nonlinear.soft_clip_tanh(v, 8.0), x, L)
    f, mag = amplitude_spectrum(y, fs, "blackman")
    keep = f >= 10
    for k in range(1, 8):
        keep &= np.abs(f - k * 3150) > 10
    aliasy[L] = to_db(mag[keep].max())
aliasy

# %%
check.task5(aliasy)

# %% [markdown]
# ### Zadanie 6
# Krzywa niesymetryczna dodaje składową stałą, którą usuwa filtr
# $y[n] = x[n] - x[n-1] + R\,y[n-1]$ (ćwiczenie 5). Dla $R = 0{,}995$
# i $f_s = 48$ kHz wyznacz jego charakterystykę
# (`freq_response([1, -1], [1, -R], n=65536, sr=fs)`) i znajdź
# częstotliwość, przy której tłumi o 3 dB (najbliższą −3,01 dB); zapisz
# w `f_3dB`. Przybliżenie $(1 - R) f_s / 2\pi$ zapisz w `przyblizenie`.

# %%
R = 0.995
f_3dB = przyblizenie = None  # TODO
### ROZWIĄZANIE
f, H = freq_response([1, -1], [1, -R], n=65536, sr=fs)
f_3dB = f[np.argmin(np.abs(to_db(H) + 3.0103))]
przyblizenie = (1 - R) * fs / (2 * np.pi)
print(f"f_3dB = {f_3dB:.2f} Hz, przybliżenie {przyblizenie:.2f} Hz")

# %%
check.task6(f_3dB, przyblizenie)

# %% [markdown]
# ## Podsumowanie
#
# - Kształtowanie fali $y = f(x)$ tworzy harmoniczne; wielomian stopnia $K$
#   — do $K$-tej, obcięcie i $\tanh$ — nieskończenie wiele.
# - Krzywa nieparzysta daje tylko nieparzyste harmoniczne; przesunięcie
#   punktu pracy dodaje parzyste i składową stałą (usuwa ją filtr DC).
# - Dwa tony dają produkty intermodulacyjne $|m f_1 \pm n f_2|$; dlatego
#   przesterowany akord brzmi chropowato, a kwinta czysto.
# - Harmoniczne powyżej $f_s/2$ zawijają się; nadpróbkowanie zmniejsza
#   aliasing o dziesiątki dB, ale go nie usuwa.
