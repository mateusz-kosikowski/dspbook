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
# # Zajęcia 18. Dźwięk przestrzenny
#
# **Cel zajęć.** Porównać prawa panoramowania, użyć stereofonii M/S do
# regulacji szerokości bazy, policzyć różnice międzyuszne (ITD, ILD)
# i usłyszeć kierunek w modelu kulistej głowy.
#
# **W książce:** rozdział 18 (panoramowanie, stereofonia M/S, ITD i ILD,
# model kulistej głowy Browna–Dudy, HRTF).
#
# **Słuchawki.** Przykłady binauralne działają tylko na słuchawkach:
# z głośników do każdego ucha docierają oba kanały i różnice międzyuszne
# znikają. Sygnał stereo to macierz o dwóch kolumnach: 0 = lewy, 1 = prawy;
# azymut 0° to przód, +90° prawo, −90° lewo.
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
from dspbook.dsp import spatial
from dspbook.dsp.spectrum import welch_psd
from dspbook.notebook import demo, explore, panel
from dspbook.notebook.checks import lesson18 as check

fs = 48000

# %% [markdown]
# ## 1. Panoramowanie
#
# Prawo liniowe $L = (1-p)/2$, $R = (1+p)/2$ ma w środku moc o 3 dB
# mniejszą niż na skrajach. Prawo stałej mocy
# $L = \cos\frac{(p+1)\pi}{4}$, $R = \sin\frac{(p+1)\pi}{4}$ trzyma
# $L^2 + R^2 = 1$, ale po zsumowaniu do mono daje w środku +3 dB.

# %%
def pan_laws(p):
    pp = np.linspace(-1, 1, 201)
    lin = np.stack([(1 - pp) / 2, (1 + pp) / 2])
    ang = (pp + 1) * np.pi / 4
    cp = np.stack([np.cos(ang), np.sin(ang)])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    for g, name in ((lin, "liniowe"), (cp, "stałej mocy")):
        a1.plot(pp, 10 * np.log10(np.maximum((g**2).sum(axis=0), 1e-12)), label=name)
        a2.plot(pp, 20 * np.log10(np.maximum(g.sum(axis=0), 1e-12)), label=name)
    for ax, title in ((a1, "moc L² + R² [dB]"), (a2, "suma mono L + R [dB]")):
        ax.axvline(p, color="0.6", ls="--")
        ax.set_title(title)
        ax.set_xlabel("pozycja p")
        ax.set_ylim(-7, 4)
        ax.legend()
    return spatial.pan_constant_power(0.5 * demo("chord-c-major").samples, p)


explore(pan_laws, p=w.FloatSlider(value=0, min=-1, max=1, step=0.05))

# %% [markdown]
# ### Zadanie 1
# Policz ze wzoru Woodwortha $\mathrm{ITD} = \frac{a}{c}(\theta + \sin\theta)$
# ITD dla azymutu 45° (`spatial.itd_woodworth(45)`, ćwiczenie 1) i zapisz
# w `itd_45` (w sekundach). Ilu próbkom odpowiada przy 48 kHz
# (`probki_45`)? Jaka jest różnica faz między uszami dla tonu 1 kHz,
# w stopniach (`faza_1k`)? Czy przekracza pół okresu?

# %%
itd_45 = probki_45 = faza_1k = None  # TODO
### ROZWIĄZANIE
itd_45 = spatial.itd_woodworth(45)
probki_45 = itd_45 * fs
faza_1k = 360 * 1000 * itd_45
print(f"ITD = {itd_45 * 1e6:.0f} µs = {probki_45:.1f} próbki, faza {faza_1k:.0f}°")

# %%
check.task1(itd_45, probki_45, faza_1k)

# %% [markdown]
# ### Zadanie 2
# Konsole stosują prawa kompromisowe ze spadkiem 4,5 dB na kanał
# w środku (ćwiczenie 2). Podnieś oba wzmocnienia prawa stałej mocy do
# potęgi $\gamma$ dobranej tak, żeby w środku każdy kanał miał −4,5 dB.
# Napisz funkcję `pan_45(p)`, która zwraca parę `(L, R)` dla pozycji $p$.

# %%
def pan_45(p):
    ...  # TODO
    ### ROZWIĄZANIE
    gamma = np.log(10 ** (-4.5 / 20)) / np.log(np.cos(np.pi / 4))
    ang = (p + 1) * np.pi / 4
    return np.cos(ang) ** gamma, np.sin(ang) ** gamma


# %%
check.task2(pan_45)

# %% [markdown]
# ## 2. Stereofonia M/S
#
# $M = (L + R)/2$, $S = (L - R)/2$; dekodowanie: $L = M + S$, $R = M - S$.
# Mnożąc $S$ przez $w$, regulujemy szerokość bazy: $w = 0$ to mono,
# $w = 1$ bez zmian, $w > 1$ szerzej.
#
# ### Zadanie 3
# Napisz funkcję `ms_width(stereo, w)` (macierz $n \times 2$ na wejściu
# i wyjściu) wprost ze wzorów, bez funkcji z `spatial`.

# %%
def ms_width(stereo, w):
    ...  # TODO
    ### ROZWIĄZANIE
    L, R = stereo[:, 0], stereo[:, 1]
    M, S = (L + R) / 2, w * (L - R) / 2
    return np.stack([M + S, M - S], axis=-1)


# %%
check.task3(ms_width)

# %% [markdown]
# Szerokość bazy na słuchawkach: najpierw szum różowy z kierunku 60°
# (model głowy), potem regulator szerokości (ćwiczenie 3). Przy
# `width = 0` obraz staje się mono.

# %%
pink = create("pink-noise", fs, seed=0).generate(2.0)
binaural_pink = create("binaural", fs, azimuth=60.0).apply(pink)
panel("stereo-width", binaural_pink, width=1.5)

# %% [markdown]
# ## 3. Model kulistej głowy
#
# Model Browna–Dudy daje każdemu uchu filtr cienia głowy pierwszego rzędu
# i opóźnienie. Posłuchaj na słuchawkach pętli perkusyjnej z różnych
# kierunków.

# %%
panel("binaural", "drum-loop-120", azimuth=60.0)

# %% [markdown]
# ### Zadanie 4
# Zmierz ILD w paśmie 6–12 kHz dla azymutów 30°, 60° i 90° (ćwiczenie 4).
# Użyj 2 s szumu różowego `create("pink-noise", fs, seed=0)`, funkcji
# `spatial.spherical_head(x, fs, azymut)` i gęstości widmowej
# `welch_psd(kanał, fs, 4096)`: ILD to
# $10 \log_{10}$ ze stosunku sumy PSD prawego kanału do sumy PSD lewego
# w prążkach od 6 do 12 kHz włącznie. Wyniki zapisz w słowniku
# `ild = {30: ..., 60: ..., 90: ...}`.
# Dlaczego 60° daje większą różnicę niż 90°?

# %%
x = create("pink-noise", fs, seed=0).generate(2.0).samples
ild = None  # TODO
### ROZWIĄZANIE
ild = {}
for az in (30, 60, 90):
    y = spatial.spherical_head(x, fs, az)
    f, PL = welch_psd(y[:, 0], fs, 4096)
    f, PR = welch_psd(y[:, 1], fs, 4096)
    band = (f >= 6000) & (f <= 12000)
    ild[az] = 10 * np.log10(PR[band].sum() / PL[band].sum())
ild

# %%
check.task4(ild)

# %% [markdown]
# ### Zadanie 5
# Sprawdź, że `spatial.spherical_head` daje dla azymutów 30° i 150°
# dokładnie ten sam sygnał (ćwiczenie 5): zapisz w `max_roznica` największy
# moduł różnicy obu wyników dla szumu `x`. Co musiałby zawierać model,
# żeby te kierunki dało się rozróżnić?

# %%
max_roznica = None  # TODO
### ROZWIĄZANIE
max_roznica = np.max(np.abs(spatial.spherical_head(x, fs, 30)
                            - spatial.spherical_head(x, fs, 150)))
max_roznica

# %%
check.task5(max_roznica)

# %% [markdown]
# ## Podsumowanie
#
# - Prawo stałej mocy utrzymuje głośność przy przesuwaniu źródła, ale
#   w sumie mono daje +3 dB w środku; prawa kompromisowe mają spadek 4,5 dB.
# - M/S rozdziela to, co wspólne, od tego, co różne; wszystko, co jest
#   tylko w $S$, w mono znika.
# - ITD działa głównie przy niskich częstotliwościach, ILD — przy wysokich
#   (teoria dupleksowa).
# - Model kulistej głowy odtwarza ITD i ILD, ale nie odróżnia przodu od
#   tyłu; to wymaga małżowin (HRTF) albo ruchów głowy.
