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
# # Zajęcia 20. Analiza sygnału muzycznego i mowy
#
# **Cel zajęć.** Wyznaczyć wysokość dźwięku trzema metodami (także przy
# brakującej podstawowej), znaleźć początki dźwięków i tempo, odczytać
# formanty samogłoski z predykcji liniowej i porównać chromagramy.
#
# **W książce:** rozdział 20 (wysokość dźwięku: autokorelacja, YIN,
# cepstrum; początki dźwięków i tempo; predykcja liniowa i formanty; skala
# melowa, MFCC i chromagram).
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
import math

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import create
from dspbook.dsp import cepstrum, lpc, mel, onset, pitch
from dspbook.dsp.spectrum import amplitude_spectrum
from dspbook.notebook import demo, explore, panel
from dspbook.notebook.checks import lesson20 as check
from dspbook.notebook.checks.lesson20 import vowel

fs = 48000

# %% [markdown]
# ## 1. Wysokość dźwięku
#
# Wysokości szukamy jako **okresu** sygnału, a nie najwyższego prążka
# widma. Trzy funkcje, w których szukamy okresu (rys. 20.1): autokorelacja
# $r[\ell]$ (maksimum przy okresie), znormalizowana funkcja różnicowa YIN
# $d'(\ell)$ (pierwsze minimum poniżej progu) i cepstrum
# $c[q] = \mathrm{DFT}^{-1}\{\log|X|\}$ (szczyt przy $q = P$). Zmieniaj
# częstotliwość podstawową syntetycznej samogłoski.

# %%
def pitch_functions(f0):
    x = vowel(f0, 2048, fs)
    lags = np.arange(1, 1024)
    r = pitch.autocorr(x - x.mean())[lags]
    d = pitch.yin_difference(x, 1024)
    cmnd = np.ones_like(d)
    cmnd[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(np.cumsum(d[1:]), 1e-12)
    c = cepstrum.real_cepstrum(x * np.hanning(len(x)))
    fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True, layout="constrained")
    axes[0].plot(lags / fs * 1e3, r / r.max())
    axes[0].set_title(f"autokorelacja: {pitch.pitch_autocorr(x, fs):.1f} Hz")
    axes[1].plot(np.arange(len(cmnd)) / fs * 1e3, cmnd)
    axes[1].axhline(0.1, color="0.6", ls="--")
    axes[1].set_title(f"YIN: {pitch.yin(x, fs)[0]:.1f} Hz")
    axes[2].plot(lags / fs * 1e3, c[lags])
    axes[2].set_title(f"cepstrum: {cepstrum.cepstral_pitch(x, fs):.1f} Hz")
    for ax in axes:
        ax.axvline(1e3 / f0, color="k", ls=":", lw=0.8)
    axes[2].set_xlabel("opóźnienie [ms]")
    axes[2].set_xlim(0, 15)
    return vowel(f0, fs, fs) * 0.3


explore(pitch_functions, f0=w.FloatSlider(value=220, min=60, max=800, step=1))

# %% [markdown]
# ### Zadanie 1
# Okres rzadko jest całkowitą liczbą próbek, więc szczyt uściślamy
# interpolacją paraboliczną: przez punkty $(-1, a)$, $(0, b)$, $(1, c)$
# prowadzimy parabolę i bierzemy jej wierzchołek (ćwiczenie 1). Napisz
# funkcję `wierzcholek(a, b, c)`, która zwraca położenie wierzchołka $u^*$.
# Wskazówka: parabola to $y = \alpha u^2 + \beta u + b$; z dwóch punktów
# wyznacz $\alpha$ i $\beta$, a wierzchołek leży w $-\beta/(2\alpha)$.

# %%
def wierzcholek(a, b, c):
    ...  # TODO
    ### ROZWIĄZANIE
    return (a - c) / (2 * (a - 2 * b + c))


# %%
check.task1(wierzcholek)
print("parabolic([1, 3, 2], 1) =", pitch.parabolic(np.array([1.0, 3.0, 2.0]), 1))

# %% [markdown]
# ### Zadanie 2
# Brakująca podstawowa (ćwiczenie 2): zbuduj ramkę 2048 próbek z
# harmonicznych od 2. do 6. tonu 200 Hz, każdą o amplitudzie $1/k$, bez
# podstawowej. Wyznacz wysokość funkcjami `pitch.pitch_autocorr(x, fs)`,
# `pitch.yin(x, fs)[0]` i `cepstrum.cepstral_pitch(x, fs)`, a także
# częstotliwość najwyższego prążka widma (`amplitude_spectrum` z
# `n_fft=8 * 2048`). Zapisz w słowniku `wysokosc` z kluczami
# `"autokorelacja"`, `"yin"`, `"cepstrum"`, `"najwyzszy_prazek"`.

# %%
t = np.arange(2048) / fs
x = sum(np.sin(2 * np.pi * 200 * k * t) / k for k in range(2, 7))
wysokosc = None  # TODO
### ROZWIĄZANIE
f, mag = amplitude_spectrum(x, fs, n_fft=8 * 2048)
wysokosc = {
    "autokorelacja": pitch.pitch_autocorr(x, fs),
    "yin": pitch.yin(x, fs)[0],
    "cepstrum": cepstrum.cepstral_pitch(x, fs),
    "najwyzszy_prazek": f[np.argmax(mag)],
}
wysokosc

# %%
check.task2(wysokosc)

# %% [markdown]
# ### Zadanie 3
# Wtyczka `pitch` śledzi wysokość metodą YIN ramka po ramce i podaje
# medianę. Dla akordu gitarowego (G-dur od G2 = 98 Hz) wynik ma sens; dla
# dzwonu FM (nośna 200 Hz, stosunek 1,4, czyli $f_m = 280$ Hz) — nie jest
# żadną z częstotliwości składowych (ćwiczenie 3). Składowe dzwonu leżą
# w $|200 + k \cdot 280|$ Hz. Policz ich największy wspólny dzielnik
# (`math.gcd`) dla $k = -3, \dots, 3$ i zapisz w `nwd`. Potem zmierz medianę
# wysokości dzwonu wtyczką z parametrami domyślnymi (`wysokosc_domyslna`)
# i z `fmin=30.0, frame=4096` (`wysokosc_niska`).

# %%
for name in ("guitar-strum", "fm-bell"):
    print(name, round(create("pitch", fs).analyze(demo(name))["median_hz"], 2), "Hz")
nwd = wysokosc_domyslna = wysokosc_niska = None  # TODO
### ROZWIĄZANIE
nwd = math.gcd(*[abs(200 + k * 280) for k in range(-3, 4)])
bell = demo("fm-bell")
wysokosc_domyslna = create("pitch", fs).analyze(bell)["median_hz"]
wysokosc_niska = create("pitch", fs, fmin=30.0, frame=4096).analyze(bell)["median_hz"]
nwd, wysokosc_domyslna, wysokosc_niska

# %%
check.task3(nwd, wysokosc_domyslna, wysokosc_niska)

# %% [markdown]
# ## 2. Początki dźwięków i tempo
#
# Strumień widmowy sumuje dodatnie przyrosty (logarytmicznego) modułu
# widma między ramkami; jego szczyty to początki dźwięków. Tempo to okres
# funkcji detekcji: $\mathrm{BPM} = 60 f_r / \ell$, gdzie $f_r = f_s/H$
# ramek na sekundę. Zmieniaj próg $\lambda$ (`delta`).

# %%
drums = demo("drum-loop-120").samples


def show_onsets(delta):
    odf = onset.spectral_flux(drums, 1024, 256)
    t_odf = np.arange(len(odf)) * 256 / fs
    found = onset.onsets(drums, fs, delta=delta)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True, layout="constrained")
    a1.plot(np.arange(len(drums)) / fs, drums, lw=0.5)
    a2.plot(t_odf, odf / odf.max())
    for t0 in found:
        a1.axvline(t0, color="C3", ls="--", lw=0.8)
    a2.set_xlabel("Czas [s]")
    a1.set_title(f"wykryte początki: {len(found)}")


explore(show_onsets, delta=w.FloatSlider(value=0.1, min=0.0, max=0.6, step=0.02))

# %% [markdown]
# ### Zadanie 4
# Policz tempo pętli perkusyjnej funkcją `onset.tempo(x, fs)` (zakres
# domyślny 60–200 BPM) i z `bpm_range=(130, 260)`, a także liczbę
# wykrytych początków `len(onset.onsets(x, fs))` (ćwiczenie 4). Zapisz
# w `tempo_60_200`, `tempo_130_260` i `liczba_poczatkow`.
#
# *Pytania:* dlaczego wynik nie jest dokładnie 120 BPM? (Policz opóźnienie
# $\ell$ odpowiadające 120 BPM przy $H = 256$.) Co się dzieje w zakresie
# 130–260 BPM?

# %%
tempo_60_200 = tempo_130_260 = liczba_poczatkow = None  # TODO
### ROZWIĄZANIE
tempo_60_200 = onset.tempo(drums, fs)
tempo_130_260 = onset.tempo(drums, fs, bpm_range=(130, 260))
liczba_poczatkow = len(onset.onsets(drums, fs))
tempo_60_200, tempo_130_260, liczba_poczatkow

# %%
check.task4(tempo_60_200, tempo_130_260, liczba_poczatkow)

# %% [markdown]
# ## 3. Predykcja liniowa i formanty
#
# Kanał głosowy przybliżamy filtrem $1/A(z)$; współczynniki $A$ daje
# predykcja liniowa (równania Yule'a–Walkera, algorytm Levinsona–Durbina).
# Biegun $\rho e^{j\theta}$ to formant o częstotliwości
# $F = \theta f_s / 2\pi$ i szerokości pasma
# $B_w \approx -\frac{f_s}{\pi}\ln\rho$.
#
# ### Zadanie 5
# Biegun ma promień $\rho = 0{,}98$. Policz szerokość pasma formantu przy
# $f_s = 11\,025$ Hz i 48 kHz (ćwiczenie 5) i zapisz w
# `szerokosci = {11025: ..., 48000: ...}`.
#
# Następnie wyznacz formanty syntetycznej samogłoski (formanty 700, 1220
# i 2600 Hz) tak, jak robi to wtyczka `formants`: ramka 30 ms przy
# $f_s = 11\,025$ Hz (`vowel(110.0, int(0.03 * 11025), 11025)`), preemfaza
# $x[n] - 0{,}97\,x[n-1]$, `lpc.lpc(x, 13)` i `lpc.formants(a, 11025)`.
# Trzy pierwsze częstotliwości zapisz w `formanty`.

# %%
szerokosci = formanty = None  # TODO
### ROZWIĄZANIE
szerokosci = {f: -f / np.pi * np.log(0.98) for f in (11025, 48000)}
sr_lpc = 11025
xv = vowel(110.0, int(0.03 * sr_lpc), sr_lpc)
xv = np.append(xv[0], xv[1:] - 0.97 * xv[:-1])
a, err = lpc.lpc(xv, 13)
formanty = lpc.formants(a, sr_lpc)[0][:3]
szerokosci, formanty

# %%
check.task5(szerokosci, formanty)

# %% [markdown]
# ## 4. Chromagram
#
# Chromagram sumuje energię prążków w 12 klasach wysokości, bez względu na
# oktawę. Posłuchaj akordu i zobacz jego chromagram; zmieniaj `n_fft`.

# %%
panel("chroma", "chord-c-major", n_fft=4096, hop=1024)

# %% [markdown]
# ### Zadanie 6
# Policz średni (po ramkach) wektor chroma akordu C-dur
# (`demo("chord-c-major")`) funkcją `mel.chroma(x, fs, n_fft, hop)` dla
# okna 4096 / skoku 1024 (`chroma_krotkie`) i 16384 / 4096
# (`chroma_dlugie`); średnia to `.mean(axis=0)` (ćwiczenie 6).
#
# *Pytanie:* dlaczego przy krótszym oknie C i E są słabsze od G, choć
# wszystkie trzy dźwięki mają tę samą amplitudę, i skąd energia w C# i F?
# (Porównaj odstęp prążków $f_s/N$ z odstępem półtonów wokół C4.)

# %%
c_major = demo("chord-c-major").samples
chroma_krotkie = chroma_dlugie = None  # TODO
### ROZWIĄZANIE
chroma_krotkie = mel.chroma(c_major, fs, 4096, 1024).mean(axis=0)
chroma_dlugie = mel.chroma(c_major, fs, 16384, 4096).mean(axis=0)

# %%
check.task6(chroma_krotkie, chroma_dlugie)
names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
ax.bar(np.arange(12) - 0.2, chroma_krotkie, 0.4, label="4096")
ax.bar(np.arange(12) + 0.2, chroma_dlugie, 0.4, label="16384")
ax.set_xticks(range(12), names)
ax.legend()
plt.show()

# %% [markdown]
# ## Podsumowanie
#
# - Wysokość to okres sygnału: autokorelacja, YIN i cepstrum znajdują ją
#   także przy brakującej podstawowej; najwyższy prążek widma — nie.
# - Interpolacja paraboliczna uściśla okres do ułamka próbki.
# - Strumień widmowy wskazuje początki dźwięków, a jego autokorelacja —
#   tempo, z błędami oktawowymi jak przy wysokości.
# - LPC modeluje kanał głosowy filtrem samobiegunowym; formanty to bieguny
#   $1/A(z)$, a analiza przy 11 kHz daje wąskie, łatwe do odczytania pasma.
# - Chromagram z krótkim oknem przecieka do sąsiednich półtonów w niskich
#   rejestrach; dłuższe okno to poprawia kosztem rozdzielczości czasowej.
