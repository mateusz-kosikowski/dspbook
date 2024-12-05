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
# # Zajęcia 19. Synteza dźwięku
#
# **Cel zajęć.** Usłyszeć i zmierzyć cztery klasyczne metody syntezy:
# addytywną, subtraktywną, FM i strunę Karplusa–Stronga; zobaczyć, skąd
# biorą się aliasy oscylatora i jak usuwa je PolyBLEP; napisać obwiednię,
# której wynik nie zależy od podziału na bloki.
#
# **W książce:** rozdział 19 (synteza addytywna, oscylatory o ograniczonym
# paśmie, synteza subtraktywna, FM, obwiednia ADSR, algorytm
# Karplusa–Stronga, głosy i polifonia).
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
from dspbook.dsp import synth
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.dsp.svf import SVF
from dspbook.notebook import explore, panel, plot_spectrum
from dspbook.notebook.checks import lesson19 as check

fs = 48000

# %% [markdown]
# ## 1. Synteza addytywna
#
# Dźwięk okresowy to suma harmonicznych,
# $x[n] = \sum_k a_k \sin(2\pi k f_0 n / f_s)$. Prostokąt ma tylko
# nieparzyste harmoniczne o amplitudach $\frac{4}{\pi}\frac{1}{k}$.
# Skończona suma ma przy skoku przerost (zjawisko Gibbsa), który nie znika,
# gdy dodajemy harmoniczne — tylko się zwęża. Zmieniaj liczbę harmonicznych.

# %%
def square_sum(K):
    f0 = 50.0
    amps = [4 / np.pi / k if k % 2 else 0.0 for k in range(1, K + 1)]
    y = synth.additive(f0, fs, int(fs / f0), amps)
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    ax.plot(np.arange(len(y)) / fs * 1e3, y, lw=0.9)
    ax.axhline(1, color="0.6", ls="--")
    ax.set_xlabel("Czas [ms]")
    ax.set_title(f"{(K + 1) // 2} nieparzystych harmonicznych, maksimum {y.max():.3f}")


explore(square_sum, K=w.IntSlider(value=29, min=1, max=199, step=2))

# %% [markdown]
# ### Zadanie 1
# Zmierz przerost przy skoku (ćwiczenie 1). Dla najwyższej harmonicznej
# $K = 9, 29, 99$ zsyntezuj jeden okres prostokąta 50 Hz funkcją
# `synth.additive` (jak w komórce wyżej) i policz przerost jako ułamek
# wysokości skoku: skok ma wysokość 2 (od −1 do 1), więc przerost to
# `(y.max() - 1) / 2`. Zapisz wyniki w `przerost = {9: ..., 29: ..., 99: ...}`.

# %%
przerost = None  # TODO
### ROZWIĄZANIE
przerost = {}
for K in (9, 29, 99):
    amps = [4 / np.pi / k if k % 2 else 0.0 for k in range(1, K + 1)]
    y = synth.additive(50.0, fs, fs // 50, amps)
    przerost[K] = (y.max() - 1) / 2
przerost

# %%
check.task1(przerost)

# %% [markdown]
# ## 2. Aliasy oscylatora i PolyBLEP
#
# Naiwna piła $2p - 1$ ma skok, a więc nieskończenie wiele harmonicznych.
# Te powyżej $f_s/2$ zawijają się w pasmo. Harmoniczna $k$ trafia
# w $|k f_0 - m f_s|$, gdzie $m$ to najbliższa liczba całkowita
# $k f_0 / f_s$. Porównaj piłę naiwną (`saw-naive`) z PolyBLEP (`saw`)
# dla E6 = 1318,5 Hz (rys. 19.1); aliasy najłatwiej zobaczyć poniżej
# podstawowej, gdzie nie ma żadnej harmonicznej.

# %%
panel("polyblep", wave="saw-naive", freq=1318.5, amp=0.3, duration=1.0)

# %% [markdown]
# ### Zadanie 2
# Napisz funkcję `alias_harmonicznej(k, f0, fs)`, która zwraca
# częstotliwość, w którą trafia $k$-ta harmoniczna (ćwiczenie 2).

# %%
def alias_harmonicznej(k, f0, fs):
    ...  # TODO
    ### ROZWIĄZANIE
    return abs(k * f0 - round(k * f0 / fs) * fs)


# %%
check.task2(alias_harmonicznej)
print([alias_harmonicznej(k, 1318.5, fs) for k in range(30, 40)])

# %% [markdown]
# ### Zadanie 3
# Policz widmo 1 s piły naiwnej (`synth.saw_naive(synth.phase_ramp(f0, fs, fs))`)
# i piły PolyBLEP (`synth.saw_polyblep(f0, fs, fs)`) dla $f_0 = 1318{,}5$ Hz
# funkcją `amplitude_spectrum(x, fs)`. Zapisz poziom najsilniejszej
# składowej między 20 Hz a 1200 Hz (poniżej podstawowej i jej listka
# głównego, więc same aliasy) w dBFS w `poziom_naiwna` i `poziom_polyblep`.

# %%
f0 = 1318.5
poziom_naiwna = poziom_polyblep = None  # TODO
### ROZWIĄZANIE
def alias_level(x):
    f, mag = amplitude_spectrum(x, fs)
    sel = (f > 20) & (f < 1200)
    return to_db(mag[sel].max())


poziom_naiwna = alias_level(synth.saw_naive(synth.phase_ramp(f0, fs, fs)))
poziom_polyblep = alias_level(synth.saw_polyblep(f0, fs, fs))
print(f"naiwna {poziom_naiwna:.1f} dBFS, PolyBLEP {poziom_polyblep:.1f} dBFS")

# %%
check.task3(poziom_naiwna, poziom_polyblep)

# %% [markdown]
# ## 3. Synteza subtraktywna
#
# Piła przez dolnoprzepustowy filtr SVF z rezonansem; częstotliwość
# graniczna idzie za obwiednią wykładniczo,
# $f_c = f_{\min} (f_{\max}/f_{\min})^{e[n]}$ (rys. 19.2). Zmieniaj $Q$
# i zakres $f_{\min}$–$f_{\max}$ (ćwiczenie 5).

# %%
def subtractive_demo(q, f_min, f_max):
    n = int(1.6 * fs)
    env = synth.adsr(n, fs, attack=0.2, decay=0.5, sustain=0.35, release=0.4, note_off=1.0)
    y = 0.5 * synth.subtractive(110.0, fs, n, env, f_min, f_max, q)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.specgram(y, NFFT=2048, Fs=fs, noverlap=1536, cmap="magma", vmin=-120)
    ax.plot(np.arange(n) / fs, f_min * (f_max / f_min) ** env, "w--", lw=1)
    ax.set_ylim(0, 6000)
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Częstotliwość [Hz]")
    return y


explore(subtractive_demo,
        q=w.FloatSlider(value=3, min=0.5, max=10, step=0.1),
        f_min=w.FloatLogSlider(value=150, base=10, min=1.5, max=3),
        f_max=w.FloatLogSlider(value=5000, base=10, min=3, max=4.2))

# %% [markdown]
# ## 4. Synteza FM
#
# $y = \sin(2\pi f_n t + I \sin(2\pi f_m t))$: prążki leżą co $f_m$ wokół
# nośnej $f_n$, a ich amplitudy to $|J_k(I)|$ (funkcje Bessela). Pasmo
# szacuje reguła Carsona: $\approx 2(I + 1) f_m$. Porównaj `ratio=1.4`
# (dzwon) z `ratio=1` (instrument dęty).

# %%
panel("fm", freq=220.0, ratio=1.4, index=5.0, sustain=0.0, decay=1.5, duration=3.0)

# %% [markdown]
# ### Zadanie 4
# Policz regułą Carsona pasmo dźwięku FM o $f_n = 220$ Hz, stosunku
# $f_m/f_n = 1{,}4$ i indeksie 5 (ćwiczenie 3); zapisz w `pasmo`.
# Następnie zsyntezuj 1 s sygnału FM o $f_n = 2$ kHz, $f_m = 200$ Hz, $I = 2$
# (`synth.fm(2000, 200, 2.0, fs, fs)`), policz `amplitude_spectrum` i odczytaj
# amplitudy prążków $f_n + k f_m$ dla $k = 0, \dots, 4$ (przy 1 s sygnału
# prążek $f$ Hz ma indeks $f$). Zapisz je w słowniku `amplitudy`
# i porównaj z `scipy.special.jv(k, 2)`.

# %%
pasmo = amplitudy = None  # TODO
### ROZWIĄZANIE
pasmo = 2 * (5 + 1) * 1.4 * 220
f, mag = amplitude_spectrum(synth.fm(2000, 200, 2.0, fs, fs), fs)
amplitudy = {k: mag[2000 + 200 * k] for k in range(5)}
print(pasmo, amplitudy)

# %%
check.task4(pasmo, amplitudy)

# %% [markdown]
# ## 5. Struna Karplusa–Stronga
#
# Szum krąży w pętli opóźnienia, a uśrednianie dwóch próbek tłumi wysokie
# harmoniczne: harmoniczna $f$ traci w każdym obiegu czynnik
# $\rho\,|\cos(\pi f/f_s)|$. Uśrednianie opóźnia o pół próbki, więc okres
# pętli to $N + \tfrac12$; brakujący ułamek daje filtr wszechprzepustowy.

# %%
panel("karplus-strong", freq=196.0, duration=3.0)

# %% [markdown]
# ### Zadanie 5
# Struna 880 Hz przy 48 kHz, $\rho = 0{,}996$ (ćwiczenie 4). Listing
# `karplus_strong` bierze $N = \lfloor f_s/f - 0{,}6 \rfloor = 53$.
# Policz, jaką częstotliwość dałaby pętla **bez** filtru wszechprzepustowego
# przy tym $N$ i przy najlepszym całkowitym $N = 54$ (okres $N + \tfrac12$);
# zapisz w `czestotliwosci = {"bez_filtru": ..., "najlepsze_N": ...}`.
# Potem policz czas wygasania o 60 dB podstawowej i piątej harmonicznej:
# w ciągu $t$ sekund sygnał przechodzi przez pętlę $f t$ razy, więc
# $T_{60} = 3 / (-f \log_{10} g)$, gdzie $g = \rho|\cos(\pi h f / f_s)|$
# dla harmonicznej $h$. Zapisz w `t60 = {1: ..., 5: ...}`.

# %%
czestotliwosci = t60 = None  # TODO
### ROZWIĄZANIE
czestotliwosci = {"bez_filtru": fs / 53.5, "najlepsze_N": fs / 54.5}
t60 = {}
for h in (1, 5):
    g = 0.996 * abs(np.cos(np.pi * h * 880 / fs))
    t60[h] = 3 / (-880 * np.log10(g))
czestotliwosci, t60

# %%
check.task5(czestotliwosci, t60)
s = create("karplus-strong", fs, freq=880.0).generate(2.0)
print("zmierzona wysokość struny z filtrem:",
      round(create("pitch", fs, fmax=2000.0).analyze(s)["median_hz"], 2), "Hz")

# %% [markdown]
# ## 6. Obwiednia na żywo
#
# Instrument grany na żywo liczy obwiednię blokami jako automat stanów
# (`ADSREnvelope`). Poziom etapu liczymy z numeru próbki $p$ w etapie,
# a nie sumując przyrosty — dlatego wynik nie zależy od rozmiaru bloku.
# Metoda `_levels(p)` dostaje tablicę numerów próbek i zwraca poziomy dla
# bieżącego etapu (`self.stage`); `self.start` to poziom na początku etapu,
# `self.n[self.stage]` — długość etapu w próbkach.
#
# ### Zadanie 6
# Napisz klasę `ExpEnvelope`, w której wybrzmienie jest wykładnicze
# (ćwiczenie 6): w etapie `"release"` poziom ma maleć od `self.start`
# o 60 dB w ciągu całego etapu,
# $\text{poziom} = \text{start} \cdot 10^{-3 (p+1)/n}$. Książka mówi
# o stałej czasowej zamiast czasu trwania: tutaj czas `release` jest
# czasem spadku o 60 dB, czyli stała czasowa (spadek $e$ razy) wynosi
# $\tau = n / (3 \ln 10) \approx n / 6{,}9$ próbek. Pozostałe etapy
# zostaw bez zmian (`super()._levels(p)`). Sprawdzenie porówna obwiednie
# liczone blokami 7, 64 i 1000 próbek.

# %%
class ExpEnvelope(synth.ADSREnvelope):
    def _levels(self, p):
        ...  # TODO
        ### ROZWIĄZANIE
        if self.stage == "release":
            return self.start * 10 ** (-3 * (p + 1) / self.n["release"])
        return super()._levels(p)


# %%
check.task6(ExpEnvelope)
env = ExpEnvelope(fs, attack=0.01, decay=0.05, sustain=0.6, release=0.2)
env.note_on()
on = env.render(int(0.15 * fs))
env.note_off()
y = np.concatenate([on, env.render(int(0.3 * fs))])
plt.figure(figsize=(8, 2.5), layout="constrained")
plt.plot(np.arange(len(y)) / fs, y)
plt.xlabel("Czas [s]")
plt.title("ADSR z wykładniczym wybrzmieniem")
plt.show()

# %% [markdown]
# ## 7. Polifonia
#
# Wtyczka `polysynth` ma pulę głosów (oscylator PolyBLEP i obwiednia na
# głos); gdy wszystkie są zajęte, odbiera najstarszy. Zmieniaj liczbę
# głosów i nuty (`+` łączy nuty grane razem).

# %%
panel("polysynth", notes="C4 E4 G4 C5+E5 G4+B4+D5", voices=4, duration=3.0)

# %% [markdown]
# ## Podsumowanie
#
# - Synteza addytywna daje pełną kontrolę nad harmonicznymi; przerost
#   Gibbsa (ok. 9 % skoku) zostaje przy każdej liczbie harmonicznych.
# - Naiwny oscylator aliasuje; PolyBLEP wygładza skok dwoma kawałkami
#   paraboli i obniża aliasy o kilkadziesiąt dB.
# - W syntezie subtraktywnej barwę ożywia częstotliwość graniczna
#   zmieniana z obwiednią (wykładniczo, bo słuch ocenia wysokość
#   logarytmicznie).
# - FM: prążki co $f_m$ z amplitudami $|J_k(I)|$, pasmo
#   $\approx 2(I+1)f_m$; stosunek $f_m:f_n$ decyduje o wysokości.
# - Struna Karplusa–Stronga potrzebuje opóźnienia ułamkowego, inaczej
#   fałszuje; wysokie harmoniczne gasną szybciej.
# - Obwiednia liczona z numeru próbki nie zależy od podziału na bloki.
