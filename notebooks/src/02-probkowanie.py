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
# # Zajęcia 2. Próbkowanie i kwantyzacja
#
# **Cel zajęć.** Usłyszeć i zobaczyć aliasing, zmierzyć szum kwantyzacji
# i przekonać się, co daje dither.
#
# **W książce:** rozdział 2 (podrozdziały „Aliasing”, „Kwantyzacja”,
# „Dither”). Zajęcia nie powtarzają wyprowadzeń; wzory przypominamy
# w jednym zdaniu i od razu sprawdzamy w praktyce.
#
# Zadania oznaczone **TODO** uzupełniasz sam; komórka pod każdym zadaniem
# sprawdza wynik i mówi, co się nie zgadza.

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

from dspbook.dsp.quantization import quantize, quant_step, snr_db, theoretical_snr_db
from dspbook.dsp.spectrum import amplitude_spectrum
from dspbook.notebook import explore, panel, play, plot_spectrum
from dspbook.notebook.checks import lesson02 as check

fs = 48000

# %% [markdown]
# ## 1. Aliasing
#
# Sinusoida o częstotliwości $f$ próbkowana z częstotliwością $f_s$ daje te
# same próbki co sinusoida $f - k f_s$. Ucho i każdy pomiar „widzą” tę jedną,
# która leży w przedziale $[0, f_s/2]$ — częstotliwość pozorną
#
# $$f_a = \bigl|\,f - f_s \operatorname{round}(f/f_s)\,\bigr|.$$
#
# Poniżej sinusoida 7 Hz próbkowana z $f_s = 8$ Hz (rys. 2.1 w książce).
# Zmień częstotliwość suwakiem i zobacz, na jakiej sinusoidzie leżą próbki.

# %%
def show_samples(f):
    fs_demo = 8
    t = np.linspace(0, 1, 2000)
    n = np.arange(fs_demo + 1)
    fa = abs(f - fs_demo * round(f / fs_demo))
    sign = 1 if (f - fs_demo * round(f / fs_demo)) >= 0 else -1
    fig, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")
    ax.plot(t, np.sin(2 * np.pi * f * t), lw=0.8, label=f"{f:g} Hz")
    ax.plot(t, sign * np.sin(2 * np.pi * fa * t), "--", lw=1.2, label=f"alias {fa:g} Hz")
    ax.plot(n / fs_demo, np.sin(2 * np.pi * f * n / fs_demo), "o", label="próbki")
    ax.set_xlabel("Czas [s]")
    ax.legend(loc="upper right")


explore(show_samples, f=w.FloatSlider(value=7, min=0, max=16, step=0.5))

# %% [markdown]
# Teraz to samo przy $f_s = 48$ kHz i tonach, których nie słyszymy.
# Ton 30 kHz po próbkowaniu staje się słyszalnym tonem 18 kHz.
# Uwaga na głośność: zacznij od cichego odsłuchu.

# %%
def tone(f, seconds=1.0, amp=0.2):
    t = np.arange(int(seconds * fs)) / fs
    return amp * np.sin(2 * np.pi * f * t)


def show_alias(f):
    x = tone(f)
    ax = plot_spectrum(x, fs, log_freq=False)
    ax.set_xlim(0, fs / 2)
    ax.set_title(f"Ton {f:g} Hz próbkowany z fs = {fs} Hz")
    return x                      # explore() doda odtwarzacz


explore(show_alias, f=w.FloatSlider(value=30000, min=100, max=96000, step=100,
                                    readout_format=".0f"))

# %% [markdown]
# ### Zadanie 1
# Napisz funkcję `alias_freq(f, fs)`, która zwraca częstotliwość pozorną
# ze wzoru powyżej.

# %%
def alias_freq(f, fs):
    ...  # TODO
    ### ROZWIĄZANIE
    return abs(f - fs * round(f / fs))


# %%
check.task1(alias_freq)

# %% [markdown]
# ### Zadanie 2
# Sprawdź wzór pomiarem (ćwiczenie 2 z rozdziału). Dla tonów 25 kHz, 47 kHz
# i 90 kHz próbkowanych z $f_s = 48$ kHz wygeneruj 1 s sygnału (funkcja
# `tone`), policz widmo funkcją `amplitude_spectrum(x, fs)` i odczytaj
# częstotliwość najwyższego prążka. Wyniki zapisz w słowniku
# `zmierzone = {25000: ..., 47000: ..., 90000: ...}`.

# %%
zmierzone = None  # TODO
### ROZWIĄZANIE
zmierzone = {}
for f in (25000, 47000, 90000):
    freqs, mag = amplitude_spectrum(tone(f), fs)
    zmierzone[f] = freqs[np.argmax(mag)]
zmierzone

# %%
check.task2(zmierzone)

# %% [markdown]
# ### Aliasing bez przetwornika
# Fala prostokątna obliczona wprost z definicji ma nieskończenie wiele
# harmonicznych; te powyżej $f_s/2$ składają się z powrotem (ćwiczenie 1).
# Porównaj widmo i brzmienie dla 1000 Hz i 1100 Hz.
#
# *Pytanie:* skąd biorą się prążki, które nie są harmonicznymi 1100 Hz?
# Dlaczego przy 1000 Hz ich nie widać? (Wskazówka: policz `alias_freq`
# kilku nieparzystych harmonicznych 1100 Hz.)

# %%
panel("square-naive", freq=1100.0, amp=0.2, duration=1.0)

# %% [markdown]
# ## 2. Kwantyzacja
#
# Kwantyzator o kroku $\Delta = 2/2^N$ zaokrągla próbkę do najbliższej
# wielokrotności $\Delta$. Błąd ma moc $\Delta^2/12$, więc dla pełnoskalowej
# sinusoidy
#
# $$\mathrm{SNR} = 6{,}02\,N + 1{,}76\ \text{dB}.$$
#
# Schodki przy 3 bitach (rys. 2.3):

# %%
t = np.arange(200) / fs
x = 0.9 * np.sin(2 * np.pi * 480 * t)
y = quantize(x, 3)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True, layout="constrained")
a1.plot(t * 1e3, x, label="sygnał")
a1.step(t * 1e3, y, where="mid", label="po kwantyzacji")
a1.legend()
a2.plot(t * 1e3, y - x)
a2.axhline(quant_step(3) / 2, color="0.5", ls="--")
a2.axhline(-quant_step(3) / 2, color="0.5", ls="--")
a2.set_ylabel("błąd")
a2.set_xlabel("Czas [ms]")
plt.show()

# %% [markdown]
# ### Zadanie 3
# Zmierz SNR sinusoidy 997 Hz o amplitudzie 0,99 (2 s, $f_s = 48$ kHz)
# skwantowanej do $N = 4, 5, \dots, 16$ bitów. Użyj funkcji
# `quantize(x, N)` i `snr_db(x, y)`. Wyniki zapisz w słowniku
# `snr = {4: ..., 5: ..., ..., 16: ...}` i porównaj na wykresie ze wzorem.
#
# *Pytanie:* dla ilu bitów pomiar odbiega od wzoru i dlaczego? (Książka,
# podrozdział „Dither”: kiedy błąd przestaje zachowywać się jak szum?)

# %%
t = np.arange(2 * fs) / fs
x = 0.99 * np.sin(2 * np.pi * 997 * t)
snr = None  # TODO
### ROZWIĄZANIE
snr = {N: snr_db(x, quantize(x, N)) for N in range(4, 17)}

# %%
check.task3(snr)
bits = np.arange(4, 17)
plt.figure(figsize=(6, 3), layout="constrained")
plt.plot(bits, theoretical_snr_db(bits), label="6,02 N + 1,76")
plt.plot(bits, [snr[n] for n in bits], "o", label="pomiar")
plt.xlabel("Liczba bitów N")
plt.ylabel("SNR [dB]")
plt.legend()
plt.show()

# %% [markdown]
# ### Zadanie 4
# Szum kwantyzacji ma stały poziom, więc cichszy sygnał ma gorszy SNR.
# Jaki SNR ma sinusoida o poziomie −30 dBFS zapisana w 24 bitach
# (ćwiczenie 3)? Policz ze wzoru i zapisz w `snr_24`.

# %%
snr_24 = None  # TODO
### ROZWIĄZANIE
snr_24 = theoretical_snr_db(24) - 30

# %%
check.task4(snr_24)

# %% [markdown]
# ## 3. Dither
#
# Sygnał cichy i prosty traci po kwantyzacji kształt: błąd staje się
# okresowy i tworzy harmoniczne. Dither — niewielki szum dodany *przed*
# kwantyzacją — zamienia te zniekształcenia w równy szum.
#
# Posłuchaj sinusoidy 440 Hz skwantowanej do 6 bitów z ditherem i bez
# (ćwiczenie 4); zmieniaj `bits` i `dither`.

# %%
panel("quantizer", "sine-440", bits=6, dither="none")

# %% [markdown]
# Sinusoida o amplitudzie 1,5 kroku przy 8 bitach (rys. 2.5): bez ditheru
# widać harmoniczne, z ditherem TPDF zostaje szum.

# %%
t = np.arange(fs) / fs
x = 1.5 * quant_step(8) * np.sin(2 * np.pi * 997 * t)
ax = plot_spectrum(quantize(x, 8), fs, label="bez ditheru")
plot_spectrum(quantize(x, 8, "tpdf", rng=1), fs, ax=ax, label="TPDF")
ax.set_ylim(-140, -40)
plt.show()

# %% [markdown]
# ### Zadanie 5
# Dither kosztuje: szum RPDF podnosi moc błędu dwukrotnie (−3,01 dB SNR),
# TPDF trzykrotnie (−4,77 dB). Zmierz SNR sinusoidy z zadania 3 (amplituda
# 0,99, 997 Hz, 2 s) skwantowanej do 12 bitów z `dither="none"`, `"rpdf"`
# i `"tpdf"` (ćwiczenie 5). Do `quantize` podaj `rng=0`, żeby wynik był
# powtarzalny.

# %%
t = np.arange(2 * fs) / fs
x = 0.99 * np.sin(2 * np.pi * 997 * t)
snr_none = snr_rpdf = snr_tpdf = None  # TODO
### ROZWIĄZANIE
snr_none = snr_db(x, quantize(x, 12, "none", rng=0))
snr_rpdf = snr_db(x, quantize(x, 12, "rpdf", rng=0))
snr_tpdf = snr_db(x, quantize(x, 12, "tpdf", rng=0))
print(f"bez ditheru {snr_none:.2f} dB, RPDF {snr_rpdf:.2f} dB, TPDF {snr_tpdf:.2f} dB")

# %%
check.task5(snr_none, snr_rpdf, snr_tpdf)

# %% [markdown]
# ## Podsumowanie
#
# - Częstotliwości powyżej $f_s/2$ nie znikają: składają się do
#   $[0, f_s/2]$ i po próbkowaniu nie da się ich odróżnić od prawdziwych.
# - Aliasing tworzą też obliczenia na próbkach (fala prostokątna,
#   przesterowanie), nie tylko przetwornik.
# - Każdy bit to ok. 6 dB SNR, ale wzór dotyczy sygnału o pełnej skali;
#   cichszy sygnał ma proporcjonalnie gorszy SNR.
# - Przy małej liczbie bitów błąd przestaje być szumem; dither TPDF
#   przywraca szum za cenę 4,77 dB.
