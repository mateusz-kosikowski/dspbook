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
# # Zajęcia 1. Dźwięk i jego cyfrowa reprezentacja
#
# **Cel zajęć.** Oswoić się z decybelami, poziomem szczytowym i skutecznym,
# wysokością dźwięku i barwą, a na koniec zobaczyć, jak próbki leżą
# w pamięci i w pliku.
#
# **W książce:** rozdział 1 (fala akustyczna i decybele, energia i moc,
# głośność, wysokość i barwa, widmo jako narzędzie pomiarowe, próbki
# w pamięci i w plikach).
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
import os
import tempfile

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import Signal, create, write_wav
from dspbook.dsp.generators import note_to_hz
from dspbook.dsp.pcm import float_to_int, int_to_float, interleave, deinterleave
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, panel, play, plot_signal, plot_spectrum
from dspbook.notebook.checks import lesson01 as check

fs = 48000

# %% [markdown]
# ## 1. Decybele
#
# Ucho ocenia zmiany głośności proporcjonalnie, dlatego poziomy podajemy
# w skali logarytmicznej:
#
# $$L = 10 \log_{10} \frac{P}{P_0} = 20 \log_{10} \frac{A}{A_0}\ \text{dB}.$$
#
# Podwojenie amplitudy to +6,02 dB, podwojenie mocy +3,01 dB. W świecie
# cyfrowym odniesieniem jest pełna skala (dBFS).
#
# ### Zadanie 1
# Napisz funkcję `amp_to_db(r)` zamieniającą stosunek amplitud na decybele
# (ćwiczenie 1). Policz też, jaki stosunek amplitud daje −1 dB
# (`stosunek_amplitud_minus_1db`) i jaki stosunek mocy daje +3 dB
# (`stosunek_mocy_plus_3db`).

# %%
def amp_to_db(r):
    ...  # TODO
    ### ROZWIĄZANIE
    return 20 * np.log10(r)


# %%
stosunek_amplitud_minus_1db = None  # TODO
stosunek_mocy_plus_3db = None  # TODO
### ROZWIĄZANIE
stosunek_amplitud_minus_1db = 10 ** (-1 / 20)
stosunek_mocy_plus_3db = 10 ** (3 / 10)

# %%
check.task1(amp_to_db, stosunek_amplitud_minus_1db, stosunek_mocy_plus_3db)
for r in (0.5, 0.1, 1 / 3):
    print(f"{r:.3f} → {amp_to_db(r):.2f} dB")

# %% [markdown]
# Dwa jednakowe sygnały w fazie dają amplitudę dwa razy większą (+6 dB),
# dwa niezależne szumy — moc dwa razy większą (+3 dB). Posłuchaj i zmierz:
# drugi sygnał to ta sama sinusoida przesunięta w fazie albo drugi,
# niezależny szum.

# %%
def suma(rodzaj, faza_stopnie):
    t = np.arange(fs) / fs
    rng = np.random.default_rng(1)
    if rodzaj == "sinusoidy":
        a = 0.25 * np.sin(2 * np.pi * 440 * t)
        b = 0.25 * np.sin(2 * np.pi * 440 * t + np.radians(faza_stopnie))
    else:
        a = 0.1 * rng.standard_normal(fs)
        b = 0.1 * rng.standard_normal(fs)
    rms = lambda x: 20 * np.log10(np.sqrt(np.mean(x**2)))
    plot_signal(a + b, fs, length=0.01)
    plt.title(f"poziom skuteczny: jeden sygnał {rms(a):.2f} dBFS, suma {rms(a + b):.2f} dBFS "
              f"(różnica {rms(a + b) - rms(a):+.2f} dB)")
    return a + b


explore(suma, rodzaj=w.Dropdown(options=["sinusoidy", "szumy"], value="sinusoidy"),
        faza_stopnie=w.FloatSlider(value=0, min=0, max=180, step=5))

# %% [markdown]
# ## 2. Poziom szczytowy, skuteczny i współczynnik szczytu
#
# Moc $P = \frac1N\sum x^2[n]$, wartość skuteczna $x_\text{RMS} = \sqrt{P}$.
# Poziom szczytowy liczymy z największej wartości bezwzględnej próbki,
# skuteczny — z $x_\text{RMS}$; różnica obu w dB to współczynnik szczytu.
#
# ### Zadanie 2
# Napisz funkcję `poziomy(x)`, która zwraca trójkę: poziom szczytowy
# w dBFS, poziom skuteczny w dBFS i współczynnik szczytu w dB
# (ćwiczenie 2). Sprawdzenie porówna ją z analizatorem `levels` dla
# sinusoidy, fali prostokątnej i szumu białego.
#
# *Pytanie:* dlaczego dla sinusoidy współczynnik szczytu to 3,01 dB, a dla
# fali prostokątnej 0 dB?

# %%
def poziomy(x):
    ...  # TODO
    ### ROZWIĄZANIE
    peak = 20 * np.log10(np.max(np.abs(x)))
    rms = 20 * np.log10(np.sqrt(np.mean(x**2)))
    return peak, rms, peak - rms


# %%
check.task2(poziomy)

# %% [markdown]
# Analizator `levels` na dźwiękach z zestawu przykładów. Porównaj perkusję
# (duży współczynnik szczytu) z akordem.

# %%
panel("levels", "drum-loop-120")

# %% [markdown]
# ## 3. Wysokość i barwa
#
# Ucho słyszy wysokość w proporcjach: oktawa to podwojenie częstotliwości.
# W stroju równomiernie temperowanym nuta MIDI $m$ ma
#
# $$f = 440 \cdot 2^{(m - 69)/12}\ \text{Hz}.$$
#
# Odległość dwóch częstotliwości w centach (setnych półtonu) to
# $1200 \log_2 (f_2/f_1)$.
#
# ### Zadanie 3
# Napisz funkcję `note_hz(m)` według wzoru powyżej i policz w `centy`,
# o ile centów strojenie A4 = 442 Hz jest wyższe niż 440 Hz (ćwiczenie 3).
# Sprawdź swoją funkcję dla A0 ($m = 21$) i C8 ($m = 108$) funkcją
# `note_to_hz("A0")`.

# %%
def note_hz(m):
    ...  # TODO
    ### ROZWIĄZANIE
    return 440.0 * 2 ** ((m - 69) / 12)


# %%
centy = None  # TODO
### ROZWIĄZANIE
centy = 1200 * np.log2(442 / 440)
print(f"A0 = {note_hz(21):.2f} Hz, C8 = {note_hz(108):.2f} Hz, 442/440 Hz = {centy:.2f} centa")

# %%
check.task3(note_hz, centy)

# %% [markdown]
# Barwę wyznaczają głównie amplitudy harmonicznych (rys. 1.2). Synteza
# addytywna sumuje harmoniczne o amplitudach $1/k^{\text{slope}}$;
# zmieniaj nachylenie i włącz same nieparzyste harmoniczne.

# %%
panel("additive", freq=220.0, harmonics=20, slope=2.0, duration=1.5)

# %% [markdown]
# ## 4. Widmo jako przyrząd pomiarowy
#
# Akord w czasie wygląda jak nieregularny zygzak, a w widmie od razu widać
# jego składniki (rys. 1.3).
#
# ### Zadanie 4
# Wygeneruj 2 s akordu A-dur (wtyczka `chord`, `notes="A3+C#4+E4"`)
# i zmierz jego widmo z jednej sekundy sygnału z dopełnieniem zerami do
# $8 f_s$ (`amplitude_spectrum(x[:fs], fs, n_fft=8 * fs)`). Odczytaj
# częstotliwości trzech najwyższych prążków (uwaga: obok szczytu leżą
# próbki tego samego prążka, więc szukaj lokalnych maksimów albo bierz
# najwyższą wartość w okolicy każdej nuty) i zapisz je w liście
# `czestotliwosci`, a wysokość prążka w `amplituda` (ćwiczenie 5).
# Dlaczego amplituda wynosi tyle, ile wynosi?

# %%
x = create("chord", fs, notes="A3+C#4+E4").generate(2.0).samples
czestotliwosci = None  # TODO
amplituda = None  # TODO
### ROZWIĄZANIE
f, mag = amplitude_spectrum(x[:fs], fs, n_fft=8 * fs)
czestotliwosci = []
for nuta in ("A3", "C#4", "E4"):
    sel = np.abs(f - note_to_hz(nuta)) < 10
    czestotliwosci.append(f[sel][np.argmax(mag[sel])])
amplituda = mag.max()
print(czestotliwosci, amplituda)

# %%
check.task4(czestotliwosci, amplituda)
ax = plot_spectrum(x[:fs], fs)
ax.set_xlim(100, 2000)
plt.show()

# %% [markdown]
# ## 5. Próbki w pamięci i w pliku
#
# W pliku WAV próbki to zwykle liczby całkowite ze znakiem. Program dzieli je
# przy odczycie przez $2^{N-1}$ i mnoży przez tę samą stałą przy zapisie,
# więc zapis i odczyt bez przetwarzania są bezstratne. Kanały leżą
# w pliku na przemian (przeplot).

# %%
stereo = np.array([[0.1, -0.1], [0.2, -0.2], [0.3, -0.3]])   # (próbki, kanały)
strumien = interleave(stereo)
print("przeplot:", strumien)
print("z powrotem:\n", deinterleave(strumien, 2))

# %% [markdown]
# ### Zadanie 5
# Ile bajtów danych zajmują 2 s sygnału mono 48 kHz w formacie `int16`,
# a ile w `float32`? Zapisz je w słowniku `dane = {"int16": ..., "float32":
# ...}`. Potem zapisz sinusoidę tej długości funkcją
# `write_wav(sciezka, Signal(x, fs), subtype)` do pliku tymczasowego
# i zapisz rozmiar pliku (`os.path.getsize`) w słowniku `plik` o tych samych
# kluczach (ćwiczenie 4). Skąd biorą się dodatkowe bajty?

# %%
x = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(2 * fs) / fs)
katalog = tempfile.mkdtemp()
dane = None  # TODO
plik = None  # TODO
### ROZWIĄZANIE
dane = {"int16": 2 * fs * 2, "float32": 2 * fs * 4}
plik = {}
for subtype in ("int16", "float32"):
    sciezka = os.path.join(katalog, f"s-{subtype}.wav")
    write_wav(sciezka, Signal(x, fs), subtype)
    plik[subtype] = os.path.getsize(sciezka)
print(dane, plik)

# %%
check.task5(dane, plik)

# %% [markdown]
# ### Zadanie 6
# Sprawdź, że dla wszystkich 65 536 wartości `int16` złożenie
# `float_to_int(int_to_float(q))` zwraca `q` — wynik (`True`/`False`)
# zapisz w `zgodne` (ćwiczenie 6). Potem policz, ile wartości zmieni się,
# jeśli przy odczycie dzielić przez 32 768, a przy zapisie mnożyć przez
# 32 767 (zaokrąglając, jak `float_to_int`) — zapisz w `bledne`.

# %%
q = np.arange(-32768, 32768)
zgodne = None  # TODO
bledne = None  # TODO
### ROZWIĄZANIE
zgodne = bool(np.array_equal(float_to_int(int_to_float(q)), q))
inna_stala = np.clip(np.round(q / 32768 * 32767), -32768, 32767)
bledne = int(np.sum(inna_stala != q))
print(zgodne, bledne)

# %%
check.task6(zgodne, bledne)

# %% [markdown]
# ## Podsumowanie
#
# - Decybel to stosunek: ×2 amplitudy = +6,02 dB, ×2 mocy = +3,01 dB;
#   w dźwięku cyfrowym odniesieniem jest pełna skala (dBFS).
# - Poziom skuteczny lepiej oddaje głośność, szczytowy mówi, ile zostało
#   do pełnej skali; ich różnica to współczynnik szczytu.
# - Wysokość słyszymy w proporcjach: $f = 440 \cdot 2^{(m-69)/12}$.
# - Widmo pokazuje składniki dźwięku, których nie widać w przebiegu.
# - Odczyt i zapis PCM muszą używać tej samej stałej $2^{N-1}$.
