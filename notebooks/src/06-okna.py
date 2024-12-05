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
# # Zajęcia 6. Okna i analiza widmowa
#
# **Cel zajęć.** Zobaczyć przeciek widma i to, jak okno go ogranicza;
# odczytać z widma poprawną amplitudę sinusoidy i poziom szumu; ocenić
# gęstość widmową mocy metodą Welcha.
#
# **W książce:** rozdział 6 (przeciek widma, okna, skalowanie widma i ENBW,
# metoda Welcha), tabela 6.1 z właściwościami okien.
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

from dspbook.dsp.spectrum import amplitude_spectrum, to_db, welch_psd
from dspbook.dsp.windows import get_window, kaiser
from dspbook.notebook import demo, explore, plot_spectrum
from dspbook.notebook.checks import lesson06 as check
from dspbook.notebook.checks.lesson06 import highest_sidelobe_db

fs = 48000

# %% [markdown]
# ## 1. Przeciek widma
#
# DFT traktuje ramkę jak jeden okres sygnału okresowego. Gdy w ramce mieści
# się całkowita liczba okresów, widmo to jeden prążek; gdy nie — na styku
# kopii ramki powstaje skok i energia „przecieka” do wszystkich prążków
# (rys. 6.1). Zmieniaj liczbę okresów w ramce 32 próbek.

# %%
def leakage(periods):
    N = 32
    n = np.arange(N)
    x = np.sin(2 * np.pi * periods * n / N)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 2.8), layout="constrained")
    a1.plot(np.arange(3 * N), np.tile(x, 3), ".-", lw=0.8)
    for k in (N, 2 * N):
        a1.axvline(k - 0.5, color="0.6", ls="--")
    a1.set_title("ramka powtórzona trzy razy")
    a2.stem(np.abs(np.fft.rfft(x)), basefmt=" ")
    a2.set_title("|DFT| ramki")
    a2.set_xlabel("prążek k")


explore(leakage, periods=w.FloatSlider(value=4.5, min=1, max=8, step=0.1))

# %% [markdown]
# ## 2. Okna
#
# Okno wygładza brzegi ramki: listki boczne opadają szybciej, za to listek
# główny się poszerza. Widma okien z dopełnieniem zerami (żeby zobaczyć
# kształt między prążkami):

# %%
N = 64
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
for name in ("rectangular", "hann", "hamming", "blackman"):
    wv = get_window(name, N)
    W = np.abs(np.fft.rfft(wv, 64 * N))
    ax.plot(np.arange(len(W)) / 64, to_db(W / W[0]), label=name, lw=0.9)
ax.set_xlim(0, 12)
ax.set_ylim(-100, 3)
ax.set_xlabel("odległość od środka [prążki]")
ax.set_ylabel("dB")
ax.legend()
plt.show()

# %% [markdown]
# ### Zadanie 1
# Szum zachowuje się inaczej niż sinusoida: moc szumu w prążku zależy od
# $\sum w^2$, a nie od $\sum w$. Napisz funkcję `enbw(w)` liczącą
# równoważne pasmo szumowe w prążkach:
#
# $$\text{ENBW} = N\,\frac{\sum_n w^2[n]}{\left(\sum_n w[n]\right)^2}.$$
#
# Porównaj wyniki dla $N = 1024$ z kolumną ENBW tabeli 6.1.

# %%
def enbw(w):
    ...  # TODO
    ### ROZWIĄZANIE
    return len(w) * np.sum(w**2) / np.sum(w) ** 2


# %%
check.task1(enbw)
for name in ("rectangular", "hann", "hamming", "blackman"):
    print(f"{name:12s} ENBW = {enbw(get_window(name, 1024)):.3f} prążka")

# %% [markdown]
# ## 3. Odczyt amplitudy: strata na zafalowaniu
#
# Sinusoida 1005 Hz o amplitudzie 0,5 (−6,02 dBFS), ramka 4800 próbek przy
# 48 kHz: prążki leżą co 10 Hz, a sinusoida wypada dokładnie w połowie
# między nimi.
#
# ### Zadanie 2
# Dla okien `"rectangular"`, `"hann"` i `"blackman"` policz widmo
# `amplitude_spectrum(x, fs, window)` i zapisz poziom najwyższego prążka
# w dBFS (`to_db`) w słowniku `poziomy`. Porównaj stratę względem
# −6,02 dBFS z ostatnią kolumną tabeli 6.1.

# %%
x = 0.5 * np.sin(2 * np.pi * 1005 * np.arange(4800) / fs)
poziomy = None  # TODO
### ROZWIĄZANIE
poziomy = {}
for name in ("rectangular", "hann", "blackman"):
    f, mag = amplitude_spectrum(x, fs, name)
    poziomy[name] = to_db(mag.max())
poziomy

# %%
check.task2(poziomy)

# %% [markdown]
# ### Zadanie 3
# Dopełnienie zerami nie dodaje informacji, ale gęściej próbkuje to samo
# widmo. Policz widmo prostokątne z `n_fft = 8 * 4800`
# (parametr `n_fft` funkcji `amplitude_spectrum`) i zapisz poziom
# najwyższego prążka w `poziom_dopelniony`. Gdzie teraz leży szczyt?

# %%
poziom_dopelniony = None  # TODO
### ROZWIĄZANIE
f, mag = amplitude_spectrum(x, fs, "rectangular", n_fft=8 * 4800)
poziom_dopelniony = to_db(mag.max())
print(f"szczyt {f[np.argmax(mag)]:.2f} Hz, {poziom_dopelniony:.3f} dBFS")

# %%
check.task3(poziom_dopelniony)

# %% [markdown]
# ## 4. Cicha składowa obok głośnej
#
# Sinusoida 1000 Hz o pełnej skali i druga, 2500 Hz, cichsza o 70 dB.
# Przy którym oknie widać słabszą? Wypróbuj okno Kaisera z różnym $\beta$.

# %%
x2 = (np.sin(2 * np.pi * 1000.5 * np.arange(4096) / fs)
      + 10 ** (-70 / 20) * np.sin(2 * np.pi * 2500 * np.arange(4096) / fs))


def weak(window, beta):
    wv = kaiser(4096, beta, periodic=True) if window == "kaiser" else window
    ax = plot_spectrum(x2, fs, window=wv, log_freq=False)
    ax.set_xlim(0, 5000)
    ax.set_ylim(-140, 5)
    ax.axhline(-70, color="0.6", ls="--")


explore(weak, window=w.Dropdown(options=["rectangular", "hann", "blackman", "kaiser"],
                                value="rectangular"),
        beta=w.FloatSlider(value=8.6, min=0, max=16, step=0.1))

# %% [markdown]
# ### Zadanie 4
# Znajdź najmniejsze $\beta$ okna Kaisera (z dokładnością 0,1), przy którym
# najwyższy listek boczny leży poniżej −80 dB (ćwiczenie 4). Poziom listka
# zmierzysz funkcją `highest_sidelobe_db(kaiser(1024, beta))`. Jak szeroki
# jest wtedy listek główny w porównaniu z oknem Blackmana?

# %%
beta = None  # TODO
### ROZWIĄZANIE
beta = next(b for b in np.arange(0, 20, 0.1).round(1)
            if highest_sidelobe_db(kaiser(1024, b)) < -80)
beta

# %%
check.task4(beta)

# %% [markdown]
# ## 5. Gęstość widmowa mocy
#
# Widmo pojedynczej ramki szumu jest „nerwowe” i dłuższa ramka tego nie
# zmienia. Metoda Welcha uśrednia periodogramy $K$ ramek; odchylenie
# standardowe oceny maleje jak $1/\sqrt{K}$.
#
# ### Zadanie 5
# Wygeneruj 10 s szumu białego (`rng.standard_normal(10 * fs)`) i policz
# `welch_psd` z segmentami 256, 1024 i 8192 próbek bez nakładania
# (`hop=n_fft`). Dla każdej długości zapisz w słowniku `odchylenie`
# odchylenie względne oceny, `P.std() / P.mean()`, z pominięciem prążka 0
# i prążka Nyquista (`P[1:-1]`). Porównaj z $1/\sqrt{K}$.

# %%
rng = np.random.default_rng(0)
noise = rng.standard_normal(10 * fs)
odchylenie = None  # TODO
### ROZWIĄZANIE
odchylenie = {}
for n_fft in (256, 1024, 8192):
    f, P = welch_psd(noise, fs, n_fft, hop=n_fft)
    odchylenie[n_fft] = P[1:-1].std() / P[1:-1].mean()
odchylenie

# %%
check.task5(odchylenie, len(noise))

# %% [markdown]
# ### Zadanie 6
# Szum różowy ma gęstość widmową malejącą o 3 dB na oktawę. Sprawdź to:
# wygeneruj 20 s szumu różowego wtyczką `pink-noise`, policz `welch_psd`
# z `n_fft=8192` i dopasuj prostą do zależności PSD w dB od $\log_2 f$
# w zakresie 100 Hz – 10 kHz (`np.polyfit`). Nachylenie w dB na oktawę
# zapisz w `nachylenie`.

# %%
from dspbook import create

pink = create("pink-noise", fs).generate(20.0).samples
nachylenie = None  # TODO
### ROZWIĄZANIE
f, P = welch_psd(pink, fs, 8192)
sel = (f > 100) & (f < 10000)
nachylenie = np.polyfit(np.log2(f[sel]), 10 * np.log10(P[sel]), 1)[0]
nachylenie

# %%
check.task6(nachylenie)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
f, P = welch_psd(pink, fs, 8192)
ax.semilogx(f[1:], 10 * np.log10(P[1:]))
ax.set_xlabel("Częstotliwość [Hz]")
ax.set_ylabel("PSD [dB/Hz]")
plt.show()

# %% [markdown]
# ## Podsumowanie
#
# - Przeciek widma bierze się z wycięcia ramki; okno zamienia wąski listek
#   główny na niższe listki boczne.
# - Hann to rozsądny kompromis; do szukania cichych składowych obok
#   głośnych — Blackman lub Kaiser z dużym $\beta$.
# - Amplitudę sinusoidy odczytujemy z widma podzielonego przez
#   $\tfrac12\sum w$; strata na zafalowaniu zależy od okna, dopełnienie
#   zerami ją zmniejsza.
# - Poziom szumu w prążku zależy od ENBW okna i długości ramki.
# - Ocena PSD metodą Welcha ma odchylenie ok. $1/\sqrt{K}$.
