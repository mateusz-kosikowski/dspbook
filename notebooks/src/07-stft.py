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
# # Zajęcia 7. STFT, spektrogramy i redukcja szumu
#
# **Cel zajęć.** Zobaczyć kompromis między rozdzielczością w czasie
# i w częstotliwości, sprawdzić warunek COLA i napisać syntezę WOLA,
# odtworzyć fazę algorytmem Griffina–Lima i odszumić nagranie.
#
# **W książce:** rozdział 7 (STFT, rozdzielczość w czasie
# i częstotliwości, synteza OLA/WOLA, algorytm Griffina–Lima, odejmowanie
# widmowe i filtr Wienera).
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
from IPython.display import display

from dspbook.dsp import denoise
from dspbook.dsp.quantization import snr_db
from dspbook.dsp.stft import griffin_lim, istft, stft
from dspbook.dsp.windows import hann
from dspbook.notebook import explore, panel, play
from dspbook.notebook.checks import lesson07 as check

fs = 48000

# %% [markdown]
# ## 1. Spektrogram i rozdzielczość
#
# STFT dzieli sygnał na ramki o długości $N$ co $H$ próbek, mnoży je przez
# okno i liczy DFT każdej:
#
# $$S[m, k] = \sum_{n=0}^{N-1} x[n + mH]\,w[n]\,e^{-j2\pi kn/N}.$$
#
# Ramka trwa $N/f_s$, a prążki leżą co $f_s/N$, więc
# $\Delta t \cdot \Delta f \approx 1$: długie okno daje ostrą częstotliwość
# i rozmyty czas, krótkie — odwrotnie (rys. 7.1). Przemiatanie wykładnicze
# z impulsem w chwili 1 s (ćwiczenie 2):

# %%
t = np.arange(2 * fs) / fs
sweep = 0.5 * np.sin(2 * np.pi * 50 * 2 / np.log(400) * (400 ** (t / 2) - 1))
sweep[fs] += 1.0


def spectrogram(n_fft):
    hop = n_fft // 4
    Sx = stft(sweep, n_fft, hop)
    db = 20 * np.log10(np.abs(Sx) + 1e-9)
    times = np.arange(len(Sx)) * hop / fs
    freqs = np.arange(Sx.shape[1]) * fs / n_fft
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.pcolormesh(times, freqs, db.T, shading="auto", vmin=db.max() - 70, vmax=db.max())
    ax.set_yscale("log")
    ax.set_ylim(50, fs / 2)
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Częstotliwość [Hz]")
    ax.set_title(f"N = {n_fft}: ramka {1e3 * n_fft / fs:.1f} ms, prążki co {fs / n_fft:.1f} Hz")


explore(spectrogram, n_fft=w.Dropdown(options=[128, 256, 512, 1024, 2048, 4096, 8192],
                                      value=256))

# %% [markdown]
# Ten sam spektrogram dla dźwięków z zestawu przykładów (wtyczka
# `spectrogram`; zmień `n_fft`):

# %%
panel("spectrogram", "guitar-strum", n_fft=2048, hop=512)

# %% [markdown]
# ### Zadanie 1
# Skok $H$ nie zmienia rozdzielczości: decyduje tylko, jak gęsto próbkujemy
# spektrogram w czasie (ćwiczenie 3). Policz `stft(x, 1024, 128)`
# i `stft(x, 1024, 512)` sygnału `x` poniżej. Ramka $4m$ przy skoku 128 ma
# środek w tej samej próbce co ramka $m$ przy skoku 512. Zapisz w `roznica`
# największą różnicę modułów (`np.abs`) między tymi dwiema ramkami dla
# $m = 10$.

# %%
x = check.demo_signal(fs)
roznica = None  # TODO
### ROZWIĄZANIE
S128 = stft(x, 1024, 128)
S512 = stft(x, 1024, 512)
roznica = np.max(np.abs(np.abs(S128[40]) - np.abs(S512[10])))
roznica

# %%
check.task1(roznica)

# %% [markdown]
# ## 2. Powrót do sygnału: COLA i WOLA
#
# Odwrotna DFT ramek nałożonych co $H$ i dodanych daje oryginał razy
# stałą $C$, jeśli przesunięte okna sumują się do stałej (warunek COLA):
#
# $$\sum_m w[n - mH] = C.$$
#
# ### Zadanie 2
# Napisz `ola_sum(w, hop, count)`, która nakłada `count` kopii okna `w`
# przesuniętych co `hop` próbek i zwraca ich sumę (tablicę długości
# $N + H(\text{count} - 1)$). Potem sprawdź warunek COLA dla okna Hanna
# okresowego i symetrycznego, $N = 1536$, skoki $N/2$, $N/3$, $N/4$
# (ćwiczenie 1): tabela pod sprawdzeniem pokazuje, jak bardzo suma
# odbiega od stałej w środkowej części.

# %%
def ola_sum(w, hop, count):
    ...  # TODO
    ### ROZWIĄZANIE
    N = len(w)
    total = np.zeros(N + hop * (count - 1))
    for m in range(count):
        total[m * hop:m * hop + N] += w
    return total


# %%
check.task2(ola_sum)
N = 1536
for periodic in (True, False):
    for R in (2, 3, 4):
        wv = hann(N, periodic)
        mid = ola_sum(wv, N // R, 20)[N:-N]
        mid2 = ola_sum(wv**2, N // R, 20)[N:-N]
        print(f"{'okresowe ' if periodic else 'symetryczne'} H = N/{R}: "
              f"Σw od {mid.min():.6f} do {mid.max():.6f},  Σw² od {mid2.min():.6f} do {mid2.max():.6f}")

# %% [markdown]
# *Pytanie:* co się zmieni dla $N = 1024$ i $H = 341$ i dlaczego?
#
# ### Zadanie 3
# Synteza WOLA używa okna dwa razy i dzieli przez sumę kwadratów okien:
#
# $$y[n] = \frac{\sum_m w[n - mH]\, y_m[n - mH]}{\sum_m w^2[n - mH]},$$
#
# gdzie $y_m$ to `np.fft.irfft(S[m], n=n_fft)`. Napisz
# `wola(S, n_fft, hop)` z oknem Hanna (`hann(n_fft)`), bez centrowania
# ramek. Wynik ma $N + H(M - 1)$ próbek ($M$ — liczba ramek). Nie dziel
# tam, gdzie mianownik jest mniejszy niż $10^{-3}$ jego maksimum (skraje).

# %%
def wola(S, n_fft, hop):
    ...  # TODO
    ### ROZWIĄZANIE
    win = hann(n_fft)
    frames = np.fft.irfft(S, n=n_fft, axis=1) * win
    y = np.zeros(n_fft + hop * (len(frames) - 1))
    wsum = np.zeros_like(y)
    for m, f in enumerate(frames):
        y[m * hop:m * hop + n_fft] += f
        wsum[m * hop:m * hop + n_fft] += win**2
    ok = wsum > 1e-3 * wsum.max()
    y[ok] /= wsum[ok]
    return y


# %%
check.task3(wola)

# %% [markdown]
# ## 3. Faza z niczego: Griffin–Lim
#
# Spektrogram ma tylko moduł. Algorytm Griffina–Lima zaczyna od losowej
# fazy i na zmianę robi ISTFT i STFT, zachowując znany moduł.
#
# ### Zadanie 4
# Odtwórz sygnał `x` (akord z przemiataniem, jak na rys. 7.3) z samego
# modułu `M = np.abs(stft(x, 512, 128))` funkcją
# `griffin_lim(M, 512, 128, n_iter=..., length=len(x), rng=0)` po 10, 50
# i 200 iteracjach (ćwiczenie 4). Dla każdej liczby iteracji zapisz w
# słowniku `bledy` względny błąd modułu w dB:
# $20\log_{10}\bigl(\|\,|\mathrm{STFT}(y)| - M\,\| / \|M\|\bigr)$
# (`np.linalg.norm`). Posłuchaj wyników.

# %%
sr16 = 16000
x = check.gl_signal(sr16)
M = np.abs(stft(x, 512, 128))
bledy = None  # TODO
### ROZWIĄZANIE
bledy = {}
for it in (10, 50, 200):
    y = griffin_lim(M, 512, 128, n_iter=it, length=len(x), rng=0)
    bledy[it] = 20 * np.log10(np.linalg.norm(np.abs(stft(y, 512, 128)) - M) / np.linalg.norm(M))
bledy

# %%
check.task4(bledy)
players = [w.VBox([w.Label(f"{it} iteracji"),
                   play(griffin_lim(M, 512, 128, n_iter=it, length=len(x), rng=0), sr16)])
           for it in (10, 50, 200)]
display(w.HBox(players + [w.VBox([w.Label("oryginał"), play(x, sr16)])]))

# %% [markdown]
# *Pytanie:* co się zmienia, gdy zamiast fazy losowej zaczniesz od fazy
# zerowej? (Skopiuj `griffin_lim` z `dspbook.dsp.stft` i zastąp losową fazę
# tablicą jedynek.)
#
# ## 4. Redukcja szumu
#
# Szum szerokopasmowy rozkłada się na wszystkie prążki, muzyka skupia się
# w nielicznych. Odejmowanie widmowe odejmuje ocenę mocy szumu
# ($\alpha$ — nadodejmowanie, $\beta$ — dolny próg); filtr Wienera mnoży
# prążek przez
#
# $$G = \frac{\xi}{1 + \xi},$$
#
# gdzie $\xi$ to stosunek mocy sygnału do mocy szumu w prążku.
#
# ### Zadanie 5
# Napisz `wiener_gain(xi)`. Ile dB tłumi prążek o $\xi = 0{,}1$, a ile
# o $\xi = 10$? (Wyprowadzenie wzoru — ćwiczenie 5.)

# %%
def wiener_gain(xi):
    ...  # TODO
    ### ROZWIĄZANIE
    return xi / (1 + xi)


# %%
check.task5(wiener_gain)
xi = np.logspace(-2, 2, 200)
plt.figure(figsize=(6, 3), layout="constrained")
plt.semilogx(xi, 20 * np.log10(wiener_gain(xi)))
plt.xlabel("ξ (SNR a priori)")
plt.ylabel("G [dB]")
plt.show()

# %% [markdown]
# Posłuchaj obu metod na akordzie z szumem (ćwiczenie 6); zmieniaj
# `alpha` odejmowania widmowego. Kiedy „szum muzyczny” (ćwierkanie)
# słychać najbardziej?

# %%
panel("spectral-subtraction", "noisy-chord", alpha=1.0)

# %%
panel("wiener", "noisy-chord")

# %% [markdown]
# ### Zadanie 6
# Dla sygnałów `clean` i `noisy` (akord z szumem białym, jak na rys. 7.4)
# policz SNR względem czystego sygnału (`snr_db(clean, y)`): samego
# nagrania, wyniku `denoise.spectral_subtraction(noisy, sr16)` i wyniku
# `denoise.wiener(noisy, sr16)`. Zapisz je w słowniku
# `snr = {"zaszumiony": ..., "odejmowanie": ..., "wiener": ...}`.

# %%
clean, noisy = check.denoise_signals(sr16)
snr = None  # TODO
### ROZWIĄZANIE
snr = {
    "zaszumiony": snr_db(clean, noisy),
    "odejmowanie": snr_db(clean, denoise.spectral_subtraction(noisy, sr16)),
    "wiener": snr_db(clean, denoise.wiener(noisy, sr16)),
}
snr

# %%
check.task6(snr)

# %% [markdown]
# ## Podsumowanie
#
# - STFT to widma krótkich, zachodzących ramek; $\Delta t \cdot \Delta f
#   \approx 1$, a skok decyduje tylko o gęstości ramek w czasie.
# - Okno Hanna okresowe spełnia COLA dla $H = N/R$; synteza WOLA dzieli
#   przez $\sum w^2$ i odtwarza sygnał z dokładnością arytmetyki.
# - Z samego modułu fazę odtwarza (nie jednoznacznie) algorytm
#   Griffina–Lima.
# - Odejmowanie widmowe zostawia szum muzyczny; filtr Wienera
#   z oceną „decision-directed” daje gładsze tło i wyższy SNR.
