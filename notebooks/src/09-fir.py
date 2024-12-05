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
# # Zajęcia 9. Filtry FIR
#
# **Cel zajęć.** Zaprojektować filtr FIR metodą okien i wzorami Kaisera,
# sprawdzić liniową fazę i jej koszt, wyznaczyć obwiednię sygnałem
# analitycznym, zmierzyć odpowiedź impulsową przemiataniem i policzyć koszt
# splotu z podziałem odpowiedzi.
#
# **W książce:** rozdział 9 (metoda okien, okno Kaisera i wzory projektowe,
# liniowa faza, transformator Hilberta, szybki splot, pomiar odpowiedzi
# impulsowej, splot z podziałem, przetwarzanie wieloszybkościowe).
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
import time

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import create
from dspbook.core.signal import Signal
from dspbook.dsp import fir
from dspbook.dsp.analytic import envelope
from dspbook.dsp.convolution import convolve_direct, fft_convolve
from dspbook.dsp.generators import exp_sweep, exp_sweep_inverse
from dspbook.dsp.response import freq_response
from dspbook.dsp.spectrum import to_db
from dspbook.notebook import explore, panel, plot_response, plot_spectrum
from dspbook.notebook.checks import lesson09 as check

fs = 48000

# %% [markdown]
# ## 1. Metoda okien
#
# Idealny filtr dolnoprzepustowy ma nieskończoną odpowiedź
# $h[n] = 2f_c \operatorname{sinc}(2 f_c n)$; metoda okien przycina ją do
# $M$ współczynników i mnoży przez okno. Długość decyduje o szerokości pasma
# przejściowego, okno — o tłumieniu. Zmieniaj obie rzeczy:

# %%
def design(numtaps, window):
    h = fir.sinc_lowpass(numtaps, 2000.0, fs, window)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    a1.stem(h, basefmt=" ")
    a1.set_title(f"h[n], M = {numtaps}")
    plot_response(h, sr=fs, ax=a2, ylim=(-120, 5))
    a2.set_xlim(100, fs / 2)


explore(design, numtaps=w.IntSlider(value=101, min=11, max=401, step=2),
        window=w.Dropdown(options=["rectangular", "hann", "hamming", "blackman"],
                          value="hamming"))

# %% [markdown]
# Ten sam filtr jako wtyczka, na ucho (`numtaps`, `window`, `kind`):

# %%
panel("fir", "drum-loop-120", cutoff=1500.0, numtaps=201)

# %% [markdown]
# ## 2. Wzory Kaisera
#
# Projekt zaczyna się od wymagań: tłumienia $A$ [dB] i szerokości pasma
# przejściowego $\Delta f$. Wzory Kaisera dają liczbę współczynników
# i parametr okna:
#
# $$M \approx \frac{A - 7{,}95}{2{,}285\,\Delta\omega} + 1,\quad
# \Delta\omega = 2\pi\frac{\Delta f}{f_s},\qquad
# \beta = \begin{cases}
# 0{,}1102\,(A - 8{,}7) & A > 50\\
# 0{,}5842\,(A-21)^{0{,}4} + 0{,}07886\,(A-21) & 21 < A \le 50\\
# 0 & A \le 21.\end{cases}$$
#
# ### Zadanie 1
# Napisz funkcję `kaiser_params(A, df, fs)`, która zwraca parę `(M, beta)`;
# $M$ zaokrąglij w górę do liczby całkowitej (`int(np.ceil(...))`).
# Ile współczynników potrzebuje filtr 2 kHz o tłumieniu 60 dB i paśmie
# przejściowym 500 Hz przy 48 kHz (ćwiczenie 1)?

# %%
def kaiser_params(A, df, fs):
    ...  # TODO
    ### ROZWIĄZANIE
    dw = 2 * np.pi * df / fs
    M = int(np.ceil((A - 7.95) / (2.285 * dw) + 1))
    if A > 50:
        beta = 0.1102 * (A - 8.7)
    elif A > 21:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21)
    else:
        beta = 0.0
    return M, beta


# %%
check.task1(kaiser_params)
print(kaiser_params(60, 500, fs))

# %% [markdown]
# ### Zadanie 2
# Zaprojektuj ten filtr funkcją `fir.kaiser_lowpass(2000, 500, 60, fs)`
# (zwiększa $M$ do nieparzystej liczby, tu 351) i filtr tej samej długości
# z oknem Hamminga: `fir.sinc_lowpass(351, 2000, fs, "hamming")`. Dla obu
# policz charakterystykę `freq_response(h, [1.0], 2**15, fs)` i zapisz
# w słowniku `tlumienie` najwyższy poziom (w dB) w paśmie zaporowym, czyli
# od 2250 Hz w górę. Który filtr spełnia wymaganie 60 dB?

# %%
tlumienie = None  # TODO
### ROZWIĄZANIE
h_kaiser = fir.kaiser_lowpass(2000, 500, 60, fs)
h_hamming = fir.sinc_lowpass(len(h_kaiser), 2000, fs, "hamming")
tlumienie = {}
for name, h in (("kaiser", h_kaiser), ("hamming", h_hamming)):
    f, H = freq_response(h, [1.0], 2**15, fs)
    tlumienie[name] = to_db(np.abs(H[f >= 2250])).max()
tlumienie

# %%
check.task2(tlumienie)
ax = plot_response(fir.kaiser_lowpass(2000, 500, 60, fs), sr=fs, label="Kaiser", ylim=(-120, 5))
plot_response(fir.sinc_lowpass(351, 2000, fs, "hamming"), sr=fs, ax=ax, label="Hamming")
ax.axhline(-60, color="0.5", ls="--")
plt.show()

# %% [markdown]
# ## 3. Liniowa faza
#
# Filtr o symetrycznych współczynnikach, $h[n] = h[M-1-n]$, ma fazę
# liniową: opóźnia wszystkie częstotliwości o $D = (M-1)/2$ próbek.
# Symetryczny filtr o **parzystym** $M$ (typ II) ma zawsze zero przy
# częstotliwości Nyquista.
#
# ### Zadanie 3
# Policz $|H(e^{j\pi})| = \left|\sum_n h[n](-1)^n\right|$ dla
# `fir.sinc_lowpass(100, 2000, fs)` (100 współczynników) i zapisz
# w `H_nyquist` (ćwiczenie 2). Dlaczego `fir.sinc_highpass` odmawia pracy
# z parzystym $M$?

# %%
H_nyquist = None  # TODO
### ROZWIĄZANIE
h = fir.sinc_lowpass(100, 2000, fs)
H_nyquist = abs(np.sum(h * (-1.0) ** np.arange(len(h))))
H_nyquist

# %%
check.task3(H_nyquist)

# %% [markdown]
# ### Zadanie 4
# Za liniową fazę płaci się opóźnieniem. O ile milisekund opóźnia dźwięk
# filtr o 1001 współczynnikach przy 48 kHz? Wynik zapisz w `opoznienie_ms`.

# %%
opoznienie_ms = None  # TODO
### ROZWIĄZANIE
opoznienie_ms = (1001 - 1) / 2 / fs * 1000
opoznienie_ms

# %%
check.task4(opoznienie_ms)

# %% [markdown]
# ## 4. Sygnał analityczny i obwiednia
#
# Sygnał analityczny $z = x + j\,\mathcal{H}\{x\}$ ma tylko dodatnie
# częstotliwości; jego moduł to obwiednia. Ton 1 kHz modulowany amplitudowo:

# %%
def am(rate, depth):
    t = np.arange(fs // 2) / fs
    x = (1 - depth * (0.5 + 0.5 * np.cos(2 * np.pi * rate * t))) * np.sin(2 * np.pi * 1000 * t)
    fig, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")
    ax.plot(t, x, lw=0.5, label="sygnał")
    ax.plot(t, envelope(x), lw=1.5, label="obwiednia |z|")
    ax.set_xlabel("Czas [s]")
    ax.legend(loc="upper right")
    return 0.3 * x


explore(am, rate=w.FloatSlider(value=4, min=0.5, max=40, step=0.5),
        depth=w.FloatSlider(value=0.8, min=0, max=1, step=0.05))

# %% [markdown]
# ## 5. Szybki splot
#
# Splot bezpośredni kosztuje $L_x M$ mnożeń, splot przez FFT około
# $N \log N$. Zmierz to na swoim komputerze (ćwiczenie 3). Wyniki zależą od
# maszyny, więc tego nie sprawdzamy — porównaj tylko, od jakiej długości
# filtru FFT zaczyna wygrywać.

# %%
x = np.random.default_rng(0).standard_normal(fs)
print(f"{'M':>6} {'direct [ms]':>12} {'np.convolve':>12} {'FFT':>8}")
for M in (8, 64, 512, 4096):
    h = np.random.default_rng(1).standard_normal(M)
    times = []
    for fn in (convolve_direct, np.convolve, fft_convolve):
        t0 = time.perf_counter()
        fn(x, h)
        times.append(1000 * (time.perf_counter() - t0))
    print(f"{M:>6} {times[0]:>12.2f} {times[1]:>12.2f} {times[2]:>8.2f}")

# %% [markdown]
# ## 6. Pomiar odpowiedzi impulsowej przemiataniem
#
# Przemiatanie wykładnicze przepuszczone przez układ i splecione z filtrem
# odwrotnym `exp_sweep_inverse` daje odpowiedź impulsową układu. Impuls
# leży w próbce o indeksie `len(sweep) - 1`.
#
# ### Zadanie 5
# Zmierz odpowiedź impulsową wtyczki `fdn-reverb` z `mix=1.0`
# (ćwiczenie 4): przemiatanie 20 Hz – 20 kHz, 3 s, amplituda 0,25;
# przepuść je przez wtyczkę (`create(...).apply(Signal(sweep, fs))`),
# splot nagrania z filtrem odwrotnym policz funkcją `fft_convolve` i wytnij
# odpowiedź od próbki `len(sweep) - 1`. Po ilu milisekundach pojawia się
# pierwsze odbicie? Przyjmij, że to pierwsza próbka, której moduł przekracza
# 10 % maksimum. Wynik zapisz w `pierwsze_odbicie_ms`.

# %%
sweep = exp_sweep(20, 20000, 3.0, fs, amp=0.25)
inverse = exp_sweep_inverse(20, 20000, 3.0, fs)
reverb = create("fdn-reverb", fs, mix=1.0)
pierwsze_odbicie_ms = None  # TODO
### ROZWIĄZANIE
recording = reverb.apply(Signal(sweep, fs)).samples
ir = fft_convolve(recording, inverse)[len(sweep) - 1:]
a = np.abs(ir[:fs // 10])
pierwsze_odbicie_ms = np.argmax(a > 0.1 * a.max()) / fs * 1000
pierwsze_odbicie_ms

# %%
check.task5(pierwsze_odbicie_ms, reverb.fdn.D)
print("opóźnienia linii FDN [ms]:", [round(1000 * d / fs, 2) for d in reverb.fdn.D])

# %% [markdown]
# ## 7. Splot z podziałem odpowiedzi
#
# Pogłos splotowy dzieli odpowiedź impulsową na $P$ fragmentów po $B_p$
# próbek. Na blok przypada jedna FFT i jedna odwrotna FFT długości $2B_p$
# oraz $P$ mnożeń widm po $B_p + 1$ prążków, a opóźnienie wynosi $B_p$
# próbek.
#
# ### Zadanie 6
# Napisz funkcję `podzial(Bp)` dla odpowiedzi o długości 3 s przy 48 kHz
# (ćwiczenie 5), która zwraca trójkę: liczbę fragmentów $P$ (zaokrągloną
# w górę), liczbę zespolonych mnożeń widm na jedną próbkę wejścia,
# $P(B_p+1)/B_p$, i opóźnienie w milisekundach.

# %%
def podzial(Bp):
    ...  # TODO
    ### ROZWIĄZANIE
    P = -(-3 * fs // Bp)
    return P, P * (Bp + 1) / Bp, 1000 * Bp / fs


# %%
check.task6(podzial)
for Bp in (64, 256, 1024):
    P, cost, lat = podzial(Bp)
    print(f"B_p = {Bp:5d}: P = {P:5d}, {cost:7.1f} mnożeń na próbkę, opóźnienie {lat:5.2f} ms")

# %% [markdown]
# ## 8. Decymacja bez filtru
#
# Zachowanie co czwartej próbki przemiatania (ćwiczenie 6) zawija wszystko
# powyżej nowej częstotliwości Nyquista 6 kHz; wtyczka `resample`
# najpierw filtruje. Porównaj widma obu wyników:

# %%
chirp = create("chirp", fs, f0=20.0, f1=20000.0).generate(3.0)
naive = Signal(chirp.samples[::4], fs // 4)
proper = create("resample", fs, target_sr=fs // 4).apply(chirp)
ax = plot_spectrum(naive, label="x[::4]", log_freq=False)
plot_spectrum(proper, ax=ax, label="resample", log_freq=False)
ax.set_ylim(-100, 0)
plt.show()

# %% [markdown]
# ## Podsumowanie
#
# - Metoda okien: długość filtru ustala szerokość pasma przejściowego,
#   okno — tłumienie; wzory Kaisera zamieniają wymagania na $M$ i $\beta$.
# - Filtr symetryczny ma liniową fazę i opóźnienie $(M-1)/2$ próbek; typ II
#   (parzyste $M$) zeruje częstotliwość Nyquista.
# - Moduł sygnału analitycznego to obwiednia.
# - Splot przez FFT wygrywa dla długich filtrów; splot z podziałem
#   odpowiedzi daje opóźnienie $B_p$ zamiast długości całej odpowiedzi.
# - Przed decymacją trzeba filtrować, inaczej sygnał się zawija.
