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
# # Zajęcia 21. Kompresja dźwięku
#
# **Cel zajęć.** Sprawdzić, dlaczego MDCT odtwarza sygnał dokładnie mimo
# próbkowania krytycznego, posłuchać, ile współczynników można wyrzucić,
# policzyć pasma słuchu i zobaczyć echo wstępne.
#
# **W książce:** rozdział 21 (maskowanie i pasma krytyczne, MDCT, koder
# percepcyjny).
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

from dspbook.dsp import mdct, mel
from dspbook.dsp.quantization import snr_db
from dspbook.notebook import explore
from dspbook.notebook.checks import lesson21 as check
from dspbook.notebook.checks.lesson21 import chord_with_noise

fs = 48000

# %% [markdown]
# ## 1. MDCT i znoszenie aliasingu
#
# Ramka ma $2M$ próbek, skok $M$, a MDCT daje z niej tylko $M$
# współczynników. IMDCT zwraca więc ramkę z aliasingiem czasowym
# $[a - b_r,\; b - a_r,\; c + d_r,\; d + c_r]$, który znosi się przy
# sumowaniu nakładających się ramek (TDAC, rys. 21.2) — pod warunkiem,
# że okno jest symetryczne i spełnia warunek Princena–Bradleya
# $w[n]^2 + w[n+M]^2 = 1$.

# %%
M = 16
n = np.arange(4 * M)
x_demo = np.sin(2 * np.pi * n / 23) + 0.3
win = mdct.sine_window(2 * M)
fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True, layout="constrained")
total = np.zeros(4 * M)
for i, s in enumerate((0, M, 2 * M)):
    y = mdct.imdct(mdct.mdct(x_demo[s:s + 2 * M] * win)) * win
    axes[0].plot(n[s:s + 2 * M], y, label=f"ramka {i} po IMDCT")
    total[s:s + 2 * M] += y
axes[0].legend(fontsize=7)
axes[1].plot(n[M:3 * M], total[M:3 * M], "o-", ms=3, label="suma ramek")
axes[1].plot(n, x_demo, "k--", lw=0.8, label="sygnał")
axes[1].legend(fontsize=7)
axes[2].plot(n[M:3 * M], total[M:3 * M] - x_demo[M:3 * M])
axes[2].set_title("błąd rekonstrukcji (część pokryta dwiema ramkami)")
plt.show()

# %% [markdown]
# ### Zadanie 1
# Napisz funkcję `blad_pb(w)`, która dla okna o długości $2M$ zwraca
# największe odchylenie od warunku Princena–Bradleya,
# $\max_n |w[n]^2 + w[n+M]^2 - 1|$ (ćwiczenie 1). Sprawdzenie użyje jej
# dla okna sinusowego, okna Hanna (`np.hanning`) i pierwiastka z
# okresowego okna Hanna, $w[n] = \sin\frac{\pi n}{2M}$.
#
# *Pytanie:* pierwiastek z okresowego okna Hanna spełnia warunek, ale nie
# jest symetryczny; o ile trzeba go przesunąć, żeby stał się oknem
# sinusowym?

# %%
def blad_pb(w):
    ...  # TODO
    ### ROZWIĄZANIE
    M = len(w) // 2
    return np.max(np.abs(w[:M] ** 2 + w[M:] ** 2 - 1))


# %%
check.task1(blad_pb)

# %% [markdown]
# ## 2. Ile współczynników trzeba zapisać?
#
# Akord ma energię skupioną w kilku pasmach, więc większość
# współczynników MDCT jest prawie zerowa. Wyzeruj współczynniki mniejsze
# niż próg (względem największego) i posłuchaj wyniku.

# %%
x_chord = chord_with_noise()
C_chord = mdct.mdct_analysis(x_chord, 1024)


def zeroing(prog_db):
    keep = np.abs(C_chord) >= 10 ** (prog_db / 20) * np.abs(C_chord).max()
    y = mdct.mdct_synthesis(np.where(keep, C_chord, 0.0), 1024, len(x_chord))
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    ax.imshow(20 * np.log10(np.abs(C_chord.T[:200]) + 1e-9), origin="lower", aspect="auto",
              cmap="magma", vmin=-120)
    ax.contour(keep.T[:200], levels=[0.5], colors="w", linewidths=0.5)
    ax.set_xlabel("ramka")
    ax.set_ylabel("współczynnik k")
    ax.set_title(f"zostało {keep.mean() * 100:.1f} % współczynników, "
                 f"SNR {snr_db(x_chord, y):.1f} dB")
    return 0.5 * y


explore(zeroing, prog_db=w.FloatSlider(value=-60, min=-120, max=-10, step=1))

# %% [markdown]
# ### Zadanie 2
# Dla sygnału `x_chord` (akord 220, 330 i 440 Hz z cichym szumem) i
# $M = 1024$ wyzeruj współczynniki mniejsze niż $10^{-3}$ największego
# (−60 dB; ćwiczenie 2). Zapisz liczbę niezerowych współczynników
# w `zostalo` i SNR po rekonstrukcji (`mdct.mdct_synthesis`, `snr_db`)
# w `snr_po`.

# %%
zostalo = snr_po = None  # TODO
### ROZWIĄZANIE
Cz = np.where(np.abs(C_chord) >= 1e-3 * np.abs(C_chord).max(), C_chord, 0.0)
zostalo = np.count_nonzero(Cz)
snr_po = snr_db(x_chord, mdct.mdct_synthesis(Cz, 1024, len(x_chord)))
zostalo, C_chord.size, snr_po

# %%
check.task2(zostalo, snr_po)

# %% [markdown]
# ## 3. Pasma krytyczne
#
# Słuch działa jak bank filtrów, wąskich przy niskich częstotliwościach
# i szerokich przy wysokich. Skala Barka numeruje pasma krytyczne
# (`mel.hz_to_bark`), a szerokość filtrów słuchu opisuje ERB:
# $\mathrm{ERB}(f) = 24{,}7\,(4{,}37 f / 1000 + 1)$ (`mel.erb`).

# %%
f = np.linspace(20, 16000, 2000)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for name, v in (("liniowa", f), ("melowa", mel.hz_to_mel(f)), ("Barka", mel.hz_to_bark(f)),
                ("ERB (liczba pasm)", np.cumsum(1 / mel.erb(f)) * (f[1] - f[0]))):
    ax.plot(f, v / v[-1], label=name)
ax.set_xlabel("Częstotliwość [Hz]")
ax.legend()
plt.show()

# %% [markdown]
# ### Zadanie 3
# Ile pasm ERB mieści się między 100 Hz a 10 kHz (ćwiczenie 3)? To całka
# z $1/\mathrm{ERB}(f)$; policz ją wzorem (całka z $1/(af + b)$ to
# $\frac{1}{a}\ln(af + b)$) albo numerycznie i zapisz w `pasma_erb`.
# Ile barków dzieli te częstotliwości? Zapisz w `barki`.

# %%
pasma_erb = barki = None  # TODO
### ROZWIĄZANIE
a, b = 24.7 * 4.37 / 1000, 24.7
pasma_erb = (np.log(a * 10000 + b) - np.log(a * 100 + b)) / a
barki = mel.hz_to_bark(10000) - mel.hz_to_bark(100)
pasma_erb, barki

# %%
check.task3(pasma_erb, barki)

# %% [markdown]
# ## 4. Echo wstępne
#
# Koder kwantyzuje współczynniki MDCT, a błąd kwantyzacji rozkłada się na
# całą ramkę — także przed nagłym atakiem, gdzie nic go nie maskuje.
#
# ### Zadanie 4
# Zakoduj funkcją `mdct.mdct_analysis` impuls w połowie 1 s ciszy
# (`x[fs // 2] = 1`) z $M = 1024$ i $M = 128$ (ćwiczenie 4). Pomnóż każdy
# współczynnik przez $(1 + 0{,}01\,\varepsilon)$, gdzie
# `eps = np.random.default_rng(0).standard_normal(C.shape)`, i zrekonstruuj
# (`mdct.mdct_synthesis`). Policz, ile próbek przed impulsem zaczyna się
# błąd: pierwsza próbka, w której $|y - x| > 10^{-6}$. Zapisz w
# `zasieg = {1024: ..., 128: ...}` i porównaj z długością ramki $2M$.
#
# *Pytanie:* dlaczego szum o stałej wariancji dodany do wszystkich
# współczynników nie pokazałby echa wstępnego?

# %%
zasieg = None  # TODO
### ROZWIĄZANIE
zasieg = {}
for M in (1024, 128):
    x = np.zeros(fs)
    x[fs // 2] = 1.0
    C = mdct.mdct_analysis(x, M)
    eps = np.random.default_rng(0).standard_normal(C.shape)
    y = mdct.mdct_synthesis(C * (1 + 0.01 * eps), M, len(x))
    zasieg[M] = fs // 2 - np.nonzero(np.abs(y - x) > 1e-6)[0].min()
zasieg

# %%
check.task4(zasieg)
check.plot_task4()

# %% [markdown]
# ## Podsumowanie
#
# - Koder percepcyjny wyrzuca to, czego nie słychać: szum kwantyzacji
#   w każdym paśmie trzyma pod progiem maskowania.
# - MDCT daje $M$ współczynników z ramki $2M$, a mimo to rekonstrukcja
#   jest dokładna: aliasing czasowy znosi się przy nakładaniu ramek, gdy
#   okno jest symetryczne i spełnia warunek Princena–Bradleya.
# - Sygnał tonalny opisuje niewielki ułamek współczynników.
# - Pasma krytyczne (Bark, ERB) są wąskie nisko i szerokie wysoko.
# - Długa ramka rozmazuje błąd przed atakiem (echo wstępne); stąd
#   przełączanie na krótkie okna.
