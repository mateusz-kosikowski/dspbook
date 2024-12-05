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
# # Zajęcia 13. Efekty oparte na opóźnieniu
#
# **Cel zajęć.** Usłyszeć i zmierzyć filtr grzebieniowy, echo, opóźnienie
# ułamkowe, chorus, flanger i phaser.
#
# **W książce:** rozdział 13 (linia opóźniająca, filtry grzebieniowe, echo,
# opóźnienie ułamkowe, chorus i flanger, phaser).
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
from dspbook.dsp import delay
from dspbook.dsp.analytic import instantaneous_frequency
from dspbook.dsp.response import freq_response, group_delay
from dspbook.dsp.spectrum import to_db
from dspbook.notebook import explore, panel, plot_response
from dspbook.notebook.checks import lesson13 as check

fs = 48000

# %% [markdown]
# ## 1. Filtry grzebieniowe
#
# Suma sygnału i jego kopii opóźnionej o $D$ próbek,
# $y[n] = x[n] + g\,x[n-D]$, ma wcięcia przy
#
# $$f_k = \frac{(2k+1)\,f_s}{2D},$$
#
# a ze sprzężeniem, $y[n] = x[n] + g\,y[n-D]$, ostre szczyty co $f_s/D$
# o wysokości $1/(1-g)$. Zmieniaj $D$ i $g$:

# %%
def comb(D, g, feedback):
    if feedback:
        a = np.zeros(D + 1)
        a[0], a[D] = 1.0, -g
        b = [1.0]
    else:
        b = np.zeros(D + 1)
        b[0], b[D] = 1.0, g
        a = [1.0]
    ax = plot_response(b, a, fs, ylim=(-40, 25))
    ax.set_xscale("linear")
    ax.set_xlim(0, 5000)
    ax.set_title("ze sprzężeniem" if feedback else "bez sprzężenia")


explore(comb, D=w.IntSlider(value=48, min=1, max=200),
        g=w.FloatSlider(value=0.9, min=-0.99, max=0.99, step=0.01),
        feedback=w.Checkbox(value=False, description="sprzężenie zwrotne"))

# %% [markdown]
# ### Zadanie 1
# Wyznacz trzy pierwsze wcięcia filtru $y[n] = \tfrac12(x[n] + x[n-72])$
# przy 48 kHz (ćwiczenie 1) i zapisz je w liście `wciecia`. Wykres pod
# zadaniem pokazuje charakterystykę zmierzoną na wtyczce `echo`
# z `delay=0.0015`, `feedback=0`, `mix=0.5`, czyli dokładnie tym filtrem.
# *Pytanie:* dlaczego przy 1000 Hz jest głębokie wcięcie, a przy 2000 Hz
# 0 dB?

# %%
wciecia = None  # TODO
### ROZWIĄZANIE
D = 72
wciecia = [(2 * k + 1) * fs / (2 * D) for k in range(3)]
wciecia

# %%
check.task1(wciecia)
ax = plot_response(create("echo", fs, delay=0.0015, feedback=0.0, mix=0.5), sr=fs,
                   ylim=(-40, 3))
ax.set_xscale("linear")
ax.set_xlim(0, 4000)
for f in wciecia:
    ax.axvline(f, color="0.6", ls="--")
plt.show()

# %% [markdown]
# ## 2. Echo
#
# Echo ze sprzężeniem $g$ daje powtórzenia o amplitudach $1, g, g^2, \dots$;
# spadek o 60 dB następuje po $k = \ln 10^{-3} / \ln g$ powtórzeniach.
# Posłuchaj:

# %%
panel("echo", "drum-loop-120", delay=0.25, feedback=0.6, mix=0.4)

# %% [markdown]
# ### Zadanie 2
# Ile powtórzeń usłyszymy, zanim echo z $g = 0{,}6$ spadnie o 60 dB, i ile
# to sekund przy opóźnieniu 350 ms (ćwiczenie 2)? Zapisz liczbę ze wzoru
# (bez zaokrąglania) w `powtorzenia`, a czas w sekundach w `czas`.

# %%
powtorzenia = czas = None  # TODO
### ROZWIĄZANIE
powtorzenia = np.log(1e-3) / np.log(0.6)
czas = powtorzenia * 0.35
print(f"{powtorzenia:.2f} powtórzenia, {czas:.2f} s")

# %%
check.task2(powtorzenia, czas)

# %% [markdown]
# ## 3. Opóźnienie ułamkowe
#
# Interpolacja liniowa między dwiema próbkami to filtr FIR, który przy
# $d = 1/2$ tłumi połowę pasma ($|H| = \cos(\omega/2)$). Filtr
# wszechprzepustowy Thirana ma $|H| = 1$, ale jego opóźnienie grupowe
# zależy od częstotliwości.
#
# ### Zadanie 3
# Porównaj oba filtry przy opóźnieniu 2,5 próbki (ćwiczenie 3):
# interpolację liniową (2 próbki opóźnienia całkowitego, a potem
# `delay.lagrange_fd(0.5, 1)`) i filtr Thirana rzędu 3
# (`delay.thiran_allpass(2.5, 3)` zwraca `(b, a)`). Zapisz:
# `lin_12k_db` — moduł interpolacji liniowej przy 12 kHz w dB
# (`freq_response` z `n=4096, sr=fs`), `thiran_gd_0` — opóźnienie grupowe
# filtru Thirana przy 0 Hz w próbkach (`group_delay`). Wykres pod zadaniem
# porównuje oba filtry w całym paśmie.

# %%
lin_12k_db = thiran_gd_0 = None  # TODO
### ROZWIĄZANIE
h_lin = np.concatenate([[0.0, 0.0], delay.lagrange_fd(0.5, 1)])
f, H = freq_response(h_lin, [1.0], 4096, fs)
lin_12k_db = to_db(H[np.argmin(np.abs(f - 12000))])
b_t, a_t = delay.thiran_allpass(2.5, 3)
f, gd = group_delay(b_t, a_t, 4096, fs)
thiran_gd_0 = gd[0]
print(f"liniowa przy 12 kHz: {lin_12k_db:.2f} dB, Thiran przy 0 Hz: {thiran_gd_0:.3f} próbki")

# %%
check.task3(lin_12k_db, thiran_gd_0)
check.plot_task3()

# %% [markdown]
# ## 4. Chorus i flanger
#
# Opóźnienie zmieniane przez LFO, $d(t) = d_0 + \tfrac{\Delta}{2}(1 + \sin 2\pi f_r t)$,
# zmienia wysokość dźwięku jak zjawisko Dopplera, o
#
# $$\frac{\Delta f}{f} = \pi f_r \Delta.$$
#
# Chorus to opóźnienie rzędu 20 ms, flanger — kilka milisekund ze
# sprzężeniem. Posłuchaj gitary przez oba efekty (ćwiczenie 5); zmień znak
# sprzężenia flangera.

# %%
panel("chorus", "guitar-strum")

# %%
panel("flanger", "guitar-strum", feedback=0.8, rate=0.2)

# %% [markdown]
# ### Zadanie 4
# Sprawdź wzór Dopplera (ćwiczenie 4): przepuść 3 s sinusoidy 1 kHz przez
# `delay.modulated_delay(x, fs, 20, 5, 0.8, 0.0, 1.0)` (nastawy chorusa,
# `mix=1`), policz częstotliwość chwilową `instantaneous_frequency(y, fs)`,
# odetnij po 0,1 s z obu końców i wygładź średnią ruchomą z 48 próbek
# (jeden okres 1 kHz; `np.convolve(f, np.ones(48) / 48, "valid")`).
# Największe względne odchylenie od 1000 Hz zapisz w `odchylenie`.
# *Pytanie:* skąd biorą się drobne skoki częstotliwości chwilowej przed
# wygładzeniem?

# %%
x = np.sin(2 * np.pi * 1000 * np.arange(3 * fs) / fs)
odchylenie = None  # TODO
### ROZWIĄZANIE
y = delay.modulated_delay(x, fs, 20, 5, 0.8, 0.0, 1.0)
fi = instantaneous_frequency(y, fs)[int(0.1 * fs):-int(0.1 * fs)]
fi = np.convolve(fi, np.ones(48) / 48, "valid")
odchylenie = np.max(np.abs(fi - 1000)) / 1000
print(f"pomiar {odchylenie:.5f}, wzór {np.pi * 0.8 * 0.005:.5f}")

# %%
check.task4(odchylenie)

# %% [markdown]
# ## 5. Phaser
#
# Łańcuch $K$ filtrów wszechprzepustowych pierwszego rzędu zmieszany
# z sygnałem suchym ma wcięcia tam, gdzie faza łańcucha jest nieparzystą
# wielokrotnością $\pi$; w przybliżeniu przy
# $f_k \approx f_c \tan\frac{(2k+1)\pi}{2K}$.

# %%
panel("phaser", "guitar-strum", stages=6, feedback=0.5)

# %% [markdown]
# ### Zadanie 5
# Przybliżenie zakłada $\tan x \approx x$. Jeden człon ma fazę
# $-2\operatorname{arctg}\bigl(\operatorname{tg}(\omega/2)/\operatorname{tg}(\pi f_c/f_s)\bigr)$.
# Wyprowadź z tego dokładny wzór na wcięcia i napisz funkcję
# `phaser_notches(fc, fs, K)`, która zwraca listę $K/2$ częstotliwości
# wcięć (ćwiczenie 6). Wykres pod zadaniem porównuje ją z przybliżeniem
# i z charakterystyką zmierzoną na wtyczce `phaser`.

# %%
def phaser_notches(fc, fs, K):
    ...  # TODO
    ### ROZWIĄZANIE
    t = np.tan(np.pi * fc / fs)
    return [fs / np.pi * np.arctan(t * np.tan((2 * k + 1) * np.pi / (2 * K)))
            for k in range(K // 2)]


# %%
check.task5(phaser_notches)
ph = create("phaser", fs, stages=6, rate=0.0, fmin=1000.0, fmax=1000.0, mix=0.5)
ax = plot_response(ph, sr=fs, ylim=(-50, 3), label="pomiar")
for k, f in enumerate(phaser_notches(1000.0, fs, 6)):
    ax.axvline(f, color="C1", ls="--", label="dokładny wzór" if k == 0 else None)
    ax.axvline(1000 * np.tan((2 * k + 1) * np.pi / 12), color="C2", ls=":",
               label="przybliżenie" if k == 0 else None)
ax.legend()
plt.show()

# %% [markdown]
# ## Podsumowanie
#
# - Suma sygnału i jego kopii opóźnionej to filtr grzebieniowy: bez
#   sprzężenia ma wcięcia, ze sprzężeniem ostre szczyty co $f_s/D$.
# - Echo ze sprzężeniem $g$ gaśnie o 60 dB po $\ln 10^{-3}/\ln g$
#   powtórzeniach.
# - Interpolacja liniowa tłumi wysokie częstotliwości; filtr Thirana nie
#   zmienia modułu, ale jego opóźnienie zależy od częstotliwości.
# - Zmienne opóźnienie zmienia wysokość o $\pi f_r \Delta$; chorus to
#   delikatne odstrojenie, flanger — przesuwany grzebień.
# - Wcięcia phasera nie są rozstawione harmonicznie.
