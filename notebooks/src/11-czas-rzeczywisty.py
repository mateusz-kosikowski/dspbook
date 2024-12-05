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
# # Zajęcia 11. Przetwarzanie w czasie rzeczywistym
#
# **Cel zajęć.** Policzyć budżet czasu i opóźnienie, napisać bufor kołowy,
# usłyszeć i zmierzyć „zamek błyskawiczny” przy zmianie parametru, zobaczyć
# liczby zdenormalizowane i sprawdzić, że przetwarzanie blokami daje ten sam
# wynik co przetwarzanie całego pliku.
#
# **W książce:** rozdział 11 (wywołanie zwrotne i budżet czasu, stan między
# blokami, bufor kołowy, opóźnienie i wyprzedzenie, wygładzanie parametrów,
# parametry z innego wątku, liczby zdenormalizowane).
#
# Notatnik nie otwiera karty dźwiękowej: wszystko liczymy blok po bloku tak,
# jak robiłoby to wywołanie zwrotne, a słuchamy wyniku. Na żywo:
# `dspbook live gain --block 256`.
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
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as w

from dspbook import create
from dspbook.core.engine import BufferSource, LiveEngine, LiveStage
from dspbook.core.realtime import bench
from dspbook.core.signal import Signal
from dspbook.dsp.blocks import RingBuffer
from dspbook.dsp.spectrum import amplitude_spectrum, to_db
from dspbook.notebook import explore, plot_spectrum
from dspbook.notebook.checks import lesson11 as check

fs = 48000

# %% [markdown]
# ## 1. Budżet czasu
#
# Karta wywołuje nasz kod co $T = B/f_s$ sekund; tyle mamy na policzenie
# bloku. Przy podwójnym buforowaniu dźwięk wychodzi co najmniej $2T$ po tym,
# jak wszedł.
#
# ### Zadanie 1
# Napisz funkcję `budzet(B, fs)`, która zwraca parę: budżet $T$ i opóźnienie
# buforowania $2T$, obie w milisekundach. Wypisz tabelę dla bloków 32, 128
# i 512 próbek przy 44,1 kHz i 96 kHz (ćwiczenie 1). Przy której kombinacji
# opóźnienie jest najmniejsze, a przy której budżet największy?

# %%
def budzet(B, fs):
    ...  # TODO
    ### ROZWIĄZANIE
    T = 1000 * B / fs
    return T, 2 * T


# %%
check.task1(budzet)
for fs_ in (44100, 96000):
    for B in (32, 128, 512):
        T, T2 = budzet(B, fs_)
        print(f"fs = {fs_:6d}, B = {B:4d}: T = {T:6.2f} ms, 2T = {T2:6.2f} ms")

# %% [markdown]
# Ile z budżetu zużywa wtyczka? `bench` mierzy czas każdego bloku
# (ćwiczenie 2). Liczy się najgorszy przypadek, nie średnia: porównaj
# kolumny „max” z budżetem. Wyniki zależą od komputera.

# %%
for name in ("fdn-reverb", "flanger", "phaser"):
    for B in (64, 256, 1024):
        r = bench(create(name, fs), B, seconds=1.0)
        print(f"{name:12s} B = {B:5d}: średnio {100 * r.load:5.1f} % budżetu, "
              f"max {r.max_ms:6.3f} ms z {r.budget_ms:6.3f} ms")

# %% [markdown]
# ## 2. Bufor kołowy
#
# Echo z opóźnieniem 10 s pamięta 480 000 próbek. Zamiast przesuwać tablicę
# przy każdym bloku, przesuwamy wskaźnik zapisu `head`, a indeksy liczymy
# modulo pojemność $C$: $i_k = (\mathit{head} + k) \bmod C$.
#
# ### Zadanie 2
# Napisz klasę `MyRingBuffer(capacity)` z metodami `write(x)` (dopisuje
# blok) i `read(delay, n)` (zwraca `n` próbek opóźnionych o `delay`
# względem ostatnio zapisanych `n` próbek), bez kopiowania całej tablicy.
# Sprawdzenie porówna ją z klasą `RingBuffer` z książki dla losowych bloków.

# %%
class MyRingBuffer:
    def __init__(self, capacity): ...  # TODO
    def write(self, x): ...  # TODO
    def read(self, delay, n): ...  # TODO
    ### ROZWIĄZANIE
    def __init__(self, capacity):
        self.buf = np.zeros(int(capacity))
        self.head = 0

    def write(self, x):
        idx = (self.head + np.arange(len(x))) % len(self.buf)
        self.buf[idx] = x
        self.head = (self.head + len(x)) % len(self.buf)

    def read(self, delay, n):
        idx = (self.head - n - delay + np.arange(n)) % len(self.buf)
        return self.buf[idx]


# %%
check.task2(MyRingBuffer)

# %% [markdown]
# Dlaczego to się opłaca (ćwiczenie 3): bufor, który przy każdym bloku
# skleja tablicę `np.concatenate`, kontra bufor kołowy, opóźnienie 10 s,
# bloki po 64 próbki.

# %%
class ShiftBuffer:
    def __init__(self, capacity):
        self.buf = np.zeros(capacity)

    def write(self, x):
        self.buf = np.concatenate([self.buf[len(x):], x])


x = np.zeros(64)
for cls in (ShiftBuffer, RingBuffer):
    b = cls(10 * fs)
    t0 = time.perf_counter()
    for _ in range(750):                       # 1 s dźwięku
        b.write(x)
    print(f"{cls.__name__:12s}: {1000 * (time.perf_counter() - t0):7.1f} ms na sekundę dźwięku")

# %% [markdown]
# ## 3. Opóźnienie i wyprzedzenie
#
# Całkowite opóźnienie to buforowanie plus opóźnienie algorytmiczne:
# $t_{\mathrm{op}} \approx (2B + D_{\mathrm{alg}})/f_s$. Każda wtyczka zgłasza
# $D_{\mathrm{alg}}$ metodą `latency()`.
#
# ### Zadanie 3
# Policz $t_{\mathrm{op}}$ w milisekundach dla bloków po 256 próbek
# i wtyczki `limiter` z domyślnym wyprzedzeniem (`create("limiter", fs)`),
# biorąc $D_{\mathrm{alg}}$ z `latency()`. Wynik zapisz w `t_op_ms`.

# %%
t_op_ms = None  # TODO
### ROZWIĄZANIE
t_op_ms = (2 * 256 + create("limiter", fs).latency()) / fs * 1000
t_op_ms

# %%
check.task3(t_op_ms)

# %% [markdown]
# ## 4. Wygładzanie parametrów
#
# Suwak wysyła nową wartość przed każdym blokiem. Bez wygładzania
# wzmocnienie zmienia się schodkami co $B$ próbek — „zamek błyskawiczny”.
# Gdy wzmocnienie zmienia się po trochu w każdym bloku (płynne przejście,
# `random` wyłączone), obok tonu pojawiają się prążki odległe
# o wielokrotności $f_s/B$ (187,5 Hz dla $B = 256$). Gdy skacze losowo
# (`random` włączone), schodki dają ciągłe pasmo wokół tonu, z minimami co
# $f_s/B$. Posłuchaj obu wariantów, z rampą i bez (zacznij od cichego
# odsłuchu).

# %%
def slider_moves(ramp_ms, random=False, B=256):
    """Sinusoida 440 Hz przez `gain`, nowa wartość `db` przed każdym blokiem."""
    g = create("gain", fs, db=0.0, ramp_ms=ramp_ms)
    x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(2 * fs) / fs)
    n_blocks = len(x) // B
    rng = np.random.default_rng(0)
    out = []
    for k in range(n_blocks):
        g.set_param("db", rng.uniform(-6, 0) if random else -6 * k / (n_blocks - 1))
        out.append(g.process(x[k * B:(k + 1) * B]))
    return np.concatenate(out)


def zipper(ramp_ms, random):
    y = slider_moves(ramp_ms, random)
    ax = plot_spectrum(y, fs, window="blackman", log_freq=False)
    ax.set_xlim(0, 2000)
    ax.set_ylim(-140, 0)
    return y


explore(zipper, ramp_ms=w.FloatSlider(value=0, min=0, max=50, step=1),
        random=w.Checkbox(value=True, description="wartości losowe"))

# %% [markdown]
# ### Zadanie 4
# Zmierz prążek „zamka” (ćwiczenie 4). Funkcja `slider_moves(ramp_ms)`
# zmienia wzmocnienie płynnie od 0 do −6 dB w ciągu 2 s. Dla `ramp_ms = 0`
# i `ramp_ms = 20` policz widmo `amplitude_spectrum(y, fs, "blackman")`
# i zapisz w słowniku `prazek` (klucze to `ramp_ms`: `{0: ..., 20: ...}`)
# poziom prążka przy 440 + 187,5 Hz względem tonu 440 Hz, w dB. Za poziom każdego z nich weź największą wartość
# z pięciu sąsiednich prążków FFT wokół danej częstotliwości.

# %%
prazek = None  # TODO
### ROZWIĄZANIE
def level(f, mag, hz):
    i = np.argmin(np.abs(f - hz))
    return to_db(mag[i - 2:i + 3].max())


prazek = {}
for ramp in (0, 20):
    f, mag = amplitude_spectrum(slider_moves(ramp), fs, "blackman")
    prazek[ramp] = level(f, mag, 440 + 187.5) - level(f, mag, 440)
prazek

# %%
check.task4(prazek)

# %% [markdown]
# ## 5. Liczby zdenormalizowane
#
# Stan gasnącego filtru maleje jak $a^n$ i po
# $n = \ln x_{\min} / \ln a$ próbkach schodzi poniżej najmniejszej liczby
# normalnej $x_{\min}$ (dla `float32` to `np.finfo(np.float32).tiny`,
# ok. 1,18·10⁻³⁸). Na liczbach zdenormalizowanych wiele procesorów liczy
# kilkadziesiąt razy wolniej.
#
# ### Zadanie 5
# Dla $a = 0{,}9999$ (ćwiczenie 5): policz $n$ ze wzoru (`n_wzor`), potem
# sprawdź pętlą na typie `np.float32`: zaczynając od stanu 1, mnóż go przez
# $a$, aż spadnie poniżej $x_{\min}$, i zapisz liczbę mnożeń w `n_petla`.
# Następnie wykonaj jeszcze 200 000 mnożeń i zapisz stan w
# `stan_koncowy`. Czy doszedł do zera? Dlaczego?

# %%
a = np.float32(0.9999)
x_min = np.finfo(np.float32).tiny
n_wzor = n_petla = stan_koncowy = None  # TODO
### ROZWIĄZANIE
n_wzor = np.log(x_min) / np.log(0.9999)
s, n_petla = np.float32(1.0), 0
while s >= x_min:
    s = np.float32(s * a)
    n_petla += 1
for _ in range(200_000):
    s = np.float32(s * a)
stan_koncowy = s
print(f"wzór: {n_wzor:.0f} próbek ({n_wzor / fs:.1f} s), pętla: {n_petla}, stan na końcu: {s:.3g}")

# %%
check.task5(n_wzor, n_petla, stan_koncowy)

# %% [markdown]
# ## 6. Parametry z innego wątku
#
# Wątek interfejsu wkłada zmiany do kolejki, wątek dźwięku stosuje je na
# początku bloku, więc blok zawsze jest liczony jednym zestawem
# współczynników (ćwiczenie 6). Tysiąc zmian `f0` na sekundę w trakcie
# przetwarzania:

# %%
bq = create("biquad", fs, kind="peak", q=4.0, gain_db=9.0)
stop = threading.Event()


def ui_thread():
    rng = np.random.default_rng(1)
    while not stop.is_set():
        bq.set_param("f0", float(rng.uniform(50, 15000)))
        time.sleep(0.001)


t = threading.Thread(target=ui_thread)
t.start()
noise = 0.1 * np.random.default_rng(2).standard_normal(2 * fs)
y = np.concatenate([bq.process(noise[i:i + 64]) for i in range(0, len(noise), 64)])
stop.set()
t.join()
print("wynik skończony:", bool(np.all(np.isfinite(y))), f"| szczyt {np.max(np.abs(y)):.2f}")

# %% [markdown]
# ## 7. Silnik czasu rzeczywistego bez karty
#
# `LiveEngine` to silnik `dspbook live` i aplikacji: źródło przez łańcuch
# wtyczek, blok po bloku. Metoda `render_block(n)` to całe ciało wywołania
# zwrotnego, więc możemy ją wołać sami.
#
# ### Zadanie 6
# Przepuść 1 s szumu (poniżej) przez łańcuch: `biquad` (`kind="peak"`,
# `f0=2000`, `gain_db=6`), potem `echo` (`delay=0.01`, `feedback=0.5`),
# silnikiem `LiveEngine(fs, 100, out_channels=1)` ze źródłem
# `BufferSource(sig, loop=False)` i stopniami `LiveStage(create(...))`,
# wołając `render_block(100)` aż zbierzesz `len(sig.samples)` próbek. Porównaj
# z przetworzeniem całego sygnału tymi samymi wtyczkami (`apply`) i zapisz
# największą różnicę w `max_roznica`.

# %%
sig = Signal(0.1 * np.random.default_rng(3).standard_normal(fs), fs)
specs = [("biquad", dict(kind="peak", f0=2000.0, gain_db=6.0)),
         ("echo", dict(delay=0.01, feedback=0.5))]
max_roznica = None  # TODO
### ROZWIĄZANIE
engine = LiveEngine(fs, 100, out_channels=1)
engine.configure(BufferSource(sig, loop=False), [LiveStage(create(n, fs, **p)) for n, p in specs])
live = np.concatenate([engine.render_block(100)[:, 0] for _ in range(len(sig.samples) // 100)])
offline = sig
for n, p in specs:
    offline = create(n, fs, **p).apply(offline)
max_roznica = np.max(np.abs(live - offline.samples[:len(live)]))
print(f"max różnica {max_roznica:.2e}, obciążenie silnika {100 * engine.meters.load:.1f} % budżetu")

# %%
check.task6(max_roznica)

# %% [markdown]
# ## Podsumowanie
#
# - Budżet bloku to $B/f_s$; opóźnienie to co najmniej $2B/f_s$ plus
#   opóźnienie algorytmiczne (`latency()`).
# - Liczy się najgorszy blok, nie średnia.
# - Bufor kołowy kosztuje tyle, ile ma blok, niezależnie od opóźnienia.
# - Parametr zmieniany przed każdym blokiem bez wygładzania daje prążki co
#   $f_s/B$; rampa 5–50 ms je usuwa.
# - Gasnący stan schodzi do liczb zdenormalizowanych i może na nich utknąć;
#   trzeba go jawnie zerować.
# - Stan między blokami sprawia, że wynik nie zależy od podziału na bloki.
