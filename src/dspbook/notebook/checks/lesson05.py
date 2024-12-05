"""Zajęcia 5: DFT i FFT."""

import numpy as np

from ...dsp import fft as F
from ...dsp.convolution import convolve_direct
from ...dsp.spectrum import amplitude_spectrum
from ..lang import tr
from . import call, close, fail, num, number, ok, require


def _array(task, value, name, n=None):
    require(task, value, name)
    try:
        a = np.asarray(value, dtype=complex)
    except (TypeError, ValueError):
        fail(task, tr(f"{name} powinno być listą lub tablicą liczb",
                      f"{name} should be a list or array of numbers"))
    if a.ndim != 1 or (n is not None and len(a) != n):
        fail(task, tr(f"{name} powinno mieć {n} elementów, ma kształt {a.shape}",
                      f"{name} should have {n} elements, but has shape {a.shape}"))
    return a


def task1(X):
    name = tr("X_reka", "X_hand")
    a = _array(1, X, name, 4)
    want = F.dft([1, 0, -1, 0])
    if not np.allclose(a, want, atol=1e-9):
        k = int(np.argmax(np.abs(a - want)))
        fail(1, tr(f"X_reka[{k}] = {np.round(a[k], 3)} się nie zgadza; policz jeszcze raz "
                   f"X[{k}] = Σ x[n] e^(−j2π{k}n/4)",
                   f"X_hand[{k}] = {np.round(a[k], 3)} is wrong; compute again "
                   f"X[{k}] = Σ x[n] e^(−j2π{k}n/4)"))
    ok(1, tr("X = [0, 2, 0, 2]: prążki 1 i 3 (czyli −1) to ta sama częstotliwość fs/4",
             "X = [0, 2, 0, 2]: bins 1 and 3 (that is, −1) are the same frequency fs/4"))


def task2(count_real):
    name = tr("liczby_rzeczywiste", "real_count")
    for N in (2, 3, 4, 7, 8, 1024, 1025):
        close(2, call(2, count_real, name, N), N, 0, f"{name}({N})")
    ok(2, tr("widmo sygnału rzeczywistego niesie dokładnie N liczb rzeczywistych",
             "the spectrum of a real signal carries exactly N real numbers"))


def task3(my_bit_reverse):
    for N in (2, 4, 8, 16, 64, 1024):
        got = np.asarray(call(3, my_bit_reverse, "my_bit_reverse", N))
        want = F.bit_reverse_indices(N)
        if got.shape != want.shape or not np.array_equal(got, want):
            fail(3, tr(f"my_bit_reverse({N}) = {got[:16]}… nie jest kolejnością odwróconych "
                       f"bitów; zapisz indeks na {int(np.log2(N))} bitach i odczytaj go od końca",
                       f"my_bit_reverse({N}) = {got[:16]}… is not the bit-reversed order; "
                       f"write the index in {int(np.log2(N))} bits and read it backward"))
    ok(3, tr("kolejność odwróconych bitów, np. dla N = 8: 0 4 2 6 1 5 3 7",
             "bit-reversed order, e.g. for N = 8: 0 4 2 6 1 5 3 7"))


def task4(my_fft):
    rng = np.random.default_rng(5)
    for N in (1, 2, 4, 8, 64, 1024):
        x = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        got = _array(4, call(4, my_fft, "my_fft", x),
                     tr(f"my_fft(<{N} próbek>)", f"my_fft(<{N} samples>)"), N)
        err = np.max(np.abs(got - np.fft.fft(x)))
        if err > 1e-9 * max(1, N):
            fail(4, tr(f"dla N = {N} wynik różni się od np.fft.fft o {num(err)}",
                       f"for N = {N} the result differs from np.fft.fft by {num(err)}"))
    ok(4, tr("FFT radix-2 daje te same liczby co np.fft.fft",
             "the radix-2 FFT gives the same numbers as np.fft.fft"))


def task5(circular, linear, x, h):
    cname = tr("kolowy", "circular")
    lname = tr("liniowy", "linear")
    c = _array(5, circular, cname, 8)
    lin = _array(5, linear, lname, 15)
    direct = convolve_direct(x, h)
    if np.allclose(c, direct[:8]):
        fail(5, tr("kolowy jest równy początkowi splotu liniowego; czy liczysz FFT długości 8 "
                   "bez dopełnienia zerami?",
                   "circular equals the beginning of the linear convolution; are you computing "
                   "FFTs of length 8 without zero-padding?"))
    if not np.allclose(c, np.fft.ifft(np.fft.fft(x) * np.fft.fft(h))):
        fail(5, tr("kolowy nie jest splotem kołowym długości 8",
                   "circular is not the circular convolution of length 8"))
    if not np.allclose(lin, direct):
        fail(5, tr("liniowy różni się od convolve_direct; dopełnij oba sygnały zerami do 16 "
                   "i weź pierwsze 15 próbek",
                   "linear differs from convolve_direct; zero-pad both signals to 16 "
                   "and take the first 15 samples"))
    ok(5, tr("bez dopełnienia ogon zawija się na początek; po dopełnieniu do 16 — już nie",
             "without padding the tail wraps around to the beginning; after padding to 16 "
             "it no longer does"))


def task6(n):
    name = tr("n_probek", "n_samples")
    v = number(6, n, name)
    sr = 48000
    x = np.sin(2 * np.pi * 1234 * np.arange(sr) / sr)
    if v != int(v) or not 1 <= v <= sr:
        fail(6, tr("n_probek powinno być liczbą całkowitą od 1 do 48000",
                   "n_samples should be an integer from 1 to 48000"))
    f, mag = amplitude_spectrum(x[:int(v)], sr)
    peak = f[np.argmax(mag[1:]) + 1]
    if peak != 1234:
        fail(6, tr(f"przy {int(v)} próbkach najwyższy prążek leży przy {num(peak)} Hz",
                   f"with {int(v)} samples the highest bin lies at {num(peak)} Hz"))
    if int(v) != 24000:
        fail(6, tr(f"{int(v)} próbek wystarcza, ale szukamy najmniejszej takiej liczby",
                   f"{int(v)} samples are enough, but we are looking for the smallest such number"))
    ok(6, tr("prążki co 2 Hz: 1234 Hz to prążek 617",
             "bins every 2 Hz: 1234 Hz is bin 617"))
