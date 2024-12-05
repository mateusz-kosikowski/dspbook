"""Zajęcia 8: transformata Z."""

import numpy as np

from ...dsp.quantization import noise_shaped_quantize, quantize
from ...dsp.response import freq_response, group_delay, zeros_poles
from ..lang import tr
from . import call, close, fail, num, number, ok, require

B1, A1 = [1.0, 0.0, -1.0], [1.0, -0.9, 0.81]


def _roots(task, value, name, n):
    require(task, value, name)
    try:
        a = np.sort_complex(np.asarray(value, dtype=complex).ravel())
    except (TypeError, ValueError):
        fail(task, tr(f"{name} powinno być listą liczb (zespolonych)",
                      f"{name} should be a list of (complex) numbers"))
    if len(a) != n:
        fail(task, tr(f"{name} powinno mieć {n} elementy, ma {len(a)}",
                      f"{name} should have {n} elements, but has {len(a)}"))
    return a


def task1(zeros, poles, peak):
    z, p = zeros_poles(B1, A1)
    zn, pn = tr("zera", "zeros"), tr("bieguny", "poles")
    if not np.allclose(_roots(1, zeros, zn, 2), np.sort_complex(z), atol=1e-3):
        fail(1, tr(f"zera = {np.round(_roots(1, zeros, zn, 2), 4)}; licznik 1 − z⁻² ma "
                   "pierwiastki tam, gdzie z² = 1",
                   f"zeros = {np.round(_roots(1, zeros, zn, 2), 4)}; the numerator 1 − z⁻² has "
                   "its roots where z² = 1"))
    if not np.allclose(_roots(1, poles, pn, 2), np.sort_complex(p), atol=1e-3):
        fail(1, tr(f"bieguny = {np.round(_roots(1, poles, pn, 2), 4)}; mianownik to "
                   "(1 − p z⁻¹)(1 − p̄ z⁻¹) z p = r e^{jθ}",
                   f"poles = {np.round(_roots(1, poles, pn, 2), 4)}; the denominator is "
                   "(1 − p z⁻¹)(1 − p̄ z⁻¹) with p = r e^{jθ}"))
    f, H = freq_response(B1, A1, 2**16, 1.0)
    close(1, peak, f[np.argmax(np.abs(H))], 0.002, tr("szczyt", "peak"), "· fs")
    ok(1, tr("zera w ±1, bieguny 0,9·e^{±jπ/3}; szczyt blisko fs/6",
             "zeros at ±1, poles at 0.9·e^{±jπ/3}; the peak is close to fs/6"))


def task2(moving_average):
    rng = np.random.default_rng(8)
    for M in (1, 4, 10):
        x = rng.standard_normal(200)
        got = np.asarray(call(2, moving_average, tr("srednia_rekurencyjna", "recursive_average"), x, M), dtype=float)
        want = np.convolve(x, np.ones(M) / M)[:len(x)]
        if got.shape != want.shape:
            fail(2, tr(f"wynik ma {got.size} próbek, oczekiwano {want.size} (tyle co wejście)",
                       f"the result has {got.size} samples, expected {want.size} (as many as "
                       "the input)"))
        if not np.allclose(got, want, atol=1e-9):
            k = int(np.argmax(np.abs(got - want)))
            fail(2, tr(f"dla M = {M} próbka {k} = {num(got[k])} nie jest średnią z {M} "
                       "ostatnich próbek; przed początkiem sygnału x[n − M] = 0",
                       f"for M = {M} sample {k} = {num(got[k])} is not the average of the last "
                       f"{M} samples; before the start of the signal x[n − M] = 0"))
    ok(2, tr("rekurencja y[n] = y[n−1] + (x[n] − x[n−M])/M daje średnią ruchomą",
             "the recursion y[n] = y[n−1] + (x[n] − x[n−M])/M gives the moving average"))


def resonator_bandwidth(r, f0, sr=48000, n=2**20):
    """Szerokość pasma −3 dB charakterystyki 1/A(z) rezonatora (w Hz)."""
    th = 2 * np.pi * f0 / sr
    f, H = freq_response([1.0], [1.0, -2 * r * np.cos(th), r * r], n, sr)
    m = np.abs(H)
    band = f[m >= m.max() / np.sqrt(2)]
    return float(band.max() - band.min())


def task3(r, bandwidth):
    rv = number(3, r, "r")
    close(3, rv, 1 - np.pi * 20 / 48000, 1e-6, "r")
    close(3, bandwidth, resonator_bandwidth(rv, 440.0), 0.5, tr("pasmo", "bandwidth"), "Hz")
    ok(3, tr(f"r ≈ {num(rv)}; zmierzone pasmo ≈ 20 Hz, jak we wzorze (1 − r) fs / π",
             f"r ≈ {num(rv)}; measured bandwidth ≈ 20 Hz, as in the formula (1 − r) fs / π"))


def task4(tau_poly):
    n = 512
    w = np.pi * np.arange(n) / n
    for c in ([1.0, 2.0, 1.0], [1.0, -0.5], [0.2, 1.0, 0.3, -0.1], [1.0, -1.8, 0.9]):
        got = np.asarray(call(4, tau_poly, "tau_poly", np.array(c), w), dtype=float)
        _, want = group_delay(c, (1.0,), n)
        C = np.exp(-1j * np.outer(w, np.arange(len(c)))) @ np.array(c)
        ok_ = np.abs(C) > 1e-6
        if got.shape != want.shape or not np.allclose(got[ok_], want[ok_], atol=1e-9):
            fail(4, tr(f"tau_poly({c}) różni się od wzoru; licznik to Σ k c_k e^(−jωk), "
                       "mianownik Σ c_k e^(−jωk), wynik to część rzeczywista ilorazu",
                       f"tau_poly({c}) differs from the formula; the numerator is "
                       "Σ k c_k e^(−jωk), the denominator Σ c_k e^(−jωk), and the result is "
                       "the real part of the quotient"))
    ok(4, tr("filtr [1, 2, 1] opóźnia wszystko o dokładnie 1 próbkę",
             "the filter [1, 2, 1] delays everything by exactly 1 sample"))


def shaping_signal(sr=48000):
    """Sygnał zadania 5: sinusoida 997 Hz o amplitudzie 0,5, 2 s."""
    t = np.arange(2 * sr) / sr
    return 0.5 * np.sin(2 * np.pi * 997 * t)


def task5(total_db, low_db):
    sr = 48000
    x = shaping_signal(sr)
    P = lambda e: np.abs(np.fft.rfft(e)) ** 2
    e0 = P(quantize(x, 8) - x)
    e1 = P(noise_shaped_quantize(x, 8, (1.0,))[0] - x)
    low = np.fft.rfftfreq(len(x), 1 / sr) < 2000
    close(5, total_db, 10 * np.log10(e1.sum() / e0.sum()), 0.05,
          tr("zmiana_calkowita", "total_change"), "dB")
    close(5, low_db, 10 * np.log10(e1[low].sum() / e0[low].sum()), 0.1,
          tr("zmiana_dol", "low_change"), "dB")
    ok(5, tr("całkowita moc szumu rośnie o ok. 3 dB, poniżej 2 kHz maleje o ok. 16 dB",
             "the total noise power rises by about 3 dB; below 2 kHz it falls by about 16 dB"))
