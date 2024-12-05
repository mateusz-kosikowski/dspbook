"""Zajęcia 2: próbkowanie i kwantyzacja."""

import numpy as np

from ...dsp.quantization import theoretical_snr_db
from ..lang import tr
from . import call, close, fail, number, ok, pl, require


def task1(alias_freq):
    cases = [(1000, 48000, 1000), (25000, 48000, 23000), (47000, 48000, 1000),
             (90000, 48000, 6000), (30000, 44100, 14100), (7, 8, 1), (24000, 48000, 24000)]
    for f, fs, want in cases:
        got = call(1, alias_freq, "alias_freq", f, fs)
        close(1, got, want, 1e-6, f"alias_freq({f}, {fs})", "Hz")
    ok(1, tr("częstotliwość pozorna zgadza się dla wszystkich przypadków",
             "the apparent frequency is right in every case"))


def task2(measured):
    name = tr("zmierzone", "measured")
    require(2, measured, name)
    want = {25000: 23000.0, 47000: 1000.0, 90000: 6000.0}
    if set(measured) != set(want):
        fail(2, tr(f"zmierzone powinno mieć klucze {sorted(want)}, ma {sorted(measured)}",
                   f"measured should have the keys {sorted(want)}, has {sorted(measured)}"))
    for f, fa in want.items():
        # prążki co 1 Hz przy ramce 1 s
        close(2, measured[f], fa, 1.0, f"{name}[{f}]", "Hz")
    ok(2, tr("pomiar zgadza się ze wzorem", "the measurement agrees with the formula"))


def task3(snr_by_bits):
    require(3, snr_by_bits, "snr")
    bits = sorted(snr_by_bits)
    if bits != list(range(4, 17)):
        fail(3, tr(f"oczekiwano wyników dla N = 4, 5, …, 16, są dla {bits}",
                   f"expected results for N = 4, 5, …, 16, got them for {bits}"))
    for n in range(8, 17):
        got = number(3, snr_by_bits[n], f"snr[{n}]")
        # amplituda 0,99 zamiast 1: -0,09 dB względem wzoru
        if abs(got - (theoretical_snr_db(n) - 0.09)) > 0.5:
            fail(3, tr(f"snr[{n}] = {pl(got)} dB, a wzór daje {pl(theoretical_snr_db(n))} dB; "
                       "czy sinusoida ma amplitudę 0,99 i częstotliwość 997 Hz?",
                       f"snr[{n}] = {pl(got)} dB, but the formula gives "
                       f"{pl(theoretical_snr_db(n))} dB; does the sine wave have amplitude 0.99 "
                       "and frequency 997 Hz?"))
    ok(3, tr("od 8 bitów pomiar zgadza się ze wzorem 6,02 N + 1,76 dB",
             "from 8 bits on, the measurement agrees with the formula 6.02 N + 1.76 dB"))


def task4(snr_value):
    close(4, snr_value, theoretical_snr_db(24) - 30, 0.05, "snr_24", "dB")
    ok(4)


def task5(snr_none, snr_rpdf, snr_tpdf):
    a = number(5, snr_none, "snr_none")
    b = number(5, snr_rpdf, "snr_rpdf")
    c = number(5, snr_tpdf, "snr_tpdf")
    close(5, a - b, 10 * np.log10(2), 0.2, "snr_none - snr_rpdf", "dB")
    close(5, a - c, 10 * np.log10(3), 0.2, "snr_none - snr_tpdf", "dB")
    ok(5, tr("dither RPDF kosztuje ok. 3,01 dB, TPDF ok. 4,77 dB",
             "RPDF dither costs about 3.01 dB, TPDF about 4.77 dB"))
