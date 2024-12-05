"""Zajęcia 10: filtry IIR i korektory."""

import numpy as np

from ...dsp import iir
from ..lang import tr
from . import call, close, fail, num, number, ok, require


def task1(stable_triangle):
    rng = np.random.default_rng(10)
    a1s = rng.uniform(-3, 3, 400)
    a2s = rng.uniform(-2, 2, 400)
    for a1, a2 in zip(a1s, a2s):
        if min(abs(abs(a2) - 1), abs(abs(a1) - (1 + a2))) < 1e-6:
            continue                                   # na brzegu trójkąta
        want = iir.is_stable([1.0, a1, a2])
        got = call(1, stable_triangle, "stable_triangle", float(a1), float(a2))
        if bool(got) != want:
            fail(1, tr(f"stable_triangle({num(a1)}, {num(a2)}) = {got}, a bieguny "
                       f"{'leżą' if want else 'nie leżą'} wewnątrz okręgu",
                       f"stable_triangle({num(a1)}, {num(a2)}) = {got}, but the poles "
                       f"{'lie' if want else 'do not lie'} inside the unit circle"))
    ok(1, tr("trójkąt stabilności zgadza się z położeniem biegunów",
             "the stability triangle agrees with the positions of the poles"))


def task2(my_lowpass):
    for f0, fs, q in ((1000.0, 48000, 0.7071), (200.0, 44100, 5.0), (15000.0, 48000, 0.5)):
        got = call(2, my_lowpass, "my_lowpass", f0, fs, q)
        try:
            b, a = (np.asarray(c, dtype=float) for c in got)
        except (TypeError, ValueError):
            fail(2, tr("my_lowpass powinna zwracać parę (b, a)",
                       "my_lowpass should return a pair (b, a)"))
        wb, wa = iir.rbj_biquad("lowpass", f0, fs, q)
        if b.shape != (3,) or a.shape != (3,):
            fail(2, tr(f"b i a powinny mieć po 3 współczynniki, mają {b.shape} i {a.shape}",
                       f"b and a should have 3 coefficients each, but have {b.shape} and {a.shape}"))
        if not np.isclose(a[0], 1.0):
            fail(2, tr(f"a[0] = {num(a[0])}; czy podzieliłeś wszystkie współczynniki przez a0?",
                       f"a[0] = {num(a[0])}; did you divide all the coefficients by a0?"))
        if not (np.allclose(b, wb, atol=1e-12) and np.allclose(a, wa, atol=1e-12)):
            bad = [f"{v}[{i}]" for v, got_, want_ in (("b", b, wb), ("a", a, wa))
                   for i in range(3) if not np.isclose(got_[i], want_[i], atol=1e-12)]
            fail(2, tr(f"dla f0 = {num(f0)}, fs = {fs}, q = {num(q)} nie zgadza się "
                       f"{', '.join(bad)}; sprawdź wzory na α, cos ω0 i dzielenie przez a0",
                       f"for f0 = {num(f0)}, fs = {fs}, q = {num(q)} the values "
                       f"{', '.join(bad)} are wrong; check the formulas for α and cos ω0 "
                       "and the division by a0"))
    ok(2, tr("współczynniki zgadzają się z przepisem RBJ",
             "the coefficients agree with the RBJ recipe"))


def task3(max_dev):
    name = tr("max_odchylenie", "max_deviation")
    v = number(3, max_dev, name)
    if v > 1e-9:
        fail(3, tr(f"{name} = {num(v)} dB; kaskada +G i −G powinna dać 0 dB "
                   "(w granicach błędu zaokrągleń)",
                   f"{name} = {num(v)} dB; a cascade of +G and −G should give 0 dB "
                   "(within rounding error)"))
    ok(3, tr("filtry +G i −G znoszą się dokładnie", "the +G and −G filters cancel exactly"))


def task4(cutoffs):
    name = tr("po_transformacji", "after_transform")
    require(4, cutoffs, name)
    if sorted(cutoffs) != [48000, 96000]:
        fail(4, tr(f"{name} powinno mieć klucze 48000 i 96000, ma {sorted(cutoffs)}",
                   f"{name} should have the keys 48000 and 96000, but has {sorted(cutoffs)}"))
    for fs, got in cutoffs.items():
        want = fs / np.pi * np.arctan(np.pi * 10000 / fs)
        close(4, got, want, 2.0, f"{name}[{fs}]", "Hz")
    ok(4, tr("bez predystorsji 10 kHz trafia w ok. 8,85 kHz (48 kHz) i 9,66 kHz (96 kHz)",
             "without prewarping, 10 kHz lands at about 8.85 kHz (48 kHz) and 9.66 kHz (96 kHz)"))


def task5(order):
    name = tr("rzad", "order")
    n = number(5, order, name)
    first = next(k for k in range(2, 20)
                 if not iir.is_stable(iir.butterworth(k, 20.0, 48000)[1]))
    if n != first:
        fail(5, tr(f"{name} = {n:g}; sprawdź moduły biegunów dla kolejnych rzędów",
                   f"{name} = {n:g}; check the pole magnitudes for successive orders"))
    ok(5, tr(f"od rzędu {first} wielomian ma pierwiastki poza okręgiem; SOS działa dla każdego",
             f"from order {first} the polynomial has roots outside the unit circle; "
             "SOS works for every order"))


def task6(max_diff):
    name = tr("max_roznica", "max_difference")
    v = number(6, max_diff, name)
    if v > 1e-6:
        fail(6, tr(f"{name} = {num(v)} dB; czy odpowiedź impulsowa jest dość długa "
                   "i czy porównujesz te same częstotliwości?",
                   f"{name} = {num(v)} dB; is the impulse response long enough, "
                   "and are you comparing the same frequencies?"))
    ok(6, tr("w decybelach charakterystyki kaskady się sumują",
             "in decibels the responses of a cascade add up"))
