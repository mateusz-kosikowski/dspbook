"""Zajęcia 3: sygnały i układy dyskretne."""

import numpy as np

from ...core.registry import create
from ...core.signal import Signal
from ...dsp.convolution import convolve_direct
from ..lang import tr
from . import as_array, as_dict, as_tuple, call, close, fail, num, number, ok, require


def task1(props):
    name = tr("wlasnosci", "properties")
    as_dict(1, props, name)
    want = {tr("mediana", "median"): (False, True), "n*x": (True, False), "x[-n]": (True, False)}
    if set(props) != set(want):
        fail(1, tr(f"wlasnosci powinny mieć klucze {sorted(want)}, mają {sorted(props)}",
                   f"properties should have the keys {sorted(want)}, has {sorted(props)}"))
    for k, (lin, ti) in want.items():
        got = as_tuple(1, props[k], f"{name}[{k!r}]", 2,
                       tr("parą (liniowy, niezmienny w czasie)",
                          "a pair (linear, time_invariant)"))
        if bool(got[0]) != lin:
            fail(1, tr(f"{k}: układ {'jest' if lin else 'nie jest'} liniowy",
                       f"{k}: the system {'is' if lin else 'is not'} linear"))
        if bool(got[1]) != ti:
            fail(1, tr(f"{k}: układ {'jest' if ti else 'nie jest'} niezmienny w czasie",
                       f"{k}: the system {'is' if ti else 'is not'} time-invariant"))
    ok(1, tr("mediana: nieliniowa, niezmienna; n·x i x[−n]: liniowe, zmienne w czasie",
             "median: nonlinear, time-invariant; n·x and x[−n]: linear, time-varying"))


def task2(convolve, by_hand):
    rng = np.random.default_rng(3)
    for nx, nh in ((5, 3), (1, 4), (20, 7)):
        x, h = rng.standard_normal(nx), rng.standard_normal(nh)
        got = np.asarray(call(2, convolve, tr("splot", "convolution"), x, h), dtype=float)
        want = convolve_direct(x, h)
        if got.shape != want.shape:
            fail(2, tr(f"splot ciągów długości {nx} i {nh} powinien mieć {len(want)} próbek, "
                       f"ma {len(got)}",
                       f"the convolution of sequences of length {nx} and {nh} should have "
                       f"{len(want)} samples, has {len(got)}"))
        if not np.allclose(got, want, atol=1e-12):
            fail(2, tr(f"splot ciągów długości {nx} i {nh} różni się od convolve_direct",
                       f"the convolution of sequences of length {nx} and {nh} differs from "
                       "convolve_direct"))
    hand = as_array(2, by_hand, tr("y_recznie", "y_by_hand"))
    if not np.array_equal(hand, [1, 1, 1, -3]):
        fail(2, tr(f"y_recznie = {[num(v) for v in hand]}; policz jeszcze raz [1, 2, 3] * [1, −1]",
                   f"y_by_hand = {[num(v) for v in hand]}; compute [1, 2, 3] * [1, −1] again"))
    ok(2, tr("h = [1, −1] to różnica sąsiednich próbek (filtr górnoprzepustowy)",
             "h = [1, −1] is the difference of neighboring samples (a highpass filter)"))


def task3(a, n):
    fs = 48000
    want_a = np.exp(-1 / (0.01 * fs))
    close(3, a, want_a, 1e-9, "a")
    want_n = int(np.ceil(np.log(0.01) / np.log(want_a)))
    close(3, n, want_n, 0, tr("n_1_procent", "n_1_percent"), tr("próbek", "samples"))
    ok(3, tr(f"a ≈ 0,99792; odpowiedź spada poniżej 1 % po {want_n} próbkach (ok. 46 ms)",
             f"a ≈ 0.99792; the response falls below 1% after {want_n} samples (about 46 ms)"))


def _decay_length(q):
    fs = 48000
    x = np.zeros(int(0.1 * fs))
    x[0] = 1.0
    h = create("biquad", fs, q=q).apply(Signal(x, fs)).samples
    m = np.max(np.abs(h))
    return int(np.nonzero(np.abs(h) >= 0.01 * m)[0][-1] + 1)


def task4(lengths):
    name = tr("dlugosc", "length")
    require(4, lengths, name)
    if sorted(lengths) != [0.7071, 2.0, 8.0, 32.0]:
        fail(4, tr(f"dlugosc powinna mieć klucze 0.7071, 2.0, 8.0, 32.0; ma {sorted(lengths)}",
                   f"length should have the keys 0.7071, 2.0, 8.0, 32.0; has {sorted(lengths)}"))
    for q, got in lengths.items():
        close(4, got, _decay_length(q), 1, f"{name}[{q}]", tr("próbek", "samples"))
    ok(4, tr("czas zaniku rośnie mniej więcej proporcjonalnie do Q",
             "the decay time grows roughly in proportion to Q"))


def task5(errors, error_no_state):
    name = tr("roznice", "errors")
    require(5, errors, name)
    if sorted(errors) != [1, 64, 1000]:
        fail(5, tr(f"roznice powinny mieć klucze 1, 64, 1000, mają {sorted(errors)}",
                   f"errors should have the keys 1, 64, 1000, has {sorted(errors)}"))
    for b, e in errors.items():
        if number(5, e, f"{name}[{b}]") > 1e-12:
            fail(5, tr(f"przy blokach po {b} próbek wynik różni się o {num(e)}; filtr blokowy "
                       "musi dawać to samo co splot całego sygnału",
                       f"with blocks of {b} samples the result differs by {num(e)}; the block "
                       "filter must give the same as convolving the whole signal"))
    if number(5, error_no_state, tr("blad_bez_stanu", "error_no_state")) < 1e-3:
        fail(5, tr("blad_bez_stanu jest prawie zerowy; czy wersja bez historii naprawdę "
                   "zaczyna każdy blok od zer?",
                   "error_no_state is almost zero; does the version without history really "
                   "start every block from zeros?"))
    ok(5, tr("z historią wynik nie zależy od bloku; bez niej na granicach bloków są skoki",
             "with history the result does not depend on the block size; without it there "
             "are jumps at the block boundaries"))
