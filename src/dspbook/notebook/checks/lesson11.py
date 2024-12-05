"""Zajęcia 11: przetwarzanie w czasie rzeczywistym."""

import numpy as np

from ...dsp.blocks import RingBuffer
from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require

FS = 48000
F32_TINY = float(np.finfo(np.float32).tiny)


def task1(budget):
    name = tr("budzet", "budget")
    for B in (32, 128, 512):
        for fs in (44100, 96000):
            got = call(1, budget, name, B, fs)
            try:
                T, T2 = got
            except (TypeError, ValueError):
                fail(1, tr(f"{name} powinna zwracać parę (T_ms, opoznienie_ms)",
                           f"{name} should return a pair (T_ms, latency_ms)"))
            close(1, T, 1000 * B / fs, 1e-9, tr(f"T dla B = {B}, fs = {fs}", f"T for B = {B}, fs = {fs}"), "ms")
            close(1, T2, 2000 * B / fs, 1e-9, tr(f"2T dla B = {B}, fs = {fs}", f"2T for B = {B}, fs = {fs}"), "ms")
    ok(1, tr("najmniejsze opóźnienie: 32 próbki przy 96 kHz (0,67 ms), największy budżet: "
             "512 próbek przy 44,1 kHz (11,6 ms)",
             "lowest latency: 32 samples at 96 kHz (0.67 ms), largest budget: "
             "512 samples at 44.1 kHz (11.6 ms)"))


def task2(ring_cls):
    if not callable(ring_cls):
        fail(2, tr("MyRingBuffer powinno być klasą", "MyRingBuffer should be a class"))
    try:
        mine, ref = ring_cls(1000), RingBuffer(1000)
    except Exception as e:
        fail(2, tr(f"MyRingBuffer(1000) zgłasza {type(e).__name__}: {e}",
                   f"MyRingBuffer(1000) raises {type(e).__name__}: {e}"))
    rng = np.random.default_rng(11)
    for k in range(60):
        x = rng.standard_normal(int(rng.integers(1, 120)))
        mine.write(x)
        ref.write(x)
        delay = int(rng.integers(0, 1000 - 120))
        n = int(rng.integers(1, 120))
        got = mine.read(delay, n)
        if got is None:
            fail(2, tr("read zwraca None; czy metoda ma instrukcję return?",
                       "read returns None; does the method have a return statement?"))
        got = np.asarray(got, dtype=float)
        want = ref.read(delay, n)
        if got.shape != want.shape or not np.allclose(got, want):
            fail(2, tr(f"po {k + 1} zapisach read({delay}, {n}) zwraca inne próbki niż "
                       "oczekiwano; czy indeksy liczysz modulo pojemność?",
                       f"after {k + 1} writes read({delay}, {n}) returns different samples "
                       "than expected; do you compute the indices modulo the capacity?"))
    ok(2, tr("bufor kołowy zapisuje i odczytuje poprawnie po wielu okrążeniach",
             "the ring buffer writes and reads correctly after many wraparounds"))


def task3(t_op_ms):
    close(3, t_op_ms, (2 * 256 + 240) / FS * 1000, 0.01, tr("t_op_ms", "t_lat_ms"), "ms")
    ok(3, tr("2·5,33 ms buforowania + 5 ms wyprzedzenia ≈ 15,7 ms",
             "2·5.33 ms of buffering + 5 ms of lookahead ≈ 15.7 ms"))


def task4(sideband):
    name = tr("prazek", "sideband")
    require(4, sideband, name)
    if set(sideband) != {0, 20}:
        fail(4, tr(f"{name} powinien mieć klucze 0 i 20, ma {sorted(sideband)}",
                   f"{name} should have the keys 0 and 20, but has {sorted(sideband)}"))
    s0 = number(4, sideband[0], f"{name}[0]")
    s20 = number(4, sideband[20], f"{name}[20]")
    close(4, s0, -70.6, 2.0, f"{name}[0]", "dB")
    if s20 > s0 - 25:
        fail(4, tr(f"{name}[20] = {pl(s20, 1)} dB, a bez rampy {pl(s0, 1)} dB; rampa 20 ms "
                   "powinna stłumić prążek o kilkadziesiąt dB",
                   f"{name}[20] = {pl(s20, 1)} dB, and without a ramp {pl(s0, 1)} dB; a 20 ms "
                   "ramp should attenuate the sideband by several tens of dB"))
    ok(4, tr(f"prążek 187,5 Hz od tonu: {pl(s0, 1)} dB bez rampy, {pl(s20, 1)} dB z rampą 20 ms",
             f"the sideband 187.5 Hz from the tone: {pl(s0, 1)} dB without a ramp, "
             f"{pl(s20, 1)} dB with a 20 ms ramp"))


def task5(n_formula, n_loop, final_state):
    # a = 0,9999 w float32 to 0,99989998…, co przesuwa wynik wzoru o ok. 145
    # próbek; obie wartości a są poprawne, stąd tolerancja 0,1 %.
    want = np.log(F32_TINY) / np.log(0.9999)
    name_f, name_l, name_s = (tr("n_wzor", "n_formula"), tr("n_petla", "n_loop"),
                              tr("stan_koncowy", "final_state"))
    close(5, n_formula, want, 0.001 * want, name_f, tr("próbek", "samples"))
    n = number(5, n_loop, name_l)
    if abs(n - want) > 0.001 * want:
        err = pl(100 * abs(n - want) / want, 1)
        fail(5, tr(f"{name_l} = {num(n)}: o {err} % "
                   f"{'za dużo' if n > want else 'za mało'} względem wzoru; czy pętla liczy na "
                   "np.float32 i kończy się, gdy stan spadnie poniżej np.finfo(np.float32).tiny?",
                   f"{name_l} = {num(n)}: {err}% "
                   f"{'too high' if n > want else 'too low'} compared with the formula; does the "
                   "loop compute in np.float32 and stop when the state falls below "
                   "np.finfo(np.float32).tiny?"))
    s = number(5, final_state, name_s)
    if not 0 < s < F32_TINY:
        fail(5, tr(f"{name_s} = {num(s)}; po dalszych mnożeniach stan powinien zostać "
                   "niezerową liczbą zdenormalizowaną",
                   f"{name_s} = {num(s)}; after further multiplications the state should "
                   "remain a nonzero denormal number"))
    ok(5, tr(f"po {pl(want / FS, 1)} s stan wchodzi w liczby zdenormalizowane i utyka na {num(s)}",
             f"after {pl(want / FS, 1)} s the state enters the denormal numbers and gets stuck "
             f"at {num(s)}"))


def task6(max_diff):
    name = tr("max_roznica", "max_difference")
    v = number(6, max_diff, name)
    if v > 1e-12:
        fail(6, tr(f"{name} = {num(v)}; przetwarzanie blokami powinno dać ten sam "
                   "wynik co apply() (czy porównujesz tyle samo próbek?)",
                   f"{name} = {num(v)}; block processing should give the same result "
                   "as apply() (are you comparing the same number of samples?)"))
    ok(6, tr("silnik blokami po 100 próbek daje to samo co przetwarzanie całego pliku",
             "the engine with blocks of 100 samples gives the same result as processing "
             "the whole file"))
