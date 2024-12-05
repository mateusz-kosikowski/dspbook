"""Zajęcia 17: nieliniowości i przesterowanie."""

import numpy as np

from ...dsp import nonlinear
from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require

SR = 48000


def _levels(y, f0, sr=SR, count=200):
    Y = np.abs(np.fft.rfft(y)) * 2 / len(y)
    Y[0] /= 2
    k0 = int(round(f0 * len(y) / sr))
    return np.array([Y[k * k0] if k * k0 < len(Y) else 0.0 for k in range(count + 1)])


def reference_thd(y, f0, sr=SR):
    A = _levels(y, f0, sr)
    return float(np.sqrt(np.sum(A[2:] ** 2)) / A[1])


def task1(thd):
    t = np.arange(SR) / SR
    cases = [
        (np.sin(2 * np.pi * 1000 * t), 1000.0, 0.0),
        (np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 3000 * t), 1000.0, 0.1),
        (0.5 * np.sin(2 * np.pi * 500 * t) + 0.05 * np.sin(2 * np.pi * 1000 * t)
         + 0.05 * np.sin(2 * np.pi * 1500 * t), 500.0, np.sqrt(0.02)),
    ]
    for y, f0, want in cases:
        got = call(1, thd, "thd", y, f0, SR)
        close(1, got, want, 1e-6, tr(f"thd(sygnał testowy, {num(f0)} Hz)",
                                     f"thd(test signal, {num(f0)} Hz)"))
    ok(1, tr("funkcja thd liczy współczynnik zawartości harmonicznych",
             "the function thd computes the total harmonic distortion"))


def task2(thd_clip, limit):
    require(2, thd_clip, tr("thd_obciecie", "thd_clip"))
    x = np.sin(2 * np.pi * 1000 * np.arange(SR) / SR)
    if sorted(thd_clip) != [0.1, 0.25, 0.5]:
        fail(2, tr(f"thd_obciecie powinno mieć klucze 0.5, 0.25, 0.1, ma {sorted(thd_clip)}",
                   f"thd_clip should have the keys 0.5, 0.25, 0.1; it has {sorted(thd_clip)}"))
    for level, got in thd_clip.items():
        want = reference_thd(nonlinear.hard_clip(x, level), 1000.0)
        close(2, got, want, 1e-3, tr(f"thd_obciecie[{num(level)}]", f"thd_clip[{num(level)}]"))
    # teoria: sqrt(π²/8 − 1) ≈ 0,483; fala prostokątna spróbkowana przy
    # 48 kHz ma harmoniczne tylko do f_s/2, więc pomiar daje ok. 0,470
    close(2, limit, 0.4766, 0.015, tr("granica", "limit"))
    ok(2, tr("obcięcie: 24 %, 36 %, 43 %; fala prostokątna: √(π²/8 − 1) ≈ 48,3 %",
             "clipping: 24%, 36%, 43%; square wave: √(π²/8 − 1) ≈ 48.3%"))


def task3(thd_tanh):
    require(3, thd_tanh, "thd_tanh")
    x = np.sin(2 * np.pi * 1000 * np.arange(SR) / SR)
    if sorted(thd_tanh) != [1.5, 2, 4]:
        fail(3, tr(f"thd_tanh powinno mieć klucze 1.5, 2, 4, ma {sorted(thd_tanh)}",
                   f"thd_tanh should have the keys 1.5, 2, 4; it has {sorted(thd_tanh)}"))
    for k, got in thd_tanh.items():
        close(3, got, reference_thd(nonlinear.soft_clip_tanh(x, k), 1000.0), 1e-3,
              f"thd_tanh[{num(k)}]")
    ok(3, tr("tanh: 12 % (k = 1,5), 17 % (k = 2), 30 % (k = 4)",
             "tanh: 12% (k = 1.5), 17% (k = 2), 30% (k = 4)"))


def task4(h2_sym, h2_asym):
    a = number(4, h2_sym, "h2_sym")
    b = number(4, h2_asym, "h2_asym")
    if a > -150:
        fail(4, tr(f"h2_sym = {pl(a, 1)} dB; krzywa symetryczna nie powinna mieć drugiej "
                   "harmonicznej (oczekiwano poziomu rzędu błędu zaokrągleń)",
                   f"h2_sym = {pl(a, 1)} dB; a symmetric curve should have no second "
                   "harmonic (a level at the rounding-error floor was expected)"))
    close(4, b, -13.06, 0.1, "h2_asym", "dB")
    ok(4, tr("krzywa nieparzysta: tylko nieparzyste harmoniczne; przesunięcie punktu pracy "
             "dodaje parzyste",
             "an odd curve: only odd harmonics; shifting the operating point adds even ones"))


def task5(aliases):
    require(5, aliases, tr("aliasy", "aliases"))
    want = {1: (-22.0, 0.2), 2: (-52.3, 0.3)}
    if sorted(aliases) != [1, 2, 4, 8]:
        fail(5, tr(f"aliasy powinny mieć klucze 1, 2, 4, 8, mają {sorted(aliases)}",
                   f"aliases should have the keys 1, 2, 4, 8; it has {sorted(aliases)}"))
    for L, (v, tol) in want.items():
        close(5, aliases[L], v, tol, tr(f"aliasy[{L}]", f"aliases[{L}]"), "dBFS")
    for L in (4, 8):
        if number(5, aliases[L], tr(f"aliasy[{L}]", f"aliases[{L}]")) > -100:
            fail(5, tr(f"aliasy[{L}] = {pl(aliases[L], 1)} dBFS; przy L = {L} oczekiwano "
                       "poniżej −100 dBFS",
                       f"aliases[{L}] = {pl(aliases[L], 1)} dBFS; with L = {L} a level "
                       "below −100 dBFS was expected"))
    ok(5, tr("nadpróbkowanie: −22 dBFS (×1), −52 dBFS (×2), poniżej −100 dBFS (×4, ×8)",
             "oversampling: −22 dBFS (×1), −52 dBFS (×2), below −100 dBFS (×4, ×8)"))


def task6(f3, approx):
    close(6, f3, 38.09, 0.5, "f_3dB", "Hz")
    close(6, approx, 0.005 * SR / (2 * np.pi), 0.01, tr("przyblizenie", "approx"), "Hz")
    ok(6, tr("filtr DC tłumi o 3 dB przy ok. 38 Hz, zgodnie z (1 − R) f_s / 2π",
             "the DC filter attenuates by 3 dB at about 38 Hz, as (1 − R) f_s / 2π predicts"))
