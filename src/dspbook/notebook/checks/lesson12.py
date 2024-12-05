"""Zajęcia 12: filtry adaptacyjne.

Dane do zadań (``identification``, ``changing_system``, ``echo_scene``)
są tutaj, żeby notatnik i sprawdzenie liczyły na tych samych sygnałach.
"""

import numpy as np

from ...dsp.adaptive import lms, nlms, rls
from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require

M = 16


def unknown_system(seed: int = 1) -> np.ndarray:
    """Odpowiedź impulsowa „nieznanego układu”: 16 próbek, gasnąca."""
    return np.random.default_rng(seed).standard_normal(M) * np.exp(-np.arange(M) / 4)


def identification(n: int = 4000, noise_db: float | None = None, seed: int = 0):
    """x (szum biały, wariancja 1), d = h * x (+ szum noise_db względem mocy x), h."""
    h = unknown_system()
    x = np.random.default_rng(seed).standard_normal(n)
    d = np.convolve(x, h)[:n]
    if noise_db is not None:
        d = d + 10 ** (noise_db / 20) * np.random.default_rng(seed + 2).standard_normal(n)
    return x, d, h


def changing_system(n: int = 6000, change: int = 2000):
    """Układ zmienia odpowiedź impulsową w próbce ``change``; szum −40 dB."""
    h1, h2 = unknown_system(1), unknown_system(5)
    x = np.random.default_rng(3).standard_normal(n)
    d = np.r_[np.convolve(x, h1)[:change], np.convolve(x, h2)[change:n]]
    return x, d + 1e-2 * np.random.default_rng(4).standard_normal(n)


def echo_scene(fs: int = 16000, seconds: float = 3.0):
    """Głos odległy (szum), pokój (1000 próbek), mikrofon = echo + słaby szum."""
    n = int(seconds * fs)
    x = 0.3 * np.random.default_rng(0).standard_normal(n)
    room = 0.1 * np.random.default_rng(1).standard_normal(1000) * np.exp(-np.arange(1000) / 200)
    mic = np.convolve(x, room)[:n] + 1e-4 * np.random.default_rng(2).standard_normal(n)
    return x, mic, room


def _stable(mu: float) -> bool:
    x, d, _ = identification()
    with np.errstate(all="ignore"):
        _, e, _ = lms(x, d, M, mu)
    tail = e[-500:]
    return bool(np.all(np.isfinite(tail)) and np.mean(tail**2) < 1)


def task1(w_opt):
    require(1, w_opt, "w_opt")
    w = np.asarray(w_opt, dtype=float)
    if w.shape != (M,):
        fail(1, tr(f"w_opt powinno mieć {M} współczynników, ma kształt {w.shape}",
                   f"w_opt should have {M} coefficients; its shape is {w.shape}"))
    err = np.max(np.abs(w - unknown_system()))
    if err > 1e-6:
        fail(1, tr(f"w_opt różni się od odpowiedzi układu o {num(err)}; czy R i p liczysz "
                   "z tych samych wektorów u[n] = [x[n], x[n-1], …]?",
                   f"w_opt differs from the system's response by {num(err)}; do you compute "
                   "R and p from the same vectors u[n] = [x[n], x[n-1], …]?"))
    ok(1, tr("filtr Wienera odtwarza nieznany układ",
             "the Wiener filter reproduces the unknown system"))


def task2(mu_max, bound):
    close(2, bound, 2 / M, 1e-9, tr("granica", "bound"))
    m = number(2, mu_max, "mu_max")
    grid = np.arange(0.005, 0.2, 0.005).round(3)
    want = max(mu for mu in grid if _stable(mu))
    close(2, m, want, 0.0026, "mu_max")
    ok(2, tr(f"LMS rozbiega się powyżej μ ≈ {pl(want, 3)}, czyli nieco poniżej granicy "
             f"{pl(2 / M, 3)}",
             f"LMS diverges above μ ≈ {pl(want, 3)}, slightly below the bound "
             f"{pl(2 / M, 3)}"))


def task3(final_db):
    require(3, final_db, tr("bledy", "errors_db"))
    if sorted(final_db) != [0.1, 0.5, 1.0]:
        fail(3, tr(f"bledy powinny mieć klucze 0.1, 0.5 i 1.0, mają {sorted(final_db)}",
                   f"errors_db should have the keys 0.1, 0.5 and 1.0; it has {sorted(final_db)}"))
    x, d, _ = identification(20000, noise_db=-30.0)
    for mu, got in final_db.items():
        _, e, _ = nlms(x, d, M, mu)
        close(3, got, 10 * np.log10(np.mean(e[-5000:] ** 2)), 0.05,
              tr(f"bledy[{mu}]", f"errors_db[{mu}]"), "dB")
    ok(3, tr("większy krok: szybsza zbieżność, ale wyższy błąd końcowy (niedopasowanie)",
             "a larger step size: faster convergence, but a higher final error (misadjustment)"))


def task4(tracking_db):
    require(4, tracking_db, tr("po_zmianie", "after_change"))
    if sorted(tracking_db) != [0.99, 0.9999]:
        fail(4, tr(f"po_zmianie powinno mieć klucze 0.99 i 0.9999, ma {sorted(tracking_db)}",
                   f"after_change should have the keys 0.99 and 0.9999; it has "
                   f"{sorted(tracking_db)}"))
    x, d = changing_system()
    for lam, got in tracking_db.items():
        _, e, _ = rls(x, d, M, lam)
        close(4, got, 10 * np.log10(np.mean(e[-1000:] ** 2)), 0.05, tr(f"po_zmianie[{lam}]", f"after_change[{lam}]"), "dB")
    if tracking_db[0.99] > tracking_db[0.9999] - 20:
        fail(4, tr("λ = 0,99 powinno nadążyć za zmianą dużo lepiej niż λ = 0,9999",
                   "λ = 0.99 should track the change much better than λ = 0.9999"))
    ok(4, tr("pamięć RLS to ok. 1/(1 − λ) próbek: 100 kontra 10 000",
             "the memory of RLS is about 1/(1 − λ) samples: 100 versus 10,000"))


def task5(erle):
    rng = np.random.default_rng(7)
    d = rng.standard_normal(1000)
    for ratio in (1.0, 0.1, 0.001):
        e = np.sqrt(ratio) * d
        close(5, call(5, erle, "erle", d, e), -10 * np.log10(ratio), 1e-9,
              tr(f"erle dla błędu {num(ratio)} mocy d",
                 f"erle for an error of {num(ratio)} of the power of d"), "dB")
    ok(5)


def task6(erle_by_taps, limit_512):
    require(6, erle_by_taps, tr("erle_wtyczki", "erle_plugin"))
    if sorted(erle_by_taps) != [512, 2048]:
        fail(6, tr(f"erle_wtyczki powinno mieć klucze 512 i 2048, ma {sorted(erle_by_taps)}",
                   f"erle_plugin should have the keys 512 and 2048; it has "
                   f"{sorted(erle_by_taps)}"))
    _, _, room = echo_scene()
    want_limit = -10 * np.log10(np.sum(room[512:] ** 2) / np.sum(room ** 2))
    close(6, limit_512, want_limit, 0.01, tr("granica_512", "bound_512"), "dB")
    close(6, erle_by_taps[512], 19.18, 1.0, tr("erle_wtyczki[512]", "erle_plugin[512]"), "dB")
    if number(6, erle_by_taps[2048], tr("erle_wtyczki[2048]", "erle_plugin[2048]")) < 50:
        fail(6, tr(f"erle_wtyczki[2048] = {pl(erle_by_taps[2048], 1)} dB; filtr obejmujący "
                   "całą odpowiedź pokoju powinien stłumić echo o ponad 50 dB",
                   f"erle_plugin[2048] = {pl(erle_by_taps[2048], 1)} dB; a filter that covers "
                   "the whole room response should attenuate the echo by more than 50 dB"))
    ok(6, tr(f"512 współczynników nie obejmuje ogona pokoju: ERLE ≈ {pl(want_limit, 1)} dB "
             "to granica",
             f"512 coefficients do not cover the tail of the room: ERLE ≈ "
             f"{pl(want_limit, 1)} dB is the limit"))
