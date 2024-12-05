"""Zajęcia 18: dźwięk przestrzenny."""

import numpy as np

from ...core.registry import create
from ...dsp import spatial
from ...dsp.spectrum import welch_psd
from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require

SR = 48000


def task1(itd, samples, phase_deg):
    want = spatial.itd_woodworth(45.0)
    close(1, itd, want, 1e-7, "itd_45", "s")
    close(1, samples, want * SR, 0.01, tr("probki_45", "samples_45"))
    close(1, phase_deg, 360 * 1000 * want, 0.1, tr("faza_1k", "phase_1k"), "°")
    ok(1, tr(f"ITD = {pl(want * 1e6, 0)} µs = {pl(want * SR, 1)} próbki; przy 1 kHz "
             f"różnica faz {pl(360 * 1000 * want, 0)}°, mniej niż pół okresu",
             f"ITD = {pl(want * 1e6, 0)} µs = {pl(want * SR, 1)} samples; at 1 kHz "
             f"the phase difference is {pl(360 * 1000 * want, 0)}°, less than half a period"))


def _pair(got, p):
    """(L, R) jako dwie liczby albo komunikat po polsku."""
    try:
        L, R = (float(v) for v in got)
    except (TypeError, ValueError):
        fail(2, tr(f"pan_45({num(p)}) zwraca {got!r}; pan_45 powinna zwracać parę (L, R)",
                   f"pan_45({num(p)}) returns {got!r}; pan_45 should return a pair (L, R)"))
    return L, R


def task2(pan_45):
    for p, side, want in ((-1.0, tr("lewo", "left"), (1.0, 0.0)),
                          (1.0, tr("prawo", "right"), (0.0, 1.0))):
        L, R = _pair(call(2, pan_45, "pan_45", p), p)
        if abs(L - want[0]) > 1e-9 or abs(R - want[1]) > 1e-9:
            fail(2, tr(f"pan_45({num(p)}) = ({num(L)}; {num(R)}); skrajnie w {side} powinien "
                       "grać tylko jeden kanał, z pełnym wzmocnieniem",
                       f"pan_45({num(p)}) = ({num(L)}, {num(R)}); panned hard {side}, only one "
                       "channel should play, at full gain"))
    L, R = _pair(call(2, pan_45, "pan_45", 0.0), 0.0)
    if abs(L - R) > 1e-12:
        fail(2, tr(f"w środku kanały powinny być równe, są {num(L)} i {num(R)}",
                   f"in the center the channels should be equal; they are {num(L)} and "
                   f"{num(R)}"))
    close(2, 20 * np.log10(L), -4.5, 0.05, tr("wzmocnienie w środku", "gain in the center"), "dB")
    ok(2, tr(f"w środku {pl(20 * np.log10(L))} dB na kanał, suma mono "
             f"{pl(20 * np.log10(2 * L))} dB",
             f"in the center {pl(20 * np.log10(L))} dB per channel, mono sum "
             f"{pl(20 * np.log10(2 * L))} dB"))


def task3(ms_width):
    rng = np.random.default_rng(3)
    st = rng.standard_normal((1000, 2))
    for wv in (0.0, 0.5, 1.0, 2.0):
        got = np.asarray(call(3, ms_width, "ms_width", st, wv), dtype=float)
        if got.shape != st.shape:
            fail(3, tr(f"ms_width zwraca tablicę {got.shape}, oczekiwano {st.shape}",
                       f"ms_width returns an array of shape {got.shape}; {st.shape} expected"))
        if not np.allclose(got, spatial.stereo_width(st, wv), atol=1e-12):
            fail(3, tr(f"ms_width(stereo; {num(wv)}) nie zgadza się ze wzorami M/S",
                       f"ms_width(stereo, {num(wv)}) does not match the M/S formulas"))
    mono = np.asarray(ms_width(st, 0.0))
    if not np.array_equal(mono[:, 0], mono[:, 1]):
        fail(3, tr("przy w = 0 oba kanały powinny być identyczne",
                   "with w = 0 both channels should be identical"))
    ok(3, tr("w = 0: L = R = M, czyli mono; w = 1: bez zmian",
             "w = 0: L = R = M, that is, mono; w = 1: unchanged"))


def reference_ild(az):
    x = create("pink-noise", SR, seed=0).generate(2.0).samples
    y = spatial.spherical_head(x, SR, az)
    f, PL = welch_psd(y[:, 0], SR, 4096)
    f, PR = welch_psd(y[:, 1], SR, 4096)
    sel = (f >= 6000) & (f <= 12000)
    return float(10 * np.log10(PR[sel].sum() / PL[sel].sum()))


def task4(ild):
    require(4, ild, "ild")
    if sorted(ild) != [30, 60, 90]:
        fail(4, tr(f"ild powinno mieć klucze 30, 60, 90, ma {sorted(ild)}",
                   f"ild should have the keys 30, 60, 90; it has {sorted(ild)}"))
    for az, got in ild.items():
        close(4, got, reference_ild(az), 0.05, f"ild[{az}]", "dB")
    if not ild[60] > ild[90]:
        fail(4, tr("ILD dla 60° powinna być większa niż dla 90°",
                   "the ILD at 60° should be larger than at 90°"))
    ok(4, tr("ILD 6–12 kHz: ok. 13 dB (30°), 20 dB (60°), 16 dB (90°); przy 60° dalsze ucho "
             "jest w najgłębszym cieniu",
             "ILD at 6–12 kHz: about 13 dB (30°), 20 dB (60°), 16 dB (90°); at 60° the far ear "
             "is in the deepest shadow"))


def task5(max_diff):
    v = number(5, max_diff, tr("max_roznica", "max_diff"))
    if v != 0.0:
        fail(5, tr(f"max_roznica = {num(v)}; model kulistej głowy powinien dać dla 30° i 150° "
                   "dokładnie ten sam sygnał",
                   f"max_diff = {num(v)}; the spherical-head model should give exactly the "
                   "same signal for 30° and 150°"))
    ok(5, tr("30° i 150° leżą na tym samym stożku niejednoznaczności",
             "30° and 150° lie on the same cone of confusion"))
