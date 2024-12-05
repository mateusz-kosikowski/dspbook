"""Zajęcia 19: synteza dźwięku."""

import numpy as np

from ...dsp import synth
from ...dsp.spectrum import amplitude_spectrum, to_db
from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require

SR = 48000


def _overshoot(K, f0=50.0, sr=SR):
    amps = [4 / np.pi / k if k % 2 else 0.0 for k in range(1, K + 1)]
    y = synth.additive(f0, sr, int(sr / f0), amps)
    return (y.max() - 1) / 2


def _alias_peak(x, f_max, sr=SR):
    f, mag = amplitude_spectrum(x, sr)
    sel = (f > 20) & (f < f_max)
    return to_db(mag[sel].max())


def task1(overshoot):
    require(1, overshoot, tr("przerost", "overshoot"))
    if sorted(overshoot) != [9, 29, 99]:
        fail(1, tr(f"przerost powinien mieć klucze 9, 29, 99, ma {sorted(overshoot)}",
                   f"overshoot should have the keys 9, 29, 99; it has {sorted(overshoot)}"))
    for K, v in overshoot.items():
        got = number(1, v, tr(f"przerost[{K}]", f"overshoot[{K}]"))
        if 5 < got < 15:
            fail(1, tr(f"przerost[{K}] = {num(got)}: podaj ułamek wysokości skoku "
                       "(np. 0,5 zamiast 50 %), nie procenty",
                       f"overshoot[{K}] = {num(got)}: give a fraction of the step height "
                       "(e.g., 0.5 instead of 50%), not a percentage"))
        close(1, got, _overshoot(K), 0.002, tr(f"przerost[{K}]", f"overshoot[{K}]"))
    ok(1, tr("przerost ok. 9 % wysokości skoku niezależnie od liczby harmonicznych",
             "an overshoot of about 9% of the step height, whatever the number of harmonics"))


def task2(alias_freq_of):
    for k, f0, want in ((37, 1318.5, 784.5), (19, 1318.5, 22948.5), (40, 1318.5, 4740.0),
                        (3, 440.0, 1320.0), (60, 1000.0, 12000.0)):
        got = call(2, alias_freq_of, tr("alias_harmonicznej", "harmonic_alias"), k, f0, SR)
        close(2, got, want, 1e-6, tr(f"alias_harmonicznej({k}; {num(f0)}; {SR})",
                                     f"harmonic_alias({k}, {num(f0)}, {SR})"), "Hz")
    ok(2, tr("37. harmoniczna piły 1318,5 Hz trafia w 784,5 Hz",
             "the 37th harmonic of a 1318.5 Hz sawtooth lands at 784.5 Hz"))


def task3(level_naive, level_blep):
    f0 = 1318.5
    n = SR
    want_naive = _alias_peak(synth.saw_naive(synth.phase_ramp(f0, SR, n)), 1200.0)
    want_blep = _alias_peak(synth.saw_polyblep(f0, SR, n), 1200.0)
    close(3, level_naive, want_naive, 0.5, tr("poziom_naiwna", "level_naive"), "dBFS")
    close(3, level_blep, want_blep, 0.5, tr("poziom_polyblep", "level_polyblep"), "dBFS")
    ok(3, tr(f"aliasy poniżej podstawowej: {pl(want_naive, 1)} dBFS → {pl(want_blep, 1)} dBFS",
             f"aliases below the fundamental: {pl(want_naive, 1)} dBFS → "
             f"{pl(want_blep, 1)} dBFS"))


def task4(bandwidth, amplitudes):
    close(4, bandwidth, 2 * (5 + 1) * 1.4 * 220, 1e-6, tr("pasmo", "bandwidth"), "Hz")
    require(4, amplitudes, tr("amplitudy", "amplitudes"))
    from scipy.special import jv

    if sorted(amplitudes) != [0, 1, 2, 3, 4]:
        fail(4, tr(f"amplitudy powinny mieć klucze 0…4, mają {sorted(amplitudes)}",
                   f"amplitudes should have the keys 0…4; it has {sorted(amplitudes)}"))
    for k, a in amplitudes.items():
        close(4, a, abs(jv(k, 2.0)), 1e-3, tr(f"amplitudy[{k}]", f"amplitudes[{k}]"))
    ok(4, tr("pasmo z reguły Carsona; prążki FM to |J_k(I)|",
             "the bandwidth from Carson's rule; the FM sidebands are |J_k(I)|"))


def task5(freqs, t60):
    require(5, freqs, tr("czestotliwosci", "frequencies"))
    want = {tr("bez_filtru", "no_filter"): SR / 53.5, tr("najlepsze_N", "best_N"): SR / 54.5}
    if set(freqs) != set(want):
        fail(5, tr(f"czestotliwosci powinny mieć klucze {sorted(want)}, mają {sorted(freqs)}",
                   f"frequencies should have the keys {sorted(want)}; it has {sorted(freqs)}"))
    for k, v in want.items():
        close(5, freqs[k], v, 0.05, tr(f"czestotliwosci[{k!r}]", f"frequencies[{k!r}]"), "Hz")
    require(5, t60, "t60")
    if sorted(t60) != [1, 5]:
        fail(5, tr(f"t60 powinno mieć klucze 1 i 5 (numery harmonicznych), ma {sorted(t60)}",
                   f"t60 should have the keys 1 and 5 (harmonic numbers); it has {sorted(t60)}"))
    for h in (1, 5):
        g = 0.996 * abs(np.cos(np.pi * h * 880 / SR))
        close(5, t60[h], 3 / (-880 * np.log10(g)), 0.01, f"t60[{h}]", "s")
    ok(5, tr("bez filtru wszechprzepustowego struna fałszuje; piąta harmoniczna gaśnie "
             "ok. 8 razy szybciej",
             "without the allpass filter the string is out of tune; the fifth harmonic decays "
             "about 8 times faster"))


def task6(env_cls):
    if not isinstance(env_cls, type) or not issubclass(env_cls, synth.ADSREnvelope):
        fail(6, tr("ExpEnvelope powinna być klasą dziedziczącą po ADSREnvelope",
                   "ExpEnvelope should be a class derived from ADSREnvelope"))
    params = dict(attack=0.01, decay=0.05, sustain=0.6, release=0.2)
    probe = env_cls(SR, **params)
    probe.note_on()
    for stage in ("attack", "release"):
        probe.stage, probe.start = stage, 0.5
        lv = call(6, probe._levels, "_levels", np.arange(4))
        if np.shape(lv) != (4,):
            fail(6, tr(f"_levels w etapie {stage!r} powinna zwracać tablicę poziomów, "
                       f"po jednym na próbkę",
                       f"_levels in the stage {stage!r} should return an array of levels, "
                       f"one per sample"))

    def run(block):
        env = env_cls(SR, **params)
        env.note_on()
        on = []
        n_on, n_off = int(0.15 * SR), int(0.25 * SR)
        try:
            while sum(len(b) for b in on) < n_on:
                on.append(env.render(min(block, n_on - sum(len(b) for b in on))))
            env.note_off()
            off = []
            while sum(len(b) for b in off) < n_off:
                off.append(env.render(min(block, n_off - sum(len(b) for b in off))))
        except Exception as e:
            fail(6, tr(f"render() zgłasza {type(e).__name__}: {e}; czy _levels zwraca poziomy?",
                       f"render() raises {type(e).__name__}: {e}; does _levels return the "
                       "levels?"))
        return np.concatenate(on + off), n_on

    y64, n_on = run(64)
    for block in (7, 1000):
        y = run(block)[0]
        if not np.allclose(y, y64, atol=1e-12):
            fail(6, tr(f"wynik zależy od rozmiaru bloku (bloki {block} i 64 dają różne obwiednie)",
                       f"the result depends on the block size (blocks of {block} and 64 give "
                       "different envelopes)"))
    rel = y64[n_on:n_on + int(0.2 * SR)]
    if np.any(rel <= 0):
        fail(6, tr("wybrzmienie spada do zera; wykładnicze powinno tylko maleć",
                   "the release falls to zero; an exponential one should only decrease"))
    ratio = rel[1:] / rel[:-1]
    if np.ptp(ratio) > 1e-9:
        fail(6, tr("kolejne próbki wybrzmienia nie maleją w stałym stosunku; to nie wykładnik",
                   "successive samples of the release do not fall by a constant ratio; this "
                   "is not an exponential"))
    start = y64[n_on - 1]
    close(6, rel[-1] / start, 1e-3, 1e-4,
          tr("poziom na końcu wybrzmienia / poziom początkowy",
             "level at the end of the release / starting level"))
    ok(6, tr("wybrzmienie wykładnicze (−60 dB w czasie release), niezależne od bloku",
             "an exponential release (−60 dB over the release time), independent of the block"))
