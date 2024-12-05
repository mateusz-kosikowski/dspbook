"""Zajęcia 20: analiza sygnału muzycznego i mowy."""

import numpy as np
import scipy.signal as ss

from ...dsp import mel, onset, synth
from .. import demo
from ..lang import tr
from . import call, close, fail, num, ok, pl, require

SR = 48000
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def vowel(f0, n, sr, formants=((700, 80), (1220, 90), (2600, 120))):
    """Samogłoska syntetyczna: piła PolyBLEP przez rezonatory formantowe
    (ta sama co na rys. 20.1 i 20.3)."""
    x = synth.saw_polyblep(f0, sr, n)
    for fc, bw in formants:
        r = np.exp(-np.pi * bw / sr)
        x = ss.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / sr), r * r], x)
    return x / np.max(np.abs(x))


def task1(vertex):
    for a, b, c in ((1.0, 3.0, 2.0), (2.0, 5.0, 1.0), (0.0, 1.0, 0.0), (-4.0, -1.0, -2.5)):
        got = call(1, vertex, tr("wierzcholek", "vertex"), a, b, c)
        close(1, got, (a - c) / (2 * (a - 2 * b + c)), 1e-12,
              tr(f"wierzcholek({num(a)}; {num(b)}; {num(c)})",
                 f"vertex({num(a)}, {num(b)}, {num(c)})"))
    ok(1, tr("dla [1, 3, 2] wierzchołek leży w u* = 1/6",
             "for [1, 3, 2] the vertex lies at u* = 1/6"))


def task2(results):
    require(2, results, tr("wysokosc", "pitch_hz"))
    want = {tr("autokorelacja", "autocorrelation"), "yin", "cepstrum",
            tr("najwyzszy_prazek", "highest_peak")}
    if set(results) != want:
        fail(2, tr(f"wysokosc powinna mieć klucze {sorted(want)}, ma {sorted(results)}",
                   f"pitch_hz should have the keys {sorted(want)}; it has {sorted(results)}"))
    for k in (tr("autokorelacja", "autocorrelation"), "yin", "cepstrum"):
        close(2, results[k], 200.0, 2.0, tr(f"wysokosc[{k!r}]", f"pitch_hz[{k!r}]"), "Hz")
    close(2, results[tr("najwyzszy_prazek", "highest_peak")], 400.0, 6.0,
          tr("wysokosc['najwyzszy_prazek']", "pitch_hz['highest_peak']"), "Hz")
    ok(2, tr("wszystkie trzy metody słyszą brakującą podstawową 200 Hz; widmo pokazuje 400 Hz",
             "all three methods hear the missing fundamental at 200 Hz; the spectrum shows "
             "400 Hz"))


def task3(gcd, pitch_default, pitch_low):
    close(3, gcd, 40, 0, tr("nwd", "gcd"), "Hz")
    from ...core.registry import create

    bell = demo("fm-bell", SR)
    close(3, pitch_default, create("pitch", SR).analyze(bell)["median_hz"], 0.01,
          tr("wysokosc_domyslna", "pitch_default"), "Hz")
    close(3, pitch_low, 40.0, 0.5, tr("wysokosc_niska", "pitch_low"), "Hz")
    ok(3, tr("okres dzwonu FM to 1/40 s: wszystkie składowe są harmonicznymi 40 Hz",
             "the period of the FM bell is 1/40 s: all its components are harmonics of 40 Hz"))


def task4(t_60_200, t_130_260, n_onsets):
    x = demo("drum-loop-120", SR).samples
    close(4, t_60_200, onset.tempo(x, SR), 1e-6, "tempo_60_200", "BPM")
    close(4, t_130_260, onset.tempo(x, SR, bpm_range=(130, 260)), 1e-6, "tempo_130_260", "BPM")
    close(4, n_onsets, len(onset.onsets(x, SR)), 0, tr("liczba_poczatkow", "n_onsets"))
    ok(4, tr(f"{pl(t_60_200, 1)} BPM zamiast 120 (opóźnienie 94 ramki zamiast 93,75); "
             "w zakresie 130–260 BPM wygrywają ósemki",
             f"{pl(t_60_200, 1)} BPM instead of 120 (a lag of 94 frames instead of 93.75); "
             "in the range 130–260 BPM the eighth notes win"))


def task5(bandwidths, formants):
    require(5, bandwidths, tr("szerokosci", "bandwidths"))
    if sorted(bandwidths) != [11025, 48000]:
        fail(5, tr(f"szerokosci powinny mieć klucze 11025 i 48000, mają {sorted(bandwidths)}",
                   f"bandwidths should have the keys 11025 and 48000; it has "
                   f"{sorted(bandwidths)}"))
    for fs, v in bandwidths.items():
        close(5, v, -fs / np.pi * np.log(0.98), 0.05,
              tr(f"szerokosci[{fs}]", f"bandwidths[{fs}]"), "Hz")
    require(5, formants, tr("formanty", "formants"))
    f = np.asarray(formants, dtype=float)
    if f.shape != (3,):
        fail(5, tr(f"formanty powinny być trzema liczbami (F1, F2, F3), są {f.shape}",
                   f"formants should be three numbers (F1, F2, F3); its shape is {f.shape}"))
    for got, want in zip(f, (700.0, 1220.0, 2600.0)):
        if abs(got - want) > 30:
            fail(5, tr(f"formant {num(got)} Hz odbiega od {num(want)} Hz o więcej niż 30 Hz; "
                       "czy użyłeś 11 025 Hz, preemfazy 0,97 i rzędu 13?",
                       f"the formant at {num(got)} Hz is more than 30 Hz away from "
                       f"{num(want)} Hz; did you use 11,025 Hz, pre-emphasis 0.97 and "
                       "order 13?"))
    ok(5, tr("ten sam biegun to przy 48 kHz ponad 4 razy szersze pasmo; LPC znajduje "
             f"formanty {', '.join(pl(v, 0) for v in f)} Hz",
             "the same pole gives a bandwidth over 4 times wider at 48 kHz; LPC finds "
             f"formants at {', '.join(pl(v, 0) for v in f)} Hz"))


def task6(short, long):
    x = demo("chord-c-major", SR).samples
    for name, got, (n_fft, hop) in ((tr("chroma_krotkie", "chroma_short"), short, (4096, 1024)),
                                    (tr("chroma_dlugie", "chroma_long"), long, (16384, 4096))):
        require(6, got, name)
        g = np.asarray(got, dtype=float)
        if g.shape != (12,):
            fail(6, tr(f"{name} powinno mieć 12 wartości (średnia po ramkach), ma kształt {g.shape}",
                       f"{name} should have 12 values (the mean over the frames); its shape "
                       f"is {g.shape}"))
        want = mel.chroma(x, SR, n_fft, hop).mean(axis=0)
        if not np.allclose(g, want, atol=1e-6):
            fail(6, tr(f"{name} nie zgadza się ze średnią z mel.chroma(x, fs, {n_fft}, {hop})",
                       f"{name} does not match the mean of mel.chroma(x, fs, {n_fft}, {hop})"))
    ok(6, tr("krótkie okno: przeciek do C# i F; długie: C, E i G równe",
             "short window: leakage into C# and F; long window: C, E and G equal"))
