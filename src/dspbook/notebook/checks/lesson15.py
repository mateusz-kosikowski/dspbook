"""Zajęcia 15: dynamika i pomiar głośności."""

import numpy as np

from ...core.registry import create
from ...core.signal import Signal
from ...dsp import dynamics
from ...dsp.loudness import true_peak
from .. import demo
from ..lang import tr
from . import close, fail, number, ok, pl, require

FS = 48000
SOUNDS = ("guitar-strum", "fm-bell", "drum-loop-120")


def task1(samples):
    n = number(1, samples, tr("probki", "samples"))
    want = np.log(0.1) / np.log(dynamics.time_constant(10, 44100))
    if not want - 0.5 <= n <= np.ceil(want) + 0.01:
        fail(1, tr(f"probki = {pl(n)}: o {pl(100 * abs(n - want) / want, 1)} % "
                   f"{'za dużo' if n > want else 'za mało'}; czy użyłeś "
                   "a = exp(-1000 / (ms · f_s)) i warunku a^n = 0,1?",
                   f"samples = {pl(n)}: {pl(100 * abs(n - want) / want, 1)}% "
                   f"{'too many' if n > want else 'too few'}; did you use "
                   "a = exp(-1000 / (ms · f_s)) and the condition a^n = 0.1?"))
    ok(1, tr(f"ok. {int(np.ceil(want))} próbek, czyli 2,3 stałej czasowej",
             f"about {int(np.ceil(want))} samples, or 2.3 time constants"))


def _compressed(attack_ms):
    return create("compressor", FS, threshold_db=-30, ratio=8, attack_ms=attack_ms).apply(
        demo("drum-loop-120"))


def _peak_db(attack_ms):
    return 20 * np.log10(np.max(np.abs(_compressed(attack_ms).samples)))


def plot_task3() -> None:
    """Pierwsze pół sekundy pętli po kompresji z atakiem 30 ms i 1 ms."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for at in (30, 1):
        y = _compressed(at)
        ax.plot(np.arange(y.n)[:FS // 2] / FS, y.samples[:FS // 2], lw=0.6,
                label=tr(f"atak {at} ms", f"attack {at} ms"))
    ax.set_xlabel(tr("Czas [s]", "Time [s]"))
    ax.legend()
    plt.show()


def task2(out_levels, knee_gain):
    require(2, out_levels, tr("wyjscie", "out_levels"))
    want = {-30: -30.0, -18: -18.0, -6: -14.0}
    if sorted(out_levels) != sorted(want):
        fail(2, tr(f"wyjscie powinno mieć klucze {sorted(want)}, ma {sorted(out_levels)}",
                   f"out_levels should have the keys {sorted(want)}; it has "
                   f"{sorted(out_levels)}"))
    for x, y in want.items():
        close(2, out_levels[x], y, 0.01, tr(f"wyjscie[{x}]", f"out_levels[{x}]"), "dBFS")
    close(2, knee_gain, float(dynamics.compressor_gain(np.array([-18.0]), -18, 3, 6)[0]),
          0.01, tr("kolano", "knee"), "dB")
    ok(2, tr("powyżej progu 12 dB nadmiaru zostają 4 dB; miękkie kolano ścisza próg o 0,5 dB",
             "above the threshold 12 dB of excess become 4 dB; the soft knee turns the "
             "threshold down by 0.5 dB"))


def task3(peak_1ms, peak_30ms):
    close(3, peak_1ms, _peak_db(1), 0.05, tr("szczyt_1ms", "peak_1ms"), "dBFS")
    close(3, peak_30ms, _peak_db(30), 0.05, tr("szczyt_30ms", "peak_30ms"), "dBFS")
    ok(3, tr("przy długim ataku początek uderzenia przechodzi, zanim kompresor zadziała",
             "with a long attack the start of the hit gets through before the compressor acts"))


def task4(gains):
    require(4, gains, tr("bramka", "gate"))
    want = dynamics.expander_gain(np.array([-40.0, -50.0, -60.0]), -45, 10, -60)
    got = [number(4, v, tr("bramka", "gate")) for v in list(gains)]
    if len(got) != 3:
        fail(4, tr(f"oczekiwano trzech wartości, jest {len(got)}",
                   f"three values expected, there are {len(got)}"))
    for x, g, w in zip((-40, -50, -60), got, want):
        close(4, g, float(w), 0.01, tr(f"wzmocnienie dla {x} dBFS", f"gain for {x} dBFS"), "dB")
    ok(4, tr("powyżej progu 0 dB, poniżej (R − 1)(x − T), ale nie mniej niż zakres",
             "0 dB above the threshold, (R − 1)(x − T) below it, but not less than the range"))


def task5(levels):
    require(5, levels, tr("po_normalizacji", "normalized"))
    if sorted(levels) != sorted(SOUNDS):
        fail(5, tr(f"po_normalizacji powinno mieć klucze {sorted(SOUNDS)}, ma {sorted(levels)}",
                   f"normalized should have the keys {sorted(SOUNDS)}; it has "
                   f"{sorted(levels)}"))
    for name in SOUNDS:
        close(5, levels[name], -23.0, 0.05,
              tr(f"po_normalizacji[{name!r}]", f"normalized[{name!r}]"), "LUFS")
    ok(5, tr("wszystkie dźwięki mają −23 LUFS", "all the sounds are at −23 LUFS"))


def task6(sample_peak_db, true_peak_db):
    x = np.sin(np.pi / 2 * np.arange(FS) + np.pi / 4)
    y = create("limiter", FS, ceiling_db=-1).apply(Signal(x, FS)).samples
    close(6, sample_peak_db, 20 * np.log10(np.max(np.abs(y))), 0.01,
          tr("szczyt_probek", "sample_peak_db"), "dBFS")
    close(6, true_peak_db, true_peak(y, FS), 0.01,
          tr("szczyt_rzeczywisty", "true_peak_db"), "dBTP")
    ok(6, tr("próbki leżą 3 dB pod szczytem sinusoidy, więc limiter niczego nie ścisza; "
             "pomógłby detektor na sygnale nadpróbkowanym",
             "the samples lie 3 dB below the peak of the sine, so the limiter turns nothing "
             "down; a detector on the oversampled signal would help"))
