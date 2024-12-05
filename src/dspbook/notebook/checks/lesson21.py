"""Zajęcia 21: kompresja dźwięku."""

import numpy as np

from ...dsp import mdct, mel
from ...dsp.quantization import snr_db
from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require

SR = 48000


def chord_with_noise(sr=SR):
    """Akord 220 + 330 + 440 Hz (1 s) z cichym szumem, jak w zadaniu 2."""
    t = np.arange(sr) / sr
    rng = np.random.default_rng(0)
    x = 0.3 * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 330 * t)
               + np.sin(2 * np.pi * 440 * t))
    return x + 1e-4 * rng.standard_normal(sr)


def _coded_impulse(M, sr=SR):
    """Impuls w połowie 1 s ciszy po MDCT z błędem 1 % we współczynnikach."""
    x = np.zeros(sr)
    x[sr // 2] = 1.0
    C = mdct.mdct_analysis(x, M)
    rng = np.random.default_rng(0)
    return x, mdct.mdct_synthesis(C * (1 + 0.01 * rng.standard_normal(C.shape)), M, len(x))


def pre_echo_reach(M, sr=SR, threshold=1e-6):
    x, y = _coded_impulse(M, sr)
    return sr // 2 - int(np.nonzero(np.abs(y - x) > threshold)[0].min())


def plot_task4() -> None:
    """Błąd rekonstrukcji wokół impulsu dla M = 1024 i M = 128."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    for M in (1024, 128):
        x, y = _coded_impulse(M)
        t = (np.arange(len(x)) - SR // 2) / SR * 1e3
        ax.plot(t, 20 * np.log10(np.abs(y - x) + 1e-12), lw=0.6, label=f"M = {M}")
    ax.set_xlim(-60, 60)
    ax.set_ylim(-140, -20)
    ax.set_xlabel(tr("Czas względem impulsu [ms]", "Time relative to the impulse [ms]"))
    ax.set_ylabel(tr("błąd [dB]", "error [dB]"))
    ax.legend()
    plt.show()


def task1(pb_error):
    M = 256
    n = np.arange(2 * M)
    cases = [(tr("okno sinusowe", "sine window"), mdct.sine_window(2 * M), 0.0),
             (tr("okno Hanna", "Hann window"), np.hanning(2 * M), None),
             (tr("pierwiastek z okresowego okna Hanna", "square root of the periodic Hann window"),
              np.sin(np.pi * n / (2 * M)), 0.0)]
    for name, w, want in cases:
        got = number(1, call(1, pb_error, tr("blad_pb", "pb_error"), w),
                     tr(f"blad_pb({name})", f"pb_error({name})"))
        if want is None:
            if got < 0.1:
                fail(1, tr(f"blad_pb({name}) = {num(got)}, a okno Hanna nie spełnia warunku "
                           "Princena–Bradleya",
                           f"pb_error({name}) = {num(got)}, but the Hann window does not "
                           "satisfy the Princen–Bradley condition"))
        elif got > 1e-12:
            fail(1, tr(f"blad_pb({name}) = {num(got)}; to okno spełnia warunek, błąd powinien "
                       "być na poziomie zaokrągleń",
                       f"pb_error({name}) = {num(got)}; this window satisfies the condition, "
                       "so the error should be at the rounding level"))
    ok(1, tr("sinusowe i pierwiastek z okresowego Hanna spełniają warunek, Hann — nie",
             "the sine window and the square root of the periodic Hann satisfy the condition; "
             "Hann does not"))


def task2(kept, snr):
    x = chord_with_noise()
    C = mdct.mdct_analysis(x, 1024)
    Cz = np.where(np.abs(C) >= 1e-3 * np.abs(C).max(), C, 0.0)
    close(2, kept, np.count_nonzero(Cz), 0, tr("zostalo", "kept"))
    close(2, snr, snr_db(x, mdct.mdct_synthesis(Cz, 1024, len(x))), 0.01,
          tr("snr_po", "snr_after"), "dB")
    ok(2, tr(f"zostało {pl(100 * np.count_nonzero(Cz) / C.size, 1)} % współczynników, "
             f"SNR {pl(snr, 1)} dB",
             f"{pl(100 * np.count_nonzero(Cz) / C.size, 1)}% of the coefficients are left, "
             f"SNR {pl(snr, 1)} dB"))


def task3(n_erb, n_bark):
    want = 1000 / (24.7 * 4.37) * np.log((4.37 * 10 + 1) / (4.37 * 0.1 + 1))
    close(3, n_erb, want, 0.01, tr("pasma_erb", "n_erb"))
    close(3, n_bark, mel.hz_to_bark(10000) - mel.hz_to_bark(100), 0.01, tr("barki", "n_bark"))
    ok(3, tr(f"ok. {pl(want, 1)} pasm ERB i {pl(n_bark, 1)} barka",
             f"about {pl(want, 1)} ERB bands and {pl(n_bark, 1)} Bark"))


def task4(reach):
    require(4, reach, tr("zasieg", "reach"))
    if sorted(reach) != [128, 1024]:
        fail(4, tr(f"zasieg powinien mieć klucze 128 i 1024, ma {sorted(reach)}",
                   f"reach should have the keys 128 and 1024; it has {sorted(reach)}"))
    for M, got in reach.items():
        close(4, got, pre_echo_reach(M), 0, tr(f"zasieg[{M}]", f"reach[{M}]"),
              tr("próbek", "samples"))
    ok(4, tr("echo wstępne sięga mniej niż ramka 2M przed impulsem; krótkie okno je skraca",
             "the pre-echo reaches less than a frame of 2M before the impulse; a short window "
             "shortens it"))
