"""Zajęcia 13: efekty oparte na opóźnieniu."""

import numpy as np

from ..lang import tr
from . import call, close, fail, num, number, ok, require


def task1(notches):
    require(1, notches, tr("wciecia", "notches"))
    got = [number(1, v, tr(f"wciecia[{i}]", f"notches[{i}]")) for i, v in enumerate(list(notches))]
    want = [(2 * k + 1) * 48000 / (2 * 72) for k in range(3)]
    if len(got) != 3:
        fail(1, tr(f"oczekiwano trzech wcięć, jest {len(got)}",
                   f"three notches expected, there are {len(got)}"))
    for i, (g, w) in enumerate(zip(sorted(got), want)):
        close(1, g, w, 0.5, tr(f"wcięcie {i + 1}", f"notch {i + 1}"), "Hz")
    ok(1, tr("wcięcia co 666,7 Hz, od 333,3 Hz; 2 kHz leży na szczycie grzebienia",
             "notches every 666.7 Hz, from 333.3 Hz; 2 kHz lies on a peak of the comb"))


def task2(repeats, seconds):
    k = np.log(1e-3) / np.log(0.6)
    close(2, repeats, k, 0.05, tr("powtorzenia", "repeats"))
    close(2, seconds, k * 0.35, 0.02, tr("czas", "seconds"), "s")
    ok(2, tr("ok. 13,5 powtórzenia, czyli ok. 4,7 s", "about 13.5 repeats, or about 4.7 s"))


def task3(lin_12k_db, thiran_gd_0):
    close(3, lin_12k_db, 20 * np.log10(np.cos(np.pi / 4)), 0.01, "lin_12k_db", "dB")
    close(3, thiran_gd_0, 2.5, 0.01, "thiran_gd_0", tr("próbki", "samples"))
    ok(3, tr("interpolacja liniowa tłumi 12 kHz o 3 dB, Thiran przepuszcza wszystko",
             "linear interpolation attenuates 12 kHz by 3 dB; Thiran passes everything"))


def plot_task3(fs: int = 48000) -> None:
    """Moduł i opóźnienie grupowe obu filtrów z zadania 3 w całym paśmie."""
    import matplotlib.pyplot as plt

    from ...dsp import delay
    from ...dsp.response import freq_response, group_delay
    from ...dsp.spectrum import to_db

    h_lin = np.concatenate([[0.0, 0.0], delay.lagrange_fd(0.5, 1)])
    b_t, a_t = delay.thiran_allpass(2.5, 3)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    for (b, a), lab in (((h_lin, [1.0]), tr("liniowa", "linear")),
                        ((b_t, a_t), tr("Thiran, rząd 3", "Thiran, order 3"))):
        f, H = freq_response(b, a, 2048, fs)
        a1.plot(f, to_db(H), label=lab)
        f, gd = group_delay(b, a, 2048, fs)
        a2.plot(f, gd, label=lab)
    a1.set_ylabel("|H| [dB]")
    a1.set_ylim(-20, 2)
    a2.set_ylabel(tr("opóźnienie grupowe [próbki]", "group delay [samples]"))
    a2.set_ylim(0, 5)
    for a in (a1, a2):
        a.set_xlabel(tr("Częstotliwość [Hz]", "Frequency [Hz]"))
        a.legend()
    plt.show()


def task4(deviation):
    close(4, deviation, np.pi * 0.8 * 0.005, 0.0004, tr("odchylenie", "deviation"))
    ok(4, tr("Δf/f = π f_r Δ ≈ 1,26 %", "Δf/f = π f_r Δ ≈ 1.26%"))


def task5(phaser_notches):
    for fc, fs, K in ((1000.0, 48000, 6), (200.0, 48000, 4), (3000.0, 44100, 8)):
        t = np.tan(np.pi * fc / fs)
        want = [fs / np.pi * np.arctan(t * np.tan((2 * k + 1) * np.pi / (2 * K)))
                for k in range(K // 2)]
        got = call(5, phaser_notches, "phaser_notches", fc, fs, K)
        got = [number(5, v, tr("wcięcie", "notch")) for v in list(got)]
        if len(got) != len(want):
            fail(5, tr(f"phaser_notches({num(fc)}; {fs}; {K}) zwraca {len(got)} wcięć, czyli "
                       f"{'za dużo' if len(got) > len(want) else 'za mało'}; ile wcięć daje "
                       f"{K} stopni wszechprzepustowych w paśmie 0…f_s/2?",
                       f"phaser_notches({num(fc)}, {fs}, {K}) returns {len(got)} notches, "
                       f"{'too many' if len(got) > len(want) else 'too few'}; how many notches "
                       f"do {K} allpass stages give in the band 0…f_s/2?"))
        for g, w in zip(sorted(got), want):
            close(5, g, w, 0.5, tr(f"wcięcie phasera ({K} stopni, fc = {num(fc)} Hz)",
                                   f"phaser notch ({K} stages, fc = {num(fc)} Hz)"), "Hz")
    ok(5, tr("dokładny wzór: f = (f_s/π) arctg(tg(π f_c/f_s) · tg((2k+1)π/2K))",
             "the exact formula: f = (f_s/π) arctan(tan(π f_c/f_s) · tan((2k+1)π/2K))"))
