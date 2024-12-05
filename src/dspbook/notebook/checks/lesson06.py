"""Zajęcia 6: okna i analiza widmowa."""

import numpy as np

from ...dsp.windows import enbw_bins, get_window, kaiser
from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require


def highest_sidelobe_db(w, pad: int = 64) -> float:
    """Najwyższy listek boczny okna (dB względem listka głównego)."""
    W = np.abs(np.fft.rfft(w, len(w) * pad))
    db = 20 * np.log10(W / W[0] + 1e-300)
    k = 1
    while k < len(db) - 1 and db[k + 1] < db[k]:   # do pierwszego zera
        k += 1
    return float(db[k:].max())


def task1(enbw):
    for name in ("rectangular", "hann", "hamming", "blackman"):
        w = get_window(name, 1024)
        close(1, call(1, enbw, "enbw", w), enbw_bins(w), 1e-9, f"enbw({name})",
              tr("prążka", "bins"))
    ok(1, tr("prostokątne 1,00, Hanna 1,50, Blackmana 1,73 prążka",
             "rectangular 1.00, Hann 1.50, Blackman 1.73 bins"))


def task2(levels):
    name = tr("poziomy", "levels")
    require(2, levels, name)
    want = {"rectangular": -9.92, "hann": -7.44, "blackman": -7.12}
    if set(levels) != set(want):
        fail(2, tr(f"poziomy powinny mieć klucze {sorted(want)}, mają {sorted(levels)}",
                   f"levels should have the keys {sorted(want)}, but has {sorted(levels)}"))
    for k, v in want.items():
        close(2, levels[k], v, 0.02, f"{name}[{k!r}]", "dBFS")
    ok(2, tr("strata na zafalowaniu: 3,92 / 1,42 / 1,10 dB względem −6,02 dBFS",
             "scalloping loss: 3.92 / 1.42 / 1.10 dB relative to −6.02 dBFS"))


def task3(level_padded):
    close(3, level_padded, 20 * np.log10(0.5), 0.02, tr("poziom_dopelniony", "level_padded"),
          "dBFS")
    ok(3, tr("po dopełnieniu zerami prążek trafia w 1005 Hz i strata znika",
             "after zero-padding a bin falls on 1005 Hz and the loss disappears"))


def task4(beta):
    b = number(4, beta, "beta")
    sl = highest_sidelobe_db(kaiser(1024, b))
    if sl >= -80:
        fail(4, tr(f"przy beta = {num(b)} najwyższy listek boczny ma {pl(sl)} dB, czyli nie mniej "
                   "niż −80 dB",
                   f"with beta = {num(b)} the highest side lobe is at {pl(sl)} dB, which is not "
                   "below −80 dB"))
    if highest_sidelobe_db(kaiser(1024, b - 0.1)) < -80:
        fail(4, tr(f"beta = {num(b)} spełnia warunek, ale mniejsze beta (o 0,1) też; "
                   "szukamy najmniejszego",
                   f"beta = {num(b)} meets the condition, but a smaller beta (by 0.1) does too; "
                   "we are looking for the smallest"))
    ok(4, tr(f"beta ≈ {pl(b, 1)}, listek boczny {pl(sl, 1)} dB",
             f"beta ≈ {pl(b, 1)}, side lobe {pl(sl, 1)} dB"))


def task5(rel_std, n_samples):
    name = tr("odchylenie", "deviation")
    require(5, rel_std, name)
    if sorted(rel_std) != [256, 1024, 8192]:
        fail(5, tr(f"odchylenie powinno mieć klucze 256, 1024, 8192, ma {sorted(rel_std)}",
                   f"deviation should have the keys 256, 1024, 8192, but has {sorted(rel_std)}"))
    for n_fft, r in rel_std.items():
        k = n_samples // n_fft
        got = number(5, r, f"{name}[{n_fft}]")
        if abs(got * np.sqrt(k) - 1) > 0.2:
            fail(5, tr(f"odchylenie[{n_fft}] = {pl(got, 4)}, a 1/√K = {pl(1 / np.sqrt(k), 4)} (K = {k}); "
                       "czy liczysz odchylenie względne (std / średnia) bez prążka 0 i Nyquista?",
                       f"deviation[{n_fft}] = {pl(got, 4)}, but 1/√K = {pl(1 / np.sqrt(k), 4)} (K = {k}); "
                       "are you computing the relative deviation (std / mean) without bin 0 and "
                       "the Nyquist bin?"))
    ok(5, tr("odchylenie maleje jak 1/√K", "the deviation falls as 1/√K"))


def task6(slope):
    close(6, slope, -3.0, 0.3, tr("nachylenie", "slope"), tr("dB/okt.", "dB/oct."))
    ok(6, tr("szum różowy: −3 dB na oktawę", "pink noise: −3 dB per octave"))
