"""Zajęcia 16: zmiana częstotliwości próbkowania i wysokości."""

from fractions import Fraction

from ..lang import tr
from . import call, close, fail, num, number, ok, pl, require


def task1(lm):
    cases = {(48000, 32000): (2, 3), (96000, 44100): (147, 320), (44100, 48000): (160, 147),
             (32000, 48000): (3, 2), (48000, 48000): (1, 1)}
    for (fin, fout), want in cases.items():
        got = call(1, lm, "lm", fin, fout)
        try:
            got = tuple(int(v) for v in got)
        except (TypeError, ValueError):
            fail(1, tr("lm powinna zwracać parę liczb całkowitych (L, M)",
                       "lm should return a pair of integers (L, M)"))
        if got != want:
            fail(1, tr(f"lm({fin}; {fout}) = {got} nie daje poprawnego stosunku L/M w postaci "
                       "nieskracalnej; czy skróciłeś ułamek przez największy wspólny dzielnik?",
                       f"lm({fin}, {fout}) = {got} is not the correct ratio L/M in lowest "
                       "terms; did you divide by the greatest common divisor?"))
    ok(1, tr("48 → 32 kHz: L/M = 2/3; 96 → 44,1 kHz: 147/320",
             "48 → 32 kHz: L/M = 2/3; 96 → 44.1 kHz: 147/320"))


def task2(cutoffs):
    require(2, cutoffs, tr("granica", "cutoff"))
    want = {(48000, 32000): 16000.0, (96000, 44100): 22050.0}
    if set(cutoffs) != set(want):
        fail(2, tr(f"granica powinna mieć klucze {sorted(want)}, ma {sorted(cutoffs)}",
                   f"cutoff should have the keys {sorted(want)}; it has {sorted(cutoffs)}"))
    for k, v in want.items():
        close(2, cutoffs[k], v, 1e-6, tr(f"granica[{k}]", f"cutoff[{k}]"), "Hz")
    ok(2, tr("filtr graniczy przy mniejszej z dwóch częstotliwości Nyquista",
             "the filter's cutoff is the lower of the two Nyquist frequencies"))


def task3(alias_linear, alias_poly):
    a = number(3, alias_linear, tr("alias_liniowa", "alias_linear"))
    b = number(3, alias_poly, tr("alias_polifazowa", "alias_poly"))
    close(3, a, -4.02, 0.1, tr("alias_liniowa", "alias_linear"), "dB")
    if b > -90:
        fail(3, tr(f"alias_polifazowa = {pl(b, 1)} dB; filtr polifazowy powinien stłumić alias "
                   "poniżej −90 dB (czy mierzysz wynik resample_poly?)",
                   f"alias_poly = {pl(b, 1)} dB; the polyphase filter should attenuate the alias "
                   "below −90 dB (are you measuring the output of resample_poly?)"))
    ok(3, tr(f"interpolacja liniowa: alias {pl(a, 1)} dB, filtr polifazowy: {pl(b, 1)} dB",
             f"linear interpolation: alias at {pl(a, 1)} dB, polyphase filter: {pl(b, 1)} dB"))


def task4(max_err):
    v = number(4, max_err, tr("max_blad", "max_err"))
    if not 5e-6 < v < 2e-5:
        fail(4, tr(f"max_blad = {num(v)} jest {'za duży' if v >= 2e-5 else 'za mały'}; czy "
                   "porównujesz z idealną sinusoidą przy 48 kHz z tą samą fazą i pomijasz "
                   "100 próbek na początku i końcu?",
                   f"max_err = {num(v)} is {'too large' if v >= 2e-5 else 'too small'}; do "
                   "you compare with an ideal sine at 48 kHz with the same phase and skip "
                   "100 samples at the start and the end?"))
    ok(4, tr("sinusoida 1 kHz po konwersji 44,1 → 48 kHz różni się od idealnej o mniej niż 2·10⁻⁵",
             "a 1 kHz sine converted from 44.1 to 48 kHz differs from the ideal one by less "
             "than 2·10⁻⁵"))


def task5(ratio, freq):
    require(5, ratio, "r")
    if not isinstance(ratio, Fraction):
        fail(5, tr("r powinno być ułamkiem (fractions.Fraction)",
                   "r should be a fraction (fractions.Fraction)"))
    if ratio != Fraction(298, 199):
        fail(5, tr(f"r = {ratio}; oczekiwano przybliżenia 2^(7/12) z mianownikiem ≤ 200",
                   f"r = {ratio}; expected the approximation of 2^(7/12) with a denominator "
                   "≤ 200"))
    close(5, freq, 440 * 298 / 199, 0.1, tr("zmierzona", "measured"), "Hz")
    ok(5, tr("kwinta: 440 Hz · 298/199 ≈ 658,9 Hz (zamiast 659,3 Hz)",
             "a fifth: 440 Hz · 298/199 ≈ 658.9 Hz (instead of 659.3 Hz)"))


def task6(length, peak, n_in):
    n = number(6, length, tr("dlugosc", "length"))
    if int(n) != 2 * n_in:
        fail(6, tr(f"dlugosc = {n:g} próbek: wynik jest {'za długi' if n > 2 * n_in else 'za krótki'}; "
                   "ile razy dłuższy powinien być sygnał przy rate = 0,5?",
                   f"length = {n:g} samples: the result is "
                   f"{'too long' if n > 2 * n_in else 'too short'}; how many times longer "
                   "should the signal be with rate = 0.5?"))
    close(6, peak, 440.0, 0.5, tr("szczyt", "peak"), "Hz")
    ok(6, tr("dwa razy dłużej, ta sama wysokość", "twice as long, the same pitch"))
