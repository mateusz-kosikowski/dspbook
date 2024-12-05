"""Zajęcia 14: pogłos."""

import numpy as np

from ...core.plugin import Processor
from ...core.signal import Signal
from ...core.registry import create
from ...dsp import reverb
from ..lang import tr
from . import close, fail, number, ok, pl, require

FS = 48000


def fdn_ir(rt60, damping, seconds=0.1, mix=1.0) -> np.ndarray:
    """Odpowiedź impulsowa wtyczki fdn-reverb (impuls o długości `seconds`)."""
    imp = np.zeros(int(seconds * FS))
    imp[0] = 1.0
    proc: Processor = create("fdn-reverb", FS, rt60=rt60, damping=damping, mix=mix)
    return proc.apply(Signal(imp, FS)).samples


def task1(rt60_room, factor):
    V = 12 * 8 * 3.5
    A = 0.15 * 2 * (12 * 8 + 12 * 3.5 + 8 * 3.5)
    rt = 0.161 * V / A
    close(1, rt60_room, rt, 0.01, tr("rt60_sali", "rt60_room"), "s")
    close(1, factor, rt / 0.6, 0.01, tr("ile_razy", "factor"))
    ok(1, tr(f"RT60 ≈ {pl(rt)} s; chłonność trzeba zwiększyć ok. {pl(rt / 0.6)} razy",
             f"RT60 ≈ {pl(rt)} s; the absorption must grow about {pl(rt / 0.6)} times"))


def task2(g, passes):
    close(2, g, reverb.rt60_gain(2000, 1.0, 44100), 1e-4, "g")
    close(2, passes, 44100 / 2000, 0.01, tr("obiegi", "passes"))
    ok(2, tr("g ≈ 0,731, ok. 22 obiegi na sekundę", "g ≈ 0.731, about 22 passes per second"))


def task3(energy):
    close(3, energy, 1.0, 1e-6, tr("energia", "energy"))
    ok(3, tr("filtr wszechprzepustowy zachowuje energię", "an allpass filter preserves energy"))


def task4(t30):
    require(4, t30, "t30")
    keys = [(1, 0.0), (1, 0.3), (3, 0.0), (3, 0.3)]
    if sorted(t30) != sorted(keys):
        fail(4, tr(f"t30 powinno mieć klucze {keys}, ma {sorted(t30)}",
                   f"t30 should have the keys {keys}; it has {sorted(t30)}"))
    for rt, d in keys:
        want = reverb.decay_time(fdn_ir(rt, d, 0.1), FS)
        close(4, t30[(rt, d)], want, 0.01 * want, f"t30[({rt}, {d})]", "s")
    if abs(number(4, t30[(1, 0.0)], "t30") - 1) > 0.05:
        fail(4, tr("bez tłumienia zmierzony czas powinien zgadzać się z nastawą",
                   "without damping the measured time should match the setting"))
    ok(4, tr("bez tłumienia T30 ≈ nastawa; tłumienie skraca pogłos o ok. 10 %",
             "without damping T30 ≈ the setting; damping shortens the reverb by about 10%"))


def fdn_impulse(matrix: str, seconds: float) -> np.ndarray:
    """Odpowiedź impulsowa FDN z zadania 5: macierz ``"hadamard"`` albo ``"eye"``."""
    imp = np.zeros(int(seconds * FS))
    imp[0] = 1.0
    f = reverb.FDN(FS, 1.5, 0.0)
    if matrix == "eye":
        f.A = np.eye(8)
    return f.process(imp)


def task5(nonzero):
    require(5, nonzero, tr("niezerowe", "nonzero"))
    if sorted(nonzero) != ["eye", "hadamard"]:
        fail(5, tr(f"niezerowe powinno mieć klucze 'hadamard' i 'eye', ma {sorted(nonzero)}",
                   f"nonzero should have the keys 'hadamard' and 'eye'; it has "
                   f"{sorted(nonzero)}"))
    for key in ("hadamard", "eye"):
        want = int(np.sum(np.abs(fdn_impulse(key, 0.3)) > 1e-9))
        close(5, nonzero[key], want, max(2, 0.02 * want),
              tr(f"niezerowe[{key!r}]", f"nonzero[{key!r}]"))
    ok(5, tr("macierz Hadamarda mnoży odbicia; macierz jednostkowa to osiem osobnych grzebieni",
             "the Hadamard matrix multiplies the reflections; the identity matrix gives eight "
             "separate combs"))


def task6(energy_ir):
    h = fdn_ir(1.0, 0.0, 0.1)
    e = float(np.sqrt(np.sum(h ** 2)))
    close(6, energy_ir, e, 1e-6, tr("energia_ir", "energy_ir"))
    ok(6, tr(f"convolution-reverb normalizuje odpowiedź do energii 1, więc jego pogłos "
             f"jest {pl(1 / e)} razy (o {pl(-20 * np.log10(e), 1)} dB) głośniejszy "
             "niż w fdn-reverb",
             f"convolution-reverb normalizes the response to energy 1, so its reverb is "
             f"{pl(1 / e)} times ({pl(-20 * np.log10(e), 1)} dB) louder than in fdn-reverb"))
