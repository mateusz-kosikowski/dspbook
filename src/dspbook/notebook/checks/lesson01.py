"""Zajęcia 1: dźwięk i jego cyfrowa reprezentacja."""

import numpy as np

from ...core.registry import create
from ...core.signal import Signal
from ...dsp.generators import note_to_hz
from ..lang import tr
from . import as_array, as_dict, call, close, fail, is_true, num, number, ok, require


def task1(amp_to_db, ratio_minus_1db, power_ratio_3db):
    for r, want in ((0.5, 20 * np.log10(0.5)), (0.1, -20.0), (1 / 3, 20 * np.log10(1 / 3)),
                    (2.0, 20 * np.log10(2.0))):
        close(1, call(1, amp_to_db, "amp_to_db", r), want, 1e-9, f"amp_to_db({num(r)})", "dB")
    close(1, ratio_minus_1db, 10 ** (-1 / 20), 1e-6,
          tr("stosunek_amplitud_minus_1db", "amplitude_ratio_minus_1db"))
    close(1, power_ratio_3db, 10 ** (3 / 10), 1e-6,
          tr("stosunek_mocy_plus_3db", "power_ratio_plus_3db"))
    ok(1, tr("0,5 → −6,02 dB; 0,1 → −20 dB; 1/3 → −9,54 dB",
             "0.5 → −6.02 dB; 0.1 → −20 dB; 1/3 → −9.54 dB"))


def task2(levels):
    sr = 48000
    fn = tr("poziomy", "levels")
    for name, params in (("sine", {"freq": 1000.0}), ("square-naive", {"freq": 1000.0}),
                         ("white-noise", {})):
        x = create(name, sr, **params).generate(1.0).samples
        got = call(2, levels, fn, x)
        try:
            peak, rms, crest = (float(v) for v in got)
        except (TypeError, ValueError):
            fail(2, tr("poziomy(x) powinno zwracać trójkę (szczyt, skuteczny, współczynnik szczytu)",
                       "levels(x) should return a triple (peak, RMS, crest factor)"))
        want = create("levels", sr).analyze(Signal(x, sr))
        close(2, peak, want["peak_dbfs"], 1e-6, tr(f"szczyt ({name})", f"peak ({name})"), "dBFS")
        close(2, rms, want["rms_dbfs"], 1e-6,
              tr(f"poziom skuteczny ({name})", f"RMS level ({name})"), "dBFS")
        close(2, crest, want["crest_db"], 1e-6,
              tr(f"współczynnik szczytu ({name})", f"crest factor ({name})"), "dB")
    ok(2, tr("sinusoida 3,01 dB, prostokąt 0 dB, szum ok. 13 dB",
             "sine 3.01 dB, square 0 dB, noise about 13 dB"))


def task3(note_hz, cents):
    for m, want in ((69, 440.0), (21, 27.5), (108, note_to_hz("C8")), (60, note_to_hz("C4"))):
        close(3, call(3, note_hz, "note_hz", m), want, 1e-6, f"note_hz({m})", "Hz")
    close(3, cents, 1200 * np.log2(442 / 440), 1e-6, tr("centy", "cents"), tr("centów", "cents"))
    ok(3, tr("A0 = 27,5 Hz, C8 ≈ 4186 Hz; 442 Hz to ok. 7,85 centa wyżej",
             "A0 = 27.5 Hz, C8 ≈ 4186 Hz; 442 Hz is about 7.85 cents higher"))


def task4(freqs, amplitude):
    got = sorted(as_array(4, freqs, tr("czestotliwosci", "freqs")))
    want = sorted(note_to_hz(n) for n in ("A3", "C#4", "E4"))
    if len(got) != 3:
        fail(4, tr(f"oczekiwano trzech częstotliwości, jest {len(got)}",
                   f"expected three frequencies, got {len(got)}"))
    for g, w in zip(got, want):
        close(4, g, w, 0.5, tr("częstotliwość prążka", "peak frequency"), "Hz")
    close(4, amplitude, 0.5 / 3, 0.005, tr("amplituda", "amplitude"))
    ok(4, tr("A3, C#4 i E4 po 1/6: amplituda 0,5 dzielona na trzy dźwięki",
             "A3, C#4 and E4 at 1/6 each: amplitude 0.5 divided among three notes"))


def task5(data_bytes, file_bytes):
    data = tr("dane", "data_size")
    file = tr("plik", "file_size")
    as_dict(5, data_bytes, data)
    as_dict(5, file_bytes, file)
    want = {"int16": 2 * 48000 * 2, "float32": 2 * 48000 * 4}
    for k, v in want.items():
        if k not in data_bytes:
            fail(5, tr(f"brak klucza {k!r} w słowniku dane",
                       f"no key {k!r} in the dictionary {data}"))
        close(5, data_bytes[k], v, 0, f"{data}[{k!r}]", "B")
        if k not in file_bytes:
            fail(5, tr(f"brak klucza {k!r} w słowniku plik",
                       f"no key {k!r} in the dictionary {file}"))
        extra = number(5, file_bytes[k], f"{file}[{k!r}]") - v
        if not 0 < extra < 200:
            fail(5, tr(f"plik[{k!r}] różni się od samych danych o {extra:g} B; "
                       "czy to rozmiar pliku z os.path.getsize?",
                       f"{file}[{k!r}] differs from the data alone by {extra:g} B; "
                       "is it the file size from os.path.getsize?"))
    ok(5, tr("reszta to nagłówek WAV (opis formatu)",
             "the rest is the WAV header (the format description)"))


def task6(roundtrip_ok, wrong):
    name = tr("zgodne", "roundtrip_ok")
    require(6, roundtrip_ok, name)
    if not is_true(roundtrip_ok):
        fail(6, tr("zgodne powinno być True: odczyt i zapis z tą samą stałą są odwracalne",
                   "roundtrip_ok should be True: reading and writing with the same constant "
                   "are inverses"))
    close(6, wrong, 32767, 0, tr("bledne", "wrong"))
    ok(6, tr("różne stałe zmieniają co drugą wartość (32 767 z 65 536)",
             "different constants change every other value (32,767 of 65,536)"))
