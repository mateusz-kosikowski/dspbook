"""Zajęcia 4: charakterystyka częstotliwościowa i DTFT."""

import numpy as np

from ...core.registry import create
from ...dsp.response import freq_response
from ...dsp.spectrum import to_db
from ...plugins.analysis import measure_response
from ..lang import tr
from . import call, close, fail, num, number, ok, require


def task1(H_ma3, f_zero):
    f, want = freq_response(np.ones(3) / 3, n=512, sr=2 * np.pi)   # f = ω
    got = np.array([complex(call(1, H_ma3, "H_ma3", float(om))) for om in f])
    if not np.allclose(got, want, atol=1e-12):
        k = int(np.argmax(np.abs(got - want)))
        fail(1, tr(f"H_ma3({num(f[k])}) = {got[k]:.4f}; to nie jest DTFT średniej z trzech "
                   "próbek, (1 + e^(−jω) + e^(−2jω)) / 3",
                   f"H_ma3({num(f[k])}) = {got[k]:.4f}; this is not the DTFT of the average of "
                   "three samples, (1 + e^(−jω) + e^(−2jω)) / 3"))
    close(1, f_zero, 16000.0, 1.0, "f_zero", "Hz")
    ok(1, tr("zero w ω = 2π/3, czyli f_s/3 = 16 kHz", "a zero at ω = 2π/3, i.e., f_s/3 = 16 kHz"))


def task2(f_3db):
    a, fs = 0.9, 48000
    c = (1 + a * a - 2 * (1 - a) ** 2) / (2 * a)
    close(2, f_3db, np.arccos(c) * fs / (2 * np.pi), 2.0, "f_3db", "Hz")
    ok(2, tr("ok. 806 Hz", "about 806 Hz"))


def task3(amp, phase):
    w = 2 * np.pi * 0.03
    H = (1 - 0.8) / (1 - 0.8 * np.exp(-1j * w))
    close(3, amp, abs(H), 0.005, tr("amplituda", "amplitude"))
    close(3, phase, np.angle(H), 0.01, tr("faza", "phase"), "rad")
    ok(3, tr("wyjście to ten sam kosinus: amplituda 0,77, faza −0,61 rad",
             "the output is the same cosine: amplitude 0.77, phase −0.61 rad"))


def task4(conv_error, parseval_time, parseval_freq):
    e = number(4, conv_error, tr("blad_splotu", "conv_error"))
    if e > 1e-9:
        fail(4, tr(f"blad_splotu = {num(e)}; DTFT splotu powinna równać się iloczynowi DTFT",
                   f"conv_error = {num(e)}; the DTFT of the convolution should equal the "
                   "product of the DTFTs"))
    t = number(4, parseval_time, tr("energia_czas", "energy_time"))
    f = number(4, parseval_freq, tr("energia_czestotliwosc", "energy_freq"))
    if abs(t - f) > 1e-3 * t:
        fail(4, tr(f"energia w czasie {num(t)}, w częstotliwości {num(f)}; czy dzielisz sumę "
                   "przez liczbę punktów siatki (to przybliża całkę podzieloną przez 2π)?",
                   f"energy in time {num(t)}, in frequency {num(f)}; do you divide the sum by "
                   "the number of grid points (this approximates the integral divided by 2π)?"))
    ok(4, tr("twierdzenie o splocie i twierdzenie Parsevala zgadzają się numerycznie",
             "the convolution theorem and Parseval's theorem agree numerically"))


def task5(error_3hz, f_reconstructed):
    e = number(5, error_3hz, tr("blad_3hz", "error_3hz"))
    if e > 0.01:
        fail(5, tr(f"blad_3hz = {num(e)}; w środku przedziału rekonstrukcja kosinusa 3 Hz "
                   "powinna być dokładna do ok. 0,003",
                   f"error_3hz = {num(e)}; in the middle of the interval the reconstruction "
                   "of the 3 Hz cosine should be accurate to about 0.003"))
    close(5, f_reconstructed, 3.0, 0.05, tr("f_odtworzona", "f_reconstructed"), "Hz")
    ok(5, tr("z próbek 7 Hz przy f_s = 10 Hz wraca alias 3 Hz",
             "the samples of 7 Hz at f_s = 10 Hz give back a 3 Hz alias"))


def task6(gains):
    name = tr("wzmocnienie", "gain")
    require(6, gains, name)
    if not isinstance(gains, dict) or sorted(gains) != ["biquad", "fir"]:
        fail(6, tr("wzmocnienie powinno być słownikiem z kluczami 'biquad' i 'fir'",
                   "gain should be a dictionary with the keys 'biquad' and 'fir'"))
    fs = 48000
    for key, params in (("biquad", {"f0": 1000.0}), ("fir", {"cutoff": 1000.0})):
        _, f, H = measure_response(create(key, fs, **params), fs)
        close(6, gains[key], to_db(abs(H[1000])), 0.05, f"{name}[{key!r}]", "dB")
    ok(6, tr("biquad: −3 dB w f0 (Butterworth), FIR z oknem: ok. −6 dB w cutoff",
             "biquad: −3 dB at f0 (Butterworth), windowed FIR: about −6 dB at cutoff"))
