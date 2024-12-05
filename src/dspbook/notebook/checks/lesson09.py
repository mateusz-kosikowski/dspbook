"""Zajęcia 9: filtry FIR."""


from ...dsp import fir
from ..lang import tr
from . import as_dict, as_tuple, call, close, fail, num, number, ok, pl

FS = 48000


def task1(kaiser_params):
    for atten, df in ((60.0, 500.0), (60.0, 1000.0), (40.0, 2000.0), (90.0, 300.0), (15.0, 1000.0)):
        got = call(1, kaiser_params, "kaiser_params", atten, df, FS)
        m, beta = as_tuple(1, got, tr("wynik kaiser_params", "the result of kaiser_params"), 2,
                           tr("parą (M, beta)", "a pair (M, beta)"))
        want_m, want_beta = fir.kaiser_order(atten, df, FS)
        close(1, m, want_m, 0, f"M (A = {num(atten)} dB, Δf = {num(df)} Hz)",
              hint=tr("czy zaokrąglasz w górę?", "are you rounding up?"))
        close(1, beta, want_beta, 1e-6, tr(f"beta dla A = {num(atten)} dB", f"beta for A = {num(atten)} dB"))
    ok(1, tr("M = 350, β ≈ 5,65 dla A = 60 dB i Δf = 500 Hz",
             "M = 350, β ≈ 5.65 for A = 60 dB and Δf = 500 Hz"))


def task2(levels):
    name = tr("tlumienie", "attenuation")
    as_dict(2, levels, name)
    if set(levels) != {"kaiser", "hamming"}:
        fail(2, tr(f"{name} powinno mieć klucze 'kaiser' i 'hamming', ma {sorted(levels)}",
                   f"{name} should have the keys 'kaiser' and 'hamming', but has {sorted(levels)}"))
    close(2, levels["kaiser"], -60.30, 0.1, f"{name}['kaiser']", "dB")
    close(2, levels["hamming"], -54.97, 0.1, f"{name}['hamming']", "dB")
    ok(2, tr("Kaiser spełnia wymaganie 60 dB, Hamming tej samej długości nie",
             "the Kaiser filter meets the 60 dB requirement, the Hamming filter of the same "
             "length does not"))


def task3(value):
    v = number(3, value, "H_nyquist")
    if v > 1e-12:
        fail(3, tr(f"H_nyquist = {num(v)}; dla symetrycznego filtru o parzystej długości "
                   "wyrazy znoszą się parami, wynik powinien być zerem",
                   f"H_nyquist = {num(v)}; for a symmetric filter of even length the terms "
                   "cancel in pairs, so the result should be zero"))
    ok(3, tr("typ II ma zero przy częstotliwości Nyquista",
             "type II has a zero at the Nyquist frequency"))


def task4(delay_ms):
    close(4, delay_ms, 1000 * (1001 - 1) / 2 / FS, 1e-6, tr("opoznienie_ms", "delay_ms"), "ms")
    ok(4, tr("1001 współczynników to 10,4 ms opóźnienia",
             "1001 coefficients mean 10.4 ms of delay"))


def task5(first_ms, delays):
    want = 1000 * min(delays) / FS
    close(5, first_ms, want, 0.5, tr("pierwsze_odbicie_ms", "first_reflection_ms"), "ms")
    ok(5, tr(f"pierwsze odbicie po {pl(want)} ms: najkrótsza linia FDN",
             f"first reflection after {pl(want)} ms: the shortest FDN delay line"))


def task6(partition):
    name = tr("podzial", "partition")
    for bp in (64, 256, 1024):
        got = call(6, partition, name, bp)
        P, cost, latency = as_tuple(6, got, tr(f"wynik {name}", f"the result of {name}"), 3,
                                    tr("trójką (P, mnozenia, opoznienie_ms)",
                                       "a triple (P, multiplications, latency_ms)"))
        want_p = -(-3 * FS // bp)
        close(6, P, want_p, 0, tr(f"P dla B_p = {bp}", f"P for B_p = {bp}"))
        close(6, cost, want_p * (bp + 1) / bp, 1e-6,
              tr(f"mnożenia na próbkę (B_p = {bp})", f"multiplications per sample (B_p = {bp})"))
        close(6, latency, 1000 * bp / FS, 1e-6,
              tr(f"opóźnienie (B_p = {bp})", f"latency (B_p = {bp})"), "ms")
    ok(6, tr("mniejszy fragment: mniejsze opóźnienie, ale więcej pracy na próbkę",
             "a smaller partition: lower latency, but more work per sample"))
