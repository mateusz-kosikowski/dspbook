"""Zajęcia 7: STFT, spektrogramy i redukcja szumu."""

import numpy as np

from ...dsp import denoise, generators
from ...dsp import stft as S
from ...dsp.quantization import snr_db
from ...dsp.windows import hann
from ..lang import tr
from . import call, close, fail, num, number, ok, require


def _ola_ref(w, hop, count):
    N = len(w)
    total = np.zeros(N + hop * (count - 1))
    for m in range(count):
        total[m * hop:m * hop + N] += w
    return total


def demo_signal(sr=48000):
    """Sygnał zadania 1: sinusoida 1 kHz i 2,5 kHz, 1 s."""
    t = np.arange(sr) / sr
    return np.sin(2 * np.pi * 1000 * t) + 0.5 * np.sin(2 * np.pi * 2500 * t)


def task1(diff):
    v = number(1, diff, tr("roznica", "difference"))
    if v > 1e-9:
        fail(1, tr(f"roznica = {num(v)}; porównujesz ramki o tym samym środku? Przy skoku 128 "
                   "ramka 4m ma środek w tej samej próbce co ramka m przy skoku 512",
                   f"difference = {num(v)}; are you comparing frames with the same center? At "
                   "hop 128, frame 4m is centered on the same sample as frame m at hop 512"))
    ok(1, tr("skok zmienia tylko gęstość ramek w czasie, nie ich widma",
             "the hop changes only how densely the frames lie in time, not their spectra"))


def task2(ola_sum):
    for N, hop, count in ((16, 8, 5), (1536, 512, 12), (1024, 341, 9), (8, 3, 4)):
        w = hann(N)
        got = np.asarray(call(2, ola_sum, "ola_sum", w, hop, count), dtype=float)
        want = _ola_ref(w, hop, count)
        if got.shape != want.shape:
            fail(2, tr(f"ola_sum(<okno {N}>; {hop}; {count}) ma {got.size} próbek, oczekiwano "
                       f"N + hop·(count − 1) = {want.size}",
                       f"ola_sum(<window {N}>, {hop}, {count}) has {got.size} samples, expected "
                       f"N + hop·(count − 1) = {want.size}"))
        if not np.allclose(got, want, atol=1e-12):
            fail(2, tr(f"ola_sum(<okno {N}>; {hop}; {count}) daje inną sumę niż oczekiwano",
                       f"ola_sum(<window {N}>, {hop}, {count}) gives a different sum than expected"))
    ok(2, tr("suma przesuniętych okien zgadza się", "the sum of the shifted windows is correct"))


def task3(wola):
    rng = np.random.default_rng(7)
    for n_fft, hop in ((64, 16), (64, 32), (256, 64), (48, 16)):
        Sm = rng.standard_normal((12, n_fft // 2 + 1)) + 1j * rng.standard_normal((12, n_fft // 2 + 1))
        Sm[:, 0] = Sm[:, 0].real
        if n_fft % 2 == 0:
            Sm[:, -1] = Sm[:, -1].real
        got = np.asarray(call(3, wola, "wola", Sm, n_fft, hop), dtype=float)
        want = S.istft(Sm, n_fft, hop, center=False)
        if got.shape != want.shape:
            fail(3, tr(f"dla n_fft = {n_fft}, hop = {hop} wynik ma {got.size} próbek, oczekiwano "
                       f"n_fft + hop·(M − 1) = {want.size}",
                       f"for n_fft = {n_fft}, hop = {hop} the result has {got.size} samples, "
                       f"expected n_fft + hop·(M − 1) = {want.size}"))
        if not np.allclose(got, want, atol=1e-9):
            k = int(np.argmax(np.abs(got - want)))
            fail(3, tr(f"dla n_fft = {n_fft}, hop = {hop} próbka {k} = {num(got[k])} się nie "
                       "zgadza; mnożysz ramki przez okno i dzielisz przez Σ w²?",
                       f"for n_fft = {n_fft}, hop = {hop} sample {k} = {num(got[k])} is wrong; "
                       "do you multiply the frames by the window and divide by Σ w²?"))
    ok(3, tr("WOLA zgadza się z funkcją istft", "WOLA agrees with the istft function"))


def gl_signal(sr=16000):
    """Sygnał zadania 4 (jak na rys. 7.3): akord z przemiataniem, 1 s."""
    return (generators.chord([220, 277.2, 330], 1.0, sr, amp=0.4)
            + 0.3 * generators.exp_sweep(200, 4000, 1.0, sr))


def task4(errors):
    name = tr("bledy", "errors")
    require(4, errors, name)
    if sorted(errors) != [10, 50, 200]:
        fail(4, tr(f"bledy powinny mieć klucze 10, 50, 200, mają {sorted(errors)}",
                   f"errors should have the keys 10, 50, 200, but has {sorted(errors)}"))
    x = gl_signal()
    M = np.abs(S.stft(x, 512, 128))
    for it in (10, 50, 200):
        y = S.griffin_lim(M, 512, 128, n_iter=it, length=len(x), rng=0)
        want = 20 * np.log10(np.linalg.norm(np.abs(S.stft(y, 512, 128)) - M) / np.linalg.norm(M))
        close(4, errors[it], want, 0.1, f"{name}[{it}]", "dB")
    ok(4, tr("błąd modułu maleje: szybko na początku, potem powoli",
             "the magnitude error falls: quickly at first, then slowly"))


def task5(wiener_gain):
    for xi in (0.01, 0.1, 1.0, 10.0, 100.0):
        close(5, call(5, wiener_gain, "wiener_gain", xi), xi / (1 + xi), 1e-12, f"wiener_gain({num(xi)})")
    ok(5, tr("ξ = 10: G ≈ 0,91; ξ = 0,1: tłumienie ponad 20 dB",
             "ξ = 10: G ≈ 0.91; ξ = 0.1: attenuation of over 20 dB"))


def denoise_signals(sr=16000):
    """Czysty i zaszumiony sygnał zadania 6 (jak na rys. 7.4)."""
    clean = np.concatenate([np.zeros(sr // 2), generators.chord([220, 330, 440], 1.5, sr, amp=0.4)])
    noisy = clean + 0.05 * np.random.default_rng(3).standard_normal(len(clean))
    return clean, noisy


def task6(snrs):
    require(6, snrs, "snr")
    noisy_k, sub_k = tr("zaszumiony", "noisy"), tr("odejmowanie", "subtraction")
    keys = [noisy_k, sub_k, "wiener"]
    if sorted(snrs) != sorted(keys):
        fail(6, tr(f"snr powinno mieć klucze {keys}, ma {sorted(snrs)}",
                   f"snr should have the keys {keys}, but has {sorted(snrs)}"))
    sr = 16000
    clean, noisy = denoise_signals(sr)
    want = {noisy_k: snr_db(clean, noisy),
            sub_k: snr_db(clean, denoise.spectral_subtraction(noisy, sr)),
            "wiener": snr_db(clean, denoise.wiener(noisy, sr))}
    for k in keys:
        close(6, snrs[k], want[k], 0.05, f"snr[{k!r}]", "dB")
    ok(6, tr("SNR: 9,1 dB → 18,5 dB (odejmowanie) → 25,7 dB (Wiener), jak na rys. 7.4",
             "SNR: 9.1 dB → 18.5 dB (subtraction) → 25.7 dB (Wiener), as in Figure 7.4"))
