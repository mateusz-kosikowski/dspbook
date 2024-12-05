"""Book algorithms checked against numpy / scipy reference implementations."""

import numpy as np
import pytest
import scipy.fft as sfft
import scipy.signal as ss
from scipy.linalg import solve_toeplitz

from dspbook.dsp import (adaptive, convolution, delay, denoise, dynamics, fft, fir,
                         generators, iir, lpc, mdct, mel, nonlinear, onset, pitch, pvoc,
                         quantization, resample, reverb, spectrum, stft, synth, windows)

SR = 48000
rng = np.random.default_rng(1234)


def tone(f, dur=1.0, sr=SR):
    return generators.sine(f, dur, sr)


# --- chapter 2 -----------------------------------------------------------

def test_quantization_snr_matches_theory():
    x = 0.999 * tone(997.0)
    for bits in (8, 12, 16):
        snr = quantization.snr_db(x, quantization.quantize(x, bits))
        assert abs(snr - quantization.theoretical_snr_db(bits)) < 1.0


def test_tpdf_dither_decorrelates_error():
    x = 0.3 * quantization.quant_step(8) * tone(100.0)  # below one LSB
    assert np.all(quantization.quantize(x, 8) == 0)       # vanishes without dither
    y = quantization.quantize(x, 8, "tpdf", rng=0)
    assert np.corrcoef(x, y)[0, 1] > 0.1                  # survives with dither


def test_noise_shaping_moves_noise_up():
    x = 0.5 * tone(500.0)
    y, _ = quantization.noise_shaped_quantize(x, 8)
    f, P = spectrum.welch_psd(y - x, SR, 1024)
    assert P[f < 2000].mean() < P[f > 16000].mean() / 10


# --- chapter 3 -----------------------------------------------------------

def test_convolutions_agree():
    x, h = rng.standard_normal(3000), rng.standard_normal(257)
    ref = np.convolve(x, h)
    assert np.allclose(convolution.convolve_direct(x, h), ref)
    assert np.allclose(convolution.fft_convolve(x, h), ref)
    assert np.allclose(convolution.overlap_add(x, h, 500), ref)


def test_partitioned_convolver_is_exact():
    x, h = rng.standard_normal(128 * 30), rng.standard_normal(1000)
    pc = convolution.PartitionedConvolver(h, 128)
    y = np.concatenate([pc.process_block(x[i:i + 128]) for i in range(0, len(x), 128)])
    assert np.allclose(y, np.convolve(x, h)[:len(x)])


def test_exp_sweep_deconvolution_gives_impulse():
    s = generators.exp_sweep(20.0, 20000.0, 2.0, SR)
    inv = generators.exp_sweep_inverse(20.0, 20000.0, 2.0, SR)
    ir = convolution.fft_convolve(s, inv)
    peak = int(np.argmax(np.abs(ir)))
    assert abs(peak - (len(s) - 1)) <= 2
    # Flat (0 dB) response across the swept band.
    h = ir[peak - 2048:peak + 2048]
    f = np.fft.rfftfreq(len(h), 1 / SR)
    H = 20 * np.log10(np.abs(np.fft.rfft(np.roll(h, -2048))))
    band = (f > 100) & (f < 10000)
    assert np.max(np.abs(H[band])) < 0.5


def test_pink_noise_slope():
    f, P = spectrum.welch_psd(generators.pink_noise(10.0, SR, rng=0), SR, 4096)
    band = lambda lo: P[(f >= lo) & (f < 2 * lo)].mean()
    # 1/f: each octave has half the power density -> about -3 dB per octave.
    assert 10 * np.log10(band(1000) / band(2000)) == pytest.approx(3.0, abs=0.5)


def test_note_to_hz():
    assert generators.note_to_hz("A4") == pytest.approx(440.0)
    assert generators.note_to_hz("C4") == pytest.approx(261.6256, rel=1e-5)


# --- chapter 5–6 ---------------------------------------------------------

@pytest.mark.parametrize("N", [1, 2, 8, 256])
def test_fft_variants(N):
    x = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    ref = np.fft.fft(x)
    assert np.allclose(fft.dft(x), ref)
    assert np.allclose(fft.fft_radix2(x), ref)
    assert np.allclose(fft.fft_iterative(x), ref)
    assert np.allclose(fft.ifft_radix2(ref), x)
    assert np.allclose(fft.idft(ref), x)


def test_fft_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        fft.fft_radix2(np.ones(12))


@pytest.mark.parametrize("name", ["hann", "hamming", "blackman"])
@pytest.mark.parametrize("periodic", [True, False])
def test_windows_match_scipy(name, periodic):
    ours = windows.get_window(name, 64, periodic)
    assert np.allclose(ours, ss.get_window(name, 64, fftbins=periodic))


def test_kaiser_matches_scipy():
    assert np.allclose(windows.kaiser(51, 6.0), ss.windows.kaiser(51, 6.0))


def test_enbw_hann_is_1_5_bins():
    assert windows.enbw_bins(windows.hann(4096)) == pytest.approx(1.5, rel=1e-3)


def test_amplitude_spectrum_reads_amplitude():
    f, mag = spectrum.amplitude_spectrum(0.25 * tone(1000.0), SR)
    assert f[np.argmax(mag)] == pytest.approx(1000.0)
    assert mag.max() == pytest.approx(0.25, rel=1e-3)


def test_welch_matches_scipy():
    x = rng.standard_normal(20000)
    f, P = spectrum.welch_psd(x, SR, 512)
    f2, P2 = ss.welch(x, SR, nperseg=512, detrend=False)
    assert np.allclose(P, P2)


# --- chapter 7–8 ---------------------------------------------------------

@pytest.mark.parametrize("n_fft,hop", [(512, 128), (1024, 256), (2048, 1024)])
def test_stft_perfect_reconstruction(n_fft, hop):
    x = rng.standard_normal(10000)
    y = stft.istft(stft.stft(x, n_fft, hop), n_fft, hop, length=len(x))
    assert np.allclose(x, y)


def test_griffin_lim_recovers_magnitude():
    x = tone(440.0, 0.5) + 0.5 * tone(1320.0, 0.5)
    mag = np.abs(stft.stft(x, 1024, 256))
    def err(n_iter):
        y = stft.griffin_lim(mag, 1024, 256, n_iter=n_iter, length=len(x), rng=0)
        return np.linalg.norm(np.abs(stft.stft(y, 1024, 256)) - mag) / np.linalg.norm(mag)

    assert err(60) < 0.5 * err(0)
    assert err(60) < 0.2


def test_dct_matches_scipy():
    x = rng.standard_normal((5, 40))
    assert np.allclose(mel.dct_ii(x), sfft.dct(x, norm="ortho"))


def test_mel_filterbank_shape_and_coverage():
    fb = mel.mel_filterbank(40, 2048, SR, norm=None)
    assert fb.shape == (40, 1025)
    assert fb.max() == pytest.approx(1.0, abs=0.05)
    assert np.all(fb.sum(axis=1) > 0)


def test_chroma_finds_a():
    C = mel.chroma(generators.sine(220.0, 1.0, SR), SR)
    assert int(np.argmax(C.mean(axis=0))) == generators.NOTE_NAMES.index("A")


# --- chapter 9–10 --------------------------------------------------------

def test_fir_lowpass_matches_firwin():
    assert np.allclose(fir.sinc_lowpass(101, 1000, 8000), ss.firwin(101, 1000, fs=8000))


def test_fir_highpass_close_to_firwin():
    # firwin rescales to exactly 1 at Nyquist; spectral inversion gives 1 - H_LP(π).
    h = fir.sinc_highpass(101, 1000, 8000)
    assert np.allclose(h, ss.firwin(101, 1000, fs=8000, pass_zero=False), atol=1e-3)
    assert abs(np.sum(h * (-1.0) ** np.arange(101))) == pytest.approx(1.0, abs=1e-3)


def test_kaiser_order_matches_scipy():
    n, beta = fir.kaiser_order(60, 200, 8000)
    n2, beta2 = ss.kaiserord(60, 200 / 4000)
    assert n == n2 and beta == pytest.approx(beta2)


def test_fir_filter_matches_lfilter():
    x, h = rng.standard_normal(2000), fir.sinc_lowpass(31, 3000, SR)
    assert np.allclose(fir.fir_filter(x, h), ss.lfilter(h, 1, x))


def test_bandpass_unity_gain_at_centre():
    h = fir.sinc_bandpass(201, 1000, 3000, SR)
    f, H = ss.freqz(h, worN=[2000.0], fs=SR)
    assert np.abs(H[0]) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("kind", iir.BIQUAD_KINDS)
def test_biquad_forms_agree(kind):
    b, a = iir.rbj_biquad(kind, 1500.0, SR, q=1.2, gain_db=6.0)
    x = rng.standard_normal(1500)
    ref = ss.lfilter(b, a, x)
    y, _ = iir.biquad_tdf2(x, b, a)
    assert np.allclose(y, ref)
    assert np.allclose(iir.difference_equation(x[:300], b, a), ref[:300])


def test_biquad_peak_gain():
    b, a = iir.rbj_biquad("peak", 1000.0, SR, q=1.0, gain_db=6.0)
    _, H = ss.freqz(b, a, worN=[1000.0], fs=SR)
    assert 20 * np.log10(abs(H[0])) == pytest.approx(6.0, abs=1e-6)


@pytest.mark.parametrize("kind,shelf_at", [("lowshelf", 20.0), ("highshelf", 20000.0)])
def test_shelf_gain(kind, shelf_at):
    b, a = iir.rbj_biquad(kind, 1000.0, SR, gain_db=-9.0)
    _, H = ss.freqz(b, a, worN=[shelf_at], fs=SR)
    assert 20 * np.log10(abs(H[0])) == pytest.approx(-9.0, abs=0.2)


@pytest.mark.parametrize("order", [1, 2, 4, 7])
@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
def test_butterworth_matches_scipy(order, kind):
    b, a = iir.butterworth(order, 1000.0, SR, kind)
    b2, a2 = ss.butter(order, 1000.0, kind, fs=SR)
    assert np.allclose(b, b2) and np.allclose(a, a2)
    x = rng.standard_normal(3000)
    assert np.allclose(iir.sos_filter(x, iir.butterworth_sos(order, 1000.0, SR, kind)),
                       ss.lfilter(b2, a2, x))


def test_filter_stream_is_block_invariant():
    b, a = ss.butter(4, 2000, fs=SR)
    x = rng.standard_normal(5000)
    st = iir.FilterStream(b, a)
    y = np.concatenate([st.process(x[i:i + 333]) for i in range(0, len(x), 333)])
    assert np.allclose(y, ss.lfilter(b, a, x))


def test_stability_check():
    assert iir.is_stable([1.0, -0.5])
    assert not iir.is_stable([1.0, -1.5])


# --- chapter 12 ----------------------------------------------------------

@pytest.mark.parametrize("algo", ["lms", "nlms", "rls"])
def test_adaptive_system_identification(algo):
    h = np.array([0.5, -0.3, 0.2, 0.1])
    x = rng.standard_normal(8000)
    d = ss.lfilter(h, 1, x)
    if algo == "lms":
        _, e, w = adaptive.lms(x, d, 4, mu=0.01)
    elif algo == "nlms":
        _, e, w = adaptive.nlms(x, d, 4)
    else:
        _, e, w = adaptive.rls(x, d, 4)
    assert np.allclose(w, h, atol=1e-3)


# --- chapter 13–14 -------------------------------------------------------

def test_feedback_delay_matches_comb_and_allpass():
    x = rng.standard_normal(4000)
    D, g = 37, 0.7
    w = delay.FeedbackDelay(D, g).process(x)
    assert np.allclose(x + g * w, delay.feedback_comb(x, D, g))
    w = delay.FeedbackDelay(D, g).process(x)
    assert np.allclose(-g * (x + g * w) + w, delay.schroeder_allpass(x, D, g))


def test_delay_line_fractional_read():
    line = delay.DelayLine(10)
    for v in range(10):
        line.write(float(v))
    assert line.read(1) == 9.0
    assert line.read(2.5) == pytest.approx(7.5)


def test_allpass_is_allpass():
    x = np.zeros(1 << 15)
    x[0] = 1.0
    H = np.fft.rfft(delay.schroeder_allpass(x, 113, 0.7))
    assert np.allclose(np.abs(H), 1.0, atol=1e-3)


def _decay_time(ir, sr):
    """RT60 from the Schroeder backward integral, fitted between -5 and -25 dB."""
    edc = np.cumsum(ir[::-1] ** 2)[::-1]
    edc_db = 10 * np.log10(edc / edc[0])
    t5 = np.argmax(edc_db < -5)
    t25 = np.argmax(edc_db < -25)
    return 3 * (t25 - t5) / sr


@pytest.mark.parametrize("rt60", [0.5, 1.5])
def test_fdn_rt60(rt60):
    x = np.zeros(int(3 * rt60 * SR))
    x[0] = 1.0
    ir = reverb.FDN(SR, rt60=rt60, damping=0.0).process(x)
    assert _decay_time(ir, SR) == pytest.approx(rt60, rel=0.15)


def test_fdn_block_invariance():
    x = rng.standard_normal(20000)
    a = reverb.FDN(SR).process(x)
    f = reverb.FDN(SR)
    b = np.concatenate([f.process(x[i:i + 100]) for i in range(0, len(x), 100)])
    assert np.allclose(a, b)


# --- chapter 15–16 -------------------------------------------------------

def test_compressor_static_curve():
    lv = np.array([-40.0, -20.0, 0.0])
    g = dynamics.compressor_gain(lv, -20.0, 4.0, 0.0)
    assert np.allclose(g, [0.0, 0.0, -15.0])


def test_compressor_soft_knee_is_continuous():
    lv = np.linspace(-40, 0, 4001)
    out = lv + dynamics.compressor_gain(lv, -20.0, 4.0, 10.0)
    assert np.max(np.abs(np.diff(out))) < 0.02


def test_oversampling_reduces_aliasing():
    x = 0.9 * tone(5000.0, 0.5)
    shape = lambda v: nonlinear.hard_clip(4 * v)
    naive = shape(x)
    over = nonlinear.oversampled(shape, x, 8)
    f, A = spectrum.amplitude_spectrum(naive, SR)
    _, B = spectrum.amplitude_spectrum(over, SR)
    # Harmonics of 5 kHz land on multiples of 5 kHz; everything else is aliasing.
    alias = np.abs(((f + 2500) % 5000) - 2500) > 200
    assert B[alias].sum() < 0.2 * A[alias].sum()


def test_oversampler_stream_latency():
    os_ = nonlinear.Oversampler(4)
    x = rng.standard_normal(4000) * 0.1
    y = np.concatenate([os_.process(x[i:i + 256], lambda v: v) for i in range(0, len(x), 256)])
    L = os_.latency()
    assert np.corrcoef(x[: len(x) - L], y[L:])[0, 1] > 0.85


# --- chapter 17 ----------------------------------------------------------

@pytest.mark.parametrize("sr_in,sr_out", [(44100, 48000), (48000, 44100), (48000, 16000), (16000, 48000)])
def test_resample_sine(sr_in, sr_out):
    x = generators.sine(1000.0, 0.2, sr_in)
    y = resample.resample(x, sr_in, sr_out)
    ref = generators.sine(1000.0, len(y) / sr_out, sr_out)
    assert len(y) == pytest.approx(len(x) * sr_out / sr_in, abs=1)
    assert np.max(np.abs(y[100:-100] - ref[100:-100])) < 1e-3


def test_polyphase_equals_upsample_then_filter():
    x, h = rng.standard_normal(500), fir.sinc_lowpass(63, 0.2, 1.0)
    ref = ss.lfilter(h, 1, resample.upsample_zeros(x, 3))
    assert np.allclose(resample.polyphase_interpolate(x, 3, h), ref)


def test_time_stretch_length_and_pitch():
    x = tone(440.0, 2.0)
    y = pvoc.time_stretch(x, 0.5)
    assert len(y) == 2 * len(x)
    f, mag = spectrum.amplitude_spectrum(y[SR:2 * SR], SR)
    assert f[np.argmax(mag)] == pytest.approx(440.0, abs=2)


def test_pitch_shift_octave():
    x = tone(220.0, 1.5)
    y = pvoc.pitch_shift(x, 12)
    f, mag = spectrum.amplitude_spectrum(y[SR // 4:SR], SR)
    assert f[np.argmax(mag)] == pytest.approx(440.0, abs=3)


# --- chapter 18 ----------------------------------------------------------

def test_polyblep_reduces_aliasing():
    f0, n = 2637.0, SR                     # high note: lots of aliasing
    naive = synth.saw_naive(synth.phase_ramp(f0, SR, n))
    blep = synth.saw_polyblep(f0, SR, n)
    f, A = spectrum.amplitude_spectrum(naive, SR, "blackman")
    _, B = spectrum.amplitude_spectrum(blep, SR, "blackman")
    k = f / f0
    alias = (np.abs(k - np.round(k)) > 0.05) & (f > 100)
    assert B[alias].sum() < 0.5 * A[alias].sum()


@pytest.mark.parametrize("freq,sr", [(110.0, 48000), (220.0, 48000), (880.0, 48000),
                                     (1760.0, 48000), (2637.0, 44100)])
def test_karplus_strong_is_in_tune(freq, sr):
    """The averaging filter adds half a sample; the allpass tunes the rest."""
    y = synth.karplus_strong(freq, sr, sr, rng=0)
    f0, _ = pitch.yin(y[3000:7096], sr, fmax=4000)
    assert abs(1200 * np.log2(f0 / freq)) < 3.0          # cents


def test_adsr_shape():
    env = synth.adsr(SR, SR, attack=0.1, decay=0.1, sustain=0.5, release=0.2, note_off=0.6)
    assert env[0] == 0.0
    assert env[int(0.1 * SR)] == pytest.approx(1.0, abs=1e-3)
    assert env[int(0.4 * SR)] == pytest.approx(0.5)
    assert env[-1] == pytest.approx(0.0, abs=1e-3)


# --- chapter 19 ----------------------------------------------------------

@pytest.mark.parametrize("f0", [82.4, 220.0, 659.3])
def test_yin_and_autocorr(f0):
    x = synth.saw_polyblep(f0, SR, 4096)
    assert pitch.yin(x, SR)[0] == pytest.approx(f0, rel=0.005)
    assert pitch.pitch_autocorr(x, SR) == pytest.approx(f0, rel=0.01)


def test_yin_difference_matches_definition():
    x = rng.standard_normal(600)
    W = 300
    d = pitch.yin_difference(x, W)
    ref = [np.sum((x[:W] - x[t:t + W]) ** 2) for t in range(len(d))]
    assert np.allclose(d, ref)


def test_levinson_matches_toeplitz_solve():
    x = rng.standard_normal(2000)
    r = lpc.autocorrelation(x, 12)
    a, _, _ = lpc.levinson_durbin(r, 12)
    assert np.allclose(a[1:], -solve_toeplitz(r[:12], r[1:13]))


def test_formants_of_synthetic_vowel():
    # Two resonances at 700 and 1200 Hz excited by a 100 Hz pulse train.
    sr = 16000
    a = np.array([1.0])
    for fc, bw in ((700, 80), (1200, 90)):
        r = np.exp(-np.pi * bw / sr)
        a = np.convolve(a, [1, -2 * r * np.cos(2 * np.pi * fc / sr), r * r])
    e = np.zeros(sr // 2)
    e[::sr // 100] = 1.0
    x = ss.lfilter([1.0], a, e)
    A, _ = lpc.lpc(x[1000:1480], 10)
    f, _ = lpc.formants(A, sr)
    assert f[:2] == pytest.approx([700, 1200], abs=40)


def test_onsets_and_tempo():
    sr = 22050
    x = np.zeros(4 * sr)
    clicks = np.arange(0, 4, 0.5)          # 120 BPM
    for t in clicks:
        s = int(t * sr)
        x[s:s + 200] += rng.standard_normal(200) * np.exp(-np.arange(200) / 40)
    found = onset.onsets(x, sr)
    assert len(found) == len(clicks)
    assert np.allclose(found, clicks, atol=0.03)
    assert onset.tempo(x, sr) == pytest.approx(120.0, rel=0.03)


# --- chapter 20–21 -------------------------------------------------------

@pytest.mark.parametrize("method", ["spectral_subtraction", "wiener"])
def test_denoise_improves_snr(method):
    clean = np.concatenate([np.zeros(SR // 2), 0.3 * tone(440.0, 1.5)])
    noisy = clean + 0.05 * np.random.default_rng(3).standard_normal(len(clean))
    out = getattr(denoise, method)(noisy, SR)
    assert quantization.snr_db(clean, out) > quantization.snr_db(clean, noisy) + 6


def test_mdct_perfect_reconstruction():
    x = rng.standard_normal(3000)
    C = mdct.mdct_analysis(x, 128)
    assert np.allclose(mdct.mdct_synthesis(C, 128, len(x)), x)


def test_mdct_critical_sampling():
    C = mdct.mdct_analysis(np.zeros(1024), 64)
    assert C.size <= 1024 + 2 * 64
