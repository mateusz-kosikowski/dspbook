"""Regression tests for the findings of the code review (algorithms)."""

import warnings

import numpy as np
import pytest
import scipy.signal as ss

from dspbook.dsp import (adaptive, convolution, delay, dynamics, fir, generators, iir, lpc,
                         mel, nonlinear, onset, pitch, quantization, response, spectrum, synth)

SR = 48000


def sine(f, dur=0.1, sr=SR, amp=1.0):
    return generators.sine(f, dur, sr, amp)


# --- quantization -------------------------------------------------------

def test_noise_shaping_does_not_wind_up_after_clipping():
    x = np.concatenate([np.full(4800, 0.999), np.zeros(400)])
    y, _ = quantization.noise_shaped_quantize(x, 8)
    assert np.max(np.abs(y[4800 + 2:])) <= quantization.quant_step(8)


def test_noise_shaping_error_bounded_on_limited_signal():
    x = np.clip(1.5 * sine(50.0, 0.2), -0.999, 0.999)
    y, _ = quantization.noise_shaped_quantize(x, 8)
    # First-order shaping: |error| <= 2 quantization steps (plus the clip at +1).
    assert np.max(np.abs(y - x)) <= 2 * quantization.quant_step(8) + 1e-12


def test_noise_shaping_blocks_equal_whole():
    x = 0.7 * sine(440.0, 0.05)
    whole, _ = quantization.noise_shaped_quantize(x, 6)
    parts, state = [], None
    for i in range(0, len(x), 97):
        y, state = quantization.noise_shaped_quantize(x[i:i + 97], 6, state=state)
        parts.append(y)
    assert np.array_equal(np.concatenate(parts), whole)


def test_unknown_dither_raises():
    with pytest.raises(ValueError):
        quantization.quantize(np.zeros(4), 8, "TPDF")


@pytest.mark.parametrize("kind", ["rpdf", "tpdf"])
def test_dither_is_block_size_invariant(kind):
    x = 0.3 * sine(440.0, 0.05)
    whole = quantization.quantize(x, 8, kind, np.random.default_rng(1))
    rng = np.random.default_rng(1)
    parts = np.concatenate([quantization.quantize(x[i:i + 100], 8, kind, rng)
                            for i in range(0, len(x), 100)])
    assert np.array_equal(whole, parts)


def test_tpdf_amplitude_range():
    d = quantization.dither_noise(100000, 8, "tpdf", np.random.default_rng(0))
    q = quantization.quant_step(8)
    assert np.max(np.abs(d)) <= q and np.max(np.abs(d)) > 0.9 * q


# --- pitch, onsets --------------------------------------------------------

@pytest.mark.parametrize("f0", [50.5, 55.0, 70.0, 82.4, 107.0, 440.0, 990.0])
@pytest.mark.parametrize("n", [2048, 4096])
def test_autocorr_pitch_low_notes(f0, n):
    x = np.sin(2 * np.pi * f0 * np.arange(n) / SR)
    f = pitch.pitch_autocorr(x, SR)
    periods = n * f0 / SR
    # The biased autocorrelation tilts long lags: < 1% error needs >= 3 periods.
    assert f == pytest.approx(f0, rel=0.01 if periods >= 3 else 0.02)


@pytest.mark.parametrize("fn", [pitch.pitch_autocorr, lambda x, sr: pitch.yin(x, sr)[0]])
def test_pitch_of_silence_is_nan(fn):
    assert np.isnan(fn(np.zeros(2048), SR))


def test_track_pitch_silence_unvoiced():
    _, f0 = pitch.track_pitch(np.zeros(SR // 2), SR)
    assert np.all(np.isnan(f0))


def test_pitch_never_exceeds_fmax():
    x = np.random.default_rng(0).standard_normal(2048)
    for fmax in (700.0, 999.0, 1000.0):
        f, _ = pitch.yin(x, SR, fmax=fmax)
        assert np.isnan(f) or f <= fmax * 1.02     # parabolic refinement may move < 1 lag


def test_tempo_of_silence_is_nan():
    assert np.isnan(onset.tempo(np.zeros(2 * SR), SR))


def test_tempo_within_requested_range():
    sr = 22050
    x = np.zeros(4 * sr)
    x[::int(sr * 0.29)] = 1.0                       # ~207 BPM clicks
    bpm = onset.tempo(x, sr, bpm_range=(60, 200))
    assert np.isnan(bpm) or 60 <= bpm <= 200


def test_tempo_too_short_signal():
    assert np.isnan(onset.tempo(np.ones(300) * np.r_[1, np.zeros(299)], 22050))


def test_onset_bias_is_as_documented():
    sr = 22050
    x = np.zeros(3 * sr)
    clicks = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    for t in clicks:
        x[int(t * sr)] = 1.0
    for n_fft in (512, 1024):
        found = onset.onsets(x, sr, n_fft=n_fft)
        assert len(found) == len(clicks)
        bias = np.mean(found - clicks)
        assert -0.5 * n_fft / sr <= bias <= 0.05 * n_fft / sr


# --- adaptive -------------------------------------------------------------

def test_rls_survives_long_silence():
    rng = np.random.default_rng(0)
    h = np.array([0.5, -0.3])
    x = np.concatenate([np.zeros(80000), rng.standard_normal(2000)])
    d = ss.lfilter(h, 1, x)
    _, e, w = adaptive.rls(x, d, 2, lam=0.99)
    assert np.all(np.isfinite(w)) and np.allclose(w, h, atol=1e-3)


@pytest.mark.parametrize("lam", [0.99, 0.95])
def test_rls_stays_converged_with_short_memory(lam):
    # Without symmetrizing P, rounding errors broke its positive definiteness
    # after ~3000 samples at lam = 0.99 and the error rose from -60 to -9 dB.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(12000)
    h = 0.5 * rng.standard_normal(16)
    d = ss.lfilter(h, 1, x) + 1e-3 * rng.standard_normal(len(x))
    _, e, _ = adaptive.rls(x, d, 16, lam=lam)
    worst = max(np.mean(e[i:i + 1000] ** 2) for i in range(2000, len(x), 1000))
    assert 10 * np.log10(worst) < -50


# --- filters --------------------------------------------------------------

@pytest.mark.parametrize("f0", [0.0, -10.0, 24000.0, 30000.0])
def test_biquad_rejects_frequency_outside_nyquist(f0):
    with pytest.raises(ValueError):
        iir.rbj_biquad("lowpass", f0, SR)


def test_biquad_rejects_nonpositive_q():
    with pytest.raises(ValueError):
        iir.rbj_biquad("peak", 1000.0, SR, q=0.0)


@pytest.mark.parametrize("fn", [iir.butterworth, iir.butterworth_sos])
def test_butterworth_rejects_bad_kind_and_frequency(fn):
    with pytest.raises(ValueError):
        fn(4, 1000.0, SR, "lowpas")
    with pytest.raises(ValueError):
        fn(4, 30000.0, SR)


def test_biquad_tdf2_normalizes_a0():
    b, a = np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])
    y, _ = iir.biquad_tdf2(np.ones(5), b, a)
    assert np.allclose(y, 0.5)


def test_fir_filter_with_filter_longer_than_block():
    x, h = np.random.default_rng(0).standard_normal(5), np.arange(1.0, 12.0)
    assert np.allclose(fir.fir_filter(x, h), ss.lfilter(h, 1, x))


def test_filter_stream_update_keeps_state():
    b, a = ss.butter(2, 1000, fs=SR)
    st = iir.FilterStream(b, a)
    st.process(np.ones(100))
    zi = st.zi.copy()
    st.update(b, a)
    assert np.array_equal(st.zi, zi)


def test_filter_stream_flushes_denormals():
    b, a = ss.butter(2, 50, fs=SR)
    st = iir.FilterStream(b, a)
    st.process(np.r_[1.0, np.zeros(SR * 5)])
    assert np.all((st.zi == 0) | (np.abs(st.zi) >= 1e-30))


# --- response -------------------------------------------------------------

def test_group_delay_of_linear_phase_fir_is_constant():
    h = fir.sinc_lowpass(31, 4000, SR)
    f, gd = response.group_delay(h, n=1024, sr=SR)
    _, gd_ref = ss.group_delay((h, [1.0]), w=1024, fs=SR)
    ok = np.isfinite(gd) & (np.abs(gd_ref - 15) < 1e-6)
    assert ok.sum() > 1000
    assert np.allclose(gd[ok], 15.0, atol=1e-6)


def test_group_delay_of_iir_matches_scipy():
    b, a = ss.butter(4, 2000, fs=SR)
    f, gd = response.group_delay(b, a, 512, SR)
    _, ref = ss.group_delay((b, a), w=512, fs=SR)
    # Near the 4-fold zero at Nyquist both formulas are ill-conditioned.
    ok = f < 0.45 * SR
    assert np.allclose(gd[ok], ref[ok], atol=1e-6)


def test_zeros_poles_include_origin():
    z, p = response.zeros_poles([1.0], [1.0, -0.5])
    assert np.allclose(z, [0.0]) and np.allclose(p, [0.5])
    z, p = response.zeros_poles([1.0, 2.0, 1.0])
    assert np.allclose(z, [-1.0, -1.0]) and np.allclose(p, [0.0, 0.0])


# --- spectrum -------------------------------------------------------------

def test_amplitude_spectrum_refuses_truncation():
    with pytest.raises(ValueError):
        spectrum.amplitude_spectrum(np.ones(1000), SR, n_fft=512)


def test_amplitude_spectrum_with_zero_padding_keeps_amplitude():
    f, mag = spectrum.amplitude_spectrum(0.25 * sine(1000.0, 0.1), SR, n_fft=16384)
    assert mag.max() == pytest.approx(0.25, rel=0.01)      # scalloping between bins


def test_welch_short_signal_raises():
    with pytest.raises(ValueError):
        spectrum.welch_psd(np.ones(100), SR, n_fft=1024)


def test_mel_filterbank_warns_on_empty_filters():
    with pytest.warns(UserWarning):
        mel.mel_filterbank(128, 512, 16000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mel.mel_filterbank(40, 2048, SR)


# --- generators, synthesis ------------------------------------------------

def test_pink_noise_has_no_dc():
    means = [generators.pink_noise(0.5, SR, 1.0, seed).mean() for seed in range(20)]
    assert np.max(np.abs(means)) < 1e-12


def test_square_naive_is_exact():
    x = generators.square_naive(1100.0, 0.5, SR, amp=0.5)
    assert set(np.unique(x)) == {-0.5, 0.5}
    assert abs(np.mean(x)) < 0.01                # 50% duty cycle


def test_adsr_zero_release_has_no_nan():
    env = synth.adsr(SR, SR, release=0.0, note_off=0.5)
    assert np.all(np.isfinite(env)) and env[-1] == 0.0


def test_adsr_release_longer_than_note_still_sounds():
    env = synth.adsr(4800, SR, release=0.2)
    assert env.max() > 0.5


def test_adsr_zero_attack_starts_immediately():
    env = synth.adsr(100, SR, attack=0.0, decay=0.0, sustain=0.5, release=0.001)
    assert env[1] >= 0.5


def test_karplus_strong_rejects_too_high_frequency():
    with pytest.raises(ValueError):
        synth.karplus_strong(SR / 2.5, SR, 1000)


# --- LPC ------------------------------------------------------------------

def test_lpc_of_silence_is_finite():
    a, err = lpc.lpc(np.zeros(480), 10)
    assert np.all(np.isfinite(a)) and a[0] == 1.0 and err == 0.0
    f, bw = lpc.formants(a, SR)
    assert len(f) == 0


def test_levinson_stops_on_perfect_prediction():
    x = np.sin(2 * np.pi * 0.05 * np.arange(1000))
    a, err, k = lpc.levinson_durbin(lpc.autocorrelation(x, 6), 6)
    assert np.all(np.isfinite(a))


# --- delays and nonlinearities -------------------------------------------

@pytest.mark.parametrize("fn", [lambda: delay.feedback_comb(np.ones(4), 0, 0.5),
                                lambda: delay.schroeder_allpass(np.ones(4), 0, 0.5),
                                lambda: delay.echo(np.ones(4), SR, 0.0)])
def test_zero_delay_loop_is_rejected(fn):
    with pytest.raises(ValueError):
        fn()


def test_echo_crossfade_and_positive_feedback():
    x = np.r_[1.0, np.zeros(9)]
    y = delay.echo(x, 10, 0.2, feedback=0.5, mix=1.0)
    assert np.allclose(y[[2, 4, 6]], [1.0, 0.5, 0.25])
    assert np.allclose(delay.echo(x, 10, 0.2, mix=0.0), x)


def test_feedback_delay_resize_keeps_recent_samples():
    fd = delay.FeedbackDelay(8, 0.0)
    fd.process(np.arange(1.0, 9.0))               # buffer now holds 1..8
    fd.resize(4)
    assert np.array_equal(fd.process(np.zeros(4)), [5.0, 6.0, 7.0, 8.0])
    fd.resize(6)
    assert np.array_equal(fd.process(np.zeros(6)), [0, 0, 0, 0, 0, 0])


def test_asymmetric_is_block_invariant_and_bounded():
    x = np.concatenate([0.1 * sine(100.0, 0.05), sine(100.0, 0.05)])
    whole = nonlinear.asymmetric(x, 3.0, 0.2)
    parts = np.concatenate([nonlinear.asymmetric(x[i:i + 64], 3.0, 0.2)
                            for i in range(0, len(x), 64)])
    assert np.allclose(whole, parts)
    assert np.max(np.abs(nonlinear.asymmetric(np.linspace(-1, 1, 101), 3.0, 0.2))) \
        == pytest.approx(1.0)


def test_tanh_drive_zero_is_identity():
    x = np.linspace(-1, 1, 11)
    assert np.allclose(nonlinear.soft_clip_tanh(x, 0.0), x)


def test_block_fir_matches_convolution():
    x, h = np.random.default_rng(1).standard_normal(1000), np.random.default_rng(2).standard_normal(31)
    bf = convolution.BlockFIR(h)
    y = np.concatenate([bf.process(x[i:i + 37]) for i in range(0, len(x), 37)])
    assert np.allclose(y, np.convolve(x, h)[:len(x)])
    one = convolution.BlockFIR([2.0])
    assert np.allclose(one.process(np.ones(3)), 2.0)


# --- dynamics -------------------------------------------------------------

@pytest.mark.parametrize("block", [1, 64, 1000])
def test_lookahead_limiter_never_exceeds_ceiling(block):
    rng = np.random.default_rng(3)
    x = rng.standard_normal(20000) * np.repeat(rng.uniform(0.01, 3.0, 20), 1000)
    x[::997] = 4.0                                     # isolated spikes
    lim = dynamics.LookaheadLimiter(SR, -3.0, 5.0, 50.0)
    y = np.concatenate([lim.process(x[i:i + block]) for i in range(0, len(x), block)])
    assert np.max(np.abs(y)) <= 10 ** (-3 / 20) * (1 + 1e-12)


def test_lookahead_limiter_empty_input():
    lim = dynamics.LookaheadLimiter(SR)
    assert lim.process(np.zeros(0)).shape == (0,)
    assert lim.process(np.zeros((0, 2))).shape == (0, 2)


def test_lookahead_limiter_is_transparent_below_ceiling():
    x = 0.1 * sine(440.0, 0.1)
    lim = dynamics.LookaheadLimiter(SR, -1.0, 2.0)
    y = lim.process(x)
    assert np.allclose(y[lim.L:], x[:-lim.L])


def test_lookahead_limiter_block_invariant_and_linked():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((5000, 2)) * [2.0, 0.1]
    a = dynamics.LookaheadLimiter(SR, -6.0).process(x)
    lim = dynamics.LookaheadLimiter(SR, -6.0)
    b = np.concatenate([lim.process(x[i:i + 77]) for i in range(0, len(x), 77)])
    assert np.allclose(a, b)
    ratio = a[300:, 1] / np.where(np.abs(x[:-240, 1]) > 1e-9, x[:-240, 1], 1)[60:]
    assert np.all(ratio <= 1 + 1e-9)               # quiet channel follows the loud one's gain


# --- fixes from the review of the first full draft -------------------------

@pytest.mark.parametrize("n_fft,hop", [(1024, 512), (1024, 341), (1024, 256)])
def test_istft_reconstructs_every_length(n_fft, hop):
    from dspbook.dsp import stft
    rng = np.random.default_rng(0)
    for L in range(4800, 4800 + hop):
        x = rng.standard_normal(L)
        y = stft.istft(stft.stft(x, n_fft, hop), n_fft, hop, length=L)
        assert np.max(np.abs(y - x)) < 1e-9, L


def test_istft_without_length_returns_whole_hops():
    from dspbook.dsp import stft
    x = np.random.default_rng(1).standard_normal(48101)
    y = stft.istft(stft.stft(x, 1024, 512), 1024, 512)
    assert len(y) == 512 * (48101 // 512)
    assert np.allclose(y, x[:len(y)])


def test_phaser_rate_change_does_not_jump():
    from dspbook.dsp.delay import Phaser
    p = Phaser(SR, rate=0.5)
    p.process(np.zeros(30000))
    before = p.coefficients(1)[0]
    p.rate = 3.0
    after = p.coefficients(1)[0]
    assert abs(after - before) < 1e-3


def test_block_fir_empty_block():
    bf = convolution.BlockFIR(np.ones(5) / 5)
    assert bf.process(np.zeros(0)).shape == (0,)
    assert len(bf.process(np.ones(3))) == 3


def test_interleave_frames():
    from dspbook.dsp import pcm
    frames = np.column_stack([[1, 2, 3], [10, 20, 30]])
    assert list(pcm.interleave(frames)) == [1, 10, 2, 20, 3, 30]


# --- denormals in decaying states (ch. 11, checklist) -------------------

def _no_tiny(v):
    """0 or a normal number well above the denormal range."""
    return v == 0.0 or abs(v) > 1e-30


def test_svf_state_never_denormal():
    from dspbook.dsp.svf import SVF
    f = SVF(SR)
    x = np.zeros(256)
    x[0] = 1.0
    f.process(x, 2000.0)
    for _ in range(60):
        f.process(np.zeros(256), 2000.0)
        assert _no_tiny(f.ic1) and _no_tiny(f.ic2)
    assert f.ic1 == 0.0 and f.ic2 == 0.0


@pytest.mark.parametrize("name, state", [("compressor", "g_state"), ("gate", "power_state"),
                                         ("gate", "g_state")])
def test_dynamics_states_never_denormal(name, state):
    from dspbook import create
    kw = {"release_ms": 1.0} if name == "compressor" else {"detector_ms": 0.2}
    p = create(name, SR, **kw)
    p.process(0.9 * np.ones((256, 2)))
    for _ in range(400):
        p.process(np.zeros((256, 2)))
        v = np.ravel(getattr(p, state))[0]
        assert _no_tiny(v)


def test_limiter_gain_never_denormal():
    from dspbook import create
    p = create("limiter", SR, release_ms=1.0)
    p.process(np.ones((256, 2)))
    for _ in range(400):
        p.process(np.zeros((256, 2)))
        assert _no_tiny(p.limiter.g)


def test_phaser_feedback_state_never_denormal():
    ph = delay.Phaser(SR, stages=4, rate=0.0, feedback=0.7)
    x = np.zeros(256)
    x[0] = 1.0
    ph.process(x)
    for _ in range(400):
        y = ph.process(np.zeros(256))
        state = np.concatenate([ph.x1, ph.y1, [ph.last]])
        assert np.all((state == 0) | (np.abs(state) > 1e-30))
        tiny = np.finfo(float).tiny          # najmniejsza liczba znormalizowana
        assert np.all((y == 0) | (np.abs(y) >= tiny))


def test_convolve_direct_accepts_lists():
    # ćwiczenie 3.2: zwykłe listy Pythona, nie tylko tablice NumPy
    assert np.allclose(convolution.convolve_direct([1, 2, 3], [1, -1]), [1, 1, 1, -3])
