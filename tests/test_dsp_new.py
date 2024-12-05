"""Tests for the modules added with the revised plan (chapters 1, 4, 10–12, 14, 17–19)."""

import threading

import numpy as np
import pytest
import scipy.signal as ss

from dspbook.dsp import (analytic, blocks, cepstrum, delay, eq, generators, iir, loudness, pcm,
                         response, sampling, spatial, svf, synth)

SR = 48000
rng = np.random.default_rng(42)


# --- sampling and DTFT (ch. 4) --------------------------------------------

def test_sinc_interpolation_hits_samples_exactly():
    x = rng.standard_normal(64)
    assert np.allclose(sampling.sinc_interpolate(x, SR, np.arange(64) / SR), x)


def test_sinc_interpolation_reconstructs_bandlimited_signal():
    sr, f = 1000, 37.0
    n = np.arange(400)
    x = np.sin(2 * np.pi * f * n / sr)
    t = (np.arange(150, 250) + 0.37) / sr               # between samples, far from edges
    err = sampling.sinc_interpolate(x, sr, t) - np.sin(2 * np.pi * f * t)
    assert np.max(np.abs(err)) < 1e-2


def test_dtft_equals_dft_at_bins():
    x = rng.standard_normal(32)
    f = np.arange(17) * SR / 32
    assert np.allclose(response.dtft(x, f, SR), np.fft.rfft(x))


# --- PCM formats (ch. 1) --------------------------------------------------

@pytest.mark.parametrize("bits", [8, 16, 24])
def test_pcm_roundtrip_is_exact(bits):
    q = np.arange(-2 ** (bits - 1), 2 ** (bits - 1), max(1, 2 ** (bits - 1) // 5000))
    assert np.array_equal(pcm.float_to_int(pcm.int_to_float(q, bits), bits), q)


def test_pcm_clips_full_scale():
    assert list(pcm.float_to_int([1.0, -1.0, 2.0, -2.0], 16)) == [32767, -32768, 32767, -32768]


def test_interleave_roundtrip():
    x = np.arange(12).reshape(6, 2)
    assert list(pcm.interleave(x)[:4]) == [0, 1, 2, 3]
    assert np.array_equal(pcm.deinterleave(pcm.interleave(x), 2), x)
    with pytest.raises(ValueError):
        pcm.deinterleave(np.arange(5), 2)


# --- real-time blocks (ch. 11) --------------------------------------------

def test_ring_buffer_delayed_read_wraps():
    rb = blocks.RingBuffer(10)
    data = np.arange(30.0)
    outs = []
    for i in range(0, 30, 3):
        rb.write(data[i:i + 3])
        outs.append(rb.read(4, 3))
    y = np.concatenate(outs)
    assert np.array_equal(y[4:], data[:-4])
    with pytest.raises(ValueError):
        rb.read(8, 3)


def test_linear_ramp():
    r = blocks.LinearRamp(0.0, 1000, ramp_s=0.01)      # 10 samples
    assert np.array_equal(r.next_block(0), [])
    r.set(1.0)
    assert len(r.next_block(0)) == 0
    a = r.next_block(4)
    b = r.next_block(10)
    assert np.allclose(np.r_[a, b][:10], np.arange(1, 11) / 10)
    assert np.all(b[6:] == 1.0) and r.current == 1.0


def test_param_queue_keeps_last_value_per_name():
    q = blocks.ParamQueue()
    for v in (1, 2, 3):
        q.push("a", v)
    q.push("b", 9)
    assert dict(q.drain()) == {"a": 3, "b": 9}
    assert q.drain() == []


def test_param_queue_is_thread_safe():
    q = blocks.ParamQueue()
    got = []

    def producer(k):
        for i in range(1000):
            q.push(f"p{k}", i)

    threads = [threading.Thread(target=producer, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        got.extend(q.drain())
    got.extend(q.drain())
    final = {}
    for name, value in got:
        final[name] = value
    assert final == {f"p{k}": 999 for k in range(4)}


def test_flush_denormals():
    x = np.array([1e-310, -1e-35, 1e-20, 0.5])
    blocks.flush_denormals(x)
    assert list(x) == [0.0, 0.0, 1e-20, 0.5]


# --- SVF and EQ (ch. 10) --------------------------------------------------

@pytest.mark.parametrize("mode,kind", [("lowpass", "lowpass"), ("highpass", "highpass"),
                                       ("bandpass", "bandpass"), ("notch", "notch"),
                                       ("allpass", "allpass")])
def test_svf_equals_rbj_biquad(mode, kind):
    x = rng.standard_normal(3000)
    b, a = iir.rbj_biquad(kind, 1234.0, SR, 1.3)
    assert np.allclose(svf.SVF(SR).process(x, 1234.0, 1.3, mode), ss.lfilter(b, a, x))


def test_svf_block_invariant_with_modulation():
    x = rng.standard_normal(4000)
    cutoff = 200 * 2 ** (6 * (1 + np.sin(np.arange(4000) / 300)) / 2)
    whole = svf.SVF(SR).process(x, cutoff, 4.0)
    f = svf.SVF(SR)
    parts = np.concatenate([f.process(x[i:i + 64], cutoff[i:i + 64], 4.0)
                            for i in range(0, 4000, 64)])
    assert np.allclose(whole, parts)


def test_svf_stays_bounded_under_fast_modulation():
    x = np.sign(np.sin(np.arange(20000) / 7))
    cutoff = np.where(np.arange(20000) % 200 < 100, 50.0, 20000.0)   # jumps every 100 samples
    y = svf.SVF(SR).process(x, cutoff, 10.0)
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) < 50


def test_svf_rejects_bad_input():
    with pytest.raises(ValueError):
        svf.SVF(SR).process(np.ones(4), 30000.0)
    with pytest.raises(ValueError):
        svf.SVF(SR).process(np.ones(4), 1000.0, mode="bandstop")


def test_parametric_eq_gains():
    sos = eq.parametric_eq([("lowshelf", 100, 0.707, 6), ("peak", 2000, 2.0, -9),
                            ("highshelf", 10000, 0.707, 3)], SR)
    f, H = ss.sosfreqz(sos, worN=[20.0, 2000.0, 22000.0], fs=SR)
    assert np.allclose(20 * np.log10(np.abs(H)), [6, -9, 3], atol=0.3)


@pytest.mark.parametrize("order", [4, 8])
def test_linkwitz_riley_sums_flat(order):
    lp, hp = eq.linkwitz_riley(order, 1500.0, SR)
    _, H1 = ss.sosfreqz(lp, worN=1024, fs=SR)
    _, H2 = ss.sosfreqz(hp, worN=1024, fs=SR)
    assert np.allclose(np.abs(H1 + H2), 1.0, atol=1e-9)
    _, Hc = ss.sosfreqz(lp, worN=[1500.0], fs=SR)
    assert 20 * np.log10(abs(Hc[0])) == pytest.approx(-6.02, abs=0.01)


def test_linkwitz_riley_rejects_odd_orders():
    with pytest.raises(ValueError):
        eq.linkwitz_riley(2, 1000.0, SR)


# --- fractional delay and phaser (ch. 12) ---------------------------------

def test_lagrange_integer_delay_is_an_impulse():
    assert np.allclose(delay.lagrange_fd(2.0, 3), [0, 0, 1, 0])
    with pytest.raises(ValueError):
        delay.lagrange_fd(4.0, 3)


@pytest.mark.parametrize("d", [1.3, 1.5, 1.8])
def test_lagrange_fractional_delay_accuracy(d):
    h = delay.lagrange_fd(d, 3)
    assert h.sum() == pytest.approx(1.0)
    w, gd = ss.group_delay((h, [1.0]), w=[0.01 * np.pi])
    assert gd[0] == pytest.approx(d, abs=1e-3)


@pytest.mark.parametrize("d,order", [(0.6, 1), (1.4, 2), (3.3, 3)])
def test_thiran_allpass(d, order):
    b, a = delay.thiran_allpass(d, order)
    w, H = ss.freqz(b, a, worN=256)
    assert np.allclose(np.abs(H), 1.0)
    _, gd = ss.group_delay((b, a), w=[0.001 * np.pi])
    assert gd[0] == pytest.approx(d, abs=1e-3)
    assert iir.is_stable(a)
    with pytest.raises(ValueError):
        delay.thiran_allpass(order - 1.0, order)


def test_phaser_notch_at_break_frequency():
    ph = delay.Phaser(SR, stages=2, fmin=1000.0, fmax=1000.0, rate=0.0)
    x = np.zeros(1 << 14)
    x[0] = 1.0
    h = 0.5 * x + 0.5 * ph.process(x)                   # mix 0.5
    f = np.fft.rfftfreq(len(h), 1 / SR)
    H = np.abs(np.fft.rfft(h))
    assert f[np.argmin(H[(f > 100) & (f < 10000)]) + np.argmax(f > 100)] == pytest.approx(1000, rel=0.01)


def test_phaser_block_invariant_and_stable_with_feedback():
    x = rng.standard_normal(6000)
    a = delay.Phaser(SR, feedback=0.9).process(x)
    p = delay.Phaser(SR, feedback=0.9)
    b = np.concatenate([p.process(x[i:i + 100]) for i in range(0, 6000, 100)])
    assert np.allclose(a, b) and np.all(np.isfinite(a))


def test_delay_line_block_read_equals_sample_reads():
    x = rng.standard_normal(500)
    d = 3 + 2 * (1 + np.sin(np.arange(500) / 20))
    one = delay.DelayLine(64)
    ref = []
    for xi, di in zip(x, d):
        ref.append(one.read(di))      # read before write, as the feedback path does
        one.write(xi)
    blk = delay.DelayLine(64)
    out = []
    for i in range(0, 500, 25):
        blk.write_block(x[i:i + 25])
        out.append(blk.read_block(d[i:i + 25]))
    assert np.allclose(np.concatenate(out), ref)


# --- adaptive filters (ch. 12) --------------------------------------------

def test_streaming_nlms_equals_offline():
    from dspbook.dsp import adaptive
    x = rng.standard_normal(5000)
    d = ss.lfilter([0.5, -0.3, 0.2], 1, x)
    _, e_ref, w_ref = adaptive.nlms(x, d, 8, 0.5)
    f = adaptive.StreamingNLMS(8, 0.5)
    e = np.concatenate([f.process(x[i:i + 333], d[i:i + 333])[1] for i in range(0, 5000, 333)])
    assert np.allclose(e, e_ref, atol=1e-9) and np.allclose(f.w, w_ref, atol=1e-9)


def test_nlms_freeze_and_resize():
    from dspbook.dsp import adaptive
    x = rng.standard_normal(3000)
    d = ss.lfilter([0.5, -0.3], 1, x)
    f = adaptive.StreamingNLMS(4, 0.5)
    f.process(x, d)
    w = f.w.copy()
    f.adapt = False
    f.process(x, 10 * d)                       # double talk: weights must not move
    assert np.array_equal(f.w, w)
    f.resize(2)
    assert np.allclose(f.w, w[:2]) and f.power == pytest.approx(f.u @ f.u)
    f.resize(6)
    assert len(f.w) == 6 and np.allclose(f.w[:2], w[:2]) and np.all(f.w[2:] == 0)


# --- loudness (ch. 15) ----------------------------------------------------

def test_k_weighting_matches_bs1770_at_48k():
    sos = loudness.k_weighting(48000)
    assert np.allclose(sos[0], [1.53512485958697, -2.69169618940638, 1.19839281085285,
                                1.0, -1.69065929318241, 0.73248077421585], atol=1e-10)
    assert np.allclose(sos[1], [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
                       atol=1e-10)


def stereo_tone(db, seconds, sr=SR, f=1000.0):
    t = np.arange(int(seconds * sr)) / sr
    x = 10 ** (db / 20) * np.sin(2 * np.pi * f * t)
    return np.stack([x, x], axis=1)


@pytest.mark.parametrize("db", [-23.0, -33.0])
def test_ebu3341_steady_tones(db):
    assert loudness.integrated_loudness(stereo_tone(db, 5), SR) == pytest.approx(db, abs=0.1)


def test_ebu3341_relative_gate():
    x = np.vstack([stereo_tone(-36, 2), stereo_tone(-23, 12), stereo_tone(-36, 2)])
    assert loudness.integrated_loudness(x, SR) == pytest.approx(-23.0, abs=0.1)


def test_ebu3341_absolute_gate():
    x = np.vstack([stereo_tone(-72, 2), stereo_tone(-36, 2), stereo_tone(-23, 12),
                   stereo_tone(-36, 2), stereo_tone(-72, 2)])
    assert loudness.integrated_loudness(x, SR) == pytest.approx(-23.0, abs=0.1)


def test_loudness_of_silence_and_mono():
    assert loudness.integrated_loudness(np.zeros(SR), SR) == -np.inf
    mono = stereo_tone(-20, 3)[:, 0]
    assert loudness.integrated_loudness(mono, SR) == pytest.approx(-23.01, abs=0.1)
    assert loudness.integrated_loudness(np.zeros(100), SR) == -np.inf   # shorter than a block


def test_loudness_at_44k1():
    assert loudness.integrated_loudness(stereo_tone(-23, 5, 44100), 44100) == \
        pytest.approx(-23.0, abs=0.1)


def test_true_peak_finds_intersample_peak():
    n = np.arange(4800)
    x = np.sin(2 * np.pi * n / 4 + np.pi / 4)                  # samples at ±0.707
    assert 20 * np.log10(np.max(np.abs(x))) == pytest.approx(-3.01, abs=0.01)
    assert loudness.true_peak(x, SR) == pytest.approx(0.0, abs=0.2)
    assert loudness.true_peak(np.zeros(100), SR) == -np.inf
    assert loudness.integrated_loudness(np.zeros(0), SR) == -np.inf


def test_true_peak_never_below_sample_peak():
    x = np.zeros(4800)
    x[2400] = 0.5                     # pojedynczy impuls: pasmo aż do f_s/2
    assert loudness.true_peak(x, SR) >= 20 * np.log10(0.5) - 1e-12


def test_momentary_and_short_term_lengths():
    x = stereo_tone(-20, 4)
    assert len(loudness.momentary_loudness(x, SR)) == 37        # (4 - 0.4) / 0.1 + 1
    assert len(loudness.short_term_loudness(x, SR)) == 11      # (4 - 3) / 0.1 + 1


# --- spatial (ch. 18) -----------------------------------------------------

def test_constant_power_pan_law():
    x = np.ones(5)
    for pan in (-1.0, -0.3, 0.0, 0.6, 1.0):
        y = spatial.pan_constant_power(x, pan)
        assert np.allclose((y ** 2).sum(axis=1), 1.0)
    assert np.allclose(spatial.pan_constant_power(x, 0.0)[0], [np.sqrt(0.5)] * 2)
    assert np.allclose(spatial.pan_constant_power(x, -1.0)[0], [1.0, 0.0])


def test_mid_side_roundtrip_and_width():
    st = rng.standard_normal((100, 2))
    assert np.allclose(spatial.ms_decode(spatial.ms_encode(st)), st)
    mono = spatial.stereo_width(st, 0.0)
    assert np.allclose(mono[:, 0], mono[:, 1])
    assert np.allclose(spatial.stereo_width(st, 1.0), st)


def test_woodworth_itd():
    assert spatial.itd_woodworth(0.0) == 0.0
    assert spatial.itd_woodworth(90.0) == pytest.approx(0.0875 / 343 * (np.pi / 2 + 1))
    assert spatial.itd_woodworth(-45.0) == -spatial.itd_woodworth(45.0)
    # źródło z tyłu: ITD odbicia względem osi uszu, nie maksimum
    assert spatial.itd_woodworth(150.0) == pytest.approx(spatial.itd_woodworth(30.0))
    assert spatial.itd_woodworth(-150.0) == pytest.approx(spatial.itd_woodworth(-30.0))
    assert spatial.itd_woodworth(180.0) == pytest.approx(0.0, abs=1e-15)
    assert spatial.itd_woodworth(270.0) == pytest.approx(spatial.itd_woodworth(-90.0))


def band_level(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X = np.abs(np.fft.rfft(x)) ** 2
    return 10 * np.log10(X[(f >= lo) & (f < hi)].sum())


def test_spherical_head_front_is_symmetric():
    x = rng.standard_normal(SR // 2)
    y = spatial.spherical_head(x, SR, 0.0)
    assert np.allclose(y[:, 0], y[:, 1])


def test_spherical_head_ild_and_itd():
    x = rng.standard_normal(SR)
    y = spatial.spherical_head(x, SR, 90.0)             # source on the right
    L, R = y[:, 0], y[:, 1]
    assert band_level(R, 6000, 12000) - band_level(L, 6000, 12000) > 6.0     # head shadow
    assert abs(band_level(R, 50, 200) - band_level(L, 50, 200)) < 1.0        # no shadow at LF
    lags = np.arange(-60, 61)
    xc = [np.dot(R[100:-100], np.roll(L, -k)[100:-100]) for k in lags]
    itd = lags[int(np.argmax(xc))] / SR
    assert itd == pytest.approx(spatial.itd_woodworth(90.0), abs=1.5e-4)


# --- Hilbert, cepstrum (ch. 19) -------------------------------------------

@pytest.mark.parametrize("n", [999, 1000])
def test_analytic_signal_matches_scipy(n):
    x = rng.standard_normal(n)
    assert np.allclose(analytic.analytic_signal(x), ss.hilbert(x))


def test_envelope_and_instantaneous_frequency():
    t = np.arange(SR) / SR
    am = (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) * np.sin(2 * np.pi * 1000 * t)
    env = analytic.envelope(am)
    assert np.allclose(env[2000:-2000], (1 + 0.5 * np.sin(2 * np.pi * 3 * t))[2000:-2000],
                       atol=1e-3)
    f = analytic.instantaneous_frequency(np.sin(2 * np.pi * 440 * t), SR)
    assert np.allclose(f[1000:-1000], 440.0, atol=0.5)


def test_hilbert_fir_quadrature():
    h = analytic.hilbert_fir(101)
    w, H = ss.freqz(h, worN=[0.1 * np.pi, 0.5 * np.pi, 0.8 * np.pi])
    # After removing the linear-phase delay of 50 samples, the phase is -90 degrees.
    phase = np.angle(H * np.exp(1j * w * 50))
    assert np.allclose(phase, -np.pi / 2, atol=1e-6)
    assert np.allclose(np.abs(H), 1.0, atol=0.02)
    with pytest.raises(ValueError):
        analytic.hilbert_fir(100)


def test_cepstral_pitch_over_range():
    """Saw tones 60–950 Hz, including periods that fall between samples."""
    for f0 in np.geomspace(60, 950, 60):
        x = synth.saw_polyblep(f0, SR, 4096)
        assert cepstrum.cepstral_pitch(x, SR) == pytest.approx(f0, rel=0.02)


def test_cepstral_pitch_of_silence():
    assert np.isnan(cepstrum.cepstral_pitch(np.zeros(2048), SR))


def test_real_cepstrum_of_impulse_is_zero():
    x = np.zeros(64)
    x[0] = 1.0
    assert np.allclose(cepstrum.real_cepstrum(x), 0.0, atol=1e-9)


# --- streaming synthesis (ch. 18) -----------------------------------------

def test_adsr_envelope_stages():
    e = synth.ADSREnvelope(SR, attack=0.01, decay=0.1, sustain=0.5, release=0.2)
    assert not e.active and np.all(e.render(10) == 0)
    e.note_on()
    a = e.render(480 + 4800 + 100)
    assert a[479] == 1.0 and a[480 + 4799] == pytest.approx(0.5) and e.stage == "sustain"
    e.note_off()
    r = e.render(9600 + 10)
    assert r[0] == pytest.approx(0.5 * (1 - 1 / 9600)) and r[9599] == 0.0
    assert not e.active


def test_adsr_note_off_during_attack_and_retrigger():
    e = synth.ADSREnvelope(SR, attack=0.1, release=0.01)
    e.note_on()
    lvl = e.render(2400)[-1]                      # halfway up
    e.note_off()
    assert e.render(480)[-1] == 0.0
    e.note_on()
    e.render(10)
    e.note_off()
    e.note_on()                                   # retrigger starts from the current level
    assert e.render(1)[0] >= e.level - 1e-12 and lvl == pytest.approx(0.5)


def run_synth(block, voices=2):
    s = synth.PolySynth(SR, voices=voices)
    events = {0: ("on", 60), 5000: ("on", 64), 9000: ("on", 67), 15000: ("off", 60),
              20000: ("off", 64)}
    out, i, n_total = [], 0, 30000
    while i < n_total:
        if i in events:
            kind, note = events[i]
            (s.note_on if kind == "on" else s.note_off)(note)
        nxt = min([t for t in events if t > i] + [n_total])
        n = min(block, nxt - i)
        out.append(s.render(n))
        i += n
    return np.concatenate(out), s


@pytest.mark.parametrize("block", [1, 64, 257])
def test_polysynth_block_invariant(block):
    ref, _ = run_synth(30000)
    y, _ = run_synth(block)
    assert np.allclose(y, ref, atol=1e-7)


def test_polysynth_steals_oldest_voice():
    _, s = run_synth(30000, voices=2)             # three notes on two voices
    s = synth.PolySynth(SR, voices=2)
    s.note_on(60)
    s.note_on(64)
    s.note_on(67)
    assert sorted(v.note for v in s.voices) == [64, 67]


def test_midi_to_hz_and_note_to_midi():
    assert synth.midi_to_hz(69) == 440.0
    assert generators.note_to_midi("C4") == 60
    with pytest.raises(ValueError):
        generators.note_to_midi("H4")


# --- additions requested by the chapter drafts ----------------------------

def test_energy_decay_curve_and_decay_time():
    from dspbook.dsp import reverb
    sr = 8000
    n = np.arange(3 * sr)
    rt60 = 0.8
    h = rng.standard_normal(len(n)) * 10 ** (-3 * n / (rt60 * sr))
    edc = reverb.energy_decay_curve(h)
    assert edc[0] == 0.0 and np.all(np.diff(edc) <= 1e-12)
    assert reverb.decay_time(h, sr) == pytest.approx(rt60, rel=0.05)
    assert reverb.decay_time(h, sr, -5, -25) == pytest.approx(rt60, rel=0.05)


def test_decay_time_of_fdn_matches_setting():
    from dspbook.dsp import reverb
    x = np.zeros(2 * SR)
    x[0] = 1.0
    ir = reverb.FDN(SR, rt60=0.7, damping=0.0).process(x)
    assert reverb.decay_time(ir, SR) == pytest.approx(0.7, rel=0.1)


def test_decay_time_errors():
    from dspbook.dsp import reverb
    with pytest.raises(ValueError):
        reverb.energy_decay_curve(np.zeros(10))
    with pytest.raises(ValueError):
        reverb.decay_time(np.ones(100), SR)              # never decays by 35 dB


def test_subtractive_synthesis():
    n = SR // 2
    quiet = synth.subtractive(110.0, SR, n, 0.0, 150.0, 5000.0, 3.0)
    assert np.all(quiet == 0)                             # env = 0 -> silence
    dark = synth.subtractive(110.0, SR, n, 0.3, 150.0, 5000.0)
    bright = synth.subtractive(110.0, SR, n, 1.0, 150.0, 5000.0)
    f = np.fft.rfftfreq(n, 1 / SR)

    def hf_share(x):
        p = np.abs(np.fft.rfft(x)) ** 2
        return p[f > 2000].sum() / p.sum()

    assert hf_share(bright) > 10 * hf_share(dark)
    env = np.linspace(0, 1, n)
    manual = env * svf.SVF(SR).process(synth.saw_polyblep(110.0, SR, n),
                                       150.0 * (5000.0 / 150.0) ** env, 0.7071)
    assert np.allclose(synth.subtractive(110.0, SR, n, env, 150.0, 5000.0), manual)


def test_voice_stealing_keeps_the_waveform_continuous():
    s = synth.PolySynth(SR, voices=1, attack=0.001, release=0.05)
    s.note_on(60)
    a = s.render(4800)
    s.note_on(64)                                         # steals the only voice
    b = s.render(4800)
    typical = np.max(np.abs(np.diff(a[-480:])))
    assert abs(b[0] - a[-1]) < 2 * typical
