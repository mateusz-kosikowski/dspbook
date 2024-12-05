"""Offline transforms (chapters 2, 7, 16)."""

from __future__ import annotations

import numpy as np

from ..core.plugin import Param, Transform
from ..core.registry import register
from ..core.signal import Signal
from ..dsp import denoise, pvoc, resample


def _per_channel(signal: Signal, fn, sr: int | None = None) -> Signal:
    out = [fn(x) for x in signal.iter_channels()]
    return Signal.from_channels(out, sr or signal.sr, signal.meta)


@register
class Resample(Transform):
    name = "resample"
    summary = "Polyphase sample-rate conversion"
    chapter = 16
    params = (Param("target_sr", 48000, "output sampling rate", "Hz", min=1000),)

    def apply(self, signal: Signal) -> Signal:
        target = self.p.target_sr
        return _per_channel(signal, lambda x: resample.resample(x, signal.sr, target), target)


@register
class TimeStretch(Transform):
    name = "time-stretch"
    summary = "Phase-vocoder time stretching (pitch unchanged)"
    chapter = 16
    params = (
        Param("rate", 0.75, "speed (>1 faster, <1 slower)", min=0.1, max=10.0),
        Param("n_fft", 2048, "FFT size", min=256),
        Param("hop", 512, "hop size", min=32),
    )

    def apply(self, signal: Signal) -> Signal:
        p = self.p
        return _per_channel(signal, lambda x: pvoc.time_stretch(x, p.rate, p.n_fft, p.hop))


@register
class PitchShift(Transform):
    name = "pitch-shift"
    summary = "Pitch shift by semitones (phase vocoder + resampling)"
    chapter = 16
    params = (
        Param("semitones", 3.0, "shift", "semitones", min=-24.0, max=24.0),
        Param("n_fft", 2048, "FFT size", min=256),
        Param("hop", 512, "hop size", min=32),
    )

    def apply(self, signal: Signal) -> Signal:
        p = self.p
        return _per_channel(signal, lambda x: pvoc.pitch_shift(x, p.semitones, p.n_fft, p.hop))


NOISE_PARAMS = (
    Param("noise_s", 0.5, "length of the noise-only intro", "s", min=0.01),
    Param("n_fft", 1024, "FFT size", min=128),
    Param("hop", 256, "hop size", min=16),
)


@register
class SpectralSubtraction(Transform):
    name = "spectral-subtraction"
    summary = "Noise reduction by power spectral subtraction"
    chapter = 7
    params = (
        *NOISE_PARAMS,
        Param("alpha", 2.0, "over-subtraction factor", min=0.5, max=10.0),
        Param("floor", 0.02, "spectral floor", min=0.0, max=1.0),
    )

    def apply(self, signal: Signal) -> Signal:
        p = self.p
        return _per_channel(
            signal,
            lambda x: denoise.spectral_subtraction(x, signal.sr, p.noise_s, p.n_fft, p.hop, p.alpha, p.floor),
        )


@register
class Wiener(Transform):
    name = "wiener"
    summary = "Noise reduction with a decision-directed Wiener filter"
    chapter = 7
    params = (
        *NOISE_PARAMS,
        Param("floor", 0.05, "minimum gain", min=0.0, max=1.0),
        Param("smooth", 0.98, "decision-directed smoothing", min=0.0, max=0.999),
    )

    def apply(self, signal: Signal) -> Signal:
        p = self.p
        return _per_channel(
            signal,
            lambda x: denoise.wiener(x, signal.sr, p.noise_s, p.n_fft, p.hop, p.floor, p.smooth),
        )


@register
class Normalize(Transform):
    name = "normalize"
    summary = "Peak normalization"
    chapter = 2
    params = (Param("peak_db", -1.0, "target peak", "dB", min=-60.0, max=0.0),)

    def apply(self, signal: Signal) -> Signal:
        peak = float(np.max(np.abs(signal.samples))) if signal.n else 0.0
        if peak == 0:
            return signal
        return signal.with_samples(signal.samples * 10 ** (self.p.peak_db / 20) / peak)
