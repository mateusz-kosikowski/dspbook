"""Filters (chapters 2, 9, 10, 12). All are block-based Processors.

Coefficients are computed in ``setup()`` and filter state lives in
``reset()``, so changing a parameter while audio plays keeps the signal
running instead of restarting the filter.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ..core.plugin import Param, Processor
from ..core.registry import register
from ..dsp import adaptive, eq, fir, iir, quantization, svf, windows
from ..dsp.blocks import flush_denormals

T60 = np.log(1e-3)       # -60 dB


def check_below_nyquist(sr: int, **freqs: float) -> None:
    for name, f in freqs.items():
        if not 0 < f < sr / 2:
            raise ValueError(f"{name}={f:g} Hz must lie in (0, {sr / 2:g}) Hz at {sr} Hz")


def iir_tail(a_polys: list[np.ndarray], sr: int) -> float:
    """Seconds until the impulse response decays by 60 dB (slowest pole)."""
    r = max((np.max(np.abs(np.roots(a))) for a in a_polys if len(a) > 1), default=0.0)
    if r <= 0:
        return 0.0
    if r >= 1:
        return float("inf")
    return float(T60 / np.log(r) / sr)


class SOSChain:
    """A cascade of FilterStreams whose coefficients can change without losing state."""

    def __init__(self) -> None:
        self.stages: list[iir.FilterStream] = []

    def update(self, sos: np.ndarray) -> None:
        for i, s in enumerate(sos):
            if i < len(self.stages):
                self.stages[i].update(s[:3], s[3:])
            else:
                self.stages.append(iir.FilterStream(s[:3], s[3:]))
        del self.stages[len(sos):]

    def process(self, x: np.ndarray) -> np.ndarray:
        for st in self.stages:
            x = st.process(x)
        return x


@register
class FIR(Processor):
    name = "fir"
    category = "filter"
    summary = "Windowed-sinc FIR filter (linear phase)"
    chapter = 9
    params = (
        Param("kind", "lowpass", "response", choices=("lowpass", "highpass", "bandpass", "bandstop")),
        Param("cutoff", 1000.0, "cutoff (lower edge for band filters)", "Hz", min=0.0),
        Param("high", 4000.0, "upper edge for band filters", "Hz", min=0.0),
        Param("numtaps", 101, "number of taps (made odd)", min=3, max=100001),
        Param("window", "hamming", "window",
              choices=("hamming", "hann", "blackman", "rectangular", "kaiser")),
        Param("atten_db", 60.0, "stopband attenuation for the Kaiser window", "dB",
              min=21.0, max=150.0),
        Param("compensate", True, "report the group delay as latency so apply() aligns output"),
    )

    def validate(self, p) -> None:
        check_below_nyquist(self.sr, cutoff=p.cutoff)
        if p.kind in ("bandpass", "bandstop"):
            check_below_nyquist(self.sr, high=p.high)
            if p.high <= p.cutoff:
                raise ValueError(f"{p.kind}: high ({p.high:g}) must exceed cutoff ({p.cutoff:g})")

    def setup(self) -> None:
        p = self.p
        n = p.numtaps | 1
        window = p.window
        if window == "kaiser":
            # beta from the Kaiser formulas; the transition width does not affect it
            beta = fir.kaiser_order(p.atten_db, 1.0, self.sr)[1]
            window = windows.kaiser(n, beta)
        if p.kind == "lowpass":
            self.h = fir.sinc_lowpass(n, p.cutoff, self.sr, window)
        elif p.kind == "highpass":
            self.h = fir.sinc_highpass(n, p.cutoff, self.sr, window)
        elif p.kind == "bandpass":
            self.h = fir.sinc_bandpass(n, p.cutoff, p.high, self.sr, window)
        else:
            self.h = fir.sinc_bandstop(n, p.cutoff, p.high, self.sr, window)
        if hasattr(self, "stream"):
            self.stream.update(self.h)

    def reset(self) -> None:
        super().reset()
        self.stream = iir.FilterStream(self.h)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return self.stream.process(block)

    def latency(self) -> int:
        return (len(self.h) - 1) // 2 if self.p.compensate else 0

    def tail(self) -> float:
        return (len(self.h) - 1 - self.latency()) / self.sr


@register
class Biquad(Processor):
    name = "biquad"
    category = "filter"
    summary = "Second-order IIR from the RBJ Audio EQ Cookbook"
    chapter = 10
    params = (
        Param("kind", "lowpass", "response", choices=iir.BIQUAD_KINDS),
        Param("f0", 1000.0, "centre / cutoff frequency", "Hz", min=0.0),
        Param("q", 0.7071, "quality factor", min=0.05, max=100.0),
        Param("gain_db", 0.0, "gain for peak and shelf", "dB", min=-48.0, max=48.0),
    )

    def validate(self, p) -> None:
        check_below_nyquist(self.sr, f0=p.f0)

    def setup(self) -> None:
        p = self.p
        # One tuple, assigned at once: process() never sees new b with old a.
        self.coeffs = iir.rbj_biquad(p.kind, p.f0, self.sr, p.q, p.gain_db)

    def reset(self) -> None:
        super().reset()
        self.state = np.zeros(2)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        b, a = self.coeffs
        y, zf = lfilter(b, a, block, zi=self.state)
        self.state = flush_denormals(zf)
        return y

    def tail(self) -> float:
        return iir_tail([self.coeffs[1]], self.sr)


@register
class Butterworth(Processor):
    name = "butterworth"
    category = "filter"
    summary = "Butterworth filter as a cascade of biquads"
    chapter = 10
    params = (
        Param("kind", "lowpass", "response", choices=("lowpass", "highpass")),
        Param("cutoff", 1000.0, "-3 dB frequency", "Hz", min=0.0),
        Param("order", 4, "filter order", min=1, max=16),
    )

    def validate(self, p) -> None:
        check_below_nyquist(self.sr, cutoff=p.cutoff)

    def setup(self) -> None:
        p = self.p
        self.sos = iir.butterworth_sos(p.order, p.cutoff, self.sr, p.kind)
        if hasattr(self, "chain"):
            self.chain.update(self.sos)

    def reset(self) -> None:
        super().reset()
        self.chain = SOSChain()
        self.chain.update(self.sos)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return self.chain.process(block)

    def tail(self) -> float:
        return iir_tail([s[3:] for s in self.sos], self.sr)


@register
class StateVariable(Processor):
    name = "svf"
    category = "filter"
    summary = "TPT state-variable filter; cutoff can be swept without clicks"
    chapter = 10
    smoothed = ("cutoff",)
    params = (
        Param("mode", "lowpass", "output", choices=svf.MODES),
        Param("cutoff", 1000.0, "cutoff / centre frequency", "Hz", min=0.0),
        Param("q", 0.7071, "quality factor", min=0.05, max=100.0),
    )

    def validate(self, p) -> None:
        check_below_nyquist(self.sr, cutoff=p.cutoff)

    def reset(self) -> None:
        super().reset()
        self.filter = svf.SVF(self.sr)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        cutoff = self.ramp("cutoff", len(block))
        y = self.filter.process(block, cutoff, self.p.q, self.p.mode)
        self.filter.ic1, self.filter.ic2 = (0.0 if abs(v) < 1e-30 else v
                                            for v in (self.filter.ic1, self.filter.ic2))
        return y

    def tail(self) -> float:
        b, a = iir.rbj_biquad("lowpass", self.p.cutoff, self.sr, self.p.q)
        return iir_tail([a], self.sr)


@register
class Equalizer(Processor):
    name = "eq"
    category = "filter"
    summary = "Four-band parametric equalizer (low shelf, two peaks, high shelf)"
    chapter = 10
    params = (
        Param("low_freq", 100.0, "low shelf frequency", "Hz", min=0.0),
        Param("low_gain", 0.0, "low shelf gain", "dB", min=-24.0, max=24.0),
        Param("mid1_freq", 500.0, "first peak frequency", "Hz", min=0.0),
        Param("mid1_q", 1.0, "first peak Q", min=0.1, max=20.0),
        Param("mid1_gain", 0.0, "first peak gain", "dB", min=-24.0, max=24.0),
        Param("mid2_freq", 2500.0, "second peak frequency", "Hz", min=0.0),
        Param("mid2_q", 1.0, "second peak Q", min=0.1, max=20.0),
        Param("mid2_gain", 0.0, "second peak gain", "dB", min=-24.0, max=24.0),
        Param("high_freq", 8000.0, "high shelf frequency", "Hz", min=0.0),
        Param("high_gain", 0.0, "high shelf gain", "dB", min=-24.0, max=24.0),
    )

    def validate(self, p) -> None:
        check_below_nyquist(self.sr, low_freq=p.low_freq, mid1_freq=p.mid1_freq,
                            mid2_freq=p.mid2_freq, high_freq=p.high_freq)

    def setup(self) -> None:
        p = self.p
        self.sos = eq.parametric_eq([
            ("lowshelf", p.low_freq, 0.7071, p.low_gain),
            ("peak", p.mid1_freq, p.mid1_q, p.mid1_gain),
            ("peak", p.mid2_freq, p.mid2_q, p.mid2_gain),
            ("highshelf", p.high_freq, 0.7071, p.high_gain),
        ], self.sr)
        if hasattr(self, "chain"):
            self.chain.update(self.sos)

    def reset(self) -> None:
        super().reset()
        self.chain = SOSChain()
        self.chain.update(self.sos)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return self.chain.process(block)

    def tail(self) -> float:
        return iir_tail([s[3:] for s in self.sos], self.sr)


@register
class Quantizer(Processor):
    name = "quantizer"
    category = "filter"
    summary = "Requantize to N bits with optional dither / noise shaping"
    chapter = 2
    params = (
        Param("bits", 8, "word length", min=1, max=24),
        Param("dither", "none", "dither", choices=quantization.DITHERS),
        Param("noise_shaping", False, "first-order error feedback"),
        Param("seed", 0, "random seed for dither"),
    )

    def reset(self) -> None:
        super().reset()
        self.rng = np.random.default_rng(self.p.seed)
        self._seed = self.p.seed
        self.error_state = None

    def on_param_change(self, name: str) -> None:
        if name == "seed" and self.p.seed != self._seed:
            self.rng = np.random.default_rng(self.p.seed)
            self._seed = self.p.seed

    def process_block(self, block: np.ndarray) -> np.ndarray:
        p = self.p
        if not p.noise_shaping:
            return quantization.quantize(block, p.bits, p.dither, self.rng)
        d = quantization.dither_noise(len(block), p.bits, p.dither, self.rng)
        y, self.error_state = quantization.noise_shaped_quantize(
            block + d, p.bits, state=self.error_state
        )
        return y


@register
class EchoCanceller(Processor):
    name = "echo-canceller"
    category = "filter"
    summary = "Acoustic echo canceller (NLMS): input [far-end, microphone] -> residual"
    chapter = 12
    multichannel = True
    params = (
        Param("taps", 512, "filter length (longest echo path it can model)", "samples",
              min=1, max=16384),
        Param("mu", 0.5, "NLMS step size (0 < mu < 2)", min=0.0, max=2.0),
        Param("adapt", True, "adapt the filter (turn off during double talk)"),
    )

    def setup(self) -> None:
        f = getattr(self, "filter", None)
        if f is not None:
            if len(f.w) != self.p.taps:
                f.resize(self.p.taps)
            f.mu, f.adapt = self.p.mu, self.p.adapt

    def reset(self) -> None:
        super().reset()
        self.filter = adaptive.StreamingNLMS(self.p.taps, self.p.mu)
        self.filter.adapt = self.p.adapt

    def output_channels(self, input_channels: int) -> int:
        return 1

    def process_block(self, block: np.ndarray) -> np.ndarray:
        if block.shape[1] != 2:
            raise ValueError("echo-canceller needs 2 channels: [far-end, microphone]")
        _, residual = self.filter.process(block[:, 0], block[:, 1])
        return residual[:, None]
