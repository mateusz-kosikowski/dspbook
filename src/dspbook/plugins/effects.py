"""Delay-based effects, reverbs and distortion (chapters 11, 13, 14, 17).

Every effect keeps its state (delay lines, reverb tails, LFO phase) when a
parameter changes, and ramps ``mix``/levels so live changes do not click.
The only exceptions are parameters that change the processing structure
(convolution IR or partition size, oversampling factor): those rebuild the
engine and say so in their docs.
"""

from __future__ import annotations

import numpy as np

from ..core.io import read_wav
from ..core.plugin import Param, Processor
from ..core.registry import register
from ..dsp import delay as dly
from ..dsp import nonlinear, reverb
from ..dsp.blocks import LinearRamp, flush_denormals
from ..dsp.convolution import PartitionedConvolver
from ..dsp.resample import resample

MIX = Param("mix", 0.3, "wet level (crossfade: 0 = dry, 1 = wet)", min=0.0, max=1.0)


def feedback_tail(loop_s: float, feedback: float) -> float:
    """Seconds until a feedback loop of period ``loop_s`` decays by 60 dB."""
    g = abs(feedback)
    if g == 0:
        return loop_s
    if g >= 1:
        return float("inf")
    return loop_s * (1 + np.log(1e-3) / np.log(g))


def crossfade(dry: np.ndarray, wet: np.ndarray, mix: np.ndarray) -> np.ndarray:
    return (1 - mix) * dry + mix * wet


@register
class Gain(Processor):
    name = "gain"
    summary = "Gain with click-free (smoothed) parameter changes"
    chapter = 11
    smoothed = ("db",)
    params = (Param("db", 0.0, "gain", "dB", min=-96.0, max=48.0),
              Param("ramp_ms", 20.0, "smoothing time", "ms", min=0.0, max=10000.0))

    def reset(self) -> None:
        super().reset()
        self._ramps["db"] = LinearRamp(self.p.db, self.sr, self.p.ramp_ms / 1000)

    def on_param_change(self, name: str) -> None:
        if name == "ramp_ms":
            old = self._ramps["db"]
            new = LinearRamp(old.current, self.sr, self.p.ramp_ms / 1000)
            if old.target != old.current:
                new.set(old.target)
            self._ramps["db"] = new

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return block * 10 ** (self.ramp("db", len(block)) / 20)


@register
class Echo(Processor):
    name = "echo"
    summary = "Feedback echo (comb filter); delay changes keep the echoes"
    chapter = 13
    smoothed = ("mix",)
    params = (
        Param("delay", 0.35, "delay time", "s", min=0.001, max=10.0),
        Param("feedback", 0.4, "feedback gain", min=0.0, max=0.99),
        MIX,
    )

    def _samples(self) -> int:
        return max(1, int(round(self.p.delay * self.sr)))

    def setup(self) -> None:
        if hasattr(self, "loop"):
            if len(self.loop.buf) != self._samples():
                self.loop.resize(self._samples())
            self.loop.g = self.p.feedback

    def reset(self) -> None:
        super().reset()
        self.loop = dly.FeedbackDelay(self._samples(), self.p.feedback)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        wet = self.loop.process(block)
        return crossfade(block, wet, self.ramp("mix", len(block)))

    def tail(self) -> float:
        return feedback_tail(self.p.delay, self.p.feedback)


class _ModulatedDelay(Processor):
    """Shared engine for chorus and flanger: a delay line read by an LFO.

    The LFO phase is accumulated, so changing ``rate`` bends the sweep
    smoothly instead of jumping. Without feedback the block is computed
    with vectorized reads; with feedback the loop runs sample by sample.
    """

    smoothed = ("mix",)
    CHUNK = 256

    def _max_delay(self) -> float:
        spec = self.spec()
        return (spec["base_ms"].max + spec["depth_ms"].max) * self.sr / 1000 + 2

    def setup(self) -> None:
        self.base = self.p.base_ms * self.sr / 1000
        self.depth = self.p.depth_ms * self.sr / 1000

    def reset(self) -> None:
        super().reset()
        self.line = dly.DelayLine(self._max_delay() + self.CHUNK + 2)
        self.lfo_phase = 0.0

    def _delays(self, n: int) -> np.ndarray:
        inc = self.p.rate / self.sr
        phase = self.lfo_phase + inc * np.arange(n)
        self.lfo_phase = (self.lfo_phase + inc * n) % 1.0
        lfo = np.sin(2 * np.pi * phase)
        return self.base + self.depth * (1 + lfo) / 2 + 1

    def process_block(self, block: np.ndarray) -> np.ndarray:
        if self.p.feedback == 0:
            wet = np.concatenate([self._feedforward(block[i:i + self.CHUNK])
                                  for i in range(0, len(block), self.CHUNK)])
        else:
            wet = self._feedback_loop(block)
        return crossfade(block, wet, self.ramp("mix", len(block)))

    def _feedforward(self, x: np.ndarray) -> np.ndarray:
        d = self._delays(len(x))
        self.line.write_block(x)
        return self.line.read_block(d)

    def _feedback_loop(self, x: np.ndarray) -> np.ndarray:
        d = self._delays(len(x))
        fb, line = self.p.feedback, self.line
        wet = np.empty(len(x))
        for i, xi in enumerate(x):
            w = line.read(d[i])
            line.write(xi + fb * w)
            wet[i] = w
        flush_denormals(line.buf)        # the feedback loop decays into subnormals
        return wet

    def tail(self) -> float:
        loop_s = (self.base + self.depth + 1) / self.sr
        return feedback_tail(loop_s, self.p.feedback)


@register
class Chorus(_ModulatedDelay):
    name = "chorus"
    summary = "Chorus: 15-30 ms delay slowly modulated"
    chapter = 13
    params = (
        Param("base_ms", 20.0, "base delay", "ms", min=1.0, max=60.0),
        Param("depth_ms", 5.0, "modulation depth", "ms", min=0.0, max=30.0),
        Param("rate", 0.8, "LFO rate", "Hz", min=0.0, max=10.0),
        Param("feedback", 0.0, "feedback", min=-0.95, max=0.95),
        Param("mix", 0.5, "wet level (crossfade)", min=0.0, max=1.0),
    )


@register
class Flanger(_ModulatedDelay):
    name = "flanger"
    summary = "Flanger: 0.5-5 ms delay with feedback"
    chapter = 13
    params = (
        Param("base_ms", 1.0, "base delay", "ms", min=0.1, max=10.0),
        Param("depth_ms", 3.0, "modulation depth", "ms", min=0.0, max=10.0),
        Param("rate", 0.25, "LFO rate", "Hz", min=0.0, max=10.0),
        Param("feedback", 0.6, "feedback", min=-0.95, max=0.95),
        Param("mix", 0.5, "wet level (crossfade)", min=0.0, max=1.0),
    )


@register
class PhaserEffect(Processor):
    name = "phaser"
    summary = "Phaser: swept chain of first-order allpass filters"
    chapter = 13
    smoothed = ("mix",)
    params = (
        Param("stages", 4, "number of allpass stages", min=1, max=16),
        Param("fmin", 200.0, "lowest break frequency", "Hz", min=1.0),
        Param("fmax", 2000.0, "highest break frequency", "Hz", min=1.0),
        Param("rate", 0.5, "LFO rate", "Hz", min=0.0, max=10.0),
        Param("feedback", 0.0, "feedback", min=-0.95, max=0.95),
        Param("mix", 0.5, "wet level (crossfade; 0.5 = deepest notches)", min=0.0, max=1.0),
    )

    def validate(self, p) -> None:
        if not 0 < p.fmin <= p.fmax < self.sr / 2:
            raise ValueError(f"need 0 < fmin <= fmax < {self.sr / 2:g} Hz")

    def setup(self) -> None:
        if hasattr(self, "phaser"):
            ph, p = self.phaser, self.p
            ph.fmin, ph.fmax, ph.rate, ph.feedback = p.fmin, p.fmax, p.rate, p.feedback
            if ph.stages != p.stages:
                keep = min(ph.stages, p.stages)
                x1, y1 = np.zeros(p.stages), np.zeros(p.stages)
                x1[:keep], y1[:keep] = ph.x1[:keep], ph.y1[:keep]
                ph.stages, ph.x1, ph.y1 = p.stages, x1, y1

    def reset(self) -> None:
        super().reset()
        p = self.p
        self.phaser = dly.Phaser(self.sr, p.stages, p.fmin, p.fmax, p.rate, p.feedback)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        wet = self.phaser.process(block)
        return crossfade(block, wet, self.ramp("mix", len(block)))

    def tail(self) -> float:
        return feedback_tail(self.p.stages / (2 * np.pi * self.p.fmin), self.p.feedback)


@register
class SchroederReverb(Processor):
    name = "schroeder-reverb"
    summary = "Schroeder reverb: 4 parallel combs + 2 series allpasses"
    chapter = 14
    smoothed = ("mix",)
    params = (Param("rt60", 1.5, "decay time to -60 dB", "s", min=0.05, max=20.0), MIX)

    def setup(self) -> None:
        self.comb_delays = [int(ms * self.sr / 1000) for ms in reverb.SCHROEDER_COMBS_MS]
        self.comb_gains = [reverb.rt60_gain(D, self.p.rt60, self.sr) for D in self.comb_delays]
        for comb, g in zip(getattr(self, "combs", []), self.comb_gains):
            comb.g = g

    def reset(self) -> None:
        super().reset()
        self.combs = [dly.FeedbackDelay(D, g) for D, g in zip(self.comb_delays, self.comb_gains)]
        self.allpasses = [
            (dly.FeedbackDelay(int(ms * self.sr / 1000), g), g) for ms, g in reverb.SCHROEDER_ALLPASS
        ]

    def process_block(self, block: np.ndarray) -> np.ndarray:
        # Comb output: x + g·w. Allpass output: -g·v + w, with v = x + g·w.
        wet = sum(block + c.g * c.process(block) for c in self.combs) / len(self.combs)
        for ap, g in self.allpasses:
            w = ap.process(wet)
            wet = -g * (wet + g * w) + w
        return crossfade(block, wet, self.ramp("mix", len(block)))

    def tail(self) -> float:
        return self.p.rt60


@register
class FDNReverb(Processor):
    name = "fdn-reverb"
    summary = "Feedback delay network reverb (8 lines, Hadamard matrix)"
    chapter = 14
    smoothed = ("mix",)
    params = (
        Param("rt60", 2.0, "decay time to -60 dB (low frequencies)", "s", min=0.05, max=30.0),
        Param("damping", 0.3, "high-frequency damping", min=0.0, max=0.99),
        MIX,
    )

    def setup(self) -> None:
        if hasattr(self, "fdn"):
            self.fdn.set_rt60(self.p.rt60)
            self.fdn.damp = self.p.damping

    def reset(self) -> None:
        super().reset()
        self.fdn = reverb.FDN(self.sr, self.p.rt60, self.p.damping)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return crossfade(block, self.fdn.process(block), self.ramp("mix", len(block)))

    def tail(self) -> float:
        return self.p.rt60


@register
class ConvolutionReverb(Processor):
    name = "convolution-reverb"
    summary = "Partitioned convolution with an impulse response (WAV or synthetic)"
    chapter = 14
    smoothed = ("mix",)
    params = (
        Param("ir", "", "impulse response WAV; empty = synthetic decaying noise"),
        Param("rt60", 1.8, "decay of the synthetic IR", "s", min=0.05, max=20.0),
        Param("block", 256, "partition size = latency; match the audio callback size "
                            "for an even CPU load", "samples", min=16, max=65536),
        Param("seed", 0, "random seed of the synthetic IR"),
        MIX,
    )

    def setup(self) -> None:
        """Changing ir/rt60/seed/block loads a new IR and restarts the engine;
        changing only ``mix`` keeps the reverb tail."""
        p = self.p
        key = (p.ir, p.rt60, p.seed, p.block)
        if key == getattr(self, "_ir_key", None):
            return
        self._ir_key = key
        self.h = self._load_ir()
        if hasattr(self, "conv"):
            self._new_engine()

    def reset(self) -> None:
        super().reset()
        self._new_engine()

    def _new_engine(self) -> None:
        B = self.p.block
        self.conv = PartitionedConvolver(self.h, B)
        self.inbuf = np.zeros(0)
        # One block of latency on both paths keeps dry and wet aligned.
        self.outbuf = np.zeros(B)
        self.drybuf = np.zeros(B)

    def _load_ir(self) -> np.ndarray:
        if self.p.ir:
            sig = read_wav(self.p.ir).mono()
            h = sig.samples if sig.sr == self.sr else resample(sig.samples, sig.sr, self.sr)
        else:
            rng = np.random.default_rng(self.p.seed)
            n = int(self.p.rt60 * self.sr)
            t = np.arange(n) / self.sr
            h = rng.standard_normal(n) * 10 ** (-3 * t / self.p.rt60)
        energy = np.sqrt(np.sum(h ** 2))
        if energy == 0:
            raise ValueError("impulse response is silent")
        return h / energy                                  # unit energy

    def process_block(self, block: np.ndarray) -> np.ndarray:
        B = self.p.block
        self.inbuf = np.concatenate([self.inbuf, block])
        out = [self.outbuf]
        while len(self.inbuf) >= B:
            xb, self.inbuf = self.inbuf[:B], self.inbuf[B:]
            out.append(self.conv.process_block(xb))
        stream = np.concatenate(out)
        y, self.outbuf = stream[: len(block)], stream[len(block):]
        dry_stream = np.concatenate([self.drybuf, block])
        dry, self.drybuf = dry_stream[: len(block)], dry_stream[len(block):]
        return crossfade(dry, y, self.ramp("mix", len(block)))

    def latency(self) -> int:
        return self.p.block

    def tail(self) -> float:
        return len(self.h) / self.sr


@register
class Distortion(Processor):
    name = "distortion"
    summary = "Waveshaping distortion with streaming oversampling"
    chapter = 17
    smoothed = ("mix", "level_db")
    params = (
        Param("shape", "tanh", "transfer curve", choices=tuple(nonlinear.SHAPES)),
        Param("drive", 4.0, "input drive", min=0.1, max=100.0),
        Param("oversample", 4, "oversampling factor (1 = off); changing it restarts the "
                               "oversampling filters", min=1, max=16),
        Param("mix", 1.0, "wet level (crossfade)", min=0.0, max=1.0),
        Param("level_db", -6.0, "output level", "dB", min=-48.0, max=12.0),
    )

    def setup(self) -> None:
        if hasattr(self, "oversampler") and self._factor != self.p.oversample:
            self._new_oversampler()

    def reset(self) -> None:
        super().reset()
        self._new_oversampler()

    def _new_oversampler(self) -> None:
        self._factor = self.p.oversample
        self.oversampler = (nonlinear.Oversampler(self._factor) if self._factor > 1 else None)
        self.drybuf = np.zeros(self.latency())

    def _shape(self, v: np.ndarray) -> np.ndarray:
        return nonlinear.SHAPES[self.p.shape](v, self.p.drive)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        n = len(block)
        wet = self.oversampler.process(block, self._shape) if self.oversampler else self._shape(block)
        stream = np.concatenate([self.drybuf, block])
        dry, self.drybuf = stream[:n], stream[n:]
        y = crossfade(dry, wet, self.ramp("mix", n))
        return y * 10 ** (self.ramp("level_db", n) / 20)

    def latency(self) -> int:
        os_ = getattr(self, "oversampler", None)
        return os_.latency() if os_ else 0

    def tail(self) -> float:
        os_ = getattr(self, "oversampler", None)
        return (len(os_.h) - 1) / os_.L / self.sr if os_ else 0.0
