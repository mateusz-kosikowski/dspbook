"""Dynamics processors (chapter 15).

All three are ``multichannel``: the level is detected from all channels at
once (maximum) and one gain is applied to every channel, so a stereo image
does not shift when only one side is loud ("linked" dynamics).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ..core.plugin import Param, Processor
from ..core.registry import register
from ..dsp import dynamics as dyn
from ..dsp.blocks import TINY, flush_denormals


def flushed(v: float) -> float:
    """A gain state decays exponentially towards its target (often 0 dB); stop it
    before it reaches denormal numbers, which are slow on many CPUs (chapter 11)."""
    return 0.0 if abs(v) < TINY else v


def linked_peak_db(block: np.ndarray) -> np.ndarray:
    return dyn.to_db(np.max(np.abs(block), axis=1))


@register
class Compressor(Processor):
    name = "compressor"
    category = "dynamics"
    summary = "Feed-forward compressor with soft knee (linked channels)"
    chapter = 15
    multichannel = True
    smoothed = ("makeup_db",)
    params = (
        Param("threshold_db", -20.0, "threshold", "dB", min=-80.0, max=0.0),
        Param("ratio", 4.0, "compression ratio", min=1.0, max=100.0),
        Param("knee_db", 6.0, "knee width", "dB", min=0.0, max=24.0),
        Param("attack_ms", 5.0, "attack", "ms", min=0.0, max=1000.0),
        Param("release_ms", 100.0, "release", "ms", min=0.0, max=10000.0),
        Param("makeup_db", 0.0, "makeup gain", "dB", min=-24.0, max=48.0),
    )

    def reset(self) -> None:
        super().reset()
        self.g_state = 0.0
        self.last_gain_db = np.zeros(0)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        p = self.p
        target = dyn.compressor_gain(linked_peak_db(block), p.threshold_db, p.ratio, p.knee_db)
        g, g_state = dyn.smooth_gain(target, self.sr, p.attack_ms, p.release_ms, self.g_state)
        self.g_state = flushed(g_state)
        self.last_gain_db = g
        makeup = self.ramp("makeup_db", len(block))
        return block * (10 ** ((g + makeup) / 20))[:, None]


@register
class Limiter(Processor):
    name = "limiter"
    category = "dynamics"
    summary = "Lookahead peak limiter: never exceeds the ceiling (latency = lookahead)"
    chapter = 15
    multichannel = True
    params = (
        Param("ceiling_db", -1.0, "maximum output peak", "dB", min=-60.0, max=0.0),
        Param("lookahead_ms", 5.0, "lookahead; changing it restarts the limiter", "ms",
              min=0.1, max=50.0),
        Param("release_ms", 80.0, "release", "ms", min=1.0, max=10000.0),
    )

    def setup(self) -> None:
        lim = getattr(self, "limiter", None)
        if lim is None:
            return
        if lim.L != self._lookahead_samples():
            self._new_limiter()
        else:
            lim.ceiling_db = self.p.ceiling_db
            lim.ar = dyn.time_constant(self.p.release_ms, self.sr)

    def _lookahead_samples(self) -> int:
        return max(1, int(round(self.p.lookahead_ms * self.sr / 1000)))

    def _new_limiter(self) -> None:
        p = self.p
        self.limiter = dyn.LookaheadLimiter(self.sr, p.ceiling_db, p.lookahead_ms, p.release_ms)

    def reset(self) -> None:
        super().reset()
        self._new_limiter()

    def process_block(self, block: np.ndarray) -> np.ndarray:
        y = self.limiter.process(block)
        self.limiter.g = flushed(self.limiter.g)
        ceiling = 10 ** (self.p.ceiling_db / 20)
        return np.clip(y, -ceiling, ceiling)   # safety net only; the envelope already holds

    def latency(self) -> int:
        return self.limiter.L


@register
class Gate(Processor):
    name = "gate"
    category = "dynamics"
    summary = "Downward expander / noise gate (linked channels)"
    chapter = 15
    multichannel = True
    params = (
        Param("threshold_db", -45.0, "threshold", "dB", min=-100.0, max=0.0),
        Param("ratio", 10.0, "expansion ratio (large = gate)", min=1.0, max=100.0),
        Param("range_db", -60.0, "maximum attenuation", "dB", min=-120.0, max=0.0),
        Param("attack_ms", 1.0, "attack (opening)", "ms", min=0.0, max=1000.0),
        Param("release_ms", 120.0, "release (closing)", "ms", min=0.0, max=10000.0),
        Param("detector_ms", 10.0, "RMS detector time", "ms", min=0.1, max=1000.0),
    )

    def reset(self) -> None:
        super().reset()
        self.power_state = np.zeros(1)
        self.g_state = self.p.range_db

    def process_block(self, block: np.ndarray) -> np.ndarray:
        p = self.p
        a = dyn.time_constant(p.detector_ms, self.sr)
        # One-pole smoothing of the power, vectorized with filter state.
        power, self.power_state = lfilter([1 - a], [1, -a], np.max(block ** 2, axis=1),
                                          zi=self.power_state)
        flush_denormals(self.power_state)
        level = 10 * np.log10(np.maximum(power, 1e-12))
        target = dyn.expander_gain(level, p.threshold_db, p.ratio, p.range_db)
        # For a gate, "attack" is the gain going up (opening): swap the roles.
        g, g_state = dyn.smooth_gain(target, self.sr, p.release_ms, p.attack_ms, self.g_state)
        self.g_state = flushed(g_state)
        return block * (10 ** (g / 20))[:, None]
