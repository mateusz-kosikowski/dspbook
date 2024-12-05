"""Stereo and spatial processors (chapter 18). All are multichannel."""

from __future__ import annotations

import copy

import numpy as np

from ..core.plugin import Param, Processor
from ..core.registry import register
from ..dsp import spatial
from ..dsp.iir import FilterStream


@register
class Pan(Processor):
    name = "pan"
    category = "spatial"
    summary = "Constant-power panning (mono) or balance (stereo) -> stereo"
    chapter = 18
    multichannel = True
    smoothed = ("pan",)
    params = (Param("pan", 0.0, "position: -1 left, 0 centre, +1 right", min=-1.0, max=1.0),)

    def output_channels(self, input_channels: int) -> int:
        return 2

    def process_block(self, block: np.ndarray) -> np.ndarray:
        if block.shape[1] > 2:
            raise ValueError("pan takes mono or stereo input")
        pan = self.ramp("pan", len(block))
        if block.shape[1] == 1:
            return spatial.pan_constant_power(block[:, 0], pan)
        # Stereo balance: same law, normalized so the centre is unity gain.
        gains = np.sqrt(2) * spatial.pan_constant_power(np.ones(len(block)), pan)
        return block * gains


@register
class StereoWidth(Processor):
    name = "stereo-width"
    category = "spatial"
    summary = "Mid/side stereo width: 0 = mono, 1 = unchanged, 2 = wider"
    chapter = 18
    multichannel = True
    smoothed = ("width",)
    params = (Param("width", 1.0, "side-signal gain", min=0.0, max=4.0),)

    def output_channels(self, input_channels: int) -> int:
        return 2

    def process_block(self, block: np.ndarray) -> np.ndarray:
        if block.shape[1] == 1:
            return np.repeat(block, 2, axis=1)       # mono has no side signal
        if block.shape[1] != 2:
            raise ValueError("stereo-width takes stereo input")
        ms = spatial.ms_encode(block)
        ms[:, 1] *= self.ramp("width", len(block))
        return spatial.ms_decode(ms)


@register
class Binaural(Processor):
    name = "binaural"
    category = "spatial"
    summary = "Spherical-head model (Brown-Duda): mono -> binaural stereo (ILD + ITD)"
    chapter = 18
    multichannel = True
    params = (
        Param("azimuth", 45.0, "source direction: 0 front, +90 right, -90 left", "deg",
              min=-180.0, max=180.0),
        Param("radius", 0.0875, "head radius", "m", min=0.05, max=0.15),
    )

    def output_channels(self, input_channels: int) -> int:
        return 2

    FADE = 256      # samples of crossfade after a change of direction

    def setup(self) -> None:
        self.filters = [spatial.ear_filters(self.sr, self.p.azimuth, ear, self.p.radius)
                        for ear in (-90.0, 90.0)]
        if hasattr(self, "streams"):
            # Keep rendering with the old filters and crossfade to the new ones,
            # so a moving source does not click at block boundaries.
            self._old = self.streams
            self.streams = [(copy.deepcopy(shadow), copy.deepcopy(fir))
                            for shadow, fir in self._old]
            for (shadow, fir), (b, a, h) in zip(self.streams, self.filters):
                shadow.update(b, a)
                fir.update(h)
            self._fade_pos = 0

    def reset(self) -> None:
        super().reset()
        self.streams = [(FilterStream(b, a), FilterStream(h)) for b, a, h in self.filters]
        self._old = None

    @staticmethod
    def _render(streams, x: np.ndarray) -> np.ndarray:
        return np.stack([fir.process(shadow.process(x)) for shadow, fir in streams], axis=1)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        x = block.mean(axis=1)
        y = self._render(self.streams, x)
        if self._old is not None:
            y_old = self._render(self._old, x)
            w = np.clip((self._fade_pos + np.arange(1, len(x) + 1)) / self.FADE, 0.0, 1.0)
            y = (1 - w)[:, None] * y_old + w[:, None] * y
            self._fade_pos += len(x)
            if self._fade_pos >= self.FADE:
                self._old = None
        return y

    def tail(self) -> float:
        return max(len(h) for _, _, h in self.filters) / self.sr
