"""The Signal type: samples plus sampling rate."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Signal:
    """An audio signal.

    ``samples`` are float64 values nominally in [-1, 1], shaped ``(n,)`` for
    mono or ``(n, channels)`` for multichannel audio. ``sr`` is the sampling
    rate in Hz.
    """

    samples: np.ndarray
    sr: int
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x = np.asarray(self.samples, dtype=np.float64)
        if x.ndim not in (1, 2):
            raise ValueError(f"samples must be 1-D or 2-D, got shape {x.shape}")
        if int(self.sr) <= 0:
            raise ValueError(f"sampling rate must be positive, got {self.sr}")
        object.__setattr__(self, "samples", x)
        object.__setattr__(self, "sr", int(self.sr))

    @property
    def n(self) -> int:
        return self.samples.shape[0]

    @property
    def channels(self) -> int:
        return 1 if self.samples.ndim == 1 else self.samples.shape[1]

    @property
    def duration(self) -> float:
        return self.n / self.sr

    @property
    def t(self) -> np.ndarray:
        """Time axis in seconds."""
        return np.arange(self.n) / self.sr

    def channel(self, i: int) -> np.ndarray:
        if self.samples.ndim == 1:
            if i != 0:
                raise IndexError("mono signal has only channel 0")
            return self.samples
        return self.samples[:, i]

    def iter_channels(self):
        for i in range(self.channels):
            yield self.channel(i)

    def mono(self) -> Signal:
        if self.samples.ndim == 1:
            return self
        return self.with_samples(self.samples.mean(axis=1))

    def with_samples(self, samples: np.ndarray, sr: int | None = None) -> Signal:
        return replace(self, samples=samples, sr=self.sr if sr is None else sr)

    def normalized(self, peak: float = 0.99) -> Signal:
        m = np.max(np.abs(self.samples)) if self.n else 0.0
        return self if m == 0 else self.with_samples(self.samples * (peak / m))

    @staticmethod
    def from_channels(channels: list[np.ndarray], sr: int, meta: dict | None = None) -> Signal:
        if len(channels) == 1:
            return Signal(channels[0], sr, dict(meta or {}))
        n = max(len(c) for c in channels)
        data = np.zeros((n, len(channels)))
        for i, c in enumerate(channels):
            data[: len(c), i] = c
        return Signal(data, sr, dict(meta or {}))
