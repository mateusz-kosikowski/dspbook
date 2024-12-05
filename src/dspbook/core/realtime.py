"""Real-time helpers: parameter smoothing, block-time benchmark, live audio.

``live`` needs the optional ``sounddevice`` package (``pip install -e
".[realtime]"`` in the repository). Everything else runs without an audio device, so the
real-time behaviour of a plugin can be measured on any machine.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..dsp.blocks import LinearRamp
from .plugin import Processor


# Kept for backwards compatibility; the book's version lives in dsp.blocks.
SmoothedValue = LinearRamp


@dataclass(frozen=True)
class BenchResult:
    block_size: int
    sr: int
    budget_ms: float
    mean_ms: float
    p99_ms: float
    max_ms: float

    @property
    def load(self) -> float:
        """Fraction of the per-block time budget used on average."""
        return self.mean_ms / self.budget_ms

    @property
    def safe(self) -> bool:
        return self.max_ms < self.budget_ms

    def __str__(self) -> str:
        return (
            f"block {self.block_size} @ {self.sr} Hz: budget {self.budget_ms:.3f} ms, "
            f"mean {self.mean_ms:.3f} ms ({100 * self.load:.1f}%), "
            f"p99 {self.p99_ms:.3f} ms, max {self.max_ms:.3f} ms -> "
            + ("OK" if self.safe else "DROPOUTS LIKELY")
        )


def bench(proc: Processor, block_size: int = 256, seconds: float = 5.0, seed: int = 0) -> BenchResult:
    """Time ``proc.process`` per block against the real-time budget.

    The budget for one block is ``block_size / sr`` seconds: if processing
    takes longer, the sound card runs out of samples and you hear a dropout.
    Processors that see all channels at once (``multichannel``) get stereo
    noise, the others mono.
    """
    if block_size < 1 or seconds <= 0:
        raise ValueError("block_size must be >= 1 and seconds > 0")
    rng = np.random.default_rng(seed)
    proc.reset()
    n_blocks = max(1, int(seconds * proc.sr / block_size))
    shape = (n_blocks, block_size) + ((2,) if proc.multichannel else ())
    x = 0.1 * rng.standard_normal(shape)
    times = np.empty(n_blocks)
    for i in range(n_blocks):
        t0 = time.perf_counter()
        proc.process(x[i])
        times[i] = time.perf_counter() - t0
    ms = times * 1e3
    return BenchResult(
        block_size=block_size,
        sr=proc.sr,
        budget_ms=1e3 * block_size / proc.sr,
        mean_ms=float(ms.mean()),
        p99_ms=float(np.percentile(ms, 99)),
        max_ms=float(ms.max()),
    )


def live(proc: Processor, block_size: int = 256, device=None, duration: float | None = None,
         channels: int = 1) -> None:
    """Run ``proc`` on the default input and output device.

    Stop with Ctrl+C, or after ``duration`` seconds if given. If ``process``
    raises inside the audio callback, the stream stops and the exception is
    re-raised here instead of leaving the program silently playing nothing.
    Runs on ``LiveEngine``, the engine of the desktop app.
    """
    from .engine import InputSource, LiveEngine, LiveStage

    proc.reset()
    out_channels = proc.output_channels(channels) if proc.multichannel else 1
    in_channels = channels if proc.multichannel else 1
    engine = LiveEngine(proc.sr, block_size, out_channels)
    engine.configure(InputSource(in_channels), [LiveStage(proc)])
    start = time.monotonic()
    try:
        engine.start(device)
        lat = engine.latency
        if lat is not None:
            print(f"stream latency (input, output): {lat[0] * 1000:.1f} ms, {lat[1] * 1000:.1f} ms"
                  if isinstance(lat, (tuple, list)) else f"stream latency: {float(lat) * 1000:.1f} ms")
        while engine.running and (duration is None or time.monotonic() - start < duration):
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
    if engine.error is not None:
        raise RuntimeError(f"{proc.name} failed in the audio callback: {engine.error!r}") from engine.error
    if engine.meters.xruns:
        print(f"{engine.meters.xruns} callback(s) reported under/overflow")
