"""Plugin interfaces.

Five kinds of plugin cover everything in the book:

* ``Generator``  - produces a signal (test signals, synthesizers),
* ``Instrument`` - a Generator that can also be played live (note on/off),
* ``Processor``  - stateful, block-based effect that can run in real time,
* ``Transform``  - offline operation Signal -> Signal,
* ``Analyzer``   - Signal -> results (and an optional plot).

A plugin declares its parameters as a tuple of ``Param``. Values passed to
the constructor are validated and exposed as ``self.p.<name>``.

Lifecycle of a Processor (the real-time contract):

* ``setup()`` turns parameters into coefficients. It must NOT clear state,
  because it runs again whenever a parameter changes while audio plays.
* ``reset()`` clears state (delay lines, filter memories, envelopes).
* ``process(block)`` may be called from the audio thread. Parameter changes
  made with ``set_param`` from any thread are queued and applied at the start
  of the next block, so a block is always computed with one set of values.
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np

from ..dsp.blocks import LinearRamp, ParamQueue
from .signal import Signal

ParamValue = float | int | str | bool
MAX_TAIL_S = 30.0          # apply() never extends a signal by more than this


@dataclass(frozen=True)
class Param:
    name: str
    default: ParamValue
    doc: str = ""
    unit: str = ""
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] = ()

    def coerce(self, value: Any) -> ParamValue:
        """Convert ``value`` (possibly a string from the CLI) and validate it."""
        try:
            value = self._convert(value)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"{self.name}: {e}") from None
        if self.choices and value not in self.choices:
            raise ValueError(f"{self.name}: {value!r} is not one of {self.choices}")
        if self.min is not None and value < self.min:
            raise ValueError(f"{self.name}: {value} is below the minimum {self.min}")
        if self.max is not None and value > self.max:
            raise ValueError(f"{self.name}: {value} is above the maximum {self.max}")
        return value

    def _convert(self, value: Any) -> ParamValue:
        kind = type(self.default)
        if kind is bool:
            if isinstance(value, str):
                v = value.strip().lower()
                if v not in ("1", "0", "true", "false", "yes", "no", "on", "off"):
                    raise ValueError(f"expected a boolean, got {value!r}")
                return v in ("1", "true", "yes", "on")
            return bool(value)
        if kind in (int, float):
            f = float(value)
            if not math.isfinite(f):
                raise ValueError(f"expected a finite number, got {value!r}")
            if kind is int:
                if f != int(f):
                    raise ValueError(f"expected an integer, got {value!r}")
                return int(f)
            return f
        return str(value)

    def describe(self) -> str:
        rng = ""
        if self.choices:
            rng = " {" + ", ".join(self.choices) + "}"
        elif self.min is not None or self.max is not None:
            lo = "" if self.min is None else f"{self.min:g}"
            hi = "" if self.max is None else f"{self.max:g}"
            rng = f" [{lo}..{hi}]"
        unit = f" {self.unit}" if self.unit else ""
        return f"{self.name}={self.default!r}{unit}{rng}  {self.doc}"


class Plugin(ABC):
    name: ClassVar[str]
    category: ClassVar[str]
    summary: ClassVar[str] = ""
    chapter: ClassVar[int | None] = None
    params: ClassVar[tuple[Param, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        names = [p.name for p in cls.params]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise TypeError(f"{cls.__qualname__}: duplicate parameter name(s) {dup}")

    def __init__(self, sr: int, **values: Any) -> None:
        if isinstance(sr, bool) or not isinstance(sr, (int, float, np.integer, np.floating)) \
                or not math.isfinite(sr) or sr <= 0:
            raise ValueError(f"sampling rate must be a positive number, got {sr!r}")
        self.sr = int(sr)
        spec = self.spec()
        unknown = set(values) - set(spec)
        if unknown:
            raise ValueError(f"{self.name}: unknown parameter(s) {sorted(unknown)}")
        p = SimpleNamespace(
            **{name: prm.coerce(values.get(name, prm.default)) for name, prm in spec.items()}
        )
        self.validate(p)
        self.p = p
        self.setup()

    @classmethod
    def spec(cls) -> dict[str, Param]:
        return {p.name: p for p in cls.params}

    def validate(self, p: SimpleNamespace) -> None:
        """Cross-parameter checks (e.g. low < high); raise ValueError."""

    def setup(self) -> None:
        """Turn parameters into coefficients. Must not clear state."""

    def param_values(self) -> dict[str, ParamValue]:
        return dict(vars(self.p))

    def _checked(self, name: str, value: Any) -> ParamValue:
        spec = self.spec()
        if name not in spec:
            raise ValueError(f"{self.name}: unknown parameter {name!r}")
        value = spec[name].coerce(value)
        trial = SimpleNamespace(**{**self._requested_values(), name: value})
        self.validate(trial)
        return value

    def _requested_values(self) -> dict[str, ParamValue]:
        """The values a new change is validated against."""
        return dict(vars(self.p))

    def set_param(self, name: str, value: Any) -> None:
        """Change a parameter (validated immediately)."""
        setattr(self.p, name, self._checked(name, value))
        self.on_param_change(name)

    def on_param_change(self, name: str) -> None:
        """React to a parameter change. The default recomputes coefficients."""
        self.setup()


class Generator(Plugin):
    category = "generator"

    @abstractmethod
    def generate(self, duration: float) -> Signal: ...


class Instrument(Generator):
    """A generator that can also be played live: note_on / note_off / render."""

    category = "instrument"

    @abstractmethod
    def note_on(self, note: int, velocity: float = 1.0) -> None: ...

    @abstractmethod
    def note_off(self, note: int) -> None: ...

    @abstractmethod
    def render(self, n: int) -> np.ndarray: ...


class Transform(Plugin):
    """Offline Signal -> Signal operation."""

    category = "transform"

    @abstractmethod
    def apply(self, signal: Signal) -> Signal: ...


class Processor(Transform):
    """Stateful block-based processor.

    Subclasses implement ``process_block``. ``process`` wraps it: it applies
    queued parameter changes, passes empty blocks through, and (for
    ``multichannel`` processors) accepts mono 1-D blocks as one channel.

    Processing a signal in blocks must give the same output as processing it
    in one go, for any block size - the contract real-time audio needs.

    * ``multichannel = False``: blocks are 1-D (one channel); ``apply`` runs
      one instance per channel.
    * ``multichannel = True``: blocks are 2-D ``(n, channels)`` and one
      instance sees all channels (linked dynamics, panning, stereo width).
    * ``smoothed``: parameters that ``ramp(name, n)`` returns as per-sample
      linear ramps, so live changes do not click.
    """

    category = "effect"
    multichannel: ClassVar[bool] = False
    smoothed: ClassVar[tuple[str, ...]] = ()
    ramp_seconds: ClassVar[float] = 0.02

    def __init__(self, sr: int, **values: Any) -> None:
        self._queue = ParamQueue()
        # Latest value requested for each parameter, applied or still queued.
        # A new change is validated against these, so two changes queued
        # before the next block cannot together break validate().
        self._requested: dict[str, ParamValue] = {}
        self._request_lock = threading.Lock()
        super().__init__(sr, **values)
        self.reset()

    def reset(self) -> None:
        """Clear all state. Subclasses with state extend this (call super)."""
        self._ramps = {
            name: LinearRamp(getattr(self.p, name), self.sr, self.ramp_seconds)
            for name in self.smoothed
        }

    def set_param(self, name: str, value: Any) -> None:
        """Thread-safe: validated now, applied at the start of the next block."""
        with self._request_lock:
            value = self._checked(name, value)
            self._requested[name] = value
            self._queue.push(name, value)

    def _requested_values(self) -> dict[str, ParamValue]:
        return {**vars(self.p), **self._requested}

    def apply_pending(self) -> None:
        """Apply queued parameter changes. Called by ``process``."""
        for name, value in self._queue.drain():
            setattr(self.p, name, value)
            if name in self._ramps:
                self._ramps[name].set(value)
            self.on_param_change(name)

    def ramp(self, name: str, n: int) -> np.ndarray:
        return self._ramps[name].next_block(n)

    def output_channels(self, input_channels: int) -> int:
        return input_channels

    def process(self, block: np.ndarray) -> np.ndarray:
        self.apply_pending()
        block = np.asarray(block, dtype=np.float64)
        if not self.multichannel:
            if block.ndim != 1:
                raise ValueError(f"{self.name} processes one channel; got shape {block.shape}")
            return block.copy() if len(block) == 0 else self.process_block(block)
        mono = block.ndim == 1
        x = block[:, None] if mono else block
        if len(x) == 0:
            y = np.zeros((0, self.output_channels(x.shape[1])))
        else:
            y = self.process_block(x)
        return y[:, 0] if mono and y.shape[1] == 1 else y

    @abstractmethod
    def process_block(self, block: np.ndarray) -> np.ndarray: ...

    def latency(self) -> int:
        """Delay in samples between input and output (e.g. block FFT, lookahead)."""
        return 0

    def tail(self) -> float:
        """Seconds of output that continue after the input ends (e.g. reverb)."""
        return 0.0

    def clone(self) -> Processor:
        return type(self)(self.sr, **self.param_values())

    def apply(self, signal: Signal, block_size: int = 1024,
              max_tail_s: float = MAX_TAIL_S) -> Signal:
        """Process a whole signal in blocks."""
        if signal.sr != self.sr:
            raise ValueError(f"{self.name}: signal is {signal.sr} Hz, plugin is {self.sr} Hz")
        if int(block_size) < 1:
            raise ValueError(f"block size must be at least 1, got {block_size}")
        self.apply_pending()
        tail = self.tail()
        tail = max_tail_s if not math.isfinite(tail) else min(max(tail, 0.0), max_tail_s)
        if self.multichannel:
            x = signal.samples if signal.samples.ndim == 2 else signal.samples[:, None]
            return self._run(self.clone(), x, block_size, tail, signal)
        outs = [self._run(self.clone(), c, block_size, tail, None) for c in signal.iter_channels()]
        return Signal.from_channels(outs, signal.sr, signal.meta)

    def _run(self, proc: Processor, x: np.ndarray, block_size: int, tail: float,
             signal: Signal | None):
        lat = proc.latency()
        extra = lat + int(round(tail * self.sr))
        pad = np.zeros((extra,) + x.shape[1:])
        x = np.concatenate([x, pad])
        blocks = [proc.process(x[i:i + block_size]) for i in range(0, len(x), block_size)]
        if blocks:
            y = np.concatenate(blocks)
        else:
            y = np.zeros((0,) + ((proc.output_channels(x.shape[1]),) if x.ndim == 2 else ()))
        y = y[lat:]
        if signal is None:
            return y
        return Signal(y[:, 0] if y.shape[1] == 1 and signal.samples.ndim == 1 else y,
                      signal.sr, signal.meta)


class Analyzer(Plugin):
    category = "analysis"

    @abstractmethod
    def analyze(self, signal: Signal) -> dict[str, Any]: ...

    def plot(self, result: dict[str, Any], ax) -> None:
        raise NotImplementedError(f"{self.name} has no plot")

    def summary_text(self, result: dict[str, Any]) -> str:
        lines = []
        for k, v in result.items():
            if isinstance(v, np.ndarray):
                lines.append(f"{k}: array{v.shape}")
            else:
                lines.append(f"{k}: {v}")
        return "\n".join(lines)
