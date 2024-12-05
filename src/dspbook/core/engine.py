"""Live audio engine: a source through a chain of processors to the sound card.

``LiveEngine`` is what ``dspbook live`` and the desktop app run on. Unlike a
plain callback it can be reconfigured while it plays:

* the source (a sound in memory, looped or not, the audio input, or an
  instrument played from a keyboard) and the chain are swapped as one ``Program`` object, so the audio thread always
  sees a source and a chain that belong together;
* stages keep their state when the chain around them changes, and every
  stage can be bypassed (``set_bypass``); ``bypass_all`` is the A/B switch;
* switching between a sound in memory and the audio input while playing
  reopens the stream (an output-only stream has no input);
* meters (peak levels, block load per stage, under/overflows, the last
  output samples for a scope) are written by the audio thread into
  preallocated arrays and read by the GUI without locks.

The audio thread never allocates a plugin or touches the GUI: stages are
prepared for their channel count in the thread that builds the program.
``render_block`` is the whole callback body, so the engine can be tested
without a sound card.
"""

from __future__ import annotations

import contextlib
import time
from collections import deque
from types import SimpleNamespace
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .plugin import Instrument, Processor
from .signal import Signal

SCOPE_SAMPLES = 8192         # output kept for the scope and spectrum views


class LiveStage:
    """One processor in a live chain.

    A processor with ``multichannel = False`` gets one instance per channel,
    as in ``Processor.apply``; ``set_param`` reaches all of them.
    """

    def __init__(self, processor: Processor) -> None:
        if not isinstance(processor, Processor):
            raise TypeError(f"{getattr(processor, 'name', processor)!r} is not a block processor")
        self.processor = processor
        self.instances: list[Processor] = [processor]
        self.bypass = False
        self.load = 0.0                      # smoothed share of the block budget
        self.in_channels = 1

    @property
    def name(self) -> str:
        return self.processor.name

    def prepare(self, channels: int) -> int:
        """Make instances for ``channels`` input channels; return output channels."""
        p = self.processor
        if p.multichannel:
            self.in_channels = channels
            return p.output_channels(channels)
        insts = list(self.instances[:channels])
        if len(insts) < channels:
            # Built in one step from the applied and queued values together:
            # replaying queued changes one by one could pass through a
            # combination that validate() rejects.
            with p._request_lock:
                values = p._requested_values()
            while len(insts) < channels:
                insts.append(type(p)(p.sr, **values))
        # A new list, assigned at once: the audio thread may be iterating the old one.
        self.instances = insts
        self.in_channels = channels
        return channels

    def set_param(self, name: str, value) -> None:
        """Validated once (on the first instance), then queued for all."""
        for inst in self.instances:
            inst.set_param(name, value)

    def reset(self) -> None:
        for inst in self.instances:
            inst.reset()

    def latency(self) -> int:
        return self.processor.latency()

    def process(self, x: np.ndarray) -> np.ndarray:
        """``x`` has shape (n, channels); the result too."""
        if self.processor.multichannel:
            y = np.asarray(self.instances[0].process(x))
            return y[:, None] if y.ndim == 1 else y
        insts = self.instances
        y = x.copy()
        # During a source swap one block may have more channels than instances
        # (or fewer): channels without an instance pass through for that block.
        for c, inst in enumerate(insts[:x.shape[1]]):
            y[:, c] = inst.process(x[:, c])
        return y


class BufferSource:
    """A signal in memory, played once or looped."""

    live_input = False

    def __init__(self, signal: Signal, loop: bool = True) -> None:
        x = signal.samples
        self.samples = (x[:, None] if x.ndim == 1 else x).astype(np.float64)
        self.sr = signal.sr
        self.loop = loop
        self.pos = 0
        self.finished = False

    @property
    def channels(self) -> int:
        return self.samples.shape[1]

    def read(self, n: int, indata: np.ndarray | None) -> np.ndarray:
        out = np.zeros((n, self.channels))
        total = len(self.samples)
        if total == 0:
            self.finished = True
            return out
        done = 0
        while done < n:
            if self.pos >= total:
                if not self.loop:
                    self.finished = True
                    break                              # silence after the end: tails ring out
                self.pos = 0
            k = min(n - done, total - self.pos)
            out[done:done + k] = self.samples[self.pos:self.pos + k]
            self.pos += k
            done += k
        return out

    def rewind(self) -> None:
        self.pos, self.finished = 0, False


class InputSource:
    """The audio interface's input."""

    live_input = True
    finished = False

    def __init__(self, channels: int = 1) -> None:
        if channels < 1:
            raise ValueError("the input needs at least one channel")
        self.channels = channels

    def read(self, n: int, indata: np.ndarray | None) -> np.ndarray:
        if indata is None:
            return np.zeros((n, self.channels))
        return np.asarray(indata[:, :self.channels], dtype=np.float64)


class InstrumentSource:
    """An instrument played live (mono).

    Notes and parameter changes may come from any thread (the GUI, a MIDI
    callback); they are queued and applied by the audio thread at the start
    of the next block, so the instrument is only ever touched by one thread.
    A parameter value is validated when it is queued.
    """

    live_input = False
    finished = False
    channels = 1

    def __init__(self, instrument: Instrument) -> None:
        if not isinstance(instrument, Instrument):
            raise TypeError(f"{getattr(instrument, 'name', instrument)!r} is not an instrument")
        self.instrument = instrument
        self.sr = instrument.sr
        self._events: deque = deque()            # append and popleft are thread-safe
        self._requested: dict = {}               # the newest value queued for each parameter
        self.sounding: set[int] = set()          # notes on (written by the audio thread)

    def note_on(self, note: int, velocity: float = 1.0) -> None:
        self._events.append(("on", int(note), float(velocity)))

    def note_off(self, note: int) -> None:
        self._events.append(("off", int(note), 0.0))

    def all_notes_off(self) -> None:
        self._events.append(("panic", 0, 0.0))

    def set_param(self, name: str, value) -> None:
        """Checked now, against the values queued before it (which the
        instrument will have by the time this one is applied)."""
        inst = self.instrument
        spec = inst.spec()
        if name not in spec:
            raise ValueError(f"{inst.name}: unknown parameter {name!r}")
        value = spec[name].coerce(value)
        inst.validate(SimpleNamespace(**{**vars(inst.p), **self._requested, name: value}))
        self._requested[name] = value
        self._events.append(("param", name, value))

    def apply_events(self) -> None:
        inst = self.instrument
        while self._events:
            kind, a, b = self._events.popleft()
            if kind == "on":
                inst.note_on(a, b)
                self.sounding.add(a)
            elif kind == "off":
                inst.note_off(a)
                self.sounding.discard(a)
            elif kind == "panic":
                for note in sorted(self.sounding):
                    inst.note_off(note)
                self.sounding.clear()
            else:
                try:
                    inst.set_param(a, b)
                except ValueError:
                    pass                         # checked when queued; never stop the audio

    def read(self, n: int, indata: np.ndarray | None) -> np.ndarray:
        self.apply_events()
        return np.asarray(self.instrument.render(n), dtype=np.float64).reshape(n, 1)


@dataclass(frozen=True)
class Program:
    """A source and the chain it feeds, swapped into the engine as one."""

    source: BufferSource | InputSource | InstrumentSource
    stages: tuple[LiveStage, ...]
    out_channels: int                    # channels at the end of the chain


@dataclass
class Meters:
    """Written by the audio thread, read by the GUI (no locks: a torn read
    only shows a slightly stale value)."""

    peak_in: float = 0.0
    peak_out: float = 0.0
    load: float = 0.0                    # whole chain, smoothed share of the budget
    blocks: int = 0
    xruns: int = 0                       # callbacks with an under/overflow flag
    clipped: int = 0                     # blocks with samples beyond ±1 (or not finite)
    scope: np.ndarray = field(default_factory=lambda: np.zeros(SCOPE_SAMPLES))
    scope_pos: int = 0

    def scope_snapshot(self) -> np.ndarray:
        """The last ``SCOPE_SAMPLES`` output samples (mono mix), oldest first."""
        return np.roll(self.scope, -self.scope_pos)


class LiveEngine:
    LOAD_SMOOTHING = 0.9                 # one-pole smoothing of the load meters

    def __init__(self, sr: int = 48000, block_size: int = 512, out_channels: int = 2) -> None:
        if block_size < 1 or out_channels < 1:
            raise ValueError("block_size and out_channels must be at least 1")
        self.sr, self.block_size, self.out_channels = int(sr), int(block_size), int(out_channels)
        self.meters = Meters()
        self.bypass_all = False
        self.error: BaseException | None = None
        self.latency: tuple[float, float] | float | None = None
        self._program: Program | None = None
        self._stream = None
        self._device = None
        self._in_channels: int | None = None
        self._stack: contextlib.ExitStack | None = None

    # --- configuration (any thread except the audio one) -------------------
    @property
    def program(self) -> Program | None:
        return self._program

    def configure(self, source: BufferSource | InputSource | InstrumentSource,
                  stages: Sequence[LiveStage]) -> Program:
        """Install a new source and chain at the next block.

        Stages already in use keep their state; new stages start reset.
        Bypassed stages are skipped when channel counts are worked out (they
        pass their input through), so ``set_bypass`` re-runs this. If the
        engine is playing and the source switches between the audio input
        and a sound in memory (or needs more input channels), the stream is
        reopened.
        """
        if isinstance(source, (BufferSource, InstrumentSource)) and source.sr != self.sr:
            raise ValueError(f"the source is {source.sr} Hz, the engine runs at {self.sr} Hz")
        for st in stages:
            if st.processor.sr != self.sr:
                raise ValueError(f"{st.name} runs at {st.processor.sr} Hz, the engine at {self.sr} Hz")
        ch = source.channels
        for st in stages:
            if not st.bypass:
                ch = st.prepare(ch)
        old = self._program
        prog = Program(source, tuple(stages), ch)
        self._program = prog                     # one assignment: atomic for the audio thread
        if self.running and old is not None and self._stream_mismatch(old.source, source):
            self.start(self._device, self._in_channels)
        return prog

    def _stream_mismatch(self, old, new) -> bool:
        if old.live_input != new.live_input:
            return True
        return new.live_input and new.channels > (self._in_channels or old.channels)

    def set_bypass(self, stage: LiveStage | int, on: bool) -> Program:
        """Bypass a stage (by object or index) and rework the channel counts.

        A stage that changes the channel count (e.g. 2 -> 1) changes what the
        stages after it receive, so they are prepared again here, outside the
        audio thread. For a stage that keeps the count, setting
        ``stage.bypass`` directly is enough.
        """
        prog = self._program
        if prog is None:
            raise RuntimeError("set a source first")
        st = prog.stages[stage] if isinstance(stage, int) else stage
        if st not in prog.stages:
            raise ValueError(f"{st.name} is not in the current chain")
        st.bypass = bool(on)
        return self.configure(prog.source, prog.stages)

    def set_source(self, source: BufferSource | InputSource | InstrumentSource) -> Program:
        stages = self._program.stages if self._program else ()
        return self.configure(source, stages)

    def set_chain(self, stages: Sequence[LiveStage]) -> Program:
        if self._program is None:
            raise RuntimeError("set a source first")
        return self.configure(self._program.source, stages)

    # --- the audio thread ----------------------------------------------------
    def render_block(self, frames: int, indata: np.ndarray | None = None) -> np.ndarray:
        """One block of output, shape (frames, out_channels). The callback body."""
        prog = self._program
        m = self.meters
        if prog is None:
            return np.zeros((frames, self.out_channels))
        t0 = time.perf_counter()
        x = prog.source.read(frames, indata)
        m.peak_in = float(np.max(np.abs(x))) if x.size else 0.0
        y = x
        if not self.bypass_all:
            budget = frames / self.sr
            for st in prog.stages:
                if st.bypass:
                    continue
                ts = time.perf_counter()
                y = st.process(y)
                st.load = self._smooth(st.load, (time.perf_counter() - ts) / budget)
        y = self._fit_channels(y, frames)
        if not np.all(np.isfinite(y)) or np.any(np.abs(y) > 1.0):
            m.clipped += 1
            y = np.clip(np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        m.peak_out = float(np.max(np.abs(y))) if y.size else 0.0
        self._scope(y.mean(axis=1))
        m.blocks += 1
        m.load = self._smooth(m.load, (time.perf_counter() - t0) / (frames / self.sr))
        return y

    def _fit_channels(self, y: np.ndarray, frames: int) -> np.ndarray:
        """Mono goes to every output channel; extra channels are dropped."""
        if y.shape[1] == self.out_channels:
            return y
        if y.shape[1] == 1:
            return np.repeat(y, self.out_channels, axis=1)
        if y.shape[1] > self.out_channels:
            return y[:, :self.out_channels]
        out = np.zeros((frames, self.out_channels))
        out[:, :y.shape[1]] = y
        return out

    def _scope(self, mono: np.ndarray) -> None:
        m = self.meters
        n = len(mono)
        if n >= SCOPE_SAMPLES:
            m.scope[:] = mono[-SCOPE_SAMPLES:]
            m.scope_pos = 0
            return
        end = m.scope_pos + n
        if end <= SCOPE_SAMPLES:
            m.scope[m.scope_pos:end] = mono
        else:
            k = SCOPE_SAMPLES - m.scope_pos
            m.scope[m.scope_pos:] = mono[:k]
            m.scope[:n - k] = mono[k:]
        m.scope_pos = end % SCOPE_SAMPLES

    def _smooth(self, old: float, new: float) -> float:
        a = self.LOAD_SMOOTHING
        return a * old + (1 - a) * new

    # --- the sound card ----------------------------------------------------
    @property
    def running(self) -> bool:
        return self._stream is not None and bool(getattr(self._stream, "active", False))

    def start(self, device=None, in_channels: int | None = None) -> None:
        """Open the sound card and start playing the current program.

        The input is opened only when the source is the audio input
        (``in_channels`` defaults to the source's channel count).
        """
        try:
            import sounddevice as sd
        except ImportError as e:
            raise RuntimeError('live audio needs sounddevice: pip install -e ".[realtime]" '
                               "in the repository") from e
        if self._program is None:
            raise RuntimeError("set a source first")
        self.stop()
        self.error = None
        self._device, self._in_channels = device, in_channels
        src = self._program.source
        needs_input = src.live_input
        ins = (in_channels or src.channels) if needs_input else 0

        def callback(indata, outdata, frames, time_info, status):
            if status:
                self.meters.xruns += 1
            try:
                y = self.render_block(frames, indata if needs_input else None)
                outdata[:] = y.astype(np.float32)
            except Exception as e:                # never let an exception escape into PortAudio
                self.error = e
                outdata.fill(0)
                raise sd.CallbackAbort from e

        def out_callback(outdata, frames, time_info, status):
            callback(None, outdata, frames, time_info, status)

        # latency="low": sounddevice defaults to "high", which adds far more delay than 2B/fs.
        if needs_input:
            stream = sd.Stream(samplerate=self.sr, blocksize=self.block_size,
                               channels=(ins, self.out_channels), dtype="float32",
                               device=device, callback=callback, latency="low")
        else:
            stream = sd.OutputStream(samplerate=self.sr, blocksize=self.block_size,
                                     channels=self.out_channels, dtype="float32",
                                     device=device, callback=out_callback, latency="low")
        self._stack = contextlib.ExitStack()
        self._stream = self._stack.enter_context(stream)
        self.latency = getattr(stream, "latency", None)

    def stop(self) -> None:
        if self._stack is not None:
            stack, self._stack, self._stream = self._stack, None, None
            stack.close()

    def chain_latency(self) -> int:
        """Samples of delay added by the active stages (lookahead, block FFT)."""
        prog = self._program
        if prog is None or self.bypass_all:
            return 0
        return sum(st.latency() for st in prog.stages if not st.bypass)
