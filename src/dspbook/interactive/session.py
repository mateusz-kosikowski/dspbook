"""A session: source, chain and analyzer, with their parameter values.

The desktop app edits a ``Session``; the notebooks build one in a line. A
session can be saved as a JSON preset, loaded back, rendered offline, and
written out as the ``dspbook`` commands that give the same result, so
anything set up in the app can be repeated in the terminal or a script.

JSON format (``version`` 1)::

    {"version": 1, "sr": 48000,
     "source": {"kind": "demo", "name": "drum-loop-120"},
     "chain": [{"name": "biquad", "params": {"f0": 800.0}, "bypass": false}],
     "analyzer": {"name": "spectrum", "params": {}}}

Only parameters that differ from the defaults are stored.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..core.chain import run_chain
from ..core.io import read_wav
from ..core.plugin import Analyzer, Generator, Instrument, ParamValue, Plugin, Transform
from ..core.registry import get
from ..core.signal import Signal

VERSION = 1
SOURCE_KINDS = ("demo", "file", "generator", "instrument", "input")
PLUGIN_SOURCES = ("generator", "instrument")      # kinds with a plugin, its params and a duration
# Characters with a meaning in a chain spec: a value containing them cannot
# be written as `dspbook chain "..."`.
SPEC_SPECIAL = set(",|=")


@dataclass
class Stage:
    """One plugin with its non-default parameter values."""

    name: str
    params: dict[str, ParamValue] = field(default_factory=dict)
    bypass: bool = False

    def plugin_class(self) -> type[Plugin]:
        return get(self.name)

    def create(self, sr: int) -> Plugin:
        return self.plugin_class()(sr, **self.params)

    def set(self, name: str, value: Any) -> None:
        """Set a parameter (validated alone; cross checks run in ``create``)."""
        spec = self.plugin_class().spec()
        if name not in spec:
            raise ValueError(f"{self.name}: unknown parameter {name!r}")
        value = spec[name].coerce(value)
        if value == spec[name].default:
            self.params.pop(name, None)
        else:
            self.params[name] = value

    def spec_text(self) -> str:
        """``name:key=value,...`` as used by ``dspbook chain``."""
        parts = []
        for key, value in self.params.items():
            text = _format_value(value)
            if SPEC_SPECIAL & set(text):
                raise ValueError(f"{self.name}.{key}={text!r} cannot be written in a chain spec "
                                 f"(it contains one of {''.join(sorted(SPEC_SPECIAL))})")
            parts.append(f"{key}={text}")
        return self.name + (":" + ",".join(parts) if parts else "")

    def to_dict(self) -> dict:
        d = {"name": self.name, "params": dict(self.params)}
        if self.bypass:
            d["bypass"] = True
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Stage:
        stage = cls(str(d["name"]), bypass=bool(d.get("bypass", False)))
        stage.plugin_class()                      # an unknown name fails here, not later
        for key, value in dict(d.get("params", {})).items():
            stage.set(key, value)
        return stage


@dataclass
class Source:
    """Where the sound comes from.

    ``kind`` is ``"demo"`` (``name`` = a demo-kit sound), ``"file"`` (``name``
    = a WAV path), ``"generator"`` (``name`` = a generator plugin, with
    ``params`` and ``duration``), ``"instrument"`` (an instrument played
    from a keyboard; offline it plays its own ``generate``, e.g. the
    ``notes`` pattern of ``polysynth``) or ``"input"`` (the audio interface;
    live only, cannot be rendered offline).
    """

    kind: str = "demo"
    name: str = "drum-loop-120"
    params: dict[str, ParamValue] = field(default_factory=dict)
    duration: float = 2.0

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"source kind must be one of {SOURCE_KINDS}, got {self.kind!r}")

    def load(self, sr: int) -> Signal:
        if self.kind == "demo":
            kit = _demo_kit(sr)
            if self.name not in kit:
                raise ValueError(f"no demo sound {self.name!r}; available: {', '.join(kit)}")
            return kit[self.name]
        if self.kind == "file":
            return read_wav(self.name)
        if self.kind in PLUGIN_SOURCES:
            cls = get(self.name)
            kind = Instrument if self.kind == "instrument" else Generator
            if not issubclass(cls, kind):
                raise ValueError(f"{self.name!r} is not a{'n' if self.kind == 'instrument' else ''} "
                                 f"{self.kind}")
            return cls(sr, **self.params).generate(self.duration)
        raise ValueError("the audio input is live only; it cannot be rendered offline")

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"kind": self.kind, "name": self.name}
        if self.kind in PLUGIN_SOURCES:
            d["params"] = dict(self.params)
            d["duration"] = self.duration
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Source:
        src = cls(str(d.get("kind", "demo")), str(d.get("name", "")),
                  duration=float(d.get("duration", 2.0)))
        if src.kind in PLUGIN_SOURCES:
            gen = Stage(src.name)
            for key, value in dict(d.get("params", {})).items():
                gen.set(key, value)
            src.params = gen.params
        return src


@dataclass
class Session:
    sr: int = 48000
    source: Source = field(default_factory=Source)
    chain: list[Stage] = field(default_factory=list)
    analyzer: Stage | None = None

    # --- building and running --------------------------------------------
    def add(self, name: str, **params: Any) -> Stage:
        """Append a chain stage (a Transform or Processor)."""
        cls = get(name)
        if not issubclass(cls, Transform):
            raise ValueError(f"{name!r} is a {cls.category} plugin and cannot be chained")
        stage = Stage(name)
        for key, value in params.items():
            stage.set(key, value)
        self.chain.append(stage)
        return stage

    def build_chain(self, sr: int | None = None) -> list[Transform]:
        """Plugin instances of the active (not bypassed) stages."""
        return [s.create(sr or self.sr) for s in self.chain if not s.bypass]

    def render(self, source: Signal | None = None) -> Signal:
        """The source through the active stages, offline (tails included)."""
        sig = source if source is not None else self.source.load(self.sr)
        chain = self.build_chain(sig.sr)
        return run_chain(chain, sig) if chain else sig

    def analyze(self, signal: Signal | None = None) -> tuple[Analyzer, dict]:
        if self.analyzer is None:
            raise ValueError("the session has no analyzer")
        sig = signal if signal is not None else self.render()
        plugin = self.analyzer.create(sig.sr)
        if not isinstance(plugin, Analyzer):
            raise ValueError(f"{self.analyzer.name!r} is not an analyzer")
        return plugin, plugin.analyze(sig)

    # --- presets ------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"version": VERSION, "sr": self.sr, "source": self.source.to_dict(),
             "chain": [s.to_dict() for s in self.chain]}
        if self.analyzer is not None:
            d["analyzer"] = {"name": self.analyzer.name, "params": dict(self.analyzer.params)}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Session:
        """A session from a preset; a malformed one raises ValueError (an
        unknown plugin: LookupError)."""
        if not isinstance(d, dict):
            raise ValueError("a preset must be a JSON object")
        version = d.get("version")
        if version != VERSION:
            raise ValueError(f"unsupported preset version {version!r} (expected {VERSION})")
        chain, an, src = d.get("chain", []), d.get("analyzer"), d.get("source", {})
        if not isinstance(chain, list) or not all(isinstance(s, dict) for s in chain):
            raise ValueError("'chain' must be a list of stages")
        if not isinstance(src, dict) or not (an is None or isinstance(an, dict)):
            raise ValueError("'source' and 'analyzer' must be objects")
        try:
            session = cls(
                sr=int(d.get("sr", 48000)),
                source=Source.from_dict(src),
                chain=[Stage.from_dict(s) for s in chain],
                analyzer=Stage.from_dict(an) if an else None,
            )
        except (TypeError, AttributeError, KeyError) as e:
            raise ValueError(f"malformed preset: {e}") from None
        if session.sr <= 0:
            raise ValueError(f"the sampling rate must be positive, got {session.sr}")
        for st in session.chain:
            if not issubclass(st.plugin_class(), Transform):
                raise ValueError(f"{st.name!r} is a {st.plugin_class().category} plugin "
                                 "and cannot be a stage of the chain")
        if session.analyzer is not None \
                and not issubclass(session.analyzer.plugin_class(), Analyzer):
            raise ValueError(f"{session.analyzer.name!r} is not an analyzer")
        return session

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Session:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # --- the same thing on the command line --------------------------------
    def chain_spec(self) -> str:
        """The active stages as a ``dspbook chain`` spec."""
        return " | ".join(s.spec_text() for s in self.chain if not s.bypass)

    def commands(self, output: str = "wynik.wav") -> list[str]:
        """``dspbook`` commands that reproduce this session offline.

        The files are written as 32-bit float, so samples beyond ±1 are kept
        (as in ``render``) instead of being clipped by an int16 file.
        """
        cmds = []
        if self.source.kind == "demo":
            cmds.append(f"dspbook samples generate --sr {self.sr}")
            src = f"samples/generated/{self.source.name}.wav"
        elif self.source.kind == "file":
            src = self.source.name
        elif self.source.kind in PLUGIN_SOURCES:      # an instrument: its own generate()
            src = "zrodlo.wav"
            cmds.append(" ".join([
                "dspbook gen", shlex.quote(self.source.name), "-o", src,
                "-d", f"{self.source.duration:g}", "--sr", str(self.sr), "--subtype float32",
                *_param_args(self.source.params),
            ]))
        else:
            raise ValueError("the audio input is live only; use `dspbook live` for one processor")
        spec = self.chain_spec()
        out = src
        if spec:
            cmds.append(f"dspbook chain {shlex.quote(spec)} -i {shlex.quote(src)} "
                        f"-o {shlex.quote(output)} --subtype float32")
            out = output
        if self.analyzer is not None:
            cmds.append(" ".join(["dspbook analyze", shlex.quote(self.analyzer.name),
                                  "-i", shlex.quote(out), *_param_args(self.analyzer.params)]))
        return cmds


@lru_cache(maxsize=2)
def _demo_kit(sr: int) -> dict[str, Signal]:
    from .. import samples

    return samples.demo_kit(sr)


def demo_names(sr: int = 48000) -> list[str]:
    return list(_demo_kit(sr))


def _format_value(value: ParamValue) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}" if float(f"{value:g}") == value else repr(value)
    return str(value)


def _param_args(params: dict[str, ParamValue]) -> list[str]:
    return [f"-p {shlex.quote(f'{k}={_format_value(v)}')}" for k, v in params.items()]
