"""Chains of transforms and processors, parsed from a compact text spec.

Spec syntax: ``name:key=value,key=value | name2 | ...``, for example::

    biquad:kind=lowpass,f0=2000 | compressor:ratio=4 | gain:db=3
"""

from __future__ import annotations

from .plugin import Transform
from .registry import get
from .signal import Signal


def parse_spec(spec: str) -> list[tuple[str, dict[str, str]]]:
    stages = []
    for part in spec.split("|"):
        part = part.strip()
        if not part:
            continue
        name, _, args = part.partition(":")
        if not name.strip():
            raise ValueError(f"missing plugin name in {part!r}")
        params = {}
        for kv in filter(None, (a.strip() for a in args.split(","))):
            key, sep, value = kv.partition("=")
            if not sep or not key.strip():
                raise ValueError(f"expected key=value in {part!r}, got {kv!r}")
            params[key.strip()] = value.strip()
        stages.append((name.strip(), params))
    if not stages:
        raise ValueError("empty chain")
    return stages


def build_chain(spec: str, sr: int) -> list[Transform]:
    chain = []
    for name, params in parse_spec(spec):
        cls = get(name)
        if not issubclass(cls, Transform):
            raise ValueError(f"{name!r} is a {cls.category} plugin and cannot be chained")
        chain.append(cls(sr, **params))
    return chain


def run_chain(chain: list[Transform], signal: Signal) -> Signal:
    for stage in chain:
        if stage.sr != signal.sr:
            # Stages after a resampler need to run at the new rate.
            stage = type(stage)(signal.sr, **stage.param_values())
        signal = stage.apply(signal)
    return signal
