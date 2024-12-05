"""Controls for plugin parameters, shared by the notebooks and the desktop app.

``Control.from_param`` decides how a ``Param`` is shown: a slider (linear or
logarithmic), an integer box, a list of choices, a switch or a text field.
The front ends only draw what it describes, so every plugin, including user
plugins, gets the same controls in both.

A slider covers a *soft* range: the useful part of the parameter's range.
Values outside it but within the hard bounds (``Param.min``/``max``) can
still be typed into the number box next to the slider.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..core.plugin import Param, ParamValue

# Times: a slider starting at 0 starts at this floor instead and is
# logarithmic (0 itself can still be typed into the number box).
LOG_FLOOR = {"ms": 0.1, "s": 0.001}
# A slider whose range spans this many times its lower end is logarithmic.
LOG_RATIO = 100
# Highest sampling rate offered for a sampling-rate parameter (int, Hz).
MAX_SR = 192000
# Parameters with a power-of-two default and one of these names (FFT size,
# frame, partition) are offered as a list of powers of two.
POW2_NAMES = {"n_fft", "frame", "block"}
# Half-width of the slider for a float with default 0 and no bounds.
ZERO_SPAN = {"dB": 24.0}
SLIDER_STEPS = 1000          # resolution of a slider position
MAX_INT_SLIDER_SPAN = 128    # wider integer ranges get a number box instead


@dataclass(frozen=True)
class Control:
    """How one parameter is shown and edited.

    ``kind`` is one of ``"slider"`` (float, or int with a small range),
    ``"number"`` (int without a useful slider), ``"choice"``, ``"switch"``
    and ``"text"``. For sliders, ``lo``/``hi`` is the soft range and
    ``scale`` is ``"lin"`` or ``"log"``; ``hard_lo``/``hard_hi`` are the
    parameter's own bounds (``None`` = unbounded).
    """

    name: str
    kind: str
    default: ParamValue
    unit: str = ""
    doc: str = ""
    scale: str = "lin"
    lo: float | None = None
    hi: float | None = None
    hard_lo: float | None = None
    hard_hi: float | None = None
    step: float | None = None
    integer: bool = False
    options: tuple[ParamValue, ...] = ()

    @classmethod
    def from_param(cls, param: Param, sr: int = 48000) -> Control:
        base = dict(name=param.name, default=param.default, unit=param.unit, doc=param.doc,
                    hard_lo=param.min, hard_hi=param.max)
        kind = type(param.default)
        if param.choices:
            return cls(kind="choice", options=tuple(param.choices), **base)
        if kind is bool:
            return cls(kind="switch", **base)
        if kind is str:
            return cls(kind="text", **base)
        integer = kind is int
        if integer and param.name in POW2_NAMES and _is_pow2(param.default):
            return cls(kind="choice", options=_powers_of_two(param), integer=True, **base)
        lo, hi = _soft_range(param, sr)
        if integer and (lo is None or hi is None or hi - lo > MAX_INT_SLIDER_SPAN):
            return cls(kind="number", integer=True, lo=lo, hi=hi, step=1, **base)
        if lo > 0 and hi / lo >= LOG_RATIO:
            # step = None: a logarithmic slider has no uniform step
            return cls(kind="slider", scale="log", lo=lo, hi=hi, integer=integer, **base)
        step = 1 if integer else _nice_step((hi - lo) / SLIDER_STEPS)
        return cls(kind="slider", lo=lo, hi=hi, step=step, integer=integer, **base)

    @property
    def label(self) -> str:
        return f"{self.name} [{self.unit}]" if self.unit else self.name

    def clamp(self, value: float) -> float:
        """Clamp to the hard bounds (the soft range does not limit typed values)."""
        if self.hard_lo is not None:
            value = max(value, self.hard_lo)
        if self.hard_hi is not None:
            value = min(value, self.hard_hi)
        return value

    def to_position(self, value: float) -> int:
        """Slider position (0..SLIDER_STEPS) of ``value``, clipped to the soft range."""
        if self.kind != "slider":
            raise TypeError(f"{self.name}: not a slider")
        v = min(max(float(value), self.lo), self.hi)
        if self.scale == "log":
            t = math.log(v / self.lo) / math.log(self.hi / self.lo)
        else:
            t = (v - self.lo) / (self.hi - self.lo)
        return round(t * SLIDER_STEPS)

    def from_position(self, pos: int) -> ParamValue:
        """Value at slider position ``pos``, rounded to a readable number."""
        if self.kind != "slider":
            raise TypeError(f"{self.name}: not a slider")
        t = min(max(pos, 0), SLIDER_STEPS) / SLIDER_STEPS
        if self.scale == "log":
            v = _round_sig(self.lo * (self.hi / self.lo) ** t, 3)
        else:
            v = self.lo + t * (self.hi - self.lo)
            v = round(v / self.step) * self.step
        v = self.clamp(min(max(v, self.lo), self.hi))
        return int(round(v)) if self.integer else float(_round_sig(v, 6))


def controls_for(plugin_cls, sr: int = 48000) -> list[Control]:
    """Controls for every parameter of a plugin class, in declaration order."""
    return [Control.from_param(p, sr) for p in plugin_cls.params]


def _soft_range(param: Param, sr: int) -> tuple[float | None, float | None]:
    """The useful range of a numeric parameter (``None`` = no useful bound).

    Frequencies without a maximum stop below Nyquist; a sampling rate (an
    integer in Hz) goes up to ``MAX_SR``; times without a maximum go up to
    1000 ms or 10 s; other unbounded values get a range around their
    default: ±``ZERO_SPAN`` (±24 dB for decibels) for a default of 0 with no
    bounds. Integer seeds and counts with default 0 and no maximum get no
    range. A float range is never empty and holds the default (except that
    a logarithmic slider cannot reach 0; it can still be typed).
    """
    lo, hi, d = param.min, param.max, float(param.default)
    integer = type(param.default) is int
    if hi is None and d == 0 and integer:
        return (None if lo is None else float(lo)), None
    if param.unit == "Hz":
        if integer:
            return float(lo or 1), float(max(MAX_SR, d))
        if hi is None:
            hi = 0.45 * sr
        if lo is None or lo < 20:
            # audio frequencies from 20 Hz; LFO rates (max ~10 Hz) from max/1000
            floor = 20.0 if hi >= 2000 else hi / 1000
            lo = max(lo or 0.0, min(floor, d) if d > 0 else floor)
        return float(lo), float(hi)
    if hi is None and lo is None and d == 0 and param.unit not in LOG_FLOOR:
        span = ZERO_SPAN.get(param.unit, 1.0)
        return -span, span
    if hi is None:
        hi = max(10 * abs(d), 1.0)
        if param.unit in LOG_FLOOR:
            hi = max(hi, {"ms": 1000.0, "s": 10.0}[param.unit])
    if lo is None:
        lo = -hi if d < 0 else 0.0
        if lo > d or lo >= hi:
            # e.g. max = 0 and default -20 dB: reach as far below the default
            lo = min(d, hi) - max(abs(d), 1.0)
    lo, hi = float(lo), float(hi)
    if param.unit in LOG_FLOOR and lo <= 0:
        floor = LOG_FLOOR[param.unit]
        lo = min(floor, d) if d > 0 else floor
    if hi <= lo:
        hi = lo + max(abs(lo), 1.0)
    return lo, hi


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _powers_of_two(param: Param) -> tuple[int, ...]:
    lo = int(param.min) if param.min is not None else min(16, int(param.default))
    hi = int(param.max) if param.max is not None else max(65536, int(param.default))
    k = max(1, lo)
    k = 1 << (k - 1).bit_length()
    out = []
    while k <= hi:
        out.append(k)
        k *= 2
    return tuple(out)


def _nice_step(raw: float) -> float:
    """The 1-2-5 step closest to ``raw`` from below."""
    if raw <= 0:
        return 1.0
    e = math.floor(math.log10(raw))
    for m in (5, 2, 1):
        if m * 10 ** e <= raw:
            return m * 10 ** e
    return 10 ** e


def _round_sig(x: float, digits: int) -> float:
    if x == 0:
        return 0.0
    return round(x, digits - 1 - math.floor(math.log10(abs(x))))
