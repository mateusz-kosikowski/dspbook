"""Pomocnicze funkcje do zajęć w Jupyterze (notebooks/).

Odsłuch, wykresy i panel z suwakami dla dowolnej wtyczki::

    from dspbook.notebook import play, plot_spectrum, panel
    panel("biquad", "drum-loop-120")

Wymaga dodatku ``notebooks`` (``pip install -e ".[notebooks]"``); moduł
importuje IPython i ipywidgets dopiero wtedy, gdy są potrzebne.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.plugin import Analyzer, Generator, Plugin, Processor, Transform
from ..core.registry import get
from ..core.signal import Signal
from ..dsp import spectrum as _spectrum
from ..dsp.response import freq_response, zeros_poles
from ..interactive.controls import Control, controls_for
from ..interactive.session import _demo_kit
from .lang import tr

SR = 48000
FIGSIZE = (8, 3)


# --- sygnały -------------------------------------------------------------------

def as_signal(x: Signal | np.ndarray | str, sr: int = SR) -> Signal:
    """Signal, tablica NumPy (z ``sr``) albo nazwa dźwięku z zestawu przykładów."""
    if isinstance(x, Signal):
        return x
    if isinstance(x, str):
        kit = _demo_kit(sr)
        if x not in kit:
            raise ValueError(tr(f"nie ma dźwięku {x!r}; dostępne: {', '.join(kit)}",
                                f"no sound {x!r}; available: {', '.join(kit)}"))
        return kit[x]
    return Signal(np.asarray(x, dtype=float), sr)


def demo(name: str, sr: int = SR) -> Signal:
    """Dźwięk z zestawu przykładów (te same co ``dspbook samples generate``)."""
    return as_signal(name, sr)


# --- odsłuch -------------------------------------------------------------------

def play(x: Signal | np.ndarray | str, sr: int = SR, *, normalize: bool = False):
    """Odtwarzacz w notatniku (widżet ipywidgets.Audio z plikiem WAV).

    Bez normalizacji (domyślnie) głośność odpowiada poziomowi sygnału, więc
    cichszy sygnał brzmi ciszej; próbki poza [-1, 1] są obcinane, jak
    w przetworniku.
    """
    # Widżet, a nie IPython.display.Audio: kilka sekund dźwięku wyświetlone
    # wewnątrz widżetu Output (panel, interact) zatrzymuje wykonanie
    # notatnika bez przeglądarki (nbclient) do końca limitu czasu.
    import ipywidgets as w
    from IPython.display import Audio

    s = as_signal(x, sr)
    y = s.samples
    if normalize:
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        y = y / peak if peak > 0 else y
    y = np.clip(y, -1.0, 1.0)
    wav = Audio(y.T if y.ndim == 2 else y, rate=s.sr, normalize=False).data
    return w.Audio(value=wav, format="wav", autoplay=False, loop=False)


# --- wykresy -------------------------------------------------------------------

def _axes(ax, figsize=FIGSIZE):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    _, ax = plt.subplots(figsize=figsize, layout="constrained")
    return ax


def plot_signal(x, sr: int = SR, *, start: float = 0.0, length: float | None = None,
                ax=None, label: str | None = None, stem: bool = False):
    """Przebieg w czasie (od ``start`` przez ``length`` sekund)."""
    s = as_signal(x, sr)
    ax = _axes(ax)
    i0 = int(round(start * s.sr))
    i1 = s.n if length is None else min(s.n, i0 + int(round(length * s.sr)))
    t = np.arange(i0, i1) / s.sr
    y = s.mono().samples[i0:i1]
    if stem:
        ax.stem(t * 1e3, y, label=label, basefmt=" ")
        ax.set_xlabel(tr("Czas [ms]", "Time [ms]"))
    else:
        ax.plot(t, y, label=label, lw=0.8)
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))
    ax.set_ylabel(tr("Amplituda", "Amplitude"))
    if label:
        ax.legend()
    return ax


def plot_spectrum(x, sr: int = SR, *, window: str = "hann", n_fft: int | None = None,
                  ax=None, label: str | None = None, log_freq: bool = True,
                  floor_db: float = -120.0):
    """Widmo amplitudowe w dBFS (sinusoida o amplitudzie A daje prążek ≈ A)."""
    s = as_signal(x, sr)
    ax = _axes(ax)
    f, mag = _spectrum.amplitude_spectrum(s.mono().samples, s.sr, window, n_fft)
    db = _spectrum.to_db(mag, floor_db=floor_db)
    if log_freq:
        ax.semilogx(f[1:], db[1:], label=label, lw=0.8)
    else:
        ax.plot(f, db, label=label, lw=0.8)
    ax.set_xlabel(tr("Częstotliwość [Hz]", "Frequency [Hz]"))
    ax.set_ylabel(tr("Amplituda [dBFS]", "Amplitude [dBFS]"))
    ax.set_ylim(bottom=max(floor_db, float(np.min(db)) - 5))
    if label:
        ax.legend()
    return ax


def plot_response(b, a=(1.0,), sr: int = SR, *, ax=None, label: str | None = None,
                  n: int = 4096, ylim: tuple[float, float] | None = None):
    """Charakterystyka amplitudowa |H| w dB.

    ``b`` może być też wtyczką Processor (mierzymy jej odpowiedź impulsową)
    albo macierzą sekcji SOS (wiersze ``[b0 b1 b2 a0 a1 a2]``).
    """
    ax = _axes(ax)
    if isinstance(b, Processor):
        from ..plugins.analysis import measure_response

        _, f, H = measure_response(b, 2 * n)
        f, H = f[:-1], H[:-1]
    else:
        b = np.asarray(b, dtype=float)
        if b.ndim == 2:
            H = np.ones(n, dtype=complex)
            for sec in b:
                f, Hs = freq_response(sec[:3], sec[3:], n, sr)
                H *= Hs
        else:
            f, H = freq_response(b, a, n, sr)
    ax.semilogx(f[1:], _spectrum.to_db(H[1:]), label=label, lw=0.9)
    ax.set_xlabel(tr("Częstotliwość [Hz]", "Frequency [Hz]"))
    ax.set_ylabel("|H| [dB]")
    if ylim:
        ax.set_ylim(*ylim)
    if label:
        ax.legend()
    return ax


def plot_zplane(b, a=(1.0,), *, ax=None):
    """Zera (○) i bieguny (×) na płaszczyźnie z, z okręgiem jednostkowym."""
    ax = _axes(ax, figsize=(3.5, 3.5))
    z, p = zeros_poles(b, a)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="0.6", lw=0.8)
    ax.plot(z.real, z.imag, "o", mfc="none", label=tr("zera", "zeros"))
    ax.plot(p.real, p.imag, "x", label=tr("bieguny", "poles"))
    ax.set_aspect("equal")
    ax.set_xlabel("Re z")
    ax.set_ylabel("Im z")
    r = max(1.1, *(np.abs(np.concatenate([z, p])) * 1.1)) if len(z) + len(p) else 1.1
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.legend(loc="upper right")
    return ax


def compare(*signals, labels: list[str] | None = None, sr: int = SR, window: str = "hann"):
    """Kilka sygnałów naraz: odtwarzacze obok siebie i nałożone widma."""
    from IPython.display import display
    import ipywidgets as w

    sigs = [as_signal(s, sr) for s in signals]
    labels = labels or [tr(f"sygnał {i + 1}", f"signal {i + 1}") for i in range(len(sigs))]
    display(w.HBox([w.VBox([w.Label(lab), play(s)]) for s, lab in zip(sigs, labels)]))
    ax = _axes(None)
    for s, lab in zip(sigs, labels):
        plot_spectrum(s, window=window, ax=ax, label=lab)
    return ax


def _clear(out) -> None:
    # Tylko po zmianie kontrolki, nie przy pierwszym rysowaniu: clear_output
    # zaraz po utworzeniu widżetu Output zatrzymuje nbclient (testy, wykonanie
    # bez przeglądarki) do końca limitu czasu. wait=True: bez mrugania.
    out.clear_output(wait=True)


# --- własne eksperymenty z suwakami ------------------------------------------------

def explore(fn, sr: int = SR, **widgets):
    """Jak ``ipywidgets.interact``, ale z odtwarzaczem.

    ``fn`` dostaje wartości kontrolek jako argumenty, rysuje wykresy
    i może zwrócić sygnał (Signal lub tablicę z ``sr``) — wtedy pod
    wykresem pojawia się odtwarzacz z tym sygnałem::

        explore(lambda f: tone(f), f=w.FloatSlider(min=100, max=96000))
    """
    import ipywidgets as w
    from IPython.display import display
    import matplotlib.pyplot as plt

    for name, wd in widgets.items():
        if not getattr(wd, "description", ""):
            wd.description = name
        if hasattr(wd, "continuous_update"):
            wd.continuous_update = False
    out = w.Output()
    players = w.HBox()

    def update(change=None):
        if change is not None:
            _clear(out)
        # Wyjątek z fn trafia (z pełnym śladem) do widżetu out, który go
        # przechwytuje; result zostaje wtedy None.
        result = None
        with out:
            result = fn(**{k: wd.value for k, wd in widgets.items()})
            plt.show()
        players.children = () if result is None else (play(result, sr),)

    for wd in widgets.values():
        wd.observe(update, names="value")
    update()
    display(w.VBox([*widgets.values(), out, players]))


# --- panel z suwakami ------------------------------------------------------------

def make_widget(c: Control):
    """Kontrolka ipywidgets dla parametru (patrz ``dspbook.interactive.controls``)."""
    import ipywidgets as w

    style = {"description_width": "initial"}
    common = dict(description=c.label, tooltip=c.doc, style=style)
    if c.kind == "choice":
        return w.Dropdown(options=list(c.options), value=c.default, **common)
    if c.kind == "switch":
        return w.Checkbox(value=bool(c.default), indent=False, **common)
    if c.kind == "text":
        return w.Text(value=str(c.default), continuous_update=False, **common)
    if c.kind == "number":
        lo = int(c.hard_lo) if c.hard_lo is not None else -(2**31)
        hi = int(c.hard_hi) if c.hard_hi is not None else 2**31 - 1
        return w.BoundedIntText(value=int(c.default), min=lo, max=hi, step=1, **common)
    value = min(max(float(c.default), c.lo), c.hi)
    if c.integer:
        return w.IntSlider(value=int(value), min=int(c.lo), max=int(c.hi), step=1,
                           continuous_update=False, **common)
    if c.scale == "log":
        lo, hi = math.log10(c.lo), math.log10(c.hi)
        return w.FloatLogSlider(value=value, base=10, min=lo, max=hi, step=(hi - lo) / 400,
                                continuous_update=False, readout_format=".3g", **common)
    return w.FloatSlider(value=value, min=c.lo, max=c.hi, step=c.step,
                         continuous_update=False, readout_format=".4g", **common)


def _clamped(asked, got) -> bool:
    """Czy kontrolka zmieniła podaną wartość (obcięła ją do swojego zakresu)?"""
    if isinstance(asked, (int, float)) and not isinstance(asked, bool):
        return not math.isclose(float(asked), float(got), rel_tol=1e-3, abs_tol=1e-9)
    return asked != got


class Panel:
    """Suwaki dla każdego parametru wtyczki, wykres i odsłuch.

    Po każdej zmianie wtyczka jest tworzona od nowa i przeliczana offline.
    Ostatni wynik jest dostępny jako ``panel.plugin``, ``panel.output``
    (sygnał po przetworzeniu) i ``panel.result`` (wynik analizatora).
    """

    def __init__(self, name: str, source=None, *, duration: float = 2.0, sr: int = SR,
                 **params: Any) -> None:
        import ipywidgets as w

        self.cls: type[Plugin] = get(name)
        self.sr = sr
        self.duration = duration
        self.source = None if issubclass(self.cls, Generator) else \
            as_signal(source if source is not None else "drum-loop-120", sr)
        self.controls = controls_for(self.cls, sr)
        self.widgets = {c.name: make_widget(c) for c in self.controls}
        for key, value in params.items():
            if key not in self.widgets:
                raise ValueError(tr(f"{name}: nie ma parametru {key!r}",
                                    f"{name}: no parameter {key!r}"))
            wd = self.widgets[key]
            wd.value = value
            if _clamped(value, wd.value):
                print(tr(f"Uwaga: {key} = {value} leży poza zakresem suwaka; "
                         f"ustawiono {wd.value}",
                         f"Note: {key} = {value} is outside the slider's range; "
                         f"set to {wd.value}"))
        self.plugin: Plugin | None = None
        self.output: Signal | None = None
        self.result: dict | None = None
        self.out = w.Output()
        self.players = w.HBox()
        for wd in self.widgets.values():
            wd.observe(self._update, names="value")
        title = w.HTML(f"<b>{self.cls.name}</b> — {self.cls.summary}"
                       + (tr(f" (rozdz. {self.cls.chapter})", f" (Chapter {self.cls.chapter})") if self.cls.chapter else ""))
        self.box = w.VBox([title, w.VBox(list(self.widgets.values())), self.out, self.players])
        self._update()

    @property
    def values(self) -> dict[str, Any]:
        return {k: wd.value for k, wd in self.widgets.items()}

    def _update(self, change=None) -> None:
        import matplotlib.pyplot as plt

        if change is not None:
            _clear(self.out)
        self.players.children = ()
        with self.out:
            try:
                self.plugin = self.cls(self.sr, **self.values)
            except ValueError as e:
                print(tr(f"Niepoprawne parametry: {e}", f"Invalid parameters: {e}"))
                return
            try:
                self._render(self.plugin)
            except ValueError as e:
                plt.close("all")
                print(tr(f"Nie da się przeliczyć: {e}", f"Cannot compute: {e}"))

    def _render(self, p: Plugin) -> None:
        import ipywidgets as w
        import matplotlib.pyplot as plt

        if isinstance(p, Generator):
            self.output = p.generate(self.duration)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
            plot_signal(self.output, length=min(0.02, self.output.duration), ax=a1)
            plot_spectrum(self.output, ax=a2)
            plt.show()
            self.players.children = (play(self.output),)
        elif isinstance(p, Analyzer):
            self.result = p.analyze(self.source)
            print(p.summary_text(self.result))
            if type(p).plot is not Analyzer.plot:
                fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
                p.plot(self.result, ax)
                plt.show()
        elif isinstance(p, Transform):
            self.output = p.apply(self.source)
            filt = isinstance(p, Processor) and p.category == "filter"
            fig, axes = plt.subplots(1, 2 if filt else 1, figsize=(10 if filt else 8, 3),
                                     layout="constrained", squeeze=False)
            plot_spectrum(self.source, ax=axes[0, 0], label=tr("wejście", "input"))
            plot_spectrum(self.output, ax=axes[0, 0], label=tr("wyjście", "output"))
            if filt:
                plot_response(p, sr=self.sr, ax=axes[0, 1])
            plt.show()
            self.players.children = (
                w.VBox([w.Label(tr("wejście", "input")), play(self.source)]),
                w.VBox([w.Label(tr("wyjście", "output")), play(self.output)]),
            )

    def _ipython_display_(self) -> None:
        from IPython.display import display

        display(self.box)


def panel(name: str, source=None, *, duration: float = 2.0, sr: int = SR, **params) -> Panel:
    """Panel z suwakami dla wtyczki ``name``.

    ``source`` (dla efektów, filtrów i analizatorów): Signal, tablica albo
    nazwa dźwięku z zestawu przykładów; domyślnie ``"drum-loop-120"``.
    Parametry podane jako argumenty ustawiają początkowe położenie suwaków.
    """
    return Panel(name, source, duration=duration, sr=sr, **params)


__all__ = [
    "as_signal", "compare", "demo", "explore", "make_widget", "panel", "Panel", "play",
    "plot_response", "plot_signal", "plot_spectrum", "plot_zplane",
]
