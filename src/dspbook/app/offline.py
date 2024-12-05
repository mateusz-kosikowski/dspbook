"""Offline tools: transforms (time-stretch, wiener, …) and analyzers.

They work on a whole recording, so they do not run in the audio thread, and
they have a window of their own (``OfflineWindow``), next to the live one.
The panel takes either the sound the main window gives it (the source
through the chain) or a WAV file, runs the tool in a worker thread and shows
the result: an analyzer's own ``summary_text`` and ``plot(ax)``, or for a
transform the spectra before and after, with buttons to save the result or
use it as the source.

„Przerwij” abandons a run: Python cannot stop a thread from outside, so the
computation finishes in the background and its result is thrown away.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtCore import Signal as QtSignal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QPlainTextEdit, QProgressBar,
    QPushButton, QRadioButton, QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from ..core.io import read_wav, write_wav
from ..core.plugin import Analyzer, Plugin, Transform
from ..core.registry import available, get
from ..core.signal import Signal
from ..dsp.spectrum import welch_psd
from .browser import is_offline_tool
from .params import ParamPanel
from .worker import run_job

WAV_FILTER = "Pliki WAV (*.wav *.WAV);;Wszystkie pliki (*)"


class OfflinePanel(QWidget):
    """``use_as_source(path)``: the user wants a transform's result as the source."""

    use_as_source = QtSignal(str)
    finished = QtSignal()                     # a run ended (result, error or cancel)

    def __init__(self, get_input: Callable[[], Signal], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.get_input = get_input            # called in the GUI thread; may raise ValueError
        self.sr = 48000                       # rate for the parameter ranges
        self.input_file: str | None = None    # None: the source through the chain
        self.plugin_cls: type[Plugin] | None = None
        self.panel: ParamPanel | None = None
        self.result: dict | Signal | None = None
        self.input: Signal | None = None
        self._run = 0                         # id of the run whose result is awaited
        self._job = None
        self._alive: set = set()              # jobs still running, abandoned ones included
        self._tmpdir = tempfile.TemporaryDirectory(prefix="dspbook-")

        self.tool_box = QComboBox()
        self.tool_box.setToolTip("Analizator albo przekształcenie całego nagrania")
        self.tool_box.activated.connect(self._tool_chosen)
        self.from_chain = QRadioButton("źródło przez łańcuch")
        self.from_chain.setToolTip("To, co słychać w oknie głównym, przeliczone offline")
        self.from_file = QRadioButton("plik WAV…")
        self.from_chain.setChecked(True)
        self.from_file.clicked.connect(self.choose_input_file)
        self.from_chain.clicked.connect(lambda: self.set_input_file(None))
        self.file_label = QLabel()
        tool_row = QHBoxLayout()
        tool_row.addWidget(QLabel("Narzędzie:"))
        tool_row.addWidget(self.tool_box, 1)
        input_row = QHBoxLayout()
        input_row.addWidget(QLabel("Wejście:"))
        input_row.addWidget(self.from_chain)
        input_row.addWidget(self.from_file)
        input_row.addWidget(self.file_label, 1)
        self.fill_tools()

        self.title = QLabel("Wybierz narzędzie: analizator albo przekształcenie.")
        self.title.setWordWrap(True)
        self.params_box = QVBoxLayout()
        self.run_button = QPushButton("Uruchom")
        self.run_button.setToolTip("Przelicz źródło przez łańcuch, a wynik przez to narzędzie")
        self.run_button.clicked.connect(self.run)
        self.cancel_button = QPushButton("Przerwij")
        self.cancel_button.setToolTip("Porzuć obliczenie (dokończy się w tle, a wynik "
                                      "zostanie odrzucony)")
        self.cancel_button.clicked.connect(self.cancel)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)              # indeterminate: the plugins report no progress
        self.busy.setMaximumWidth(160)
        self.save_button = QPushButton("Zapisz wynik…")
        self.save_button.clicked.connect(self.save)
        self.source_button = QPushButton("Użyj wyniku jako źródła")
        self.source_button.setToolTip("Wynik zastąpi źródło; łańcuch nadal działa na nim")
        self.source_button.clicked.connect(self._use_as_source)
        self.status = QLabel()
        self.status.setWordWrap(True)

        row = QHBoxLayout()
        for w in (self.run_button, self.cancel_button, self.busy, self.save_button,
                  self.source_button):
            row.addWidget(w)
        row.addStretch(1)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumHeight(140)
        self.figure = Figure(figsize=(6, 3), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(200)

        # Left: the tool, its parameters, the buttons and the text result;
        # right: the plot, at the full height of the tab.
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addLayout(tool_row)
        ll.addLayout(input_row)
        ll.addWidget(self.title)
        ll.addLayout(self.params_box)
        ll.addLayout(row)
        ll.addWidget(self.status)
        ll.addWidget(self.text)
        ll.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(self.canvas)
        split.setSizes([420, 600])
        layout = QVBoxLayout(self)
        layout.addWidget(split)
        self._idle()

    # --- the tool -------------------------------------------------------------------
    def fill_tools(self) -> None:
        """The tools in the list: analyzers, then transforms (plugins may have
        been loaded since)."""
        box = self.tool_box
        box.blockSignals(True)
        box.clear()
        box.addItem("(wybierz)", None)
        tools = [c for c in available() if is_offline_tool(c)]
        for label, group in (("Analiza", [c for c in tools if issubclass(c, Analyzer)]),
                             ("Przekształcenia", [c for c in tools
                                                  if not issubclass(c, Analyzer)])):
            box.insertSeparator(box.count())
            for cls in group:
                box.addItem(f"{cls.name}  ({label.lower()})", cls.name)
        name = self.plugin_cls.name if self.plugin_cls is not None else None
        if name is not None and box.findData(name) < 0:
            try:
                get(name)                        # still there, e.g. a block processor
                box.addItem(name, name)
            except LookupError:
                pass                             # gone: the window clears the tool
        box.setCurrentIndex(max(box.findData(name), 0))
        box.blockSignals(False)

    def clear_tool(self) -> None:
        """No tool (its plugin is gone)."""
        self.cancel()
        self.plugin_cls = None
        if self.panel is not None:
            self.panel.setParent(None)
            self.panel.deleteLater()
            self.panel = None
        self.title.setText("Wybierz narzędzie: analizator albo przekształcenie.")
        self.result = None
        self.text.clear()
        self.figure.clear()
        self.canvas.draw_idle()
        self.fill_tools()
        self._idle()

    def _tool_chosen(self, index: int) -> None:
        name = self.tool_box.itemData(index)
        if name and (self.plugin_cls is None or self.plugin_cls.name != name):
            self.set_tool(get(name), self.sr)

    def choose_input_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Plik do analizy", "", WAV_FILTER)
        self.set_input_file(path or self.input_file)

    def set_input_file(self, path: str | None) -> None:
        """Work on this WAV file (None: on the source through the chain)."""
        self.input_file = path or None
        self.from_file.setChecked(self.input_file is not None)
        self.from_chain.setChecked(self.input_file is None)
        self.file_label.setText(Path(path).name if path else "")
        self.file_label.setToolTip(path or "")

    def current_input(self) -> Signal:
        if self.input_file is not None:
            return read_wav(self.input_file)
        return self.get_input()

    def set_tool(self, cls: type[Plugin], sr: int) -> None:
        if not issubclass(cls, (Transform, Analyzer)):
            raise TypeError(f"{cls.name} is not a transform or an analyzer")
        self.cancel()
        self.sr = sr
        self.plugin_cls = cls
        i = self.tool_box.findData(cls.name)
        if i < 0:                             # e.g. a block processor run offline
            self.tool_box.addItem(cls.name, cls.name)
            i = self.tool_box.count() - 1
        self.tool_box.setCurrentIndex(i)
        if self.panel is not None:
            self.panel.setParent(None)
            self.panel.deleteLater()
        self.panel = ParamPanel(cls, sr)
        self.params_box.addWidget(self.panel)
        kind = "Analiza" if issubclass(cls, Analyzer) else "Przekształcenie"
        self.title.setText(f"{kind}: <b>{cls.name}</b>")
        self.result = None
        self.text.clear()
        self.figure.clear()
        self.canvas.draw_idle()
        self.status.setText("")
        self._idle()

    def make_plugin(self, sr: int) -> Plugin:
        return self.plugin_cls(sr, **self.panel.values())

    # --- running ----------------------------------------------------------------------
    def run(self):
        """Start a run; returns the job (``None`` if it could not start)."""
        if self.plugin_cls is None:
            return None
        try:
            sig = self.current_input()
            plugin = self.make_plugin(sig.sr)
        except (ValueError, OSError) as e:
            self.status.setText(f"Nie da się uruchomić: {e}")
            return None
        self.panel.show_error(None)
        self._run += 1
        run_id = self._run
        self.input = sig
        self.status.setText(f"Liczę… ({sig.duration:.2f} s, {sig.sr} Hz)")
        self._busy()

        def work():
            if isinstance(plugin, Analyzer):
                return plugin, plugin.analyze(sig)
            return plugin, plugin.apply(sig)

        def done(r):
            self._alive.discard(job)
            self._done(run_id, r)

        def failed(e):
            self._alive.discard(job)
            self._failed(run_id, e)

        job = run_job(work, done, failed)
        self._alive.add(job)                  # a job must outlive its signals, even if abandoned
        self._job = job
        return job

    def cancel(self) -> None:
        if self._job is not None:
            self._run += 1                    # the running job's result is now ignored
            self._job = None
            self.status.setText("Przerwano.")
            self._idle()
            self.finished.emit()

    @property
    def running(self) -> bool:
        return self._job is not None

    def _done(self, run_id: int, result) -> None:
        if run_id != self._run:
            return
        self._job = None
        plugin, out = result
        self.figure.clear()
        if isinstance(plugin, Analyzer):
            self.result = out
            self.text.setPlainText(plugin.summary_text(out))
            if type(plugin).plot is not Analyzer.plot:
                plugin.plot(out, self.figure.add_subplot())
            self.status.setText("Gotowe.")
        else:
            self.result = out
            self.text.setPlainText(describe(self.input, out))
            plot_spectra(self.figure.add_subplot(), self.input, out)
            self.status.setText("Gotowe. Wynik możesz zapisać albo użyć jako źródła.")
        self.canvas.draw_idle()
        self._idle()
        self.finished.emit()

    def _failed(self, run_id: int, error: BaseException) -> None:
        if run_id != self._run:
            return
        self._job = None
        self.status.setText(f"Błąd: {error}")
        self._idle()
        self.finished.emit()

    # --- the result --------------------------------------------------------------------
    def save(self) -> None:
        if isinstance(self.result, Signal):
            path, _ = QFileDialog.getSaveFileName(self, "Zapisz wynik", "wynik.wav", WAV_FILTER)
            if path:
                write_wav(path, self.result, "float32")
                self.status.setText(f"Zapisano {Path(path).name}.")

    def result_path(self) -> str:
        """The transform's result as a WAV in a temporary folder (kept while the app runs)."""
        path = Path(self._tmpdir.name) / f"{self.plugin_cls.name}-{self._run}.wav"
        write_wav(path, self.result, "float32")
        return str(path)

    def _use_as_source(self) -> None:
        if isinstance(self.result, Signal):
            self.use_as_source.emit(self.result_path())

    def _busy(self) -> None:
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.busy.show()
        self.save_button.setEnabled(False)
        self.source_button.setEnabled(False)

    def _idle(self) -> None:
        self.run_button.setEnabled(self.plugin_cls is not None)
        self.cancel_button.setEnabled(False)
        self.busy.hide()
        has_signal = isinstance(self.result, Signal)
        self.save_button.setEnabled(has_signal)
        self.source_button.setEnabled(has_signal)
        self.save_button.setVisible(self.plugin_cls is None or issubclass(self.plugin_cls, Transform))
        self.source_button.setVisible(self.save_button.isVisible())


class OfflineWindow(QMainWindow):
    """The offline tools in a window of their own (Narzędzia → Narzędzia
    offline…), so they can sit next to the main window or on another screen."""

    def __init__(self, panel: OfflinePanel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window)
        self.setWindowTitle("Narzędzia offline — dspbook")
        self.setObjectName("offline-window")
        self.panel = panel
        self.setCentralWidget(panel)
        self.resize(1100, 620)

    def show_tool(self, cls: type[Plugin] | None = None, sr: int | None = None) -> None:
        if cls is not None:
            self.panel.set_tool(cls, sr or self.panel.sr)
        self.panel.fill_tools()
        self.show()
        self.raise_()
        self.activateWindow()


def describe(before: Signal, after: Signal) -> str:
    def info(s: Signal) -> str:
        peak = float(np.max(np.abs(s.samples))) if s.n else 0.0
        return f"{s.duration:.3f} s, {s.sr} Hz, {s.channels} kan., szczyt {peak:.3f}"

    return f"Wejście: {info(before)}\nWyjście: {info(after)}"


def plot_spectra(ax, before: Signal, after: Signal) -> None:
    """Power spectral density before and after (Welch, mono mix)."""
    for sig, label in ((before, "wejście"), (after, "wyjście")):
        x = sig.mono().samples
        n_fft = min(4096, 1 << max(4, (len(x) - 1).bit_length() - 1)) if len(x) > 16 else 16
        if len(x) < n_fft:
            continue
        f, P = welch_psd(x, sig.sr, n_fft)
        ax.semilogx(f[1:], 10 * np.log10(P[1:] + 1e-30), label=label, lw=0.9)
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("PSD [dB/Hz]")
    ax.grid(True, alpha=0.3)
    ax.legend()
