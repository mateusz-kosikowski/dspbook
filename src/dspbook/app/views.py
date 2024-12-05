"""Live views (pyqtgraph): waveform, spectrum, spectrogram and frequency response.

The live views read the engine's scope buffer (the last output samples) when
the window's timer asks them to; they never run in the audio thread.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QLabel, QSplitter, QVBoxLayout, QWidget

from ..dsp.windows import get_window

FLOOR_DB = -120.0
FREQ_LABEL = "Częstotliwość [Hz]"


def _plot(ylabel: str, xlabel: str) -> pg.PlotWidget:
    w = pg.PlotWidget()
    w.setBackground("w")
    w.showGrid(x=True, y=True, alpha=0.25)
    w.setLabel("left", ylabel)
    w.setLabel("bottom", xlabel)
    w.setMouseEnabled(x=False, y=False)
    w.hideButtons()
    return w


FREQ_TICKS = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)


def _freq_label(f: float) -> str:
    return f"{f // 1000:g}k" if f >= 1000 else f"{f:g}"


def _audio_range(plot: pg.PlotWidget, sr: int) -> None:
    """20 Hz to Nyquist on a logarithmic axis (pyqtgraph takes log10 values),
    labelled 20, 50, 100, … 10k, 20k."""
    plot.setXRange(np.log10(20), np.log10(sr / 2), padding=0)
    ticks = [(np.log10(f), _freq_label(f)) for f in FREQ_TICKS if f <= sr / 2]
    plot.getAxis("bottom").setTicks([ticks, []])


def _db(x: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(x), 10 ** (FLOOR_DB / 20)))


class ScopeView(QWidget):
    """The last output samples (mono mix)."""

    def __init__(self, samples: int = 4096, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.samples = samples
        self.plot = _plot("Amplituda", "Czas [ms]")
        self.plot.setYRange(-1.05, 1.05)
        self.curve = self.plot.plot(pen=pg.mkPen("#1f5fa8", width=1))
        QVBoxLayout(self).addWidget(self.plot)

    def update_view(self, scope: np.ndarray, sr: int) -> None:
        y = scope[-self.samples:]
        t = 1000 * np.arange(len(y)) / sr
        self.curve.setData(t, y)


class SpectrumView(QWidget):
    """Amplitude spectrum in dBFS (Hann window), averaged over a few frames."""

    def __init__(self, n_fft: int = 4096, smoothing: float = 0.6,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.n_fft = n_fft
        self.smoothing = smoothing
        self.window = get_window("hann", n_fft)
        self.avg: np.ndarray | None = None
        self.sr = 0
        self.plot = _plot("Poziom [dBFS]", FREQ_LABEL)
        self.plot.setLogMode(x=True, y=False)
        self.plot.setYRange(FLOOR_DB, 6)
        self.curve = self.plot.plot(pen=pg.mkPen("#1f5fa8", width=1))
        QVBoxLayout(self).addWidget(self.plot)

    def spectrum_db(self, x: np.ndarray) -> np.ndarray:
        """dBFS: a full-scale sine reads 0 dB (amplitude spectrum, 2/Σw)."""
        X = np.fft.rfft(x[-self.n_fft:] * self.window)
        return _db(2 * np.abs(X) / self.window.sum())

    def update_view(self, scope: np.ndarray, sr: int) -> None:
        db = self.spectrum_db(scope)
        if self.avg is None or len(self.avg) != len(db):
            self.avg = db
        else:
            self.avg = self.smoothing * self.avg + (1 - self.smoothing) * db
        f = np.fft.rfftfreq(self.n_fft, 1 / sr)
        self.curve.setData(f[1:], self.avg[1:])
        if sr != self.sr:
            self.sr = sr
            _audio_range(self.plot, sr)


class SpectrogramView(QWidget):
    """A scrolling spectrogram: one column per update (``fps`` a second)."""

    def __init__(self, n_fft: int = 2048, columns: int = 300, fps: int = 30,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.n_fft = n_fft
        self.window = get_window("hann", n_fft)
        self.image = np.full((columns, n_fft // 2 + 1), FLOOR_DB, dtype=np.float32)
        self.plot = _plot(FREQ_LABEL, "Czas [s] (teraz = 0)")
        self.seconds = columns / fps
        self.item = pg.ImageItem(axisOrder="col-major")
        self.item.setColorMap(pg.colormap.get("viridis"))
        self.item.setLevels((-100, 0))
        self.plot.addItem(self.item)
        self.sr = 0
        QVBoxLayout(self).addWidget(self.plot)

    def update_view(self, scope: np.ndarray, sr: int) -> None:
        X = np.fft.rfft(scope[-self.n_fft:] * self.window)
        col = _db(2 * np.abs(X) / self.window.sum())
        self.image = np.roll(self.image, -1, axis=0)
        self.image[-1] = col
        self.item.setImage(self.image, autoLevels=False)
        if sr != self.sr:
            self.sr = sr
            self.item.setRect(QRectF(-self.seconds, 0, self.seconds, sr / 2))
            self.plot.setYRange(0, sr / 2)

    def clear(self) -> None:
        self.image.fill(FLOOR_DB)
        self.item.setImage(self.image, autoLevels=False)


class ResponseView(QWidget):
    """The selected stage and the whole chain: magnitude, group delay, poles and zeros.

    The magnitude is measured from the impulse response, so it works for any
    processor. Group delay and the pole–zero plot need the filter's
    coefficients (``app.filters.sections``) and are shown only when the
    selected stage has them.
    """

    NOTE = ("Charakterystyka zmierzona z odpowiedzi na impuls. Dla wtyczek nieliniowych "
            "(dynamika, przester) pokazuje tylko odpowiedź na jeden impuls.")
    NO_COEFFS = "Opóźnienie grupowe oraz zera i bieguny: tylko dla filtrów o znanych współczynnikach."

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plot = _plot("|H| [dB]", FREQ_LABEL)
        self.plot.setLogMode(x=True, y=False)
        self.plot.addLegend(offset=(-10, 10))
        self.curve = self.plot.plot(pen=pg.mkPen("#c0392b", width=1.5), name="wybrany stopień")
        self.chain_curve = self.plot.plot(pen=pg.mkPen("#1f5fa8", width=1, style=Qt.PenStyle.DashLine),
                                          name="cały łańcuch")
        self.delay = _plot("Opóźnienie grupowe [próbki]", FREQ_LABEL)
        self.delay.setLogMode(x=True, y=False)
        self.delay_curve = self.delay.plot(pen=pg.mkPen("#c0392b", width=1.2))
        self.zplane = pg.PlotWidget()
        self.zplane.setBackground("w")
        self.zplane.setAspectLocked(True)
        self.zplane.showGrid(x=True, y=True, alpha=0.25)
        self.zplane.setLabel("bottom", "Re z")
        self.zplane.setLabel("left", "Im z")
        self.zplane.hideButtons()
        t = np.linspace(0, 2 * np.pi, 361)
        self.zplane.plot(np.cos(t), np.sin(t), pen=pg.mkPen("#888888", width=1))
        self.zeros_item = pg.ScatterPlotItem(symbol="o", size=10, pen=pg.mkPen("#1f5fa8", width=1.5),
                                             brush=None)
        self.poles_item = pg.ScatterPlotItem(symbol="x", size=11, pen=pg.mkPen("#c0392b", width=1.5),
                                             brush=pg.mkBrush("#c0392b"))
        self.zplane.addItem(self.zeros_item)
        self.zplane.addItem(self.poles_item)
        self.zplane.setMinimumWidth(220)
        self.note = QLabel(self.NOTE)
        self.note.setWordWrap(True)

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.plot)
        left.addWidget(self.delay)
        left.setSizes([300, 160])
        row = QSplitter(Qt.Orientation.Horizontal)
        row.addWidget(left)
        row.addWidget(self.zplane)
        row.setSizes([700, 260])
        layout = QVBoxLayout(self)
        layout.addWidget(row, 1)
        layout.addWidget(self.note)

    def set_response(self, f: np.ndarray | None, H: np.ndarray | None,
                     chain: np.ndarray | None = None) -> None:
        """Magnitude of the selected stage (``H``) and of the chain (``chain``)."""
        if f is None or (H is None and chain is None):
            self.curve.setData([], [])
            self.chain_curve.setData([], [])
            return
        tops = []
        for item, X in ((self.curve, H), (self.chain_curve, chain)):
            if X is None:
                item.setData([], [])
                continue
            db = _db(X[1:])
            item.setData(f[1:], db)
            tops.append(float(np.max(db)))
        top = max(tops)
        self.plot.setYRange(max(FLOOR_DB, min(-60.0, top - 80)), top + 6)
        _audio_range(self.plot, 2 * f[-1])

    def set_filter(self, f: np.ndarray | None, delay: np.ndarray | None,
                   zeros: np.ndarray | None, poles: np.ndarray | None) -> None:
        """Group delay and poles/zeros; ``None`` when the stage has no coefficients."""
        known = f is not None and delay is not None
        self.delay.setEnabled(known)
        self.zplane.setEnabled(known)
        self.note.setText(self.NOTE if known else f"{self.NOTE} {self.NO_COEFFS}")
        if not known:
            self.delay_curve.setData([], [])
            self.zeros_item.setData([], [])
            self.poles_item.setData([], [])
            return
        ok = np.isfinite(delay)
        self.delay_curve.setData(f[1:][ok[1:]], delay[1:][ok[1:]])
        _audio_range(self.delay, 2 * f[-1] + (f[1] - f[0]))
        if zeros is None or poles is None:        # too many coefficients to factor
            self.zeros_item.setData([], [])
            self.poles_item.setData([], [])
            self.zplane.setEnabled(False)
            return
        self.zeros_item.setData(np.real(zeros), np.imag(zeros))
        self.poles_item.setData(np.real(poles), np.imag(poles))
        pts = np.concatenate([zeros, poles, [1.0]])
        r = max(1.1, float(np.max(np.abs(pts[np.isfinite(pts)]))) * 1.1)
        r = min(r, 3.0)                       # far-away zeros (some FIRs) are left off-screen
        self.zplane.setXRange(-r, r)
        self.zplane.setYRange(-r, r)
