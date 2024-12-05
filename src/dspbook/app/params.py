"""Parameter editors drawn from ``dspbook.interactive.controls``.

``ParamEditor`` shows one ``Control``: a slider with a number box (linear or
logarithmic), an integer box, a list, a switch or a text field. ``ParamPanel``
stacks the editors of one plugin and reports every change as
``changed(name, value)``; it does not touch the plugin itself.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from ..core.plugin import Plugin
from ..interactive.controls import SLIDER_STEPS, Control, controls_for

INT_LIMIT = 2**31 - 1        # QSpinBox holds a C int
FLOAT_LIMIT = 1e12           # "unbounded" for a QDoubleSpinBox


def _decimals(c: Control) -> int:
    """Digits after the point that show the slider's resolution."""
    if c.integer:
        return 0
    if c.scale == "log":
        return min(6, max(0, 2 - math.floor(math.log10(c.lo))))
    return min(6, max(0, -math.floor(math.log10(c.step))))


def _is_path(c: Control) -> bool:
    doc = c.doc.lower()
    return c.kind == "text" and ("wav" in doc or "path" in doc or "file" in doc)


class ParamEditor(QWidget):
    """The editor of one parameter; ``changed`` carries the new value."""

    changed = Signal(object)

    def __init__(self, control: Control, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.control = c = control
        self.setToolTip(c.doc)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.slider: QSlider | None = None
        if c.kind == "slider":
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(0, SLIDER_STEPS)
            self.slider.setMinimumWidth(160)
            self.slider.valueChanged.connect(self._slider_moved)
            self.box = QSpinBox() if c.integer else QDoubleSpinBox()
            if not c.integer:
                self.box.setDecimals(_decimals(c))
            limit = INT_LIMIT if c.integer else FLOAT_LIMIT
            self.box.setRange(c.hard_lo if c.hard_lo is not None else -limit,
                              c.hard_hi if c.hard_hi is not None else limit)
            if c.step:
                self.box.setSingleStep(c.step)
            self.box.setKeyboardTracking(False)
            self.box.valueChanged.connect(self._box_changed)
            if c.unit:
                self.box.setSuffix(f" {c.unit}")
            self.box.setMinimumWidth(110)
            row.addWidget(self.slider, 1)
            row.addWidget(self.box)
        elif c.kind == "number":
            self.box = QSpinBox()
            self.box.setRange(int(max(c.hard_lo, -INT_LIMIT)) if c.hard_lo is not None else -INT_LIMIT,
                              int(min(c.hard_hi, INT_LIMIT)) if c.hard_hi is not None else INT_LIMIT)
            self.box.setKeyboardTracking(False)
            if c.unit:
                self.box.setSuffix(f" {c.unit}")
            self.box.valueChanged.connect(lambda v: self.changed.emit(int(v)))
            row.addWidget(self.box)
            row.addStretch(1)
        elif c.kind == "choice":
            self.box = QComboBox()
            for opt in c.options:
                self.box.addItem(str(opt), opt)
            self.box.currentIndexChanged.connect(
                lambda i: self.changed.emit(self.box.itemData(i)))
            row.addWidget(self.box)
            row.addStretch(1)
        elif c.kind == "switch":
            self.box = QCheckBox()
            self.box.toggled.connect(lambda on: self.changed.emit(bool(on)))
            row.addWidget(self.box)
            row.addStretch(1)
        else:
            self.box = QLineEdit()
            self.box.editingFinished.connect(lambda: self.changed.emit(self.box.text()))
            row.addWidget(self.box, 1)
            if _is_path(c):
                browse = QPushButton("…")
                browse.setToolTip("Wybierz plik")
                browse.setFixedWidth(32)
                browse.clicked.connect(self._browse)
                row.addWidget(browse)
        self.set_value(c.default)

    # --- value ------------------------------------------------------------
    def value(self):
        c = self.control
        if c.kind == "slider":
            return int(self.box.value()) if c.integer else float(self.box.value())
        if c.kind == "number":
            return int(self.box.value())
        if c.kind == "choice":
            return self.box.currentData()
        if c.kind == "switch":
            return self.box.isChecked()
        return self.box.text()

    def set_value(self, value) -> None:
        """Show ``value`` without emitting ``changed``."""
        c = self.control
        self.blockSignals(True)
        for w in (self.box, self.slider):
            if w is not None:
                w.blockSignals(True)
        try:
            if c.kind == "slider":
                self.box.setValue(int(value) if c.integer else float(value))
                self.slider.setValue(c.to_position(value))
            elif c.kind == "number":
                self.box.setValue(int(value))
            elif c.kind == "choice":
                i = self.box.findData(value)
                self.box.setCurrentIndex(max(i, 0))
            elif c.kind == "switch":
                self.box.setChecked(bool(value))
            else:
                self.box.setText(str(value))
        finally:
            for w in (self.box, self.slider):
                if w is not None:
                    w.blockSignals(False)
            self.blockSignals(False)

    # --- slider and number box kept in step ---------------------------------
    def _slider_moved(self, pos: int) -> None:
        value = self.control.from_position(pos)
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)
        self.changed.emit(value)

    def _box_changed(self, value) -> None:
        c = self.control
        value = int(value) if c.integer else float(value)
        self.slider.blockSignals(True)
        self.slider.setValue(c.to_position(value))
        self.slider.blockSignals(False)
        self.changed.emit(value)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Wybierz plik", "", "Pliki WAV (*.wav);;Wszystkie (*)")
        if path:
            self.box.setText(path)
            self.changed.emit(path)


class ParamPanel(QWidget):
    """Editors for every parameter of a plugin class, with a reset button.

    ``changed(name, value)`` is emitted for each edit. ``reset`` sets every
    editor back to its default and emits ``was_reset`` once, so the owner
    applies all defaults together: one by one, a default could be rejected
    against values that are about to change too.
    """

    changed = Signal(str, object)
    was_reset = Signal()

    def __init__(self, plugin_cls: type[Plugin], sr: int = 48000, title: bool = True,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plugin_cls = plugin_cls
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if title:
            head = QLabel(self._title())
            head.setWordWrap(True)
            layout.addWidget(head)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.editors: dict[str, ParamEditor] = {}
        for c in controls_for(plugin_cls, sr):
            ed = ParamEditor(c)
            ed.changed.connect(lambda v, n=c.name: self.changed.emit(n, v))
            label = QLabel(c.label)
            label.setToolTip(c.doc)
            form.addRow(label, ed)
            self.editors[c.name] = ed
        if not self.editors:
            form.addRow(QLabel("Ta wtyczka nie ma parametrów."))
        layout.addLayout(form)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.reset_button = QPushButton("Domyślne")
        self.reset_button.setToolTip("Przywróć domyślne wartości wszystkich parametrów")
        self.reset_button.clicked.connect(self.reset)
        self.reset_button.setEnabled(bool(self.editors))
        buttons.addWidget(self.reset_button)
        layout.addLayout(buttons)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #c0392b")
        self.error.hide()
        layout.addWidget(self.error)

    def _title(self) -> str:
        cls = self.plugin_cls
        text = f"<b>{cls.name}</b>"
        if cls.chapter:
            text += f" (rozdz. {cls.chapter})"
        if cls.summary:
            text += f"<br>{cls.summary}"
        return text

    def values(self) -> dict:
        return {name: ed.value() for name, ed in self.editors.items()}

    def set_values(self, values: dict) -> None:
        for name, value in values.items():
            if name in self.editors:
                self.editors[name].set_value(value)

    def reset(self) -> None:
        for ed in self.editors.values():
            ed.set_value(ed.control.default)
        self.show_error(None)
        self.was_reset.emit()

    def show_error(self, text: str | None) -> None:
        self.error.setText(text or "")
        self.error.setVisible(bool(text))
