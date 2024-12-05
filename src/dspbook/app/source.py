"""The source panel: a demo-kit sound, a WAV file, a generator, an instrument
or the audio input.

``SourcePanel`` edits a ``Source`` (from ``dspbook.interactive.session``)
and emits ``changed`` after every edit; the window loads the signal. It is
shown in the parameter panel when the source is selected. ``SourceCard`` is
the compact line above the chain: the source's name, and a menu to pick
another one.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMenu,
    QPushButton, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from ..core.plugin import Generator, Instrument
from ..core.registry import available, categories, get
from ..interactive.session import PLUGIN_SOURCES, Source, demo_names
from .params import ParamPanel

KINDS = [("demo", "Przykład"), ("file", "Plik WAV"), ("generator", "Generator"),
         ("instrument", "Instrument"), ("input", "Wejście audio")]
INPUT_NAME = "wejście"
INPUT_NOTE = ("Mikrofon albo inne wejście karty (urządzenie: Odtwarzanie → Urządzenia audio). "
              "Używaj słuchawek: mikrofon słyszący głośniki daje sprzężenie.")
WAV_FILTER = "Pliki WAV (*.wav *.WAV);;Wszystkie pliki (*)"


def generator_names() -> list[str]:
    """Generators that are not instruments (those are a source kind of their own)."""
    return [cls.name for cat in categories() for cls in available(cat)
            if issubclass(cls, Generator) and not issubclass(cls, Instrument)]


def instrument_names() -> list[str]:
    return [cls.name for cls in available() if issubclass(cls, Instrument)]


KIND_ICONS = {"demo": "♪", "file": "📄", "generator": "∿", "instrument": "🎹", "input": "🎤"}


def source_label(source: Source) -> str:
    """'🎹 polysynth' — the source as one short line."""
    name = Path(source.name).name if source.kind == "file" else source.name
    if source.kind == "input":
        name = "wejście audio"
    return f"{KIND_ICONS.get(source.kind, '')} {name or '(brak)'}".strip()


class SourcePanel(QWidget):
    changed = Signal()

    def __init__(self, sr: int = 48000, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sr = sr
        self.source = Source("demo", "drum-loop-120")
        self.gen_panel: ParamPanel | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.kind = QComboBox()
        for key, label in KINDS:
            self.kind.addItem(label, key)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        top.addWidget(QLabel("Źródło:"))
        top.addWidget(self.kind)

        self.stack = QStackedWidget()
        # demo
        self.demo = QComboBox()
        self.demo.addItems(demo_names(sr))
        self.demo.setCurrentText(self.source.name)
        self.demo.currentTextChanged.connect(self._demo_changed)
        self.stack.addWidget(self.demo)
        # file
        file_box = QWidget()
        fl = QHBoxLayout(file_box)
        fl.setContentsMargins(0, 0, 0, 0)
        self.file_label = QLabel("(nie wybrano pliku)")
        open_button = QPushButton("Otwórz…")
        open_button.clicked.connect(self.choose_file)
        fl.addWidget(self.file_label, 1)
        fl.addWidget(open_button)
        self.stack.addWidget(file_box)
        # generator
        self.generator = QComboBox()
        self.generator.addItems(generator_names())
        self.generator.currentTextChanged.connect(self.set_generator)
        self.stack.addWidget(self.generator)
        # instrument
        self.instrument = QComboBox()
        self.instrument.addItems(instrument_names())
        self.instrument.currentTextChanged.connect(self.set_instrument)
        self.stack.addWidget(self.instrument)
        # audio input: an empty row; the note goes below, where it can wrap
        self.stack.addWidget(QLabel("mikrofon / wejście karty"))
        # one line high: the stack is as tall as its tallest page
        self.stack.setMaximumHeight(self.demo.sizeHint().height() + 4)
        top.addWidget(self.stack, 1)
        layout.addLayout(top)
        self.input_note = QLabel(INPUT_NOTE)
        self.input_note.setWordWrap(True)
        self.input_note.hide()
        layout.addWidget(self.input_note)

        self.gen_box = QWidget()
        gl = QVBoxLayout(self.gen_box)
        gl.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.1, 60.0)
        self.duration.setValue(self.source.duration)
        self.duration.setSuffix(" s")
        self.duration.setKeyboardTracking(False)
        self.duration.valueChanged.connect(self._duration_changed)
        self.duration_label = QLabel("Czas trwania")
        form.addRow(self.duration_label, self.duration)
        gl.addLayout(form)
        self.gen_params = QVBoxLayout()
        gl.addLayout(self.gen_params)
        self.gen_box.hide()
        layout.addWidget(self.gen_box)

    # --- choosing --------------------------------------------------------------
    def _kind_changed(self, index: int) -> None:
        key = self.kind.itemData(index)
        self._show_kind(key)
        if key == "demo":
            self._set(Source("demo", self.demo.currentText()))
        elif key == "file":
            if self.source.kind != "file":
                self.choose_file()
        elif key == "input":
            self.set_input()
        elif key == "instrument":
            self.set_instrument(self.instrument.currentText())
        else:
            self.set_generator(self.generator.currentText())

    def set_demo(self, name: str) -> None:
        self._show_kind("demo")
        self.demo.blockSignals(True)
        self.demo.setCurrentText(name)
        self.demo.blockSignals(False)
        self._set(Source("demo", name))

    def _demo_changed(self, name: str) -> None:
        if self.kind.currentData() == "demo":
            self._set(Source("demo", name))

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Otwórz plik WAV", "", WAV_FILTER)
        if path:
            self.set_file(path)
        elif self.source.kind != "file":            # cancelled: back to the previous kind
            self._show_kind(self.source.kind)

    def set_file(self, path: str) -> None:
        self._show_kind("file")
        self.file_label.setText(Path(path).name)
        self.file_label.setToolTip(path)
        self._set(Source("file", path))

    def set_input(self) -> None:
        self._show_kind("input")
        self._set(Source("input", INPUT_NAME))

    def set_generator(self, name: str) -> None:
        self._set_plugin("generator", name)

    def set_instrument(self, name: str) -> None:
        self._set_plugin("instrument", name)

    def _set_plugin(self, kind: str, name: str) -> None:
        self._show_kind(kind)
        box = self.generator if kind == "generator" else self.instrument
        if box.currentText() != name:
            box.blockSignals(True)
            box.setCurrentText(name)
            box.blockSignals(False)
        self._new_gen_panel(name)
        self._set(Source(kind, name, duration=self.duration.value()))

    def _new_gen_panel(self, name: str) -> None:
        if self.gen_panel is not None:
            self.gen_panel.setParent(None)
            self.gen_panel.deleteLater()
        self.gen_panel = ParamPanel(get(name), self.sr)
        self.gen_panel.changed.connect(self._gen_param)
        self.gen_panel.was_reset.connect(self._gen_reset)
        self.gen_params.addWidget(self.gen_panel)

    def refresh_plugins(self) -> None:
        """Fill the generator and instrument lists again (plugins were loaded)."""
        for box, names in ((self.generator, generator_names()),
                           (self.instrument, instrument_names())):
            current = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(names)
            box.setCurrentText(current)
            box.blockSignals(False)

    def _gen_param(self, name: str, value) -> None:
        cls = get(self.source.name)
        try:
            cls(self.sr, **{**self.source.params, name: value})
        except Exception as e:                   # bad values, or a user plugin's bug
            self.gen_panel.show_error(f"Niepoprawne parametry: {e}")
            # the editor shows the value still in use, not the rejected one
            self.gen_panel.editors[name].set_value(
                self.source.params.get(name, cls.spec()[name].default))
            return
        self.gen_panel.show_error(None)
        default = cls.spec()[name].default
        if value == default:
            self.source.params.pop(name, None)
        else:
            self.source.params[name] = cls.spec()[name].coerce(value)
        self.changed.emit()

    def _gen_reset(self) -> None:
        self.source.params = {}
        self.changed.emit()

    def _duration_changed(self, value: float) -> None:
        if self.source.kind in PLUGIN_SOURCES:
            self.source.duration = float(value)
            self.changed.emit()

    def _show_kind(self, key: str) -> None:
        i = [k for k, _ in KINDS].index(key)
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(i)
        self.kind.blockSignals(False)
        self.stack.setCurrentIndex(i)
        self.gen_box.setVisible(key in PLUGIN_SOURCES)
        self.input_note.setVisible(key == "input")
        playable = key == "instrument"
        self.duration_label.setText("Czas zapisu (offline)" if playable else "Czas trwania")
        self.duration.setToolTip("Zapis do WAV i narzędzia offline grają sekwencję „notes”"
                                 if playable else "")

    def _set(self, source: Source) -> None:
        self.source = source
        self.changed.emit()

    def show_source(self, source: Source, rebuild: bool = False) -> None:
        """Show ``source`` without emitting ``changed`` (e.g. after a file that
        failed to load, to go back to the source still in use). ``rebuild``
        makes a new parameter panel even for the same plugin (its class was
        reloaded)."""
        self.source = source
        self._show_kind(source.kind)
        if source.kind == "demo":
            self.demo.blockSignals(True)
            self.demo.setCurrentText(source.name)
            self.demo.blockSignals(False)
        elif source.kind == "file":
            self.file_label.setText(Path(source.name).name)
            self.file_label.setToolTip(source.name)
        elif source.kind in PLUGIN_SOURCES:
            box = self.generator if source.kind == "generator" else self.instrument
            box.blockSignals(True)
            box.setCurrentText(source.name)
            box.blockSignals(False)
            self.duration.blockSignals(True)
            self.duration.setValue(source.duration)
            self.duration.blockSignals(False)
            if rebuild or self.gen_panel is None or self.gen_panel.plugin_cls.name != source.name:
                self._new_gen_panel(source.name)
            defaults = {p.name: p.default for p in get(source.name).params}
            self.gen_panel.set_values({**defaults, **source.params})


class SourceCard(QWidget):
    """The source in one line: a button that selects it (its parameters go to
    the parameter panel) and a ▾ menu to pick another.

    ``picked(kind, name)``: an item of the menu (``name`` is empty for a
    file, which the window asks for, and for the input).
    """

    selected = Signal()
    picked = Signal(str, str)

    def __init__(self, sr: int = 48000, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sr = sr
        self.button = QPushButton()
        self.button.setCheckable(True)
        self.button.setToolTip("Źródło dźwięku; kliknij, żeby zobaczyć jego parametry")
        self.button.setStyleSheet("text-align: left; padding: 4px 8px;")
        self.button.clicked.connect(self._clicked)
        self.menu = QMenu(self)
        self.menu.aboutToShow.connect(self.fill_menu)
        self.more = QToolButton()
        self.more.setText("Zmień ▾")
        self.more.setToolTip("Wybierz inne źródło")
        self.more.setMenu(self.menu)
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Źródło:"))
        row.addWidget(self.button, 1)
        row.addWidget(self.more)
        self.fill_menu()

    def show_source(self, source: Source) -> None:
        self.button.setText(source_label(source))

    def set_selected(self, on: bool) -> None:
        self.button.setChecked(on)

    def _clicked(self) -> None:
        self.button.setChecked(True)               # selecting again keeps it selected
        self.selected.emit()

    def fill_menu(self) -> None:
        """Built again each time it opens: plugins may have been loaded."""
        m = self.menu
        for a in m.actions():                    # clear() keeps the submenus alive
            if a.menu():
                a.menu().deleteLater()
        m.clear()
        demos = m.addMenu("♪ Przykłady")
        for name in demo_names(self.sr):
            demos.addAction(name, lambda n=name: self.picked.emit("demo", n))
        m.addAction("📄 Plik WAV…", lambda: self.picked.emit("file", ""))
        gens = m.addMenu("∿ Generatory")
        for name in generator_names():
            gens.addAction(name, lambda n=name: self.picked.emit("generator", n))
        insts = m.addMenu("🎹 Instrumenty")
        for name in instrument_names():
            insts.addAction(name, lambda n=name: self.picked.emit("instrument", n))
        m.addAction("🎤 Wejście audio", lambda: self.picked.emit("input", ""))

    def actions_by_text(self) -> dict[str, object]:
        """Every action of the menu by its text (submenus included), for tests."""
        self.fill_menu()
        out = {}

        def walk(menu):
            for a in menu.actions():
                if a.menu():
                    walk(a.menu())
                elif a.text():
                    out[a.text()] = a
        walk(self.menu)
        return out
