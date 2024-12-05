"""The main window: a source through a chain of processors to the sound card.

The source can be a sound (demo, file, generator), the audio input, or an
instrument played from the on-screen keyboard, the computer keyboard or a
MIDI keyboard. The whole setup can be saved as a JSON preset, opened again,
or copied as the equivalent ``dspbook`` commands. Plugins written by the
user (appendix C) are loaded from a .py file and reloaded whenever the file
is saved, so a change to the code is heard at once.

Threads: the audio callback (``LiveEngine.render_block``) never touches Qt.
The GUI changes parameters through ``set_param`` (queued, applied at the next
block) and swaps the source and chain with ``LiveEngine.configure``; it reads
the engine's meters on a 30 Hz timer. Saving a WAV and the offline tools
(transforms, analyzers) run in worker threads.

State: ``session.chain`` holds the stages and their parameter values (what
is saved and rendered offline); ``live[i]`` is the playing instance of stage
``i``, or ``None`` when its values are invalid at the current rate
(``errors[i]`` says why). A stage that cannot take the channels it would get
(``echo-canceller`` on a mono sound) is left out of the engine's program
and ``run_errors[i]`` says why. ``instrument`` is the playing instrument
when the source is one.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import numpy as np
from PySide6.QtCore import QFileSystemWatcher, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDockWidget, QFileDialog, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QStackedWidget,
    QTabWidget, QVBoxLayout, QWidget,
)

from ..core.engine import BufferSource, InputSource, InstrumentSource, LiveEngine, LiveStage
from ..core.io import write_wav
from ..core.plugin import Analyzer, Generator, Instrument, Processor, Transform
from ..core.registry import PluginError, available, get, load_plugin_file
from ..core.signal import Signal
from ..interactive.session import PLUGIN_SOURCES, Session, Source, Stage
from ..plugins.analysis import measure_response
from .browser import PluginPicker, is_effect, is_offline_tool
from .chain import ChainEditor
from .devices import AudioSettings, DeviceDialog
from .filters import cascade_group_delay, chain_impulse_response, poles_zeros, sections
from .midi import MidiInput, midi_ports, rtmidi_module
from .keyboard import HELP, PianoKeyboard
from .offline import OfflinePanel, OfflineWindow
from .params import ParamPanel
from .source import WAV_FILTER, SourceCard, SourcePanel
from .views import ResponseView, ScopeView, SpectrogramView, SpectrumView
from .worker import run_job

BLOCK_SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
DEFAULT_BLOCK = 512
FPS = 30
RESPONSE_N = 16384
QUIET = 1e-4                  # output peak below which a finished sound has died away
QUIET_BLOCKS_S = 0.5          # ... for this long: playback stops by itself
START_PLUGIN = "biquad"
EMPTY_CHAIN = "Łańcuch jest pusty: dodaj efekt przyciskiem „+ Dodaj efekt…” (albo Ctrl+E)."
PRESET_FILTER = "Presety dspbook (*.json);;Wszystkie pliki (*)"
PLUGIN_FILTER = "Pliki Pythona (*.py);;Wszystkie pliki (*)"
RELOAD_DELAY_MS = 200         # an editor may write a file in several steps


def dbfs(peak: float) -> str:
    return "−∞" if peak <= 1e-6 else f"{20 * np.log10(peak):+.1f}".replace("-", "−")


def ms(seconds: float) -> str:
    return f"{1000 * seconds:.1f}".replace(".", ",")


def card_latency(latency) -> float:
    """Seconds of delay reported by the stream (input + output for a duplex one)."""
    if latency is None:
        return 0.0
    if isinstance(latency, (tuple, list)):
        return float(sum(latency))
    return float(latency)


class MainWindow(QMainWindow):
    def __init__(self, sr: int = 48000, block_size: int = DEFAULT_BLOCK,
                 plugin: str | None = START_PLUGIN,
                 plugin_files: list[str] | None = None,
                 settings: QSettings | None = None) -> None:
        super().__init__()
        self.setWindowTitle("dspbook — Cyfrowe przetwarzanie dźwięku")
        # Fits a 1920×1080 screen with room for the system's bars; usable at 1280×720.
        self.resize(1440, 860)
        self.settings = settings                  # where the layout is kept (None: nowhere)
        self.setAcceptDrops(True)

        self.base_sr = sr
        self.session = Session(sr=sr)
        self.engine = LiveEngine(sr, block_size)
        self.audio = AudioSettings()
        self.live: list[LiveStage | None] = []
        self.errors: list[str | None] = []
        self.run_errors: list[str | None] = []
        self.selected = -1
        self.inspecting_source = False            # the parameter panel shows the source
        self._keyboard_for_instrument = False     # the keyboard dock was shown for one
        self.signal: Signal | None = None
        self.instrument: InstrumentSource | None = None
        self.plugin_files: dict[str, list[str]] = {}     # user plugin file -> its plugins
        self._mtimes: dict[str, float] = {}
        self.panel: ParamPanel | None = None
        self.output_peak = 0.0
        self.input_peak = 0.0
        self._quiet_blocks = 0
        self._last_blocks = 0
        self._jobs: set = set()

        self._build_ui(block_size)
        self._build_menu()

        self.timer = QTimer(self)
        self.timer.setInterval(1000 // FPS)
        self.timer.timeout.connect(self.poll)
        self.response_timer = QTimer(self)
        self.response_timer.setSingleShot(True)
        self.response_timer.setInterval(120)
        self.response_timer.timeout.connect(self.update_response)
        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self._plugin_file_touched)
        self.watcher.directoryChanged.connect(self._plugin_file_touched)
        self.reload_timer = QTimer(self)
        self.reload_timer.setSingleShot(True)
        self.reload_timer.setInterval(RELOAD_DELAY_MS)
        self.reload_timer.timeout.connect(self.reload_changed_plugins)
        self.midi = MidiInput(self)
        self.midi.note.connect(self.midi_note)

        for path in plugin_files or []:
            try:
                self.load_plugin(path)
            except PluginError as e:
                self.say(str(e))
        self.load_source()
        if plugin:
            self.choose_plugin(plugin)
            self.browser.select(plugin)
        self._show_panel()
        self.restore_layout()
        # Start with the window focused rather than the search box, so Space
        # plays at once (keyPressEvent).
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()

    # --- layout ------------------------------------------------------------
    def _build_ui(self, block_size: int) -> None:
        self.setDockNestingEnabled(True)
        self.effect_picker = PluginPicker("Dodaj efekt", is_effect, self)
        self.effect_picker.chosen.connect(self.add_stage)
        self.browser = self.effect_picker.browser

        # --- transport (the toolbar) ---
        self.play_button = QPushButton("▶ Odtwórz")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._play_toggled)
        self.loop_box = QCheckBox("Pętla")
        self.loop_box.setChecked(True)
        self.loop_box.toggled.connect(self._loop_toggled)
        self.ab_button = QPushButton("A/B: z efektem")
        self.ab_button.setCheckable(True)
        self.ab_button.setToolTip("Przełącz między sygnałem przetworzonym (A) i oryginalnym (B)")
        self.ab_button.toggled.connect(self.set_bypass)
        self.block_box = QComboBox()
        sizes = sorted(set(BLOCK_SIZES) | {block_size})   # a size given at start joins the list
        for n in sizes:
            self.block_box.addItem(str(n), n)
        self.block_box.setCurrentIndex(sizes.index(block_size))
        self.block_box.currentIndexChanged.connect(self._block_changed)
        self.block_box.setToolTip("Rozmiar bloku w próbkach (rozdz. 11)")
        self.sr_label = QLabel()
        self.load_bar = QProgressBar()
        self.load_bar.setRange(0, 100)
        self.load_bar.setFormat("Obciążenie %p%")
        self.load_bar.setMaximumWidth(150)
        self.load_bar.setToolTip("Czas przetwarzania bloku jako część czasu jego trwania")
        self.latency_label = QLabel()
        self.latency_label.setToolTip("Opóźnienie karty (bufory wejścia i wyjścia) "
                                      "plus opóźnienie algorytmiczne wtyczek")
        self.xrun_label = QLabel()
        self.level_label = QLabel()
        self.clip_label = QLabel()
        self.clip_label.setToolTip("Bloki z próbkami poza ±1 (przycięte na wyjściu)")
        fm = self.fontMetrics()
        for label, sample in ((self.latency_label, "opóźn. wtyczek 999,9 ms"),
                              (self.level_label, "wej. −99.9 dBFS   wyj. −99.9 dBFS"),
                              (self.xrun_label, "xrun 9999"),
                              (self.clip_label, "⚠ przester 9999")):
            label.setMinimumWidth(fm.horizontalAdvance(sample) + 6)
        bar = self.addToolBar("Transport")
        bar.setObjectName("transport")
        bar.setMovable(True)
        for w in (self.play_button, self.loop_box, self.ab_button):
            bar.addWidget(w)
        bar.addSeparator()
        bar.addWidget(QLabel(" Blok: "))
        bar.addWidget(self.block_box)
        bar.addWidget(self.sr_label)
        bar.addSeparator()
        for w in (self.load_bar, self.latency_label, self.xrun_label, self.level_label,
                  self.clip_label):
            bar.addWidget(w)
            bar.addSeparator()
        self.toolbar = bar

        # --- source and chain ---
        self.source_panel = SourcePanel(self.base_sr)
        self.source_panel.changed.connect(self.load_source)
        self.source_card = SourceCard(self.base_sr)
        self.source_card.selected.connect(self.select_source)
        self.source_card.picked.connect(self.pick_source)
        self.chain_editor = ChainEditor()
        self.chain_editor.selected.connect(self.select_stage)
        self.chain_editor.moved.connect(self.move_stage)
        self.chain_editor.removed.connect(self.remove_stage)
        self.chain_editor.cleared.connect(self.clear_chain)
        self.chain_editor.bypass_changed.connect(self.set_stage_bypass)
        self.chain_editor.add_requested.connect(self.effect_picker.popup)
        chain_box = QWidget()
        cl = QVBoxLayout(chain_box)
        cl.addWidget(self.source_card)
        cl.addWidget(QLabel("Łańcuch (od góry do dołu):"))
        cl.addWidget(self.chain_editor, 1)

        # --- the parameter panel: the source's or the selected stage's ---
        self.param_group = QWidget()
        self.param_layout = QVBoxLayout(self.param_group)
        self.empty_label = QLabel(EMPTY_CHAIN)
        self.empty_label.setWordWrap(True)
        self.param_layout.addWidget(self.empty_label)
        self.param_layout.addStretch(1)
        self.param_scroll = QScrollArea()
        self.param_scroll.setWidgetResizable(True)
        self.param_scroll.setWidget(self.param_group)
        self.source_scroll = QScrollArea()
        self.source_scroll.setWidgetResizable(True)
        source_page = QWidget()
        sp = QVBoxLayout(source_page)
        sp.addWidget(self.source_panel)
        sp.addStretch(1)
        self.source_scroll.setWidget(source_page)
        self.inspector = QStackedWidget()
        self.inspector.addWidget(self.param_scroll)
        self.inspector.addWidget(self.source_scroll)

        # --- live views ---
        self.scope = ScopeView()
        self.spectrum = SpectrumView()
        self.spectrogram = SpectrogramView(fps=FPS)
        self.response = ResponseView()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.scope, "Przebieg")
        self.tabs.addTab(self.spectrum, "Widmo")
        self.tabs.addTab(self.spectrogram, "Spektrogram")
        self.tabs.addTab(self.response, "Charakterystyka")
        self.live_views = (self.scope, self.spectrum, self.spectrogram)

        # --- the keyboard (shown for an instrument) ---
        self.keyboard = PianoKeyboard()
        self.keyboard.note_on.connect(self.note_on)
        self.keyboard.note_off.connect(self.note_off)
        self.keyboard.setMaximumHeight(130)
        kb_box = QWidget()
        kl = QHBoxLayout(kb_box)
        kl.addWidget(self.keyboard, 1)
        kl.addWidget(QLabel(HELP))

        # --- offline tools: a window of their own ---
        self.offline = OfflinePanel(self.offline_input)
        self.offline.use_as_source.connect(self.source_panel.set_file)
        self.offline_window = OfflineWindow(self.offline, self)

        def dock(key: str, title: str, widget: QWidget) -> QDockWidget:
            d = QDockWidget(title, self)
            d.setObjectName(key)                     # saveState/restoreState need names
            d.setWidget(widget)
            return d

        self.dock_chain = dock("chain", "Źródło i łańcuch", chain_box)
        self.dock_params = dock("params", "Parametry", self.inspector)
        self.dock_views = dock("views", "Widoki", self.tabs)
        self.dock_keyboard = dock("keyboard", "Klawiatura", kb_box)
        self.docks = (self.dock_chain, self.dock_params, self.dock_views, self.dock_keyboard)
        self.default_layout()

        self.message = QLabel()
        self.statusBar().addWidget(self.message, 1)
        self._show_meters()

    def default_layout(self) -> None:
        """Docks back where they start: source and chain on the left, the
        parameters next to them, the views below, the keyboard at the bottom."""
        for d in self.docks:
            d.setFloating(False)
            self.removeDockWidget(d)
        self.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, self.dock_chain)
        self.splitDockWidget(self.dock_chain, self.dock_params, Qt.Orientation.Horizontal)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_views)
        self.splitDockWidget(self.dock_views, self.dock_keyboard, Qt.Orientation.Vertical)
        for d in self.docks:
            d.show()
        self.dock_keyboard.setVisible(self.session.source.kind == "instrument")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)
        self.toolbar.show()
        self.resizeDocks([self.dock_chain, self.dock_params], [340, 900], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_chain, self.dock_views], [420, 330], Qt.Orientation.Vertical)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&Plik")
        act = QAction("&Otwórz plik WAV…", self)
        act.setShortcut(QKeySequence.StandardKey.Open)
        act.triggered.connect(self.source_panel.choose_file)
        file_menu.addAction(act)
        self.save_action = QAction("&Zapisz wynik jako WAV…", self)
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_action.triggered.connect(self.save_wav)
        file_menu.addAction(self.save_action)
        file_menu.addSeparator()
        act = QAction("Otwórz &preset…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act.triggered.connect(self.open_preset)
        file_menu.addAction(act)
        act = QAction("Zapisz p&reset…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+S"))
        act.triggered.connect(self.save_preset)
        file_menu.addAction(act)
        act = QAction("&Kopiuj jako polecenie", self)
        act.setToolTip("Polecenia dspbook, które dają ten sam wynik w terminalu")
        act.triggered.connect(self.copy_command)
        file_menu.addAction(act)
        file_menu.addSeparator()
        act = QAction("&Wczytaj wtyczkę z pliku…", self)
        act.triggered.connect(self.choose_plugin_file)
        file_menu.addAction(act)
        file_menu.addSeparator()
        act = QAction("Za&kończ", self)
        act.setShortcut(QKeySequence.StandardKey.Quit)
        act.triggered.connect(self.close)
        file_menu.addAction(act)

        chain_menu = self.menuBar().addMenu("Łań&cuch")
        act = QAction("&Dodaj efekt…", self)
        act.setShortcut(QKeySequence("Ctrl+E"))
        act.triggered.connect(self.effect_picker.popup)
        chain_menu.addAction(act)
        act = QAction("Parametry ź&ródła", self)
        act.triggered.connect(self.select_source)
        chain_menu.addAction(act)
        act = QAction("&Wyczyść łańcuch", self)
        act.triggered.connect(self.clear_chain)
        chain_menu.addAction(act)

        play_menu = self.menuBar().addMenu("&Odtwarzanie")
        # Space and B are not QAction shortcuts: those would fire even when a
        # focused checkbox, list or text field wants the key. The text after the
        # tab only shows the key in the menu; keyPressEvent handles it.
        act = QAction("Odtwórz / zatrzymaj\tSpacja", self)
        act.triggered.connect(self.play_button.toggle)
        play_menu.addAction(act)
        act = QAction("A/B (z efektem / bez)\tB", self)
        act.triggered.connect(self.ab_button.toggle)
        play_menu.addAction(act)
        play_menu.addSeparator()
        act = QAction("&Urządzenia audio…", self)
        act.triggered.connect(self.choose_devices)
        play_menu.addAction(act)
        self.midi_menu = play_menu.addMenu("Wejście &MIDI")
        self.midi_menu.aboutToShow.connect(self.fill_midi_menu)   # ports may come and go

        self.tools_menu = self.menuBar().addMenu("&Narzędzia")
        self.tools_menu.aboutToShow.connect(self.fill_tools_menu)
        self.fill_tools_menu()

        view_menu = self.menuBar().addMenu("&Widok")
        for d in self.docks:
            view_menu.addAction(d.toggleViewAction())
        view_menu.addAction(self.toolbar.toggleViewAction())
        view_menu.addSeparator()
        act = QAction("Układ &domyślny", self)
        act.triggered.connect(self.default_layout)
        view_menu.addAction(act)

        help_menu = self.menuBar().addMenu("Pomo&c")
        act = QAction("O programie", self)
        act.triggered.connect(self._about)
        help_menu.addAction(act)

    def fill_tools_menu(self) -> None:
        """Analyzers and transforms by group (built again: plugins may be loaded)."""
        menu = self.tools_menu
        for a in menu.actions():                 # clear() keeps the submenus alive
            if a.menu():
                a.menu().deleteLater()
        menu.clear()
        act = menu.addAction("&Narzędzia offline…", lambda: self.offline_window.show_tool(
            None, self.engine.sr))
        act.setShortcut(QKeySequence("Ctrl+T"))
        menu.addSeparator()
        tools = [c for c in available() if is_offline_tool(c)]
        for title, group in (("&Analiza", [c for c in tools if issubclass(c, Analyzer)]),
                             ("&Przekształcenia", [c for c in tools
                                                   if not issubclass(c, Analyzer)])):
            sub = menu.addMenu(title)
            for cls in group:
                sub.addAction(cls.name, lambda n=cls.name: self.choose_plugin(n)) \
                    .setToolTip(cls.summary)

    # --- choosing plugins -----------------------------------------------------
    def choose_plugin(self, name: str) -> None:
        """What a plugin chosen in the browser does depends on its kind."""
        cls = get(name)
        if issubclass(cls, Instrument):
            self.pick_source("instrument", name)
        elif issubclass(cls, Generator):
            self.pick_source("generator", name)
        elif issubclass(cls, Processor):
            self.add_stage(name)
        elif issubclass(cls, (Transform, Analyzer)):
            self.offline_window.show_tool(cls, self.engine.sr)
        else:
            self.say(f"{name}: tej wtyczki nie da się tu użyć.")

    def pick_source(self, kind: str, name: str = "") -> None:
        """A source from the source card's menu; its parameters are shown."""
        sp = self.source_panel
        if kind == "demo":
            sp.set_demo(name)
        elif kind == "file":
            sp.choose_file()
        elif kind == "generator":
            sp.set_generator(name)
        elif kind == "instrument":
            sp.set_instrument(name)
        elif kind == "input":
            sp.set_input()
        else:
            raise ValueError(f"unknown source kind {kind!r}")
        self.select_source()

    def select_source(self) -> None:
        """Show the source's parameters in the parameter panel."""
        self.inspecting_source = True
        self.chain_editor.set_current(-1)
        self._show_inspector()

    def _show_inspector(self) -> None:
        self.source_card.set_selected(self.inspecting_source)
        if self.inspecting_source:
            self.inspector.setCurrentWidget(self.source_scroll)
            self.dock_params.setWindowTitle("Parametry: źródło")
        else:
            self.inspector.setCurrentWidget(self.param_scroll)
            i = self.selected
            title = (f"Parametry: {i + 1}. {self.session.chain[i].name}"
                     if 0 <= i < len(self.session.chain) else "Parametry")
            self.dock_params.setWindowTitle(title)

    # --- the chain ------------------------------------------------------------
    def add_stage(self, name: str) -> None:
        if not issubclass(get(name), Processor):
            raise ValueError(f"{name} is not a processor")
        self.session.chain.append(Stage(name))
        self.live.append(None)
        self.errors.append(None)
        self.run_errors.append(None)
        self._build_stage(len(self.session.chain) - 1)
        self.selected = len(self.session.chain) - 1
        self.inspecting_source = False
        self._chain_changed()

    def remove_stage(self, i: int) -> None:
        if not 0 <= i < len(self.session.chain):
            return
        for lst in (self.session.chain, self.live, self.errors, self.run_errors):
            del lst[i]
        n = len(self.session.chain)
        self.selected = min(i, n - 1) if n else -1
        self._chain_changed()

    def move_stage(self, i: int, j: int) -> None:
        n = len(self.session.chain)
        if not (0 <= i < n and 0 <= j < n) or i == j:
            self._show_chain()                # e.g. a drag the window did not accept
            return
        for lst in (self.session.chain, self.live, self.errors, self.run_errors):
            lst.insert(j, lst.pop(i))
        self.selected = j
        self._chain_changed()

    def clear_chain(self) -> None:
        self.session.chain.clear()
        self.live.clear()
        self.errors.clear()
        self.run_errors.clear()
        self.selected = -1
        self._chain_changed()

    def set_stage_bypass(self, i: int, on: bool) -> None:
        if 0 <= i < len(self.session.chain):
            self.session.chain[i].bypass = bool(on)
            self._install(keep_position=True)
            self._show_chain()
            self.schedule_response()

    def select_stage(self, i: int) -> None:
        if (i == self.selected and not self.inspecting_source) \
                or not -1 <= i < len(self.session.chain):
            return
        self.selected = i
        self.inspecting_source = False
        self.chain_editor.set_current(i)
        self._show_panel()
        self.schedule_response()

    def _chain_changed(self) -> None:
        self._install(keep_position=True)
        self._show_chain()
        self._show_panel()
        self.schedule_response()

    def _show_chain(self) -> None:
        names = [s.name for s in self.session.chain]
        bypass = [s.bypass for s in self.session.chain]
        errs = [e or r for e, r in zip(self.errors, self.run_errors)]
        self.chain_editor.show_chain(names, bypass, errs,
                                     -1 if self.inspecting_source else self.selected)

    def _build_stage(self, i: int) -> bool:
        """The live stage ``i`` at the engine's rate.

        If the values are invalid at this rate (e.g. a frequency above the new
        Nyquist), there is no live stage and ``errors[i]`` says why; the next
        parameter change tries again.
        """
        self.live[i] = None
        self.errors[i] = None
        try:
            self.live[i] = LiveStage(self.session.chain[i].create(self.engine.sr))
        except ValueError as e:
            self.errors[i] = f"Niepoprawne parametry: {e}"
            return False
        except Exception as e:                   # a mistake in a user plugin's code
            self.errors[i] = f"Błąd w kodzie wtyczki: {type(e).__name__}: {e}"
            return False
        return True

    # --- the parameter panel ----------------------------------------------------
    def _show_panel(self) -> None:
        """The panel of the selected stage (or a hint when nothing is selected)."""
        if self.panel is not None:
            self.panel.setParent(None)
            self.panel.deleteLater()
            self.panel = None
        i = self.selected
        self._show_inspector()
        if not 0 <= i < len(self.session.chain):
            self.empty_label.setVisible(True)
            self.empty_label.setText(EMPTY_CHAIN if not self.session.chain
                                     else "Wybierz stopień łańcucha, żeby zmienić jego parametry.")
            return
        self.empty_label.setVisible(False)
        st = self.session.chain[i]
        cls = st.plugin_class()
        self.panel = ParamPanel(cls, self.engine.sr)
        defaults = {p.name: p.default for p in cls.params}
        self.panel.set_values({**defaults, **st.params})
        self.panel.changed.connect(self.set_param)
        self.panel.was_reset.connect(self.reset_params)
        self.param_layout.insertWidget(0, self.panel)
        self.panel.show_error(self.errors[i] or self.run_errors[i])

    def set_param(self, name: str, value) -> None:
        i = self.selected
        if not 0 <= i < len(self.session.chain):
            return
        st = self.session.chain[i]
        if self.live[i] is None:
            # No live stage (values invalid at this rate): keep the edit and try
            # to build the stage again with it.
            try:
                st.set(name, value)
            except ValueError as e:
                self._reject(name, f"Niepoprawne parametry: {e}")
                return
            if self._build_stage(i):
                self._install(keep_position=True)
            self._show_chain()
            self.panel.show_error(self.errors[i] or self.run_errors[i])
            self.schedule_response()
            return
        try:
            self.live[i].set_param(name, value)
        except ValueError as e:
            self._reject(name, f"Niepoprawne parametry: {e}")
            return
        st.set(name, value)
        self.panel.show_error(self.run_errors[i])
        self.schedule_response()

    def _reject(self, name: str, message: str) -> None:
        """Show why a value was refused, and put back the value still in use."""
        st = self.session.chain[self.selected]
        self.panel.editors[name].set_value(st.params.get(name, st.plugin_class().spec()[name].default))
        self.panel.show_error(message)

    def reset_params(self) -> None:
        """All defaults at once: a new stage, so no default is checked against
        values that are about to change."""
        i = self.selected
        if not 0 <= i < len(self.session.chain):
            return
        self.session.chain[i].params.clear()
        if self._build_stage(i):
            self._install(keep_position=True)
        self._show_chain()
        self.panel.show_error(self.errors[i] or self.run_errors[i])
        self.schedule_response()

    # --- the response view -------------------------------------------------------
    def schedule_response(self) -> None:
        self.response_timer.start()

    def update_response(self) -> None:
        """Magnitude of the selected stage and of the active chain, and for a
        filter with known coefficients its group delay, poles and zeros."""
        sr = self.engine.sr
        f = np.fft.rfftfreq(RESPONSE_N, 1 / sr)
        H = None
        filt = (None, None, None, None)
        i = self.selected
        if 0 <= i < len(self.session.chain):
            try:
                proc = self.session.chain[i].create(sr)
                _, _, H = measure_response(proc, RESPONSE_N)
                secs = sections(proc)
                if secs:
                    fd, tau = cascade_group_delay(secs, RESPONSE_N // 2, sr)
                    pz = poles_zeros(secs)
                    filt = (fd, tau, *(pz if pz is not None else (None, None)))
            except Exception:                      # invalid values, a gone or broken plugin
                H = None
        chain = None
        try:
            procs = [s.create(sr) for k, s in enumerate(self.session.chain)
                     if not s.bypass and not self.errors[k] and not self.run_errors[k]]
            if procs:
                chain = np.fft.rfft(chain_impulse_response(procs, RESPONSE_N))
        except Exception:
            chain = None
        self.response.set_response(f, H, chain)
        self.response.set_filter(*filt)

    # --- the source -----------------------------------------------------------
    def load_source(self) -> None:
        """Use the source the source panel shows."""
        self._load_source()
        self.source_card.show_source(self.session.source)
        playable = self.session.source.kind == "instrument"
        if playable != self._keyboard_for_instrument:
            # Shown and hidden when the source becomes or stops being an
            # instrument; in between, the user's Widok choice stands.
            self._keyboard_for_instrument = playable
            self.dock_keyboard.setVisible(playable)
        if not playable:
            self.keyboard.release_all()

    def _load_source(self) -> None:
        src = self.source_panel.source
        if src.kind == "file" and not src.name:
            return
        if src.kind == "instrument":
            self._load_instrument(src)
            return
        if src.kind == "input":
            self.session.source = src
            self.signal = None
            self.instrument = None
            if self.engine.sr != self.base_sr:
                self._set_rate(self.base_sr)
            self.sr_label.setText(f"{self.engine.sr} Hz, wejście {self.audio.in_channels} kan.")
            self.say("Źródło: wejście audio. Używaj słuchawek, żeby uniknąć sprzężenia.")
            self._install()
            return
        try:
            sig = src.load(self.base_sr)
        except Exception as e:                   # bad file, values, or a user plugin's bug
            self.say(f"Nie da się wczytać źródła: {e}")
            self.source_panel.show_source(self.session.source)   # back to the one in use
            return
        self.session.source = src
        self.signal = sig
        self.instrument = None
        if sig.sr != self.engine.sr:
            self._set_rate(sig.sr)
        self.sr_label.setText(f"{sig.sr} Hz, {sig.channels} kan.")
        self.say(f"Źródło: {src.name} ({sig.duration:.2f} s)")
        self._install(keep_position=True)

    def _load_instrument(self, src: Source) -> None:
        """An instrument as the source. A new value for the one already playing
        is queued to it, so the notes that sound go on."""
        cls = get(src.name)
        values = {p.name: p.default for p in cls.params} | src.params
        old_kind = self.session.source.kind
        self.session.source = src
        self.signal = None
        cur = self.instrument
        if cur is not None and type(cur.instrument) is cls and cur.sr == self.base_sr \
                and self.engine.sr == self.base_sr:
            playing = cur.instrument.param_values()
            try:
                for key, value in values.items():
                    if playing.get(key) != value:
                        cur.set_param(key, value)
            except ValueError as e:
                self.say(f"Niepoprawne parametry: {e}")
            return
        if self.engine.sr != self.base_sr:
            self._set_rate(self.base_sr)           # makes the instrument for the new rate
        else:
            self._make_instrument()
        if self.instrument is None:
            return                                 # _make_instrument said why
        self.sr_label.setText(f"{self.engine.sr} Hz, instrument (1 kan.)")
        if old_kind != "instrument" or cur is None or type(cur.instrument) is not cls:
            self.say(f"Źródło: instrument {src.name}. Graj myszą na klawiaturze albo "
                     "klawiszami A–K; odtwarzanie włączy się samo.")
        self._install(keep_position=True)

    def _make_instrument(self) -> bool:
        """A new instrument for the source at the engine's rate (None and a
        message if it cannot be made)."""
        src = self.session.source
        if self.instrument is not None:
            self.instrument.all_notes_off()
        self.instrument = None
        try:
            self.instrument = InstrumentSource(get(src.name)(self.engine.sr, **src.params))
        except Exception as e:                   # bad values, or a user plugin's bug
            self.say(f"Nie da się utworzyć instrumentu: {e}")
            return False
        return True

    # --- playing an instrument -------------------------------------------------
    @property
    def playing_instrument(self) -> bool:
        return self.session.source.kind == "instrument" and self.instrument is not None

    def note_on(self, note: int, velocity: float = 1.0) -> None:
        if not self.playing_instrument:
            return
        if not self.engine.running:
            self.play_button.setChecked(True)      # the first note starts playback
        self.instrument.note_on(note, velocity)

    def note_off(self, note: int) -> None:
        if self.playing_instrument:
            self.instrument.note_off(note)

    def midi_note(self, on: bool, note: int, velocity: float) -> None:
        """A note from the MIDI keyboard (delivered in the GUI thread)."""
        if not self.playing_instrument:
            if on:
                self.say("MIDI: wybierz instrument jako źródło (np. polysynth), żeby grać.")
            return
        self.keyboard.show_midi(note, on)
        if on:
            self.note_on(note, velocity)
        else:
            self.note_off(note)

    def release_midi(self) -> None:
        """Note off for every key held on the MIDI keyboard (the port is closing:
        their note-offs would never come)."""
        for note in sorted(self.keyboard.midi_held):
            self.midi_note(False, note, 0.0)

    def close_midi(self) -> None:
        self.release_midi()
        self.midi.close()

    def fill_midi_menu(self) -> None:
        menu = self.midi_menu
        menu.clear()
        if rtmidi_module() is None:
            act = menu.addAction('Zainstaluj python-rtmidi: pip install -e ".[midi]"')
            act.setEnabled(False)
            return
        act = menu.addAction("Brak")
        act.setCheckable(True)
        act.setChecked(self.midi.port_name is None)
        act.triggered.connect(lambda _=False: self.close_midi())
        try:
            ports = midi_ports()
        except Exception as e:                      # rtmidi's own errors
            ports = []
            self.say(f"MIDI: {e}")
        for name in ports:
            act = menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(name == self.midi.port_name)
            act.triggered.connect(lambda _=False, n=name: self.open_midi(n))
        if not ports:
            menu.addAction("(nie znaleziono urządzeń MIDI)").setEnabled(False)

    def open_midi(self, port_name: str) -> None:
        try:
            self.release_midi()
            name = self.midi.open(port_name)
        except Exception as e:                      # rtmidi's own errors
            QMessageBox.warning(self, "MIDI", f"Nie da się otworzyć wejścia MIDI:\n{e}")
            return
        self.say(f"MIDI: {name}")

    @property
    def stage(self) -> LiveStage | None:
        """The live instance of the selected stage."""
        return self.live[self.selected] if 0 <= self.selected < len(self.live) else None

    @property
    def live_input(self) -> bool:
        return self.session.source.kind == "input"

    def _set_rate(self, sr: int) -> None:
        """Rebuild the engine (and every stage) for another sampling rate."""
        running = self.engine.running
        self.engine.stop()
        self.engine = LiveEngine(sr, self.block_box.currentData())
        self._last_blocks = 0
        self.session.sr = sr
        for i in range(len(self.session.chain)):
            self._build_stage(i)
        # Frequency ranges depend on the rate: a new panel with the same values.
        self._show_panel()
        self._show_chain()
        self.schedule_response()
        self.engine.bypass_all = self.ab_button.isChecked()
        if self.session.source.kind == "instrument":
            self._make_instrument()
        if running:
            self._install()
            if not self._start():
                self.stop()

    def _install(self, keep_position: bool = False) -> bool:
        """Give the engine the current source and the stages that can run.

        Each active stage is first tried on a copy with the channel count it
        will get, so a stage that cannot take it (``run_errors``) is left out
        before the audio thread meets it. Returns False if any stage was left out.
        """
        if self.live_input:
            src = InputSource(self.audio.in_channels)
        elif self.session.source.kind == "instrument":
            if self.instrument is None:
                return False
            src = self.instrument
        elif self.signal is not None:
            old = self.engine.program.source if self.engine.program else None
            src = BufferSource(self.signal, loop=self.loop_box.isChecked())
            if keep_position and isinstance(old, BufferSource) and len(src.samples):
                src.pos = old.pos % len(src.samples)
        else:
            return False
        stages = []
        ch = src.channels
        complete = True
        for i, live in enumerate(self.live):
            self.run_errors[i] = None
            if live is None:
                continue
            live.bypass = self.session.chain[i].bypass
            if live.bypass:
                stages.append(live)                  # passes its channels through
                continue
            proc = live.processor
            try:
                trial = proc.clone()
                x = np.zeros((16, ch)) if proc.multichannel else np.zeros(16)
                trial.process(x)
                out = proc.output_channels(ch) if proc.multichannel else ch
            except Exception as e:                    # whatever the processor raises
                self.run_errors[i] = f"Nie działa na {ch} kan.: {e}"
                complete = False
                continue
            stages.append(live)
            ch = out
        self.engine.configure(src, stages)
        bad = [f"{self.session.chain[i].name}: {e}" for i, e in enumerate(self.run_errors) if e]
        if bad:
            self.say("; ".join(bad))
        return complete

    def source_signal(self) -> Signal:
        """The source as a sound: an instrument plays its own ``generate``
        (for ``polysynth`` the ``notes`` sequence)."""
        if self.live_input:
            raise ValueError("wejścia na żywo nie da się przeliczyć offline; "
                             "nagraj je do pliku WAV i otwórz ten plik")
        if self.signal is not None:
            return self.signal
        return self.session.source.load(self.engine.sr)

    def offline_input(self) -> Signal:
        """The sound the offline tools work on: the source through the chain."""
        return self._session_copy().render(self.source_signal())

    def _session_copy(self) -> Session:
        sr = self.signal.sr if self.signal is not None else self.engine.sr
        return Session(sr=sr, source=self.session.source,
                       chain=[Stage(s.name, dict(s.params), s.bypass) for k, s in
                              enumerate(self.session.chain)
                              if not self.errors[k] and not self.run_errors[k]])

    # --- transport ------------------------------------------------------------
    def _play_toggled(self, on: bool) -> None:
        if on:
            self._install()
            if not self._start():
                self.play_button.blockSignals(True)
                self.play_button.setChecked(False)
                self.play_button.blockSignals(False)
                return
            self.play_button.setText("■ Zatrzymaj")
            self._quiet_blocks = 0
            self.timer.start()
        else:
            self.stop()

    def _start(self) -> bool:
        try:
            device = self.audio.device(with_input=self.live_input)
            self.engine.start(device, self.audio.in_channels if self.live_input else None)
        except Exception as e:                       # no sound card, no sounddevice, …
            QMessageBox.warning(self, "Odtwarzanie", f"Nie da się otworzyć karty dźwiękowej:\n{e}")
            return False
        return True

    def stop(self) -> None:
        self.engine.stop()
        self.timer.stop()
        self.play_button.blockSignals(True)
        self.play_button.setChecked(False)
        self.play_button.blockSignals(False)
        self.play_button.setText("▶ Odtwórz")
        if self.instrument is not None:
            self.instrument.all_notes_off()
            self.keyboard.release_all()
        self.output_peak = self.input_peak = 0.0
        self._show_meters()

    def _loop_toggled(self, on: bool) -> None:
        prog = self.engine.program
        if prog is not None and isinstance(prog.source, BufferSource):
            prog.source.loop = on
            if on and prog.source.finished:
                # finished stays set otherwise, and the silence after the end
                # would stop the loop a moment later
                prog.source.rewind()
                self._quiet_blocks = 0

    def set_bypass(self, on: bool) -> None:
        self.engine.bypass_all = on
        self.ab_button.setText("A/B: bez efektu" if on else "A/B: z efektem")

    def _block_changed(self, index: int) -> None:
        self.engine.block_size = self.block_box.itemData(index)
        if self.engine.running and not self._start():   # start() closes the old stream first
            self.stop()

    def choose_devices(self) -> None:
        dialog = DeviceDialog(self.audio, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.set_audio(dialog.settings())

    def set_audio(self, settings: AudioSettings) -> None:
        """New devices or input channels; a running stream is reopened with them."""
        self.audio = settings
        if self.live_input:
            self.sr_label.setText(f"{self.engine.sr} Hz, wejście {settings.in_channels} kan.")
            self._install()
        if self.engine.running and not self._start():
            self.stop()

    # --- the 30 Hz timer -------------------------------------------------------
    def poll(self) -> None:
        eng = self.engine
        m = eng.meters
        if eng.error is not None:
            err, eng.error = eng.error, None
            self.stop()
            QMessageBox.warning(self, "Odtwarzanie", f"Błąd w czasie przetwarzania:\n{err}")
            return
        new = m.blocks != self._last_blocks
        blocks = m.blocks - self._last_blocks
        self._last_blocks = m.blocks
        self.output_peak = max(m.peak_out, 0.85 * self.output_peak)
        self.input_peak = max(m.peak_in, 0.85 * self.input_peak)
        self._show_meters()
        if new:
            view = self.tabs.currentWidget()
            if view in self.live_views:
                view.update_view(m.scope_snapshot(), eng.sr)
        prog = eng.program
        if prog is not None and getattr(prog.source, "finished", False):
            quiet = m.peak_out < QUIET
            self._quiet_blocks = self._quiet_blocks + blocks if quiet else 0
            if self._quiet_blocks * eng.block_size >= QUIET_BLOCKS_S * eng.sr:
                self.stop()
                prog.source.rewind()

    def stage_loads(self) -> list[float | None]:
        """Each stage's share of the block budget (None: not playing in the engine)."""
        prog = self.engine.program
        running = self.engine.running and prog is not None
        playing = set(map(id, prog.stages)) if prog is not None else set()
        return [live.load if running and live is not None and id(live) in playing
                and not live.bypass and not self.engine.bypass_all else None
                for live in self.live]

    def latency_seconds(self) -> tuple[float, float]:
        """(sound card, plugins) delay in seconds."""
        card = card_latency(self.engine.latency) if self.engine.running else 0.0
        return card, self.engine.chain_latency() / self.engine.sr

    def _show_meters(self) -> None:
        m = self.engine.meters
        running = self.engine.running
        self.load_bar.setValue(min(100, round(100 * m.load)) if running else 0)
        card, plugins = self.latency_seconds()
        # Short texts of steady width, so the toolbar fits 1280 px and does not
        # jump around; the breakdown is in the tooltip.
        if running:
            self.latency_label.setText(f"opóźn. {ms(card + plugins)} ms")
            self.latency_label.setToolTip(f"Karta {ms(card)} ms + wtyczki {ms(plugins)} ms")
        else:
            self.latency_label.setText(f"opóźn. wtyczek {ms(plugins)} ms")
            self.latency_label.setToolTip("Opóźnienie algorytmiczne wtyczek; karta dojdzie "
                                          "po włączeniu odtwarzania")
        self.xrun_label.setText(f"xrun {m.xruns}")
        self.level_label.setText(f"wej. {dbfs(self.input_peak)} dBFS   wyj. {dbfs(self.output_peak)} dBFS")
        self.clip_label.setText(f"⚠ przester {m.clipped}" if m.clipped else "")
        if self.live:
            self.chain_editor.show_loads(self.stage_loads())

    # --- saving -----------------------------------------------------------------
    def save_wav(self) -> None:
        if self.live_input or (self.signal is None and not self.playing_instrument):
            self.say("Wejścia na żywo nie da się zapisać; wybierz plik, przykład albo generator.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Zapisz wynik jako WAV", "wynik.wav", WAV_FILTER)
        if path:
            self.render_to(path)

    def render_to(self, path: str):
        """Render the session offline (tails included) in a worker thread."""
        session = self._session_copy()
        try:
            signal = self.source_signal()
        except ValueError as e:
            self.say(f"Nie da się zapisać: {e}")
            return None
        self.save_action.setEnabled(False)
        self.say("Zapisywanie…")

        def work():
            out = session.render(signal)
            write_wav(path, out, "float32")
            return out

        def done(out):
            self._jobs.discard(job)
            self.save_action.setEnabled(True)
            self.say(f"Zapisano {Path(path).name} ({out.duration:.2f} s)")

        def failed(e):
            self._jobs.discard(job)
            self.save_action.setEnabled(True)
            QMessageBox.warning(self, "Zapis", f"Nie udało się zapisać pliku:\n{e}")

        job = run_job(work, done, failed)
        self._jobs.add(job)
        return job

    # --- keys ------------------------------------------------------------------------
    def _keyboard_key(self, event, pressed: bool) -> bool:
        """With an instrument as the source, the A–K row plays it."""
        # A release is passed on whatever the modifiers: Shift pressed while a
        # key is held must not keep its note on (key_event ignores keys it did
        # not start).
        return (self.playing_instrument
                and (not pressed or event.modifiers() == Qt.KeyboardModifier.NoModifier)
                and self.keyboard.key_event(event.key(), pressed, event.isAutoRepeat()))

    def keyPressEvent(self, event) -> None:
        """Space plays or stops, B switches A/B, and with an instrument the
        letter keys play notes. Only keys that no focused widget took arrive
        here, so a checkbox, a list or a text field keeps them."""
        if self._keyboard_key(event, True):
            return
        if event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_Space:
                self.play_button.toggle()
                return
            if event.key() == Qt.Key.Key_B:
                self.ab_button.toggle()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if not self._keyboard_key(event, False):
            super().keyReleaseEvent(event)

    def changeEvent(self, event) -> None:
        # Another application (or a dialog) takes the keyboard: the key-ups of
        # held keys go there, so their notes are stopped now.
        if event.type() == event.Type.ActivationChange and not self.isActiveWindow():
            self.keyboard.release_all()
        super().changeEvent(event)

    # --- presets ------------------------------------------------------------------
    def current_session(self) -> Session:
        """What a preset stores: the source, the whole chain (bypassed stages
        too) and, if the offline tab holds an analyzer, the analyzer."""
        analyzer = None
        tool = self.offline.plugin_cls
        if tool is not None and issubclass(tool, Analyzer):
            analyzer = Stage(tool.name)
            for key, value in self.offline.panel.values().items():
                analyzer.set(key, value)
        return Session(sr=self.base_sr, source=Source.from_dict(self.session.source.to_dict()),
                       chain=[Stage(s.name, dict(s.params), s.bypass) for s in self.session.chain],
                       analyzer=analyzer)

    def apply_session(self, session: Session) -> None:
        """Make ``session`` the current setup (e.g. a preset that was opened)."""
        for st in session.chain:
            if not issubclass(st.plugin_class(), Processor):
                raise ValueError(f"{st.name} nie działa w czasie rzeczywistym, "
                                 "więc nie może być w łańcuchu")
        # The source is tried first, so a preset whose file is missing changes
        # nothing (rather than half the setup).
        src = session.source
        try:
            if src.kind == "instrument":
                InstrumentSource(get(src.name)(session.sr, **src.params))
            elif src.kind != "input":
                src.load(session.sr)
        except (ValueError, LookupError, OSError, TypeError):
            raise
        except Exception as e:                   # a user plugin's bug
            raise ValueError(f"{src.name}: {type(e).__name__}: {e}") from e
        if self.instrument is not None:
            self.instrument.all_notes_off()
        self.base_sr = session.sr
        self.source_panel.sr = session.sr
        n = len(session.chain)
        self.session.chain = [Stage(s.name, dict(s.params), s.bypass) for s in session.chain]
        self.live, self.errors, self.run_errors = [None] * n, [None] * n, [None] * n
        for i in range(n):
            self._build_stage(i)
        self.selected = 0 if n else -1
        self.instrument = None                        # a new one, even for the same name
        self.source_panel.show_source(Source.from_dict(session.source.to_dict()), rebuild=True)
        self.load_source()
        if session.analyzer is not None:
            cls = session.analyzer.plugin_class()
            self.offline.set_tool(cls, self.engine.sr)
            self.offline.panel.set_values({p.name: p.default for p in cls.params}
                                          | session.analyzer.params)
        self._install(keep_position=True)
        self._show_chain()
        self._show_panel()
        self.schedule_response()

    def open_preset(self, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Otwórz preset", "", PRESET_FILTER)
            if not path:
                return False
        try:
            session = Session.load(path)
            self.apply_session(session)
        except (LookupError, ValueError, OSError, TypeError) as e:
            QMessageBox.warning(self, "Preset", f"Nie da się otworzyć presetu:\n{e}")
            return False
        self.say(f"Otwarto preset {Path(path).name}")
        return True

    def save_preset(self, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Zapisz preset", "preset.json",
                                                  PRESET_FILTER)
            if not path:
                return False
            if not path.lower().endswith(".json"):
                path += ".json"
        try:
            self.current_session().save(path)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Preset", f"Nie udało się zapisać presetu:\n{e}")
            return False
        self.say(f"Zapisano preset {Path(path).name}")
        return True

    def commands(self) -> list[str]:
        """``dspbook`` commands that give the same result as the current setup.
        A plugin loaded from a file needs that file: ``--plugins``."""
        session = self.current_session()
        cmds = session.commands()
        used = {s.name for s in session.chain} | {session.source.name}
        if session.analyzer is not None:
            used.add(session.analyzer.name)
        files = [p for p, names in self.plugin_files.items() if used & set(names)]
        if files:
            opts = " ".join(f"--plugins {shlex.quote(p)}" for p in files)
            cmds = [c.replace("dspbook ", f"dspbook {opts} ", 1)
                    if not c.startswith("dspbook samples") else c for c in cmds]
        return cmds

    def copy_command(self) -> str | None:
        """Copy the commands to the clipboard."""
        try:
            cmds = self.commands()
        except ValueError as e:
            self.say(f"Nie da się zapisać jako polecenie: {e}")
            return None
        text = "\n".join(cmds)
        QApplication.clipboard().setText(text)
        self.say(f"Skopiowano do schowka ({len(cmds)} "
                 f"{'polecenie' if len(cmds) == 1 else 'polecenia'}): {cmds[-1]}")
        return text

    # --- user plugins -----------------------------------------------------------
    def choose_plugin_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Wczytaj wtyczkę z pliku", "", PLUGIN_FILTER)
        if not path:
            return
        try:
            names = self.load_plugin(path)
        except PluginError as e:
            QMessageBox.warning(self, "Wtyczka", f"Nie da się wczytać wtyczki:\n{e}")
            return
        if names:
            self.browser.select(names[0])

    def load_plugin(self, path: str) -> list[str]:
        """Load a plugin file and watch it: every save reloads it."""
        path = str(Path(path).resolve())
        old = self.plugin_files.get(path, [])     # loaded before: this is a reload
        names = load_plugin_file(path)
        self.plugin_files[path] = names
        self._mtimes[path] = Path(path).stat().st_mtime
        self.watcher.addPath(path)
        # An editor that saves by writing a new file and renaming it replaces
        # the watched file; the folder's change notice catches that.
        self.watcher.addPath(str(Path(path).parent))
        gone = self._plugins_changed(set(old) | set(names))
        if names:
            text = (f"Wczytano {Path(path).name}: {', '.join(names)}. "
                    "Każdy zapis pliku przeładuje wtyczkę.")
        else:
            text = (f"{Path(path).name}: plik nie zarejestrował żadnej wtyczki "
                    "(brak dekoratora @register?)")
        if gone:
            text += f" Usunięto z łańcucha (nie ma już takiej wtyczki): {', '.join(gone)}"
        self.say(text)
        return names

    def _plugin_file_touched(self, _path: str) -> None:
        self.reload_timer.start()

    def reload_changed_plugins(self) -> list[str]:
        """Reload the plugin files that changed on disk; returns their paths."""
        changed = []
        for path in list(self.plugin_files):
            p = Path(path)
            if not p.is_file():
                continue                           # in the middle of a save; it comes back
            if path not in self.watcher.files():
                self.watcher.addPath(path)
            mtime = p.stat().st_mtime
            if mtime != self._mtimes.get(path):
                self._mtimes[path] = mtime
                changed.append(path)
                self.reload_plugin(path)
        return changed

    def reload_plugin(self, path: str) -> bool:
        """Load the file again; if it fails, the previous version keeps working."""
        path = str(Path(path).resolve())
        old = self.plugin_files.get(path, [])
        try:
            names = load_plugin_file(path)
        except PluginError as e:
            self.say(f"Błąd w {Path(path).name}, działa poprzednia wersja: {e.__cause__ or e}"
                     f"{_line_of(e)}")
            return False
        self.plugin_files[path] = names
        gone = self._plugins_changed(set(old) | set(names))
        text = f"Przeładowano {Path(path).name}: {', '.join(names) or 'brak wtyczek'}"
        if gone:
            text += f". Usunięto z łańcucha (nie ma już takiej wtyczki): {', '.join(gone)}"
        self.say(text)
        return True

    def _plugins_changed(self, names: set[str]) -> list[str]:
        """Plugins were (re)loaded: the lists, and every stage, source or tool
        using one of ``names``, are made again from the new classes. Values
        the new version no longer accepts go back to the defaults; a stage
        whose plugin is gone is removed (the names of those are returned)."""
        self.browser.populate()
        self.source_panel.refresh_plugins()
        self.offline.fill_tools()
        gone: list[str] = []
        if not names:
            return gone
        selected = self.selected
        for i in reversed(range(len(self.session.chain))):
            st = self.session.chain[i]
            if st.name not in names:
                continue
            try:
                cls = get(st.name)
                if not issubclass(cls, Processor):
                    raise LookupError(st.name)
            except LookupError:
                gone.append(st.name)
                for lst in (self.session.chain, self.live, self.errors, self.run_errors):
                    del lst[i]
                if i < selected:
                    selected -= 1                 # the same stage stays selected
                continue
            self.session.chain[i] = _kept_values(st)
            self._build_stage(i)
        n = len(self.session.chain)
        self.selected = min(selected, n - 1) if n else -1
        src = self.session.source
        if src.kind in PLUGIN_SOURCES and src.name in names:
            try:
                new = Source.from_dict({**src.to_dict(), "params": _kept_values(
                    Stage(src.name, dict(src.params))).params})
            except LookupError:
                new = Source()                     # the plugin is gone: back to the demo
            self.instrument = None
            self.source_panel.show_source(new, rebuild=True)
            self.load_source()
        tool = self.offline.plugin_cls
        if tool is not None and tool.name in names:
            try:
                cls = get(tool.name)
            except LookupError:
                cls = None
            if cls is not None and issubclass(cls, (Transform, Analyzer)):
                values = self.offline.panel.values()
                self.offline.set_tool(cls, self.engine.sr)
                self.offline.panel.set_values({k: v for k, v in values.items()
                                               if k in cls.spec()})
            else:
                self.offline.clear_tool()          # the tool is gone from the file
        self._install(keep_position=True)
        self._show_chain()
        self._show_panel()
        self.schedule_response()
        return gone

    # --- drag and drop ------------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if any(u.toLocalFile().lower().endswith(".wav") for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        for u in event.mimeData().urls():
            if u.toLocalFile().lower().endswith(".wav"):
                self.source_panel.set_file(u.toLocalFile())
                return

    # --- misc ---------------------------------------------------------------------
    def say(self, text: str) -> None:
        self.message.setText(text)

    def _about(self) -> None:
        QMessageBox.about(self, "O programie",
                          "<b>dspbook</b><br>Program do książki „Cyfrowe przetwarzanie dźwięku”.<br>"
                          "Wybierz źródło dźwięku („Zmień ▾”), dodaj efekty („+ Dodaj efekt…”) "
                          "i naciśnij „Odtwórz”. Kliknięty stopień łańcucha albo źródło pokazuje "
                          "swoje parametry. Przycisk A/B porównuje dźwięk z efektami i bez nich. "
                          "Analizy i przekształcenia całego nagrania są w menu „Narzędzia”. "
                          "Panele można przesuwać i odczepiać; „Widok → Układ domyślny” je "
                          "przywraca.")

    # --- the layout of the docks ------------------------------------------------------
    def restore_layout(self) -> None:
        """The window size and the docks as they were left (if kept)."""
        if self.settings is None:
            return
        geometry = self.settings.value("geometry")
        state = self.settings.value("state")
        if geometry is not None:
            self.restoreGeometry(geometry)
        if state is not None:
            self.restoreState(state)
        # the keyboard follows the source, whatever was saved
        self.dock_keyboard.setVisible(self.session.source.kind == "instrument")

    def save_layout(self) -> None:
        if self.settings is not None:
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("state", self.saveState())

    def closeEvent(self, event) -> None:
        self.save_layout()
        self.engine.stop()
        self.midi.close()
        self.offline_window.close()
        super().closeEvent(event)


def _kept_values(stage: Stage) -> Stage:
    """The stage with its values checked by the (reloaded) plugin class;
    values it no longer accepts are dropped. Raises LookupError if the
    plugin is gone."""
    spec = get(stage.name).spec()
    new = Stage(stage.name, bypass=stage.bypass)
    for key, value in stage.params.items():
        if key in spec:
            try:
                new.set(key, value)
            except ValueError:
                pass
    return new


def _line_of(error: PluginError) -> str:
    """The ' (line N)' part of a plugin file error, kept when the cause is shown."""
    text = str(error)
    start = text.find(" (line ")
    return text[start:text.find(")", start) + 1] if start >= 0 and error.__cause__ else ""
