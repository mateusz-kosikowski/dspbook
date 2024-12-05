"""The plugin browser: plugins grouped by category, with search.

The browser shows the plugins a filter lets through (``include``); the
window uses it, filtered to processors, as the „Dodaj efekt” picker. Double
click (or Enter, or the button) chooses a plugin.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from ..core.plugin import Analyzer, Generator, Plugin, Processor, Transform
from ..core.registry import available, categories, get

# Category names shown in the browser, in this order; others follow by name.
CATEGORY_LABELS = {
    "filter": "Filtry",
    "effect": "Efekty",
    "dynamics": "Dynamika",
    "spatial": "Przestrzeń",
    "generator": "Generatory",
    "synth": "Syntezatory",
    "instrument": "Instrumenty",
    "transform": "Przekształcenia (offline)",
    "analysis": "Analiza (offline)",
}
NAME_ROLE = Qt.ItemDataRole.UserRole


def playable(cls: type[Plugin]) -> bool:
    """Plugins that run live: processors and sound sources."""
    return issubclass(cls, (Processor, Generator))


def usable(cls: type[Plugin]) -> bool:
    """Plugins the app can use: live ones plus offline transforms and analyzers."""
    return issubclass(cls, (Processor, Generator, Transform, Analyzer))


def is_effect(cls: type[Plugin]) -> bool:
    """Plugins that can be a stage of the live chain."""
    return issubclass(cls, Processor)


def is_offline_tool(cls: type[Plugin]) -> bool:
    """Plugins for the offline tools window: analyzers and the transforms that
    need the whole recording (a block processor belongs in the chain)."""
    return issubclass(cls, Analyzer) or (issubclass(cls, Transform)
                                         and not issubclass(cls, Processor))


def action_text(cls: type[Plugin]) -> str:
    """What using the plugin does, for the hint under the list."""
    if issubclass(cls, Processor):
        return "dodaj do łańcucha"
    if issubclass(cls, Generator):
        return "użyj jako źródła"
    if issubclass(cls, Analyzer):
        return "otwórz analizę"
    if issubclass(cls, Transform):
        return "otwórz przekształcenie"
    return ""


def category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category)


class PluginBrowser(QWidget):
    """``chosen(name)`` is emitted when a plugin is selected."""

    chosen = Signal(str)

    def __init__(self, include: Callable[[type[Plugin]], bool] = usable,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.include = include
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Szukaj (nazwa, opis, rozdział)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Wtyczka", "Rozdz."])
        self.tree.setColumnWidth(0, 170)
        self.tree.itemActivated.connect(self._activated)
        self.tree.currentItemChanged.connect(self._current_changed)
        layout.addWidget(self.tree)
        self.info = QLabel("Dwuklik: użyj wtyczki.")
        self.info.setWordWrap(True)
        self.use_button = QPushButton("Dodaj")
        self.use_button.setEnabled(False)
        self.use_button.clicked.connect(lambda: self._activated(self.tree.currentItem()))
        row = QHBoxLayout()
        row.addWidget(self.info, 1)
        row.addWidget(self.use_button)
        layout.addLayout(row)
        self.populate()

    def populate(self) -> None:
        self.tree.clear()
        order = list(CATEGORY_LABELS)
        cats = sorted(categories(), key=lambda c: (order.index(c) if c in order else len(order), c))
        for cat in cats:
            plugins = [p for p in available(cat) if self.include(p)]
            if not plugins:
                continue
            top = QTreeWidgetItem([category_label(cat), ""])
            top.setFlags(top.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            for cls in plugins:
                item = QTreeWidgetItem([cls.name, str(cls.chapter or "")])
                item.setData(0, NAME_ROLE, cls.name)
                item.setToolTip(0, cls.summary)
                top.addChild(item)
            self.tree.addTopLevelItem(top)
            top.setExpanded(True)
        self.filter(self.search.text())          # a search typed before stays applied

    def items(self) -> list[QTreeWidgetItem]:
        return [self.tree.topLevelItem(i).child(j)
                for i in range(self.tree.topLevelItemCount())
                for j in range(self.tree.topLevelItem(i).childCount())]

    def filter(self, text: str) -> None:
        words = text.lower().split()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            shown = 0
            for j in range(top.childCount()):
                item = top.child(j)
                hay = " ".join([item.text(0), item.toolTip(0), item.text(1)]).lower()
                hit = all(w in hay for w in words)
                item.setHidden(not hit)
                shown += hit
            top.setHidden(shown == 0)

    def select(self, name: str) -> None:
        for item in self.items():
            if item.data(0, NAME_ROLE) == name:
                self.tree.setCurrentItem(item)
                return

    def _activated(self, item: QTreeWidgetItem | None) -> None:
        name = item.data(0, NAME_ROLE) if item is not None else None
        if name:
            self.chosen.emit(name)

    def _current_changed(self, item: QTreeWidgetItem | None, _previous=None) -> None:
        name = item.data(0, NAME_ROLE) if item is not None else None
        self.use_button.setEnabled(bool(name))
        if not name:
            self.info.setText("Dwuklik: użyj wtyczki.")
            return
        cls = get(name)
        action = action_text(cls)
        self.use_button.setText(action.capitalize() if action else "Użyj")
        self.info.setText(f"<b>{cls.name}</b>: {cls.summary}")


class PluginPicker(QDialog):
    """A searchable list of plugins in a small window; ``chosen(name)`` is
    emitted and the window closes when one is picked."""

    chosen = Signal(str)

    def __init__(self, title: str, include: Callable[[type[Plugin]], bool],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(380, 520)
        self.browser = PluginBrowser(include)
        self.browser.chosen.connect(self._chosen)
        layout = QVBoxLayout(self)
        layout.addWidget(self.browser)

    def popup(self) -> None:
        """Show the picker with an empty search, ready for typing."""
        self.browser.search.clear()
        self.browser.populate()
        self.show()
        self.raise_()
        self.activateWindow()
        self.browser.search.setFocus()

    def _chosen(self, name: str) -> None:
        self.chosen.emit(name)
        self.accept()
