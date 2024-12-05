"""The chain editor: the processors between the source and the output.

Each row is one stage: its checkbox switches the stage on and off (bypass),
rows can be dragged into another order, and the row shows the stage's share
of the block budget while playing. The editor only reports what the user did;
the window changes the session and the engine.
"""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout,
    QWidget,
)

ERROR_COLOR = QColor("#c0392b")


class ChainEditor(QWidget):
    selected = Signal(int)            # row chosen (-1: none)
    moved = Signal(int, int)          # from row, to row
    removed = Signal(int)
    cleared = Signal()
    bypass_changed = Signal(int, bool)
    add_requested = Signal()          # „+ Dodaj efekt…”

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.names: list[str] = []
        self.loads: list[float | None] = []
        self._updating = False

        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list.setToolTip("Kolejność przetwarzania: od góry do dołu. Przeciągnij, "
                             "żeby zmienić kolejność; pole wyboru włącza i wyłącza stopień.")
        self.list.currentRowChanged.connect(self._row_changed)
        self.list.itemChanged.connect(self._item_changed)
        self.list.model().rowsMoved.connect(self._rows_moved)

        self.add = QPushButton("+ Dodaj efekt…")
        self.add.setToolTip("Wybierz efekt z listy; trafi na koniec łańcucha")
        self.add.clicked.connect(self.add_requested.emit)
        self.up = QPushButton("↑")
        self.up.setToolTip("W górę")
        self.down = QPushButton("↓")
        self.down.setToolTip("W dół")
        self.remove = QPushButton("Usuń")
        self.clear = QPushButton("Wyczyść")
        for b in (self.up, self.down):
            b.setMaximumWidth(36)
        self.up.clicked.connect(lambda: self._step(-1))
        self.down.clicked.connect(lambda: self._step(+1))
        self.remove.clicked.connect(self._remove)
        self.clear.clicked.connect(self.cleared.emit)

        buttons = QHBoxLayout()
        buttons.addWidget(self.add, 1)
        for b in (self.up, self.down, self.remove, self.clear):
            buttons.addWidget(b)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.list, 1)
        layout.addLayout(buttons)
        self._enable()

    # --- showing the chain ----------------------------------------------------
    def show_chain(self, names: list[str], bypass: list[bool], errors: list[str | None],
                   current: int | None) -> None:
        """Redraw all rows (no signals are emitted)."""
        self._updating = True
        try:
            self.names = list(names)
            self.loads = [None] * len(names)
            self.list.clear()
            for i, name in enumerate(names):
                item = QListWidgetItem()
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                              | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
                item.setCheckState(Qt.CheckState.Unchecked if bypass[i] else Qt.CheckState.Checked)
                self.list.addItem(item)
                self._label(i, errors[i])
            if current is not None and 0 <= current < len(names):
                self.list.setCurrentRow(current)
        finally:
            self._updating = False
        self._enable()

    def show_loads(self, loads: list[float | None]) -> None:
        """Per-stage share of the block budget (``None``: not running)."""
        self.loads = list(loads)
        for i in range(self.list.count()):
            self._label(i, self.list.item(i).data(Qt.ItemDataRole.UserRole))

    def _label(self, i: int, error: str | None) -> None:
        item = self.list.item(i)
        text = f"{i + 1}. {self.names[i]}"
        load = self.loads[i] if i < len(self.loads) else None
        if load is not None:
            text += f"   {100 * load:.1f} %"
        if error:
            text += "   ⚠"
        was = self._updating
        self._updating = True
        item.setText(text)
        item.setData(Qt.ItemDataRole.UserRole, error)
        item.setToolTip(error or "")
        item.setForeground(QBrush(ERROR_COLOR) if error else QBrush())
        self._updating = was

    def current(self) -> int:
        return self.list.currentRow()

    def set_current(self, row: int) -> None:
        """Highlight ``row`` without emitting ``selected``."""
        was, self._updating = self._updating, True
        self.list.setCurrentRow(row)
        self._updating = was
        self._enable()

    # --- user actions -------------------------------------------------------------
    def _row_changed(self, row: int) -> None:
        self._enable()
        if not self._updating:
            self.selected.emit(row)

    def _item_changed(self, item: QListWidgetItem) -> None:
        if self._updating:
            return
        row = self.list.row(item)
        self.bypass_changed.emit(row, item.checkState() != Qt.CheckState.Checked)

    def _rows_moved(self, parent: QModelIndex, start: int, end: int,
                    dest: QModelIndex, row: int) -> None:
        if self._updating:
            return
        to = row if row < start else row - 1
        if to != start:
            # After the drop has finished: the window redraws the list.
            QTimer.singleShot(0, lambda: self.moved.emit(start, to))

    def _step(self, delta: int) -> None:
        row = self.list.currentRow()
        to = row + delta
        if row >= 0 and 0 <= to < self.list.count():
            self.moved.emit(row, to)

    def _remove(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.removed.emit(row)

    def _enable(self) -> None:
        row, n = self.list.currentRow(), self.list.count()
        self.up.setEnabled(row > 0)
        self.down.setEnabled(0 <= row < n - 1)
        self.remove.setEnabled(row >= 0)
        self.clear.setEnabled(n > 0)
