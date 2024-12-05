"""An on-screen piano keyboard, also played from the computer keyboard.

The A–K row plays the white keys from C, the row above (W E T Y U) the
black ones, as in most music programs; O, L and P go on to D, D♯ and E of
the next octave. Z and X move the computer keys an octave down or up. A key
released after an octave change still stops the note it started.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..dsp.generators import NOTE_NAMES

# Computer key -> semitones above the C of the current octave.
KEY_NOTES = {
    Qt.Key.Key_A: 0, Qt.Key.Key_W: 1, Qt.Key.Key_S: 2, Qt.Key.Key_E: 3, Qt.Key.Key_D: 4,
    Qt.Key.Key_F: 5, Qt.Key.Key_T: 6, Qt.Key.Key_G: 7, Qt.Key.Key_Y: 8, Qt.Key.Key_H: 9,
    Qt.Key.Key_U: 10, Qt.Key.Key_J: 11, Qt.Key.Key_K: 12, Qt.Key.Key_O: 13, Qt.Key.Key_L: 14,
    Qt.Key.Key_P: 15,
}
OCTAVE_DOWN, OCTAVE_UP = Qt.Key.Key_Z, Qt.Key.Key_X
WHITE = (0, 2, 4, 5, 7, 9, 11)              # pitch classes of the white keys
HELP = "A…K: białe, W E T Y U: czarne\nZ / X: oktawa niżej / wyżej"


def midi_to_note(note: int) -> str:
    """60 -> 'C4' (the inverse of ``note_to_midi``)."""
    return f"{NOTE_NAMES[note % 12]}{note // 12 - 1}"


def is_black(note: int) -> bool:
    return note % 12 not in WHITE


class PianoKeyboard(QWidget):
    """``note_on(note)`` / ``note_off(note)`` with MIDI note numbers."""

    note_on = Signal(int)
    note_off = Signal(int)

    def __init__(self, low: int = 48, octaves: int = 3, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.low = low                           # a C
        self.high = low + 12 * octaves           # the C at the top, included
        self.base = 60                           # C of the computer keys (C4)
        self.held: set[int] = set()              # pressed here (mouse, computer keys)
        self.midi_held: set[int] = set()         # pressed on a MIDI keyboard (only drawn)
        self._keys: dict[int, int] = {}          # computer key -> the note it started
        self._mouse: int | None = None
        self.setMinimumHeight(90)
        self.setMinimumWidth(300)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(HELP)

    # --- geometry --------------------------------------------------------------------
    def white_notes(self) -> list[int]:
        return [n for n in range(self.low, self.high + 1) if not is_black(n)]

    def key_rect(self, note: int) -> QRectF:
        whites = self.white_notes()
        w = self.width() / len(whites)
        h = self.height()
        if not is_black(note):
            return QRectF(whites.index(note) * w, 0, w, h)
        left = whites.index(note - 1)            # the white key to its left
        return QRectF((left + 1) * w - 0.3 * w, 0, 0.6 * w, 0.6 * h)

    def note_at(self, x: float, y: float) -> int | None:
        """The key under a point; black keys lie on top of the white ones."""
        for n in range(self.low, self.high + 1):
            if is_black(n) and self.key_rect(n).contains(x, y):
                return n
        for n in self.white_notes():
            if self.key_rect(n).contains(x, y):
                return n
        return None

    # --- playing ---------------------------------------------------------------------
    def press(self, note: int) -> None:
        self.held.add(note)
        self.note_on.emit(note)
        self.update()

    def release(self, note: int) -> None:
        if note in self.held:
            self.held.discard(note)
            self.note_off.emit(note)
            self.update()

    def show_midi(self, note: int, on: bool) -> None:
        """Draw a note played on a MIDI keyboard (the window plays it). Kept
        apart from ``held``: losing the focus here must not stop MIDI notes."""
        (self.midi_held.add if on else self.midi_held.discard)(note)
        self.update()

    def release_all(self) -> None:
        for note in sorted(self.held):
            self.release(note)
        self._keys.clear()
        self._mouse = None

    def key_event(self, key: int, pressed: bool, auto_repeat: bool = False) -> bool:
        """Handle a computer key; returns False if the key is not ours."""
        if key in (OCTAVE_DOWN, OCTAVE_UP):
            if pressed and not auto_repeat:
                step = -12 if key == OCTAVE_DOWN else 12
                self.base = min(max(self.base + step, 0), 108)
                self.update()
            return True
        if key not in KEY_NOTES:
            return False
        if auto_repeat:
            return True                          # a held key repeats; the note goes on
        if pressed:
            note = self.base + KEY_NOTES[key]
            if 0 <= note <= 127 and key not in self._keys:
                self._keys[key] = note
                self.press(note)
        elif key in self._keys:
            self.release(self._keys.pop(key))
        return True

    # --- Qt events -------------------------------------------------------------------
    def keyPressEvent(self, event) -> None:
        if event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier \
                or not self.key_event(event.key(), True, event.isAutoRepeat()):
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if not self.key_event(event.key(), False, event.isAutoRepeat()):
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        # a key released while another widget has the focus would never stop its note
        self.release_all()
        super().focusOutEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._mouse is not None:
            return                               # one note at a time from the mouse
        note = self.note_at(event.position().x(), event.position().y())
        if note is not None:
            self._mouse = note
            self.press(note)

    def mouseMoveEvent(self, event) -> None:
        if self._mouse is None:
            return
        note = self.note_at(event.position().x(), event.position().y())
        if note is not None and note != self._mouse:      # sliding over the keys
            self.release(self._mouse)
            self._mouse = note
            self.press(note)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._mouse is not None:
            self.release(self._mouse)
            self._mouse = None

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setPen(QPen(QColor("#333")))
        pressed = QColor("#5dade2")
        down = self.held | self.midi_held
        for n in self.white_notes():
            r = self.key_rect(n)
            p.fillRect(r, pressed if n in down else QColor("white"))
            p.drawRect(r)
            if n % 12 == 0:
                p.drawText(r.adjusted(0, 0, 0, -4),
                           Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                           midi_to_note(n))
        for n in range(self.low, self.high + 1):
            if is_black(n):
                r = self.key_rect(n)
                p.fillRect(r, pressed if n in down else QColor("#222"))
                p.drawRect(r)
        # where the computer keys play: a line under the octave from base
        if self.low <= self.base <= self.high:
            a = self.key_rect(self.base)
            end = min(self.base + 12, self.high)
            b = self.key_rect(end if not is_black(end) else end - 1)
            p.setPen(QPen(QColor("#e67e22"), 3))
            p.drawLine(int(a.left()) + 2, self.height() - 2, int(b.right()) - 2, self.height() - 2)
        p.end()
