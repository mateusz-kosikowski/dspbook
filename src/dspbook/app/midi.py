"""MIDI input (optional: needs python-rtmidi, ``pip install -e ".[midi]"``).

rtmidi calls back from its own thread; ``MidiInput`` turns each note message
into the Qt signal ``note(on, note, velocity)``, which Qt delivers in the GUI
thread, where the window passes it to the instrument's queue.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

NOTE_OFF, NOTE_ON = 0x80, 0x90


def rtmidi_module():
    """The rtmidi module, or None if it is not installed."""
    try:
        import rtmidi
    except ImportError:
        return None
    return rtmidi


def midi_ports() -> list[str]:
    rtmidi = rtmidi_module()
    if rtmidi is None:
        return []
    probe = rtmidi.MidiIn()
    try:
        return list(probe.get_ports())
    finally:
        probe.delete()


def parse(message) -> tuple[bool, int, float] | None:
    """A note message as (on, note, velocity 0..1); None for anything else.

    Note on with velocity 0 means note off (running status in many keyboards).
    """
    if len(message) < 3:
        return None
    kind = message[0] & 0xF0
    note, velocity = int(message[1]), int(message[2])
    if kind == NOTE_ON and velocity > 0:
        return True, note, velocity / 127
    if kind == NOTE_OFF or kind == NOTE_ON:
        return False, note, 0.0
    return None


class MidiInput(QObject):
    note = Signal(bool, int, float)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._port = None
        self.port_name: str | None = None

    def open(self, port_name: str) -> str:
        """Listen to the port with this name; returns it. Looked up by name
        when opening: indices shift when a device comes or goes."""
        rtmidi = rtmidi_module()
        if rtmidi is None:
            raise RuntimeError('MIDI needs python-rtmidi: pip install -e ".[midi]"')
        self.close()
        port = rtmidi.MidiIn()
        names = port.get_ports()
        if port_name not in names:
            port.delete()
            raise ValueError(f"no MIDI port {port_name!r} (disconnected?)")
        index = names.index(port_name)
        port.open_port(index)
        port.set_callback(self._callback)
        self._port, self.port_name = port, names[index]
        return self.port_name

    def close(self) -> None:
        if self._port is not None:
            port, self._port, self.port_name = self._port, None, None
            port.cancel_callback()
            port.close_port()
            port.delete()

    def _callback(self, event, data=None) -> None:
        message, _delta = event
        parsed = parse(message)
        if parsed is not None:
            self.note.emit(*parsed)
