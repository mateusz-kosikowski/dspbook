"""Audio devices: listing them and the device settings dialog."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QSpinBox, QWidget,
)


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    inputs: int
    outputs: int


@dataclass(frozen=True)
class AudioSettings:
    """``None`` = the system's default device."""

    input: int | None = None
    output: int | None = None
    in_channels: int = 1

    def device(self, with_input: bool):
        """The ``device`` argument for ``LiveEngine.start``.

        sounddevice takes an (input, output) pair; a missing half is filled
        with the default device of that direction.
        """
        if self.input is None and self.output is None:
            return None
        if not with_input:
            return self.output
        if self.input is not None and self.output is not None:
            return (self.input, self.output)
        import sounddevice as sd

        default_in, default_out = sd.default.device
        return (self.input if self.input is not None else default_in,
                self.output if self.output is not None else default_out)


def audio_devices() -> list[Device]:
    """Devices reported by PortAudio (empty without sounddevice)."""
    try:
        import sounddevice as sd
    except ImportError:
        return []
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append(Device(i, d["name"], int(d["max_input_channels"]), int(d["max_output_channels"])))
    return out


class DeviceDialog(QDialog):
    """Choose the input and output devices and the number of input channels."""

    def __init__(self, settings: AudioSettings, devices: list[Device] | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Urządzenia audio")
        devices = audio_devices() if devices is None else devices
        form = QFormLayout(self)
        self.output = QComboBox()
        self.input = QComboBox()
        for box in (self.output, self.input):
            box.addItem("Domyślne urządzenie systemu", None)
        for d in devices:
            if d.outputs:
                self.output.addItem(f"{d.name} ({d.outputs} kan.)", d.index)
            if d.inputs:
                self.input.addItem(f"{d.name} ({d.inputs} kan.)", d.index)
        self._select(self.output, settings.output)
        self._select(self.input, settings.input)
        self.channels = QSpinBox()
        self.channels.setRange(1, 2)
        self.channels.setValue(settings.in_channels)
        form.addRow("Wyjście", self.output)
        form.addRow("Wejście", self.input)
        form.addRow("Kanały wejścia", self.channels)
        if not devices:
            form.addRow(QLabel("Nie znaleziono urządzeń (czy jest zainstalowany sounddevice?)."))
        note = QLabel("Wejście jest używane tylko wtedy, gdy źródłem jest wejście audio.")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    @staticmethod
    def _select(box: QComboBox, index: int | None) -> None:
        i = box.findData(index)
        box.setCurrentIndex(max(i, 0))

    def settings(self) -> AudioSettings:
        return AudioSettings(self.input.currentData(), self.output.currentData(),
                             self.channels.value())
