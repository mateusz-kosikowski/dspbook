"""dspbook: companion program for the book "Cyfrowe przetwarzanie dźwięku"."""

from .core import (
    Analyzer, Generator, Instrument, Param, Plugin, PluginError, Processor, Signal, Transform,
    UnknownPluginError, available, create, get, load_plugin_file, read_wav, register, write_wav,
)

__version__ = "0.2.0"
