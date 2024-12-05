"""Desktop app (PySide6): play with the book's plugins and hear the result.

Start it with ``dspbook app`` or ``dspbook-app``. It needs the ``app`` extra::

    pip install -e ".[app]"
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dspbook-app", description=__doc__.splitlines()[0])
    ap.add_argument("--sr", type=int, default=48000, help="sampling rate of the demo sounds")
    ap.add_argument("--block", type=int, default=512, help="block size in samples")
    ap.add_argument("--plugin", default="biquad", help="plugin selected at start")
    ap.add_argument("--plugins", action="append", default=[], metavar="FILE.py",
                    help="load plugins from a Python file (repeatable); reloaded when it changes")
    ap.add_argument("--preset", metavar="FILE.json", help="open a preset saved by the app")
    args = ap.parse_args(argv)
    return run(args.sr, args.block, args.plugin, args.plugins, args.preset)


def run(sr: int = 48000, block: int = 512, plugin: str | None = "biquad",
        plugin_files: list[str] | None = None, preset: str | None = None) -> int:
    try:
        import pyqtgraph as pg
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        raise SystemExit(f'the app needs PySide6 and pyqtgraph: pip install -e ".[app]" ({e})')
    from ..core.plugin import Processor
    from ..core.registry import get, load_plugin_file
    from ..interactive.session import Session
    from .window import MainWindow

    try:
        for path in plugin_files or []:
            load_plugin_file(path)
        if plugin:
            get(plugin)
        session = Session.load(preset) if preset else None
        for st in session.chain if session else []:
            if not issubclass(st.plugin_class(), Processor):
                raise ValueError(f"{preset}: {st.name} runs offline only and cannot be a stage "
                                 "of the live chain (use `dspbook preset` to render it)")
    except (LookupError, ValueError, OSError) as e:
        # a wrong name or file: one line, as in `dspbook`, not a traceback
        raise SystemExit(f"error: {e}") from None
    if block < 1:
        raise SystemExit("error: the block size must be at least 1")
    pg.setConfigOptions(antialias=True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("dspbook")
    from PySide6.QtCore import QSettings

    win = MainWindow(sr, block, None if session else plugin, plugin_files=plugin_files,
                     settings=QSettings("dspbook", "dspbook-app"))   # the layout of the docks
    if session is not None:
        win.apply_session(session)
    win.show()
    return app.exec()
