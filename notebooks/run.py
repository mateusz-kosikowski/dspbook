"""Run a lesson notebook without a browser (used by tests/test_notebooks.py).

    python notebooks/run.py notebooks/rozwiazania/02-probkowanie.ipynb
    python notebooks/run.py --timeout 300 notebooks/rozwiazania/*.ipynb

Prints the check results and any errors; exits 1 if a cell failed. Each
notebook runs in its own directory, so relative paths in it work as they do
in JupyterLab.

Why not plain ``nbclient``: with ipywidgets on the page, jupyter_client's
async ``get_msg`` sometimes misses the wake-up for the execute reply and
only sees it when its poll times out, so a cell that took 0.1 s "takes" the
whole cell timeout. Polling the shell channel in short slices avoids it.
JupyterLab reads the sockets differently and is not affected.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from queue import Empty

import nbformat
from nbclient import NotebookClient

POLL_S = 0.1


class LessonClient(NotebookClient):
    async def async_start_new_kernel_client(self):
        kc = await super().async_start_new_kernel_client()
        channel = kc.shell_channel
        get_msg = channel.get_msg

        async def sliced_get_msg(timeout=None):
            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                step = POLL_S if deadline is None else max(0.0, min(POLL_S, deadline - time.monotonic()))
                try:
                    return await get_msg(timeout=step)
                except Empty:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise

        channel.get_msg = sliced_get_msg
        return kc


def execute(path: str | Path, *, timeout: int = 120, allow_errors: bool = False,
            cwd: str | Path | None = None) -> nbformat.NotebookNode:
    """Execute a notebook and return it with outputs (the file is not changed)."""
    nb = nbformat.read(str(path), as_version=4)
    resources = {"metadata": {"path": str(cwd)}} if cwd else {}
    LessonClient(nb, timeout=timeout, kernel_name="python3", allow_errors=allow_errors,
                 resources=resources).execute()
    return nb


def errors(nb: nbformat.NotebookNode) -> list[tuple[int, str, str]]:
    """(cell index, exception name, message) for every error output."""
    return [(i, o.ename, o.evalue) for i, c in enumerate(nb.cells)
            for o in c.get("outputs", []) if o.output_type == "error"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run lesson notebooks without a browser.")
    ap.add_argument("notebooks", nargs="+", metavar="NOTEBOOK.ipynb")
    ap.add_argument("--timeout", type=int, default=120, help="seconds per cell (default 120)")
    args = ap.parse_args(argv)
    status = 0
    for path in args.notebooks:
        if not Path(path).is_file():
            print(f"{path}: no such file", file=sys.stderr)
            status = 1
            continue
        t0 = time.monotonic()
        nb = execute(path, timeout=args.timeout, allow_errors=True, cwd=Path(path).resolve().parent)
        print(f"{path}: {time.monotonic() - t0:.1f} s")
        for c in nb.cells:
            for o in c.get("outputs", []):
                if o.output_type == "stream" and "✓" in o.text:
                    print("  " + o.text.strip())
        for i, name, msg in errors(nb):
            print(f"  komórka {i}: {name}: {msg}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
