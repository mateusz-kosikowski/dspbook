"""Build the lesson notebooks from their Jupytext sources.

Each ``notebooks/src/NN-name.py`` (percent format) gives two notebooks:

* ``notebooks/NN-name.ipynb`` - the student version;
* ``notebooks/rozwiazania/NN-name.ipynb`` - with solutions.

A code cell with an exercise has the student's starting point first and the
solution after a line ``### ROZWIĄZANIE``::

    snr = None  # TODO
    ### ROZWIĄZANIE
    snr = {N: snr_db(x, quantize(x, N)) for N in range(4, 17)}

The student version keeps the lines before the marker. The solution version
drops the marker and the lines marked ``# TODO`` before it. Notebooks are
written without outputs, so they stay small and diff cleanly.

Two editions: the Polish sources ``notebooks/src/`` build into
``notebooks/`` and ``notebooks/rozwiazania/``; the English sources
``notebooks/en/src/`` build into ``notebooks/en/`` and
``notebooks/en/solutions/``. The English sources use the marker
``### SOLUTION``.

Usage: ``python notebooks/build.py`` (write) or ``--check`` (fail if any
built notebook differs from its source, or has no source left, e.g. after a
rename; used by the tests).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jupytext
import nbformat

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
SOLUTIONS = ROOT / "rozwiazania"
MARKERS = ("### ROZWIĄZANIE", "### SOLUTION")
MARKER = MARKERS[0]
TODO = "# TODO"


def editions() -> list[tuple[Path, Path, Path]]:
    """(sources, student notebooks, solutions) for each edition present."""
    out = [(SRC, ROOT, SOLUTIONS)]
    en = ROOT / "en"
    if (en / "src").is_dir():
        out.append((en / "src", en, en / "solutions"))
    return out


def split_solution(source: str) -> tuple[str, str]:
    """(student, solution) versions of one cell's source."""
    lines = source.split("\n")
    marks = [i for i, line in enumerate(lines) if line.strip() in MARKERS]
    if not marks:
        return source, source
    if len(marks) > 1:
        raise ValueError(f"more than one solution marker in a cell:\n{source}")
    i = marks[0]
    student = "\n".join(lines[:i]).rstrip()
    solution = [line for line in lines[:i] if TODO not in line] + lines[i + 1:]
    return student, "\n".join(solution).strip("\n")


def build(src: Path) -> tuple[nbformat.NotebookNode, nbformat.NotebookNode]:
    nb = jupytext.read(src)
    student = nbformat.v4.new_notebook()
    solution = nbformat.v4.new_notebook()
    meta = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    student.metadata = dict(meta)
    solution.metadata = dict(meta)
    for k, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            s, r = split_solution(cell.source)
            student.cells.append(nbformat.v4.new_code_cell(s, id=f"c{k:03d}"))
            solution.cells.append(nbformat.v4.new_code_cell(r, id=f"c{k:03d}"))
        else:
            student.cells.append(nbformat.v4.new_markdown_cell(cell.source, id=f"c{k:03d}"))
            solution.cells.append(nbformat.v4.new_markdown_cell(cell.source, id=f"c{k:03d}"))
    return student, solution


def outputs(src: Path, root: Path | None = None,
            solutions: Path | None = None) -> tuple[Path, Path]:
    name = src.stem + ".ipynb"
    return (root or ROOT) / name, (solutions or SOLUTIONS) / name


def render(nb: nbformat.NotebookNode) -> str:
    return nbformat.writes(nb) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only check that the notebooks are current")
    args = ap.parse_args(argv)
    stale = []
    sources = [(src, root, sol) for src_dir, root, sol in editions()
               for src in sorted(src_dir.glob("*.py"))]
    for src, root, sol in sources:
        for nb, path in zip(build(src), outputs(src, root, sol)):
            text = render(nb)
            if args.check:
                if not path.exists() or path.read_text(encoding="utf-8") != text:
                    stale.append(path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                print(path.relative_to(ROOT.parent))
    status = 0
    if stale:
        print("out of date (run python notebooks/build.py):", file=sys.stderr)
        for p in stale:
            print(f"  {p.relative_to(ROOT.parent)}", file=sys.stderr)
        status = 1
    orphans = orphan_notebooks()
    if orphans:
        print("no source in notebooks/src (delete them, or restore the source):", file=sys.stderr)
        for p in orphans:
            print(f"  {p.relative_to(ROOT.parent)}", file=sys.stderr)
        status = 1
    return status


def orphan_notebooks() -> list[Path]:
    """Built notebooks whose source no longer exists (e.g. after a rename)."""
    orphans = []
    for src_dir, root, sol in editions():
        sources = {src.stem for src in src_dir.glob("*.py")}
        orphans += [p for folder in (root, sol) for p in folder.glob("*.ipynb")
                    if p.stem not in sources]
    return sorted(orphans)


if __name__ == "__main__":
    sys.exit(main())
