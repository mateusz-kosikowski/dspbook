"""Lesson notebooks (notebooks/) and their helpers (dspbook.notebook).

Executing the notebooks is marked ``slow``; skip it with ``-m "not slow"``.
Everything here needs the ``notebooks`` extra.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ipywidgets")
pytest.importorskip("jupytext")
pytest.importorskip("nbclient")
os.environ.setdefault("MPLBACKEND", "Agg")

from dspbook import available                                    # noqa: E402
from dspbook.notebook import panel, play                         # noqa: E402
from dspbook.notebook.checks import CheckFailed, lesson02        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "notebooks"
LESSONS = sorted(p.stem for p in (ROOT / "src").glob("*.py"))

# Two editions: (student notebooks, solutions, what a passed check prints).
EDITIONS = {
    "pl": (ROOT, ROOT / "rozwiazania", "✓ Zadanie"),
    "en": (ROOT / "en", ROOT / "en" / "solutions", "✓ Task"),
}
# (edition, lesson) for every lesson that has a source in that edition.
EDITION_LESSONS = [("pl", name) for name in LESSONS] + [
    ("en", p.stem) for p in sorted((ROOT / "en" / "src").glob("*.py"))]


def _module(name):
    spec = importlib.util.spec_from_file_location(f"nb_{name}", ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build = _module("build")
run = _module("run")

pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def test_built_notebooks_match_their_sources():
    assert build.main(["--check"]) == 0, "run: python notebooks/build.py"


def test_split_solution():
    src = "x = None  # TODO\n### ROZWIĄZANIE\nx = 42\nprint(x)"
    student, solution = build.split_solution(src)
    assert student == "x = None  # TODO"
    assert solution == "x = 42\nprint(x)"
    assert build.split_solution("y = 1") == ("y = 1", "y = 1")
    with pytest.raises(ValueError):
        build.split_solution("### ROZWIĄZANIE\n### ROZWIĄZANIE")
    # The English sources use "### SOLUTION".
    assert build.split_solution("x = None  # TODO\n### SOLUTION\nx = 42") == \
        ("x = None  # TODO", "x = 42")


def _checks(nb):
    return sum(c.source.lstrip().startswith("check.task") for c in nb.cells if c.cell_type == "code")


@pytest.mark.slow
@pytest.mark.parametrize("edition, lesson", EDITION_LESSONS)
def test_solution_notebook_passes_every_check(edition, lesson, tmp_path):
    _, solutions, passed_mark = EDITIONS[edition]
    nb = run.execute(solutions / f"{lesson}.ipynb", allow_errors=True, cwd=tmp_path)
    assert run.errors(nb) == []
    passed = sum(o.text.count(passed_mark) for c in nb.cells
                 for o in c.get("outputs", []) if o.output_type == "stream")
    assert passed == _checks(nb) > 0


@pytest.mark.slow
@pytest.mark.parametrize("edition, lesson", EDITION_LESSONS)
def test_student_notebook_fails_only_at_the_checks(edition, lesson, tmp_path):
    # Every exercise is still to do, so every check fails, and nothing else
    # may: no NameError from a missing variable, no plotting errors.
    students, _, _ = EDITIONS[edition]
    nb = run.execute(students / f"{lesson}.ipynb", allow_errors=True, cwd=tmp_path)
    errs = run.errors(nb)
    assert {name for _, name, _ in errs} == {"CheckFailed"}
    assert len(errs) == _checks(nb)


@pytest.mark.parametrize("name", [c.name for c in available()])
def test_panel_builds_for_every_plugin(name, capsys):
    p = panel(name, duration=0.25)
    assert p.plugin is not None
    out = capsys.readouterr().out
    if name == "echo-canceller":                     # needs [far-end, microphone]
        assert "Nie da się przeliczyć" in out
    else:
        assert "Nie da się" not in out and "Niepoprawne" not in out


def test_panel_reports_invalid_parameters(capsys):
    p = panel("fir", kind="bandpass", cutoff=3000.0, high=1000.0)
    assert "Niepoprawne parametry" in capsys.readouterr().out
    assert p.values["cutoff"] == 3000.0


def test_play_clips_instead_of_normalizing():
    import io

    from scipy.io import wavfile

    a = play(np.array([0.0, 0.5, 2.0, -3.0]), 8000)
    assert a.format == "wav"
    sr, data = wavfile.read(io.BytesIO(a.value))
    assert sr == 8000
    full = np.iinfo(data.dtype).max
    # 0,5 zostaje 0,5 (bez normalizacji do szczytu 3,0), 2 i −3 są obcięte
    assert abs(data[1] / full - 0.5) < 1e-3
    assert data[2] == full and data[3] <= -full


def test_checks_explain_what_is_missing():
    with pytest.raises(CheckFailed, match="zwraca None"):
        lesson02.task1(lambda f, fs: None)
    with pytest.raises(CheckFailed, match="brak wyniku"):
        lesson02.task4(None)
    with pytest.raises(CheckFailed, match="za mało"):
        lesson02.task4(100.0)


@pytest.fixture
def english():
    from dspbook.notebook.lang import language, set_language

    before = language()
    set_language("en")
    yield
    set_language(before)


def test_checks_speak_english_in_the_english_edition(english, capsys):
    with pytest.raises(CheckFailed, match=r"^Task 1: .*returns None; does the function"):
        lesson02.task1(lambda f, fs: None)
    with pytest.raises(CheckFailed, match="^Task 4: no result in the variable"):
        lesson02.task4(None)
    # "too low" and a decimal point (Polish: "za mało", "± 0,050 dB").
    with pytest.raises(CheckFailed, match=r"too low by about [\d.]+ dB \(allowed error ± 0\.050 dB\)"):
        lesson02.task4(100.0)
    lesson02.task4(lesson02.theoretical_snr_db(24) - 30)
    assert capsys.readouterr().out.startswith("✓ Task 4")


def test_english_edition_notebooks_switch_the_language():
    # Every English source sets the language before anything prints.
    for src in sorted((ROOT / "en" / "src").glob("*.py")):
        text = src.read_text(encoding="utf-8")
        first_code = text.split("# %%\n", 1)[1].split("# %%", 1)[0]
        assert 'set_language("en")' in first_code, src.name
        assert "### ROZWIĄZANIE" not in text, src.name


def test_panel_messages_in_english(english, capsys):
    panel("fir", kind="bandpass", cutoff=3000.0, high=1000.0)
    assert "Invalid parameters" in capsys.readouterr().out
    panel("biquad", q=500.0, duration=0.1)
    assert "Note: q = 500.0 is outside the slider's range" in capsys.readouterr().out


def test_panel_warns_when_a_value_is_clamped(capsys):
    p = panel("biquad", q=500.0, duration=0.1)
    out = capsys.readouterr().out
    assert "Uwaga: q = 500.0 leży poza zakresem suwaka" in out
    assert p.values["q"] == 100.0
    panel("biquad", q=2.0, duration=0.1)
    assert "Uwaga" not in capsys.readouterr().out


def test_build_check_flags_notebooks_without_a_source(tmp_path, monkeypatch, capsys):
    src, sol = tmp_path / "src", tmp_path / "rozwiazania"
    src.mkdir()
    sol.mkdir()
    (src / "01-a.py").write_text("# %%\nx = 1\n", encoding="utf-8")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "SRC", src)
    monkeypatch.setattr(build, "SOLUTIONS", sol)
    assert build.main([]) == 0
    capsys.readouterr()
    assert build.main(["--check"]) == 0
    (tmp_path / "00-stara-nazwa.ipynb").write_text("{}", encoding="utf-8")
    assert build.main(["--check"]) == 1
    assert "00-stara-nazwa.ipynb" in capsys.readouterr().err


def test_runner_has_help(capsys):
    with pytest.raises(SystemExit) as e:
        run.main(["--help"])
    assert e.value.code == 0
    assert "--timeout" in capsys.readouterr().out


@pytest.mark.slow
def test_explore_shows_the_students_own_error(tmp_path):
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell(
        "import ipywidgets as w\n"
        "from dspbook.notebook import explore\n"
        "def f(a):\n"
        "    raise ZeroDivisionError('błąd ucznia')\n"
        "explore(f, a=w.FloatSlider(value=1.0))\n"
        "print('dalej')"))
    path = tmp_path / "t.ipynb"
    nbformat.write(nb, str(path))
    out = run.execute(path, allow_errors=True, cwd=tmp_path)
    names = {name for _, name, _ in run.errors(out)}
    assert "UnboundLocalError" not in names
    # The traceback is shown inside the explore() Output widget (widget state).
    state = str(out.metadata.get("widgets", ""))
    assert "ZeroDivisionError" in state and "błąd ucznia" in state
