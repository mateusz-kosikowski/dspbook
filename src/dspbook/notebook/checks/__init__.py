"""Sprawdzanie zadań z zajęć: ``from dspbook.notebook.checks import lesson02 as check``.

Funkcja sprawdzająca wypisuje „✓ Zadanie N” albo zgłasza ``CheckFailed``
z opisem, co się nie zgadza. ``CheckFailed`` to ``AssertionError``, więc
notatnik z rozwiązaniami, w którym coś przestało się zgadzać, nie przejdzie
testów (tests/test_notebooks.py).

Every message is written as ``tr("po polsku", "in English")`` (see
``dspbook.notebook.lang``); the English notebooks print "✓ Task N" and use
a decimal point.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..lang import language, tr


class CheckFailed(AssertionError):
    pass


def ok(task: int, note: str = "") -> None:
    print(tr(f"✓ Zadanie {task}", f"✓ Task {task}") + (f": {note}" if note else ""))


def fail(task: int, msg: str) -> None:
    raise CheckFailed(tr(f"Zadanie {task}: {msg}", f"Task {task}: {msg}"))


def require(task: int, value: Any, name: str) -> None:
    """Brak wyniku: wartość None, ``...`` albo funkcja, która zwraca None."""
    if value is None or value is Ellipsis:
        fail(task, tr(f"brak wyniku w zmiennej {name}; uzupełnij komórkę oznaczoną TODO",
                      f"no result in the variable {name}; fill in the cell marked TODO"))


def number(task: int, value: Any, name: str) -> float:
    """Liczba rzeczywista ucznia (też typy numpy i tablica 0-wymiarowa)."""
    require(task, value, name)
    if isinstance(value, (bool, np.bool_)):
        fail(task, tr(f"{name} powinno być liczbą, a jest wartością logiczną ({value})",
                      f"{name} should be a number, but it is a Boolean ({value})"))
    if isinstance(value, (str, bytes)):
        fail(task, tr(f"{name} powinno być liczbą, a jest napisem {value!r}",
                      f"{name} should be a number, but it is a string {value!r}"))
    if np.iscomplexobj(value):
        fail(task, tr(f"{name} powinno być liczbą rzeczywistą, a jest liczbą zespoloną; "
                      "czy chodzi o moduł (abs) albo część rzeczywistą?",
                      f"{name} should be a real number, but it is complex; "
                      "did you mean the magnitude (abs) or the real part?"))
    try:
        v = float(value)
    except (TypeError, ValueError):
        shape = getattr(value, "shape", None)
        if shape:
            what = tr(f"tablicą o kształcie {shape}", f"an array of shape {shape}")
        else:
            what = type(value).__name__
        fail(task, tr(f"{name} powinno być jedną liczbą, a jest {what}",
                      f"{name} should be a single number, but it is {what}"))
    if not math.isfinite(v):
        fail(task, tr(f"{name} = {v}: wynik nie jest skończoną liczbą",
                      f"{name} = {v}: the result is not a finite number"))
    return v


# Jednostki logarytmiczne: błąd względny nic tu nie mówi, podajemy bezwzględny.
LOG_UNITS = ("dB", "dBFS", "dBTP", "LUFS", "LU", "dB/okt.", "dB/oct.", "centów", "cents")


# Tolerancja poniżej tej (względnej albo bezwzględnej) to tylko błąd zaokrągleń.
ROUNDING_TOL = 1e-6


def close(task: int, got: Any, want: float, tol: float, name: str, unit: str = "",
          hint: str = "") -> None:
    """Sprawdza |got − want| ≤ tol.

    Komunikat nie podaje oczekiwanej wartości: mówi tylko, czy wynik jest za
    duży, czy za mały, i o ile (względnie, a dla wartości oczekiwanej 0 albo
    jednostek logarytmicznych — bezwzględnie), z dwiema cyframi znaczącymi.
    ``hint`` (np. „zaokrąglij w górę”) jest dopisywany na końcu.
    """
    g = number(task, got, name)
    if abs(g - want) <= tol:
        return
    u = f" {unit}" if unit else ""
    side = tr("za dużo", "too high") if g > want else tr("za mało", "too low")
    relative = want != 0 and unit not in LOG_UNITS
    scale = abs(want) if relative else 1.0
    pct = tr(" %", "%")
    if relative:
        err = f"{_approx(100 * abs(g - want) / scale)}{pct}"
        limit = f"{_approx(100 * tol / scale)}{pct}"
    else:
        err = f"{_approx(abs(g - want))}{u}"
        limit = f"{_approx(tol)}{u}"
    if tol == 0:
        allowed = tr("wynik ma być dokładny", "the result must be exact")
    elif tol / scale < ROUNDING_TOL:
        allowed = tr("dopuszczalny tylko błąd zaokrągleń", "only rounding error is allowed")
    else:
        allowed = tr(f"dopuszczalny błąd ± {limit}", f"allowed error ± {limit}")
    fail(task, tr(f"{name} = {num(g)}{u}: {side} o ok. {err} ({allowed})",
                  f"{name} = {num(g)}{u}: {side} by about {err} ({allowed})")
         + (f"; {hint}" if hint else ""))


def _decimal(s: str) -> str:
    """Decimal comma in the Polish edition, decimal point in the English one."""
    return s if language() == "en" else s.replace(".", ",")


def _approx(x: float) -> str:
    """Dwie cyfry znaczące, bez zapisu wykładniczego (przecinek po polsku)."""
    if x == 0 or not math.isfinite(x):
        return num(x)
    digits = max(0, 1 - math.floor(math.log10(abs(x))))
    return _decimal(f"{round(x, digits):.{digits}f}")


def as_dict(task: int, value: Any, name: str) -> dict:
    require(task, value, name)
    if not isinstance(value, dict):
        fail(task, tr(f"{name} powinno być słownikiem {{klucz: wartość}}, a jest {type(value).__name__}",
                      f"{name} should be a dictionary {{key: value}}, but it is {type(value).__name__}"))
    return value


def as_array(task: int, value: Any, name: str, n: int | None = None) -> np.ndarray:
    """Jednowymiarowa tablica liczb rzeczywistych (lista, krotka albo tablica numpy)."""
    require(task, value, name)
    if np.isscalar(value) or getattr(value, "ndim", 1) == 0:
        fail(task, tr(f"{name} powinno być listą lub tablicą liczb, a jest jedną wartością",
                      f"{name} should be a list or array of numbers, but it is a single value"))
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        fail(task, tr(f"{name} powinno być listą lub tablicą liczb rzeczywistych",
                      f"{name} should be a list or array of real numbers"))
    if a.ndim != 1:
        fail(task, tr(f"{name} powinno być jednowymiarowe, ma kształt {a.shape}",
                      f"{name} should be one-dimensional, but has shape {a.shape}"))
    if n is not None and len(a) != n:
        fail(task, tr(f"{name} powinno mieć {n} elementów, ma {len(a)}",
                      f"{name} should have {n} elements, but has {len(a)}"))
    return a


def as_tuple(task: int, value: Any, name: str, n: int, what: str) -> tuple:
    """Krotka (lub lista) ``n`` wartości; ``what`` opisuje ją w komunikacie.

    Po polsku w narzędniku, np. "parą (L, R)"; po angielsku z przedimkiem,
    np. "a pair (L, R)": ``tr("parą (L, R)", "a pair (L, R)")``.
    """
    require(task, value, name)
    if isinstance(value, (str, bytes, dict)) or np.isscalar(value) or not hasattr(value, "__len__"):
        fail(task, tr(f"{name} powinno być {what}", f"{name} should be {what}"))
    if len(value) != n:
        fail(task, tr(f"{name} powinno być {what}, a ma {len(value)} elementów",
                      f"{name} should be {what}, but has {len(value)} elements"))
    return tuple(value)


def is_true(value: Any) -> bool:
    """Prawda logiczna: True albo np.True_ (wynik ``.all()``), nie liczba ani napis."""
    return isinstance(value, (bool, np.bool_)) and bool(value)


def pl(x: float, digits: int = 2) -> str:
    """Liczba do komunikatu: minus jako „−”, przecinek dziesiętny po polsku
    (kropka w wydaniu angielskim)."""
    return _decimal(f"{x:.{digits}f}").replace("-", "−")


def num(x: float) -> str:
    """Liczba do komunikatu (6 cyfr znaczących); przecinek po polsku, kropka po angielsku."""
    return _decimal(f"{x:.6g}").replace("-", "−")


def _arg(a: Any) -> str:
    shape = getattr(a, "shape", None)
    if shape is not None and len(shape) > 0:
        return tr(f"<tablica {'×'.join(map(str, shape))}>", f"<array {'×'.join(map(str, shape))}>")
    if isinstance(a, float):
        return num(a)
    return repr(a)


def call(task: int, fn: Any, name: str, *args: Any) -> Any:
    """Wywołuje funkcję ucznia; brak implementacji i wyjątki zamienia na komunikat."""
    if not callable(fn):
        fail(task, tr(f"{name} powinno być funkcją", f"{name} should be a function"))
    sep = tr("; ", ", ")
    sig = f"{name}({sep.join(_arg(a) for a in args)})"
    try:
        out = fn(*args)
    except NotImplementedError:
        fail(task, tr(f"funkcja {name} nie jest jeszcze napisana",
                      f"the function {name} is not written yet"))
    except Exception as e:
        fail(task, tr(f"{sig} zgłasza {type(e).__name__}: {e}",
                      f"{sig} raises {type(e).__name__}: {e}"))
    if out is None:
        fail(task, tr(f"{sig} zwraca None; czy funkcja ma instrukcję return?",
                      f"{sig} returns None; does the function have a return statement?"))
    return out

