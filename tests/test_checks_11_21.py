"""Checks of lessons 11–21: correct alternatives pass, failures do not give the answer away."""

import re
from fractions import Fraction

import numpy as np
import pytest

from dspbook.notebook.checks import CheckFailed
from dspbook.notebook.checks import (lesson11, lesson13, lesson15, lesson16, lesson18,
                                     lesson19)


def failure(fn, *args) -> str:
    with pytest.raises(CheckFailed) as e:
        fn(*args)
    return str(e.value)


def numbers_in(text: str) -> list[float]:
    """Numbers in a Polish message (decimal comma, minus sign "−")."""
    text = text.replace("−", "-")
    return [float(m.replace(",", ".")) for m in re.findall(r"-?\d+(?:,\d+)?", text)]


# --- lesson 11, task 5: the float32 value of a is a correct choice -----------
def _loop(a):
    tiny = np.finfo(np.float32).tiny
    s, n = np.float32(1.0), 0
    while s >= tiny:
        s = np.float32(s * a)
        n += 1
    for _ in range(200_000):
        s = np.float32(s * a)
    return n, s


def test_lesson11_task5_accepts_the_formula_with_float32_a():
    a = np.float32(0.9999)
    x_min = np.finfo(np.float32).tiny
    n_float32 = np.log(x_min) / np.log(a)               # what the cell's own `a` gives
    n_float64 = np.log(x_min) / np.log(0.9999)
    assert abs(n_float32 - n_float64) > 100              # the case the old ±1 check rejected
    n_loop, final = _loop(a)
    for n_formula in (n_float32, n_float64):
        lesson11.task5(n_formula, n_loop, final)


def test_lesson11_task5_still_rejects_a_wrong_formula():
    n_loop, final = _loop(np.float32(0.9999))
    wrong = np.log(np.finfo(np.float64).tiny) / np.log(0.9999)    # float64 limit
    msg = failure(lesson11.task5, wrong, n_loop, final)
    assert "n_wzor" in msg


# --- lesson 18, task 2: a wrong return shape gets a Polish message -------------
@pytest.mark.parametrize("bad", [lambda p: 0.5, lambda p: [1.0, 0.0, 0.0], lambda p: "LR"])
def test_lesson18_task2_wrong_shape_is_explained(bad):
    msg = failure(lesson18.task2, bad)
    assert "pan_45 powinna zwracać parę (L, R)" in msg


def _pan(gamma):
    def pan(p):
        ang = (p + 1) * np.pi / 4
        return np.cos(ang) ** gamma, np.sin(ang) ** gamma
    return pan


GAMMA_45 = np.log(10 ** (-4.5 / 20)) / np.log(np.cos(np.pi / 4))


def test_lesson18_task2_rejects_the_constant_power_law_in_polish():
    msg = failure(lesson18.task2, _pan(1.0))        # −3 dB in the centre, not −4,5 dB
    assert "wzmocnienie w środku" in msg


@pytest.mark.parametrize("wrap", [tuple, list, np.array], ids=["tuple", "list", "array"])
def test_lesson18_task2_accepts_any_pair_type(wrap):
    pan = _pan(GAMMA_45)
    lesson18.task2(lambda p: wrap([np.float64(v) for v in pan(p)]))


def test_lesson18_task2_hard_left_message_hides_the_values():
    msg = failure(lesson18.task2, lambda p: (0.5, 0.5))
    assert "tylko jeden kanał" in msg and "(1.0, 0.0)" not in msg


# --- failure messages do not reveal what the task asks for ---------------------
def test_lesson15_task1_message_hides_the_sample_count():
    want = np.log(0.1) / np.log(np.exp(-1000 / (10 * 44100)))
    msg = failure(lesson15.task1, 2 * want)
    assert "za dużo" in msg
    assert all(abs(v - want) > 2 and abs(v - np.ceil(want)) > 0.5 for v in numbers_in(msg))


def test_lesson16_task1_message_hides_the_ratio():
    msg = failure(lesson16.task1, lambda fin, fout: (fout, fin))
    assert "(2, 3)" not in msg and "2/3" not in msg


def test_lesson16_task4_message_hides_the_error_level():
    msg = failure(lesson16.task4, 1e-3)
    assert "za duży" in msg
    assert "10⁻⁵" not in msg


def test_lesson16_task6_message_hides_the_length():
    msg = failure(lesson16.task6, 1000, 440.0, 1000)
    assert "za krótki" in msg and "2000" not in msg


def test_lesson13_task5_message_hides_the_notch_count():
    msg = failure(lesson13.task5, lambda fc, fs, K: [fc])
    assert "za mało" in msg and "oczekiwano" not in msg


def test_lesson19_task1_percent_hint_does_not_give_the_answer():
    msg = failure(lesson19.task1, {9: 9.0, 29: 9.0, 99: 9.0})
    assert "0,09" not in msg


def test_lesson11_task5_loop_message_gives_only_the_relative_error():
    n_formula = np.log(np.finfo(np.float32).tiny) / np.log(0.9999)
    msg = failure(lesson11.task5, n_formula, 2 * n_formula, 1e-40)
    assert "za dużo" in msg and "%" in msg
    assert all(abs(v - n_formula) > 1000 for v in numbers_in(msg))


def test_lesson16_task5_fraction_check_unchanged():
    lesson16.task5(Fraction(298, 199), 440 * 298 / 199)
