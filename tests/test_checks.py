"""Lesson checks (dspbook.notebook.checks): messages and accepted answer types.

Fast tests, no kernel: the checks are called directly.
"""

import numpy as np
import pytest

from dspbook.dsp.quantization import theoretical_snr_db
from dspbook.notebook.checks import (
    CheckFailed, as_array, as_dict, as_tuple, close, is_true, number, lesson01, lesson02,
    lesson03, lesson04, lesson05, lesson09, lesson10,
)


def message(fn, *args) -> str:
    with pytest.raises(CheckFailed) as e:
        fn(*args)
    return str(e.value)


# --- close(): direction and size of the error, never the expected value -------

def test_close_says_too_much_with_relative_error_and_hides_the_answer():
    msg = message(close, 1, 0.52, 0.5, 0.005, "amplituda")
    assert "za dużo o ok. 4,0 %" in msg
    assert "± 1,0 %" in msg
    assert "0,5 " not in msg + " " and "oczekiwano" not in msg


def test_close_says_too_little():
    msg = message(close, 1, 300.0, 350, 0, "M")
    assert "za mało" in msg and "14 %" in msg and "350" not in msg
    assert "wynik ma być dokładny" in msg


def test_close_uses_absolute_error_for_decibels():
    want = theoretical_snr_db(24) - 30
    msg = message(close, 4, 100.0, want, 0.05, "snr_24", "dB")
    assert "za mało o ok. 16 dB" in msg
    assert "116" not in msg


def test_close_uses_absolute_error_when_the_answer_is_zero():
    msg = message(close, 1, 0.003, 0.0, 0.001, "blad")
    assert "za dużo o ok. 0,0030" in msg and "%" not in msg


def test_close_passes_within_tolerance():
    close(1, 0.504, 0.5, 0.005, "amplituda")
    close(1, np.float32(0.5), 0.5, 0.0, "amplituda")


# --- number() -------------------------------------------------------------------

@pytest.mark.parametrize("value", [1, 2.5, np.float32(2.5), np.int64(3), np.array(4.0)])
def test_number_accepts_real_numbers(value):
    assert number(1, value, "x") == float(value)


@pytest.mark.parametrize("value, words", [
    (np.complex128(1 + 2j), "zespolon"),
    (1 + 0j, "zespolon"),
    ("5", "napisem"),
    (True, "logiczn"),
    (np.True_, "logiczn"),
    ([1.0, 2.0], "jedną liczbą"),
    (np.ones(3), "kształcie"),
    (float("nan"), "skończoną"),
    (None, "brak wyniku"),
    (..., "brak wyniku"),
])
def test_number_rejects_with_a_polish_message(value, words):
    assert words in message(number, 1, value, "x")


# --- shapes of answers ----------------------------------------------------------

def test_as_dict_as_array_as_tuple():
    assert as_dict(1, {"a": 1}, "d") == {"a": 1}
    assert "słownikiem" in message(as_dict, 1, [1, 2], "d")
    assert list(as_array(1, (1, 2, 3), "a")) == [1, 2, 3]
    assert "jedną wartością" in message(as_array, 1, 3.0, "a")
    assert "2 elementów" in message(as_array, 1, [1, 2, 3], "a", 2)
    assert "jednowymiarowe" in message(as_array, 1, np.ones((2, 2)), "a")
    assert as_tuple(1, [1, 2], "p", 2, "parą") == (1, 2)
    assert "parą (L, R)" in message(as_tuple, 1, 0.5, "p", 2, "parą (L, R)")
    assert "3 elementów" in message(as_tuple, 1, (1, 2, 3), "p", 2, "parą")


def test_is_true_takes_numpy_booleans_only():
    assert is_true(True) and is_true(np.True_)
    assert not is_true(np.False_) and not is_true(1) and not is_true("True")


# --- lessons 1-10: answers of another type, alternative methods ------------------

def test_lesson01_task6_accepts_numpy_bool():
    lesson01.task6((np.arange(4) == np.arange(4)).all(), 32767)


def test_lesson01_wrong_types_get_messages():
    assert "jedną wartością" in message(lesson01.task4, 220.0, 1 / 6)
    assert "słownikiem" in message(lesson01.task5, [1, 2], {})


def test_lesson03_wrong_types_get_messages():
    good = {"mediana": (False, True), "n*x": (True, False), "x[-n]": (True, False)}
    lesson03_props = dict(good, mediana=True)
    assert "parą" in message(lesson03.task1, lesson03_props)
    convolve = lambda x, h: np.convolve(x, h)                       # noqa: E731
    assert "jedną wartością" in message(lesson03.task2, convolve, 4.0)
    lesson03.task1(good)
    lesson03.task2(convolve, [1, 1, 1, -3])


def test_lesson04_parseval_accepts_a_grid_with_the_end_point():
    from dspbook.dsp.response import dtft

    rng = np.random.default_rng(4)
    x = rng.standard_normal(50)
    f = np.linspace(0, 48000, 10000)                                # endpoint=True
    e = np.mean(np.abs(dtft(x, f, 48000)) ** 2)
    lesson04.task4(0.0, np.sum(x**2), e)


@pytest.mark.parametrize("fn, args, secret", [
    (lesson02.task4, (100.0,), "116"),
    (lesson09.task1, (lambda a, df, fs: (100, 5.65),), "350"),
    (lesson05.task1, ([0, 1, 0, 1],), "2"),
    (lesson10.task2, (lambda f0, fs, q: ([1, 2, 1], [1, 0, 0]),), "0,00"),
])
def test_failures_do_not_reveal_the_answer(fn, args, secret):
    msg = message(fn, *args)
    assert "oczekiwano" not in msg
    if secret == "116":
        assert "116" not in msg
    elif secret == "350":
        assert "350" not in msg
    elif secret == "2":
        assert "[0, 2" not in msg.replace(".", "").replace("+0j", "")
    else:
        assert "oczekiwano b" not in msg


def test_lesson03_task3_does_not_reveal_a():
    msg = message(lesson03.task3, 0.99, 100)
    assert "0,9979" not in msg and "za mało" in msg
