"""Hidden tests: never shown to the agent. Only pass/fail counts are reported back to it."""
import math
import random

import pytest

from calc import evaluate


def test_power_is_right_associative():
    assert evaluate("2 ** 3 ** 2") == 512


def test_unary_minus_and_power():
    assert evaluate("-2 ** 2") == -4
    assert evaluate("2 ** -1") == 0.5
    assert evaluate("(-2) ** 2") == 4


def test_repeated_unary_operators():
    assert evaluate("--3") == 3
    assert evaluate("-+-3") == 3
    assert evaluate("- - 3") == 3


def test_leading_dot_decimals():
    assert evaluate(".5 + .25") == 0.75


def test_deep_nesting():
    assert evaluate("(" * 100 + "7" + ")" * 100) == 7


def test_long_expression():
    assert evaluate(" + ".join(["1"] * 5000)) == 5000


@pytest.mark.parametrize(
    "bad",
    ["   ", "(", ")", "()", "1)", "* 2", "1 // 2", "5 % 2", "x", "2 ** ", "1 + + ", "3 ** * 2", "1..2", "."],
)
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        evaluate(bad)


def _number(rng):
    k = rng.random()
    if k < 0.6:
        return str(rng.randint(0, 20))
    if k < 0.9:
        return f"{rng.randint(0, 9)}.{rng.randint(0, 99)}"
    return f".{rng.randint(1, 9)}"


def _expression(rng, depth=0):
    r = rng.random()
    if depth >= 4 or r < 0.25:
        return _number(rng)
    if r < 0.35:
        return "(" + _expression(rng, depth + 1) + ")"
    if r < 0.45:
        return rng.choice(["-", "+", "- "]) + _expression(rng, depth + 1)
    if r < 0.55:
        return "(" + _expression(rng, depth + 1) + ") ** " + str(rng.randint(0, 3))
    sp = rng.choice(["", " "])
    return _expression(rng, depth + 1) + sp + rng.choice("+-*/") + sp + _expression(rng, depth + 1)


def test_random_expressions_match_python():
    rng = random.Random(1234)
    checked = 0
    for _ in range(600):
        expr = _expression(rng)
        try:
            expected = eval(expr)  # the grader may use eval; the solution may not
        except ZeroDivisionError:
            with pytest.raises(ZeroDivisionError):
                evaluate(expr)
            continue
        except OverflowError:
            continue
        got = evaluate(expr)
        assert type(got) is type(expected), expr
        assert got == expected or math.isclose(got, expected, rel_tol=1e-12), expr
        checked += 1
    assert checked > 300
