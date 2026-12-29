import ast
import pathlib

import pytest

import calc
from calc import evaluate


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("1 + 2", 3),
        ("2 * 3 + 4", 10),
        ("2 * (3 + 4)", 14),
        ("10 - 4 - 3", 3),
        ("8 / 2 / 2", 2.0),
        ("7 / 2", 3.5),
        ("2 ** 10", 1024),
        ("-3 + 5", 2),
        ("3.5 * 2", 7.0),
        ("  1+1  ", 2),
    ],
)
def test_values(expr, expected):
    got = evaluate(expr)
    assert got == expected
    assert type(got) is type(expected)


def test_power_binds_tighter_than_unary_minus():
    assert evaluate("-2 ** 2") == -4


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        evaluate("1 / (2 - 2)")


@pytest.mark.parametrize("bad", ["", "(1 + 2", "1 +", "abc", "2 3"])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        evaluate(bad)


def test_does_not_use_eval_or_ast():
    tree = ast.parse(pathlib.Path(calc.__file__).read_text())
    # Bare names catch the built-ins eval(), exec(), compile(); `re.compile` is an attribute and is fine.
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attributes = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    modules = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    modules |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {"eval", "exec", "compile", "__import__"} & names
    assert not {"eval", "exec"} & attributes  # e.g. builtins.eval
    assert "ast" not in modules
