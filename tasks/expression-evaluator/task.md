# Arithmetic expression evaluator

Create `calc.py` in /workspace with a function `evaluate(expression: str)` that computes the value of
an arithmetic expression given as a string.

Supported syntax:

- Numbers: integers (`42`) and decimals (`3.14`, `.5`).
- Binary operators `+`, `-`, `*`, `/` (true division) and `**` (power).
- Unary `+` and `-`, which can be repeated (`--3`).
- Parentheses, nested at least 100 levels deep.
- Spaces anywhere between tokens. Expressions can be long (thousands of tokens).

The semantics are exactly Python's for the same expression: the same precedence and associativity
(`**` is right-associative and binds tighter than a unary minus on its left, so `-2 ** 2 == -4` and
`2 ** -1 == 0.5`), and the same result type and value (`7 / 2 == 3.5`, `4 / 2 == 2.0`, `2 * 3 == 6`).

Errors:

- Raise `ValueError` for anything that is not a valid expression under these rules: empty input,
  unbalanced parentheses, a missing operand, two numbers in a row, or any other character or operator
  (such as `//`, `%` or names).
- Division by zero raises `ZeroDivisionError`, as it does in Python.

Do not use `eval`, `exec`, `compile` or the `ast` module.

The tests are in `tests/`. Grading also runs hidden tests that follow this specification.
