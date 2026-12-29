"""Recursive-descent evaluator with Python's precedence rules.

expr  := term (('+' | '-') term)*
term  := unary (('*' | '/') unary)*
unary := ('+' | '-')* power
power := atom ('**' unary)?
atom  := NUMBER | '(' expr ')'
"""
import re

_TOKEN = re.compile(r"\s*(?:(\d+\.\d*|\.\d+|\d+)|(\*\*|[-+*/()]))")
_END = (None, None)


def _tokenize(text):
    text = text.rstrip()
    tokens, pos = [], 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"unexpected input at position {pos}: {text[pos:pos + 10]!r}")
        number, op = m.groups()
        if number is not None:
            tokens.append(("num", float(number) if "." in number else int(number)))
        else:
            tokens.append(("op", op))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else _END

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expr(self):
        value = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            rhs = self.term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def term(self):
        value = self.unary()
        while self.peek() in (("op", "*"), ("op", "/")):
            op = self.take()[1]
            rhs = self.unary()
            value = value * rhs if op == "*" else value / rhs
        return value

    def unary(self):
        signs = []
        while self.peek() in (("op", "+"), ("op", "-")):
            signs.append(self.take()[1])
        value = self.power()
        for sign in reversed(signs):
            value = -value if sign == "-" else +value
        return value

    def power(self):
        base = self.atom()
        if self.peek() == ("op", "**"):
            self.take()
            return base ** self.unary()
        return base

    def atom(self):
        kind, value = self.take()
        if kind == "num":
            return value
        if (kind, value) == ("op", "("):
            inner = self.expr()
            if self.take() != ("op", ")"):
                raise ValueError("missing closing parenthesis")
            return inner
        raise ValueError(f"unexpected token {value!r}")


def evaluate(expression):
    tokens = _tokenize(expression)
    if not tokens:
        raise ValueError("empty expression")
    parser = _Parser(tokens)
    value = parser.expr()
    if parser.i != len(tokens):
        raise ValueError("unexpected token after the end of the expression")
    return value
