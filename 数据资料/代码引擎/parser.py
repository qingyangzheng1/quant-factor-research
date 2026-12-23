"""DSL 递归下降解析器：因子表达式字符串 → AST.

支持语法：
  expr      = func_call | number | field
  func_call = NAME '(' arg (',' arg)* ')'
  arg       = expr
  field     = NAME (字母/数字/下划线)
  number    = 整数或浮点数
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ASTNode:
    pass


@dataclass
class FuncCall(ASTNode):
    name: str
    args: list[ASTNode] = field(default_factory=list)


@dataclass
class FieldRef(ASTNode):
    name: str


@dataclass
class NumberLit(ASTNode):
    value: float


_TOKEN_PATTERN = re.compile(
    r"""
    (?P<NAME>[A-Za-z_][A-Za-z0-9_]*)  |
    (?P<NUMBER>-?\d+(?:\.\d+)?)        |
    (?P<LPAREN>\()                     |
    (?P<RPAREN>\))                     |
    (?P<COMMA>,)                       |
    (?P<WS>\s+)
    """,
    re.VERBOSE,
)


@dataclass
class Token:
    kind: str
    value: str


def tokenize(expression: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    while pos < len(expression):
        m = _TOKEN_PATTERN.match(expression, pos)
        if m is None:
            raise SyntaxError(
                f"Unexpected character at position {pos}: {expression[pos]!r}"
            )
        pos = m.end()
        kind = m.lastgroup
        if kind == "WS":
            continue
        tokens.append(Token(kind=kind, value=m.group()))  # type: ignore[arg-type]
    return tokens


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def consume(self, expected_kind: str | None = None) -> Token:
        tok = self.peek()
        if tok is None:
            raise SyntaxError("Unexpected end of expression")
        if expected_kind and tok.kind != expected_kind:
            raise SyntaxError(
                f"Expected {expected_kind}, got {tok.kind} ({tok.value!r})"
            )
        self.pos += 1
        return tok

    def parse(self) -> ASTNode:
        node = self._parse_expr()
        if self.pos < len(self.tokens):
            raise SyntaxError(
                f"Unexpected token after expression: {self.tokens[self.pos].value!r}"
            )
        return node

    def _parse_expr(self) -> ASTNode:
        tok = self.peek()
        if tok is None:
            raise SyntaxError("Unexpected end of expression")

        if tok.kind == "NUMBER":
            self.consume()
            return NumberLit(value=float(tok.value))

        if tok.kind == "NAME":
            if self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1].kind == "LPAREN":
                return self._parse_func_call()
            self.consume()
            return FieldRef(name=tok.value)

        raise SyntaxError(f"Unexpected token: {tok.kind} ({tok.value!r})")

    def _parse_func_call(self) -> FuncCall:
        name_tok = self.consume("NAME")
        self.consume("LPAREN")
        args: list[ASTNode] = []
        if self.peek() and self.peek().kind != "RPAREN":  # type: ignore[union-attr]
            args.append(self._parse_expr())
            while self.peek() and self.peek().kind == "COMMA":  # type: ignore[union-attr]
                self.consume("COMMA")
                args.append(self._parse_expr())
        self.consume("RPAREN")
        return FuncCall(name=name_tok.value, args=args)


def parse_expression(expression: str) -> ASTNode:
    tokens = tokenize(expression)
    if not tokens:
        raise SyntaxError("Empty expression")
    return Parser(tokens).parse()
