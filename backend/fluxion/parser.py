"""Pratt parser for expressions, plus a statement parser for whole files.

Expressions use a Pratt (top-down operator precedence) loop. Statements
(param, domain, init, bc, run and equations) are parsed by small
recursive-descent methods that call the expression parser for the pieces.
"""
from __future__ import annotations

import re

from .ast import (
    BcDecl,
    BinOp,
    Call,
    DomainDecl,
    Equation,
    Expr,
    InitDecl,
    Neg,
    Num,
    ParamDecl,
    Program,
    RunDecl,
    Var,
)
from .lexer import Token, Tokentype, tokenize


class ParseError(Exception):
    def __init__(self, line, col, msg):
        self.line = line
        self.col = col
        self.msg = msg
        super().__init__(f"Line {line}, column {col}: {msg}")


# Binding powers: (left, right) for every infix operator. A bigger number binds
# tighter. Left-associative operators have right = left + 1, so an operator of
# the same level to the right does NOT get absorbed: a - b - c = (a - b) - c.
# "^" is right-associative, so its right power is *lower* than its left power:
# an operator of the same level to the right IS absorbed: 2^3^2 = 2^(3^2).
INFIX_BP = {
    Tokentype.PLUS: (10, 11),
    Tokentype.MINUS: (10, 11),
    Tokentype.STAR: (20, 21),
    Tokentype.SLASH: (20, 21),
    Tokentype.CARET: (31, 30),
}

# Unary minus sits between "*" and "^": -x^2 = -(x^2), but -x*y = (-x)*y.
PREFIX_MINUS_BP = 25

BC_KINDS = ("periodic", "dirichlet", "neumann")


def describe(tok: Token) -> str:
    """How a token is named inside an error message."""
    if tok.type == Tokentype.EOF:
        return "the end of the input"
    if tok.type == Tokentype.NEWLINE:
        return "the end of the line"
    return f"`{tok.text}`"


class Parser:
    def __init__(self, tokens: list[Token]):
        if not tokens or tokens[-1].type != Tokentype.EOF:
            raise ValueError("token list must end with an EOF token")
        self.tokens = tokens
        self.pos = 0

    # ---- token helpers -------------------------------------------------
    def peek(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.type != Tokentype.EOF:  # never move past EOF
            self.pos += 1
        return tok

    def expect(self, kind: Tokentype, msg: str) -> Token:
        tok = self.peek()
        if tok.type != kind:
            raise ParseError(tok.line, tok.col, msg)
        return self.advance()

    def expect_word(self, word: str, msg: str) -> Token:
        """Expect an identifier with exactly this text (n, dt, t, periodic, ...)."""
        tok = self.peek()
        if tok.type != Tokentype.IDENT or tok.text != word:
            raise ParseError(tok.line, tok.col, msg)
        return self.advance()

    # ---- expressions: the Pratt loop ------------------------------------
    def parse_expression(self, min_bp: int = 0) -> Expr:
        left = self.parse_prefix()

        while True:
            op = self.peek()
            powers = INFIX_BP.get(op.type)
            if powers is None:  # not an infix operator: expression is over
                break
            left_bp, right_bp = powers
            if left_bp < min_bp:  # operator binds too loosely for this context
                break
            self.advance()
            right = self.parse_expression(right_bp)
            left = BinOp(op.text, left, right)

        return left

    def parse_prefix(self) -> Expr:
        """Parse whatever can START an expression."""
        tok = self.advance()

        if tok.type == Tokentype.NUMBER:
            return Num(float(tok.text))

        if tok.type == Tokentype.IDENT:
            if self.peek().type == Tokentype.LPAREN:
                return self.parse_call(tok)
            return Var(tok.text, tok.line, tok.col)

        if tok.type == Tokentype.MINUS:
            return Neg(self.parse_expression(PREFIX_MINUS_BP))

        if tok.type == Tokentype.LPAREN:
            inner = self.parse_expression(0)
            self.expect(Tokentype.RPAREN, "expected `)` after expression")
            return inner

        raise ParseError(
            tok.line, tok.col, f"expected an expression, found {describe(tok)}"
        )

    def parse_call(self, name_tok: Token) -> Expr:
        self.advance()  # the "("
        arg = self.parse_expression(0)
        if self.peek().type == Tokentype.COMMA:
            comma = self.peek()
            raise ParseError(
                comma.line,
                comma.col,
                f"`{name_tok.text}` takes exactly one argument",
            )
        self.expect(
            Tokentype.RPAREN, f"expected `)` after the argument of `{name_tok.text}`"
        )
        return Call(name_tok.text, arg, name_tok.line, name_tok.col)

    # ---- statements -------------------------------------------------------
    def parse_program(self) -> Program:
        statements = []
        while True:
            tok = self.peek()
            if tok.type == Tokentype.EOF:
                break
            if tok.type == Tokentype.NEWLINE:
                self.advance()
                continue
            statements.append(self.parse_statement())
        return Program(tuple(statements))

    def parse_statement(self):
        tok = self.peek()
        handlers = {
            Tokentype.PARAM: self.parse_param,
            Tokentype.DOMAIN: self.parse_domain,
            Tokentype.INIT: self.parse_init,
            Tokentype.BC: self.parse_bc,
            Tokentype.RUN: self.parse_run,
            Tokentype.IDENT: self.parse_equation,
        }
        handler = handlers.get(tok.type)
        if handler is None:
            raise ParseError(
                tok.line,
                tok.col,
                f"expected a statement (param, domain, init, bc, run or an equation), "
                f"found {describe(tok)}",
            )
        stmt = handler()

        end = self.peek()
        if end.type == Tokentype.NEWLINE:
            self.advance()
        elif end.type != Tokentype.EOF:
            raise ParseError(
                end.line, end.col, f"unexpected {describe(end)} after the statement"
            )
        return stmt

    def parse_range(self) -> tuple[Expr, Expr]:
        """[lo, hi]"""
        self.expect(Tokentype.LBRACKET, "expected `[`")
        lo = self.parse_expression()
        self.expect(Tokentype.COMMA, "expected `,` between the two bounds")
        hi = self.parse_expression()
        self.expect(Tokentype.RBRACKET, "expected `]` after the upper bound")
        return lo, hi

    def parse_param(self) -> ParamDecl:
        kw = self.advance()
        name = self.expect(Tokentype.IDENT, "expected a parameter name after `param`")
        self.expect(Tokentype.EQUALS, "expected `=` after the parameter name")
        default = self.parse_expression()
        lo = hi = None
        if self.peek().type == Tokentype.IN:
            self.advance()
            lo, hi = self.parse_range()
        return ParamDecl(name.text, default, lo, hi, kw.line, kw.col)

    def parse_domain(self) -> DomainDecl:
        kw = self.advance()
        axis = self.expect(
            Tokentype.IDENT, "expected an axis name (x or y) after `domain`"
        )
        self.expect(Tokentype.IN, "expected `in` after the axis name")
        lo, hi = self.parse_range()
        self.expect_word("n", "expected `n = <number of grid points>` after the range")
        self.expect(Tokentype.EQUALS, "expected `=` after `n`")
        count = self.expect(Tokentype.NUMBER, "expected the number of grid points")
        if not count.text.isdigit():
            raise ParseError(
                count.line, count.col, "the number of grid points must be a whole number"
            )
        return DomainDecl(axis.text, lo, hi, int(count.text), kw.line, kw.col)

    def parse_init(self) -> InitDecl:
        kw = self.advance()
        name = self.expect(Tokentype.IDENT, "expected a variable name after `init`")
        order = 0
        while self.peek().type == Tokentype.PRIME:
            self.advance()
            order += 1
        self.expect(Tokentype.EQUALS, "expected `=` after the variable name")
        value = self.parse_expression()
        return InitDecl(name.text, order, value, kw.line, kw.col)

    def parse_bc(self) -> BcDecl:
        kw = self.advance()
        name = self.expect(Tokentype.IDENT, "expected a variable name after `bc`")
        kind_tok = self.peek()
        if kind_tok.type != Tokentype.IDENT or kind_tok.text not in BC_KINDS:
            raise ParseError(
                kind_tok.line,
                kind_tok.col,
                "expected `periodic`, `dirichlet(...)` or `neumann(...)`",
            )
        self.advance()
        value = None
        if kind_tok.text != "periodic":
            self.expect(Tokentype.LPAREN, f"expected `(` after `{kind_tok.text}`")
            value = self.parse_expression()
            self.expect(Tokentype.RPAREN, f"expected `)` after the `{kind_tok.text}` value")
        return BcDecl(name.text, kind_tok.text, value, kw.line, kw.col)

    def parse_run(self) -> RunDecl:
        kw = self.advance()
        self.expect_word(
            "t", "expected `t` after `run`, as in `run t in [0, 10] dt = 0.01`"
        )
        self.expect(Tokentype.IN, "expected `in` after `t`")
        t0, t1 = self.parse_range()
        self.expect_word("dt", "expected `dt = <time step>` after the time range")
        self.expect(Tokentype.EQUALS, "expected `=` after `dt`")
        dt = self.parse_expression()
        return RunDecl(t0, t1, dt, kw.line, kw.col)

    def parse_equation(self) -> Equation:
        name = self.advance()  # an IDENT
        primes = 0
        while self.peek().type == Tokentype.PRIME:
            self.advance()
            primes += 1

        if primes:
            var, order = name.text, primes
        else:
            m = re.fullmatch(r"(.+)_(tt|t)", name.text)
            if m is None:
                raise ParseError(
                    name.line,
                    name.col,
                    f"expected a time derivative on the left of `=`, "
                    f"such as `{name.text}'` or `{name.text}_t`",
                )
            var, order = m.group(1), len(m.group(2))

        if order > 2:
            raise ParseError(
                name.line, name.col, "only first and second time derivatives are supported"
            )
        self.expect(Tokentype.EQUALS, "expected `=` after the left-hand side")
        rhs = self.parse_expression()
        return Equation(var, order, rhs, name.line, name.col)


def parse_expr(tokens: list[Token]) -> Expr:
    """Parse a token list that holds exactly one expression."""
    parser = Parser(tokens)
    expr = parser.parse_expression()
    tok = parser.peek()
    if tok.type not in (Tokentype.NEWLINE, Tokentype.EOF):
        raise ParseError(
            tok.line, tok.col, f"unexpected {describe(tok)} after expression"
        )
    return expr


def parse(source: str) -> Expr:
    """Convenience: lex and parse a source string holding one expression."""
    return parse_expr(tokenize(source))


def parse_program(source: str) -> Program:
    """Lex and parse a whole Fluxion file into a list of statements."""
    return Parser(tokenize(source)).parse_program()
