"""Pratt parser (top-down operator precedence) for Fluxion expressions.

Day 2 scope: expressions only. The statement-level parser (param, domain, init,
bc, run, equations) is added on Day 4 and will reuse the Parser class below.
"""
from __future__ import annotations

from .ast import BinOp, Call, Expr, Neg, Num, Var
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

    # ---- the Pratt loop ------------------------------------------------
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
            return Var(tok.text)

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
        return Call(name_tok.text, arg)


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
    """Convenience: lex and parse a source string."""
    return parse_expr(tokenize(source))