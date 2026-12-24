"""Symbolic differentiation: expression tree in, expression tree out.

diff(expr, var) applies the textbook rules node by node:

    d(c)        = 0                       d(x)   = 1  (0 for any other name)
    d(u + v)    = du + dv                 d(u - v) = du - dv
    d(u * v)    = du*v + u*dv             (product rule)
    d(u / v)    = (du*v - u*dv) / v^2     (quotient rule)
    d(u ^ c)    = c * u^(c-1) * du        (c does not depend on var)
    d(a ^ v)    = a^v * ln(a) * dv        (a does not depend on var)
    d(u ^ v)    = u^v * (dv*ln(u) + v*du/u)   (general case)
    d(f(u))     = f'(u) * du              (chain rule)

The raw result is correct but cluttered (lots of "*1" and "+0"). Use
derivative(expr, var) to get the simplified version.
"""
from __future__ import annotations

from ..ast import BinOp, Call, Deriv, Expr, Neg, Num, Var
from .simplify import simplify


class DiffError(Exception):
    pass


def depends_on(expr: Expr, var: str) -> bool:
    """Does the expression contain the variable `var` anywhere?"""
    if isinstance(expr, Num):
        return False
    if isinstance(expr, Var):
        return expr.name == var
    if isinstance(expr, Deriv):
        return expr.var == var
    if isinstance(expr, Neg):
        return depends_on(expr.operand, var)
    if isinstance(expr, Call):
        return depends_on(expr.arg, var)
    if isinstance(expr, BinOp):
        return depends_on(expr.left, var) or depends_on(expr.right, var)
    raise TypeError(f"not an expression node: {expr!r}")


# small constructors, so the rules below read like the maths
def _add(a: Expr, b: Expr) -> Expr:
    return BinOp("+", a, b)


def _sub(a: Expr, b: Expr) -> Expr:
    return BinOp("-", a, b)


def _mul(a: Expr, b: Expr) -> Expr:
    return BinOp("*", a, b)


def _div(a: Expr, b: Expr) -> Expr:
    return BinOp("/", a, b)


def _pow(a: Expr, b: Expr) -> Expr:
    return BinOp("^", a, b)


def _outer_derivative(e: Call) -> Expr:
    """f'(u) for e = f(u), written in terms of u (and e itself where handy)."""
    u = e.arg
    if e.fn == "sin":
        return Call("cos", u)
    if e.fn == "cos":
        return Neg(Call("sin", u))
    if e.fn == "tan":
        return _div(Num(1.0), _pow(Call("cos", u), Num(2.0)))
    if e.fn == "exp":
        return e
    if e.fn == "log":
        return _div(Num(1.0), u)
    if e.fn == "sqrt":
        return _div(Num(1.0), _mul(Num(2.0), e))
    if e.fn == "tanh":
        return _sub(Num(1.0), _pow(e, Num(2.0)))
    if e.fn == "abs":  # d|u| = (u/|u|) du, undefined at u = 0
        return _div(u, e)
    raise DiffError(f"cannot differentiate the function `{e.fn}`")


def diff(expr: Expr, var: str) -> Expr:
    """Raw (unsimplified) derivative of expr with respect to the name `var`."""
    if isinstance(expr, Num):
        return Num(0.0)

    if isinstance(expr, Var):
        return Num(1.0) if expr.name == var else Num(0.0)

    if isinstance(expr, Deriv):
        raise DiffError(f"cannot differentiate the spatial derivative `{expr.var}_...` yet")

    if isinstance(expr, Neg):
        return Neg(diff(expr.operand, var))

    if isinstance(expr, Call):
        return _mul(_outer_derivative(expr), diff(expr.arg, var))  # chain rule

    if isinstance(expr, BinOp):
        u, v = expr.left, expr.right

        if expr.op == "+":
            return _add(diff(u, var), diff(v, var))
        if expr.op == "-":
            return _sub(diff(u, var), diff(v, var))
        if expr.op == "*":
            return _add(_mul(diff(u, var), v), _mul(u, diff(v, var)))
        if expr.op == "/":
            numerator = _sub(_mul(diff(u, var), v), _mul(u, diff(v, var)))
            return _div(numerator, _pow(v, Num(2.0)))
        if expr.op == "^":
            if not depends_on(v, var):  # u^c
                return _mul(_mul(v, _pow(u, _sub(v, Num(1.0)))), diff(u, var))
            if not depends_on(u, var):  # a^v
                return _mul(_mul(expr, Call("log", u)), diff(v, var))
            # general case: u^v = e^(v ln u)
            inner = _add(_mul(diff(v, var), Call("log", u)), _div(_mul(v, diff(u, var)), u))
            return _mul(expr, inner)

        raise DiffError(f"unknown operator {expr.op!r}")

    raise TypeError(f"not an expression node: {expr!r}")


def derivative(expr: Expr, var: str) -> Expr:
    """diff() followed by simplify(): the one you usually want."""
    return simplify(diff(expr, var))
