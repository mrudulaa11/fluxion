"""AST node types for Fluxion: expressions and statements.

Every node is a *frozen* dataclass: once built it can never change. That makes
nodes safe to share between passes (diff, simplify, codegen) and gives us
structural equality for free: BinOp("+", Num(1), Var("x")) == BinOp("+", Num(1),
Var("x")) is True, which is exactly what the tests rely on.

Source positions (line, col) are stored on the nodes that can be the subject of
an error message, but they are excluded from equality and hashing
(compare=False), so Var("x", 3, 7) == Var("x").

Convention: the parser never produces a negative Num. "-3" is Neg(Num(3)).
(Later passes such as constant folding may create negative Nums; the printers
handle that case.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union


# ------------------------------------------------------------- expressions

@dataclass(frozen=True)
class Num:
    value: float


@dataclass(frozen=True)
class Var:
    name: str
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


@dataclass(frozen=True)
class BinOp:
    op: str  # one of "+", "-", "*", "/", "^"
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Neg:
    operand: Expr


@dataclass(frozen=True)
class Call:
    fn: str
    arg: Expr
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


@dataclass(frozen=True)
class Deriv:
    """A spatial derivative such as u_xx or u_xy (created by the semantic pass).

    `orders` is a tuple of (axis, order) pairs sorted by axis letter, e.g.
    u_xx -> Deriv("u", (("x", 2),)) and u_xy -> Deriv("u", (("x", 1), ("y", 1))).
    A tuple (not a dict) so that the node stays hashable.
    """

    var: str
    orders: tuple
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


def make_deriv(var: str, orders: dict, line: int = 0, col: int = 0) -> Deriv:
    return Deriv(var, tuple(sorted(orders.items())), line, col)


Expr = Union[Num, Var, BinOp, Neg, Call, Deriv]


# -------------------------------------------------------------- statements

@dataclass(frozen=True)
class ParamDecl:
    """param NAME = expr [in [lo, hi]]"""
    name: str
    default: Expr
    lo: Optional[Expr] = None
    hi: Optional[Expr] = None
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


@dataclass(frozen=True)
class DomainDecl:
    """domain AXIS in [lo, hi] n = N"""
    axis: str
    lo: Expr
    hi: Expr
    n: int
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


@dataclass(frozen=True)
class Equation:
    """x' = rhs, x'' = rhs, u_t = rhs or u_tt = rhs  (order is 1 or 2)"""
    var: str
    order: int
    rhs: Expr
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


@dataclass(frozen=True)
class InitDecl:
    """init NAME = expr, or init NAME' = expr (order = number of primes)"""
    var: str
    order: int
    value: Expr
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


@dataclass(frozen=True)
class BcDecl:
    """bc NAME periodic | dirichlet(expr) | neumann(expr)"""
    var: str
    kind: str
    value: Optional[Expr] = None
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


@dataclass(frozen=True)
class RunDecl:
    """run t in [t0, t1] dt = dt"""
    t0: Expr
    t1: Expr
    dt: Expr
    line: int = field(default=0, compare=False)
    col: int = field(default=0, compare=False)


Statement = Union[ParamDecl, DomainDecl, Equation, InitDecl, BcDecl, RunDecl]


@dataclass(frozen=True)
class Program:
    statements: tuple
