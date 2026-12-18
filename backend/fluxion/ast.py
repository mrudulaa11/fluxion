"""AST node types for Fluxion expressions.

Every node is a *frozen* dataclass: once built it can never change. That makes
nodes safe to share between passes (diff, simplify, codegen) and gives us
structural equality for free: BinOp("+", Num(1), Var("x")) == BinOp("+", Num(1),
Var("x")) is True, which is exactly what the tests rely on.

Convention: the parser never produces a negative Num. "-3" is Neg(Num(3)).
(Later passes such as constant folding may create negative Nums; the printers
handle that case.)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class Num:
    value: float


@dataclass(frozen=True)
class Var:
    name: str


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


Expr = Union[Num, Var, BinOp, Neg, Call]