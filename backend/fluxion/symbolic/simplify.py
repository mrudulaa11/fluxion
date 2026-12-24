"""Algebraic simplifier: constant folding plus a handful of identities.

It is deliberately small. It does NOT do real algebra (it will not turn
x/x into 1 or expand (x+1)*(x+2)). Its job is to clean up the clutter that
diff() leaves behind (multiplying by 1, adding 0, double negatives, ...).

How it works: one pass rewrites the tree bottom-up (children first, then the
node itself). simplify() repeats passes until the tree stops changing (a
"fixed point"). Because AST nodes are frozen dataclasses, "did it change?"
is just `new == old`.
"""
from __future__ import annotations

import math
from typing import Optional

from ..ast import BinOp, Call, Deriv, Expr, Neg, Num, Var

_FOLD_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "tanh": math.tanh,
    "abs": abs,
}


def _is_num(e: Expr, value: Optional[float] = None) -> bool:
    return isinstance(e, Num) and (value is None or e.value == value)


def _fold_binary(op: str, a: float, b: float) -> Optional[Num]:
    """Evaluate a binary operation on two numbers, or None if it isn't safe."""
    try:
        if op == "+":
            r = a + b
        elif op == "-":
            r = a - b
        elif op == "*":
            r = a * b
        elif op == "/":
            if b == 0:
                return None
            r = a / b
        elif op == "^":
            if a < 0 and not float(b).is_integer():
                return None  # would be complex
            r = a**b
        else:
            return None
    except (OverflowError, ZeroDivisionError):
        return None
    if isinstance(r, complex) or not math.isfinite(r):
        return None
    return Num(float(r))


def _fold_call(fn: str, a: float) -> Optional[Num]:
    func = _FOLD_FUNCS.get(fn)
    if func is None:
        return None
    try:
        r = func(a)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(r):
        return None
    return Num(float(r))


def _rewrite_neg(e: Neg) -> Expr:
    inner = e.operand
    if isinstance(inner, Num):
        return Num(-inner.value) if inner.value != 0 else Num(0.0)
    if isinstance(inner, Neg):  # --x -> x
        return inner.operand
    return e


def _rewrite_call(e: Call) -> Expr:
    if isinstance(e.arg, Num):
        folded = _fold_call(e.fn, e.arg.value)
        if folded is not None:
            return folded
    return e


def _rewrite_binop(e: BinOp) -> Expr:
    op, left, right = e.op, e.left, e.right

    # constant folding
    if isinstance(left, Num) and isinstance(right, Num):
        folded = _fold_binary(op, left.value, right.value)
        if folded is not None:
            return folded

    if op == "+":
        if _is_num(left, 0):  # 0 + x -> x
            return right
        if _is_num(right, 0):  # x + 0 -> x
            return left
        if isinstance(right, Neg):  # a + -b -> a - b
            return BinOp("-", left, right.operand)
        if isinstance(left, Neg):  # -a + b -> b - a
            return BinOp("-", right, left.operand)
        if isinstance(right, Num) and right.value < 0:  # a + -3 -> a - 3
            return BinOp("-", left, Num(-right.value))

    elif op == "-":
        if _is_num(right, 0):  # x - 0 -> x
            return left
        if _is_num(left, 0):  # 0 - x -> -x
            return Neg(right)
        if left == right:  # x - x -> 0
            return Num(0.0)
        if isinstance(right, Neg):  # a - -b -> a + b
            return BinOp("+", left, right.operand)
        if isinstance(left, Neg):  # -a - b -> -(a + b)
            return Neg(BinOp("+", left.operand, right))
        if isinstance(right, Num) and right.value < 0:  # a - -3 -> a + 3
            return BinOp("+", left, Num(-right.value))

    elif op == "*":
        if _is_num(left, 0) or _is_num(right, 0):  # x*0 -> 0
            return Num(0.0)
        if _is_num(left, 1):  # 1*x -> x
            return right
        if _is_num(right, 1):  # x*1 -> x
            return left
        if _is_num(left, -1):  # -1*x -> -x
            return Neg(right)
        if _is_num(right, -1):  # x*-1 -> -x
            return Neg(left)
        if isinstance(left, Neg) and isinstance(right, Neg):  # -a*-b -> a*b
            return BinOp("*", left.operand, right.operand)
        if isinstance(left, Neg):  # -a*b -> -(a*b)
            return Neg(BinOp("*", left.operand, right))
        if isinstance(right, Neg):  # a*-b -> -(a*b)
            return Neg(BinOp("*", left, right.operand))

    elif op == "/":
        if _is_num(right, 1):  # x/1 -> x
            return left
        if _is_num(left, 0) and not _is_num(right, 0):  # 0/x -> 0
            return Num(0.0)
        if _is_num(right, -1):  # x/-1 -> -x
            return Neg(left)
        if isinstance(left, Neg) and isinstance(right, Neg):
            return BinOp("/", left.operand, right.operand)
        if isinstance(left, Neg):  # -a/b -> -(a/b)
            return Neg(BinOp("/", left.operand, right))
        if isinstance(right, Neg):  # a/-b -> -(a/b)
            return Neg(BinOp("/", left, right.operand))

    elif op == "^":
        if _is_num(right, 1):  # x^1 -> x
            return left
        if _is_num(right, 0):  # x^0 -> 1
            return Num(1.0)
        if _is_num(left, 1):  # 1^x -> 1
            return Num(1.0)

    return e


def _pass(e: Expr) -> Expr:
    """One bottom-up rewriting pass."""
    if isinstance(e, (Num, Var, Deriv)):
        return e
    if isinstance(e, Neg):
        return _rewrite_neg(Neg(_pass(e.operand)))
    if isinstance(e, Call):
        return _rewrite_call(Call(e.fn, _pass(e.arg)))
    if isinstance(e, BinOp):
        return _rewrite_binop(BinOp(e.op, _pass(e.left), _pass(e.right)))
    raise TypeError(f"not an expression node: {e!r}")


def simplify(expr: Expr, max_passes: int = 100) -> Expr:
    """Rewrite until nothing changes (a fixed point)."""
    for _ in range(max_passes):
        new = _pass(expr)
        if new == expr:
            return new
        expr = new
    return expr
