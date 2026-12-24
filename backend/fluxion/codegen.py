"""Compile an AST into a fast, vectorized NumPy function.

    f = compile_expr(parse("sin(x)^2 + y"), ["x", "y"])
    f(0.5, 2.0)                       # scalars work
    f(np.linspace(0, 1, 100), 2.0)    # so do whole grids

Instead of walking the tree on every call, we walk it ONCE, write out Python
source such as

    def _f(_a0, _a1):
        _a0 = np.asarray(_a0, dtype=np.float64)
        _a1 = np.asarray(_a1, dtype=np.float64)
        return (np.power(np.sin(_a0), np.float64(2.0)) + _a1)

and exec it. After that every call is plain NumPy with no per-node dispatch.

Number literals are written as np.float64(...) rather than bare floats: Python
floats raise ZeroDivisionError on 1.0/0.0, NumPy scalars give inf/nan like
everything else in the generated code.

Safety: the generated source is built ONLY from (a) a fixed whitelist of
function names, (b) numbers printed with repr(float), and (c) argument names
we invent ourselves (_a0, _a1, ...). User-chosen variable names and function
names never appear in the source text.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from .ast import BinOp, Call, Deriv, Expr, Neg, Num, Var


class CodegenError(Exception):
    pass


# Fluxion function name -> NumPy expression template ({0} is the argument).
FUNCTIONS = {
    "sin": "np.sin({0})",
    "cos": "np.cos({0})",
    "tan": "np.tan({0})",
    "exp": "np.exp({0})",
    "log": "np.log({0})",
    "sqrt": "np.sqrt({0})",
    "tanh": "np.tanh({0})",
    "abs": "np.abs({0})",
    "step": "np.where({0} >= 0, 1.0, 0.0)",  # init-only
}

# Names that mean a constant unless the caller passes a variable of that name.
CONSTANTS = {"pi": "np.pi", "e": "np.e"}


def _gen(e: Expr, argnames: dict) -> str:
    if isinstance(e, Num):
        value = float(e.value)
        if not math.isfinite(value):
            raise CodegenError(f"cannot compile the non-finite number {value}")
        return f"np.float64({value!r})"

    if isinstance(e, Var):
        if e.name in argnames:
            return argnames[e.name]
        if e.name in CONSTANTS:
            return CONSTANTS[e.name]
        raise CodegenError(f"unknown name `{e.name}`")

    if isinstance(e, Deriv):
        raise CodegenError("spatial derivatives must be discretized before code generation")

    if isinstance(e, Neg):
        return f"(-{_gen(e.operand, argnames)})"

    if isinstance(e, Call):
        template = FUNCTIONS.get(e.fn)
        if template is None:
            raise CodegenError(f"unknown function `{e.fn}`")
        return template.format(_gen(e.arg, argnames))

    if isinstance(e, BinOp):
        left = _gen(e.left, argnames)
        right = _gen(e.right, argnames)
        if e.op == "^":
            # np.power, not **: Python's float ** can return a complex number
            return f"np.power({left}, {right})"
        if e.op in ("+", "-", "*", "/"):
            return f"({left} {e.op} {right})"
        raise CodegenError(f"unknown operator {e.op!r}")

    raise CodegenError(f"not an expression node: {e!r}")


def to_source(expr: Expr, variables: Sequence[str]) -> str:
    """The Python source that compile_expr would exec (handy for debugging)."""
    variables = list(variables)
    if len(set(variables)) != len(variables):
        raise CodegenError("duplicate variable names")
    argnames = {name: f"_a{i}" for i, name in enumerate(variables)}
    body = _gen(expr, argnames)

    params = ", ".join(argnames[v] for v in variables)
    lines = [f"def _f({params}):"]
    for v in variables:
        a = argnames[v]
        lines.append(f"    {a} = np.asarray({a}, dtype=np.float64)")
    lines.append(f"    return {body}")
    return "\n".join(lines)


def compile_expr(expr: Expr, variables: Sequence[str]) -> Callable:
    """Return f(*values) where values follow the order of `variables`.

    Scalars and NumPy arrays (any shape, with broadcasting) both work. An
    expression with no variable in it returns a plain scalar; the caller can
    broadcast it. Division by zero gives inf/nan (NumPy warns) instead of
    raising, and a negative base with a fractional exponent gives nan.
    """
    source = to_source(expr, variables)
    namespace = {"np": np, "__builtins__": {}}
    exec(compile(source, "<fluxion-codegen>", "exec"), namespace)
    f = namespace["_f"]
    f.source = source
    return f
