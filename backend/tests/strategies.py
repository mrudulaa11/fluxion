"""Shared helpers for the Day 3 tests: random ASTs and a reference interpreter."""
import numpy as np
from hypothesis import strategies as st

from fluxion.ast import BinOp, Call, Neg, Num, Var

FUNCS = ["sin", "cos", "tan", "exp", "log", "sqrt", "tanh", "abs"]

numbers = st.floats(min_value=0.0, max_value=100.0, allow_nan=False).map(lambda v: Num(abs(v)))
variables = st.sampled_from(["x", "y"]).map(Var)

expressions = st.recursive(
    st.one_of(numbers, variables),
    lambda children: st.one_of(
        st.builds(Neg, children),
        st.builds(BinOp, st.sampled_from(["+", "-", "*", "/", "^"]), children, children),
        st.builds(Call, st.sampled_from(FUNCS), children),
    ),
    max_leaves=12,
)

_NP_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log,
    "sqrt": np.sqrt, "tanh": np.tanh, "abs": np.abs,
    "step": lambda a: np.where(a >= 0, 1.0, 0.0),
}


def evaluate(e, env):
    """A plain tree-walking interpreter. Slow, simple, and obviously right:
    the reference that the generated code is compared against."""
    if isinstance(e, Num):
        return np.float64(e.value)
    if isinstance(e, Var):
        return env[e.name]
    if isinstance(e, Neg):
        return -evaluate(e.operand, env)
    if isinstance(e, Call):
        return _NP_FUNCS[e.fn](evaluate(e.arg, env))
    left, right = evaluate(e.left, env), evaluate(e.right, env)
    if e.op == "+":
        return left + right
    if e.op == "-":
        return left - right
    if e.op == "*":
        return left * right
    if e.op == "/":
        return left / right
    return np.power(left, right)
