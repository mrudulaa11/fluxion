import random

import numpy as np
import pytest
import sympy

from fluxion.ast import BinOp, Call, Neg, Num, Var
from fluxion.codegen import compile_expr
from fluxion.parser import parse
from fluxion.printers import to_text
from fluxion.symbolic import DiffError, depends_on, derivative, diff


def d(src, var="x"):
    return to_text(derivative(parse(src), var))


# ------------------------------------------------------------ depends_on

def test_depends_on():
    assert depends_on(parse("x + 1"), "x")
    assert depends_on(parse("sin(y*x)"), "x")
    assert not depends_on(parse("y + 1"), "x")
    assert not depends_on(parse("alpha * 2"), "x")


# ---------------------------------------------------- worked examples (by hand)

def test_constants_and_variables():
    assert d("5") == "0"
    assert d("x") == "1"
    assert d("y") == "0"
    assert d("pi") == "0"


def test_sum_difference_and_constant_multiple():
    assert d("x + y") == "1"
    assert d("x - y") == "1"
    assert d("3*x") == "3"
    assert d("x^2 + y", "y") == "1"


def test_product_rule():
    assert d("x*y", "x") == "y"
    assert d("x*y", "y") == "x"


def test_power_rule_constant_exponent():
    assert d("x^2") == "2*x"
    assert d("x^3") == "3*x^2"
    assert d("-x^2") == "-(2*x)"


def test_quotient_rule():
    assert d("1/x") == "-1/x^2"
    assert d("x/y", "y") == "-(x/y^2)"


def test_chain_rule():
    assert d("sin(x)") == "cos(x)"
    assert d("cos(x)") == "-sin(x)"
    assert d("sin(x^2)") == "cos(x^2)*(2*x)"
    assert d("exp(2*x)") == "exp(2*x)*2"
    assert d("log(x)") == "1/x"
    assert d("sqrt(x)") == "1/(2*sqrt(x))"
    assert d("tanh(x)") == "1 - tanh(x)^2"
    assert d("tan(x)") == "1/cos(x)^2"


def test_exponential_with_constant_base_and_general_power():
    assert d("2^x") == "2^x*0.6931471805599453"  # log(2) is folded
    assert d("x^x") == "x^x*(log(x) + x/x)"  # correct, just not simplified


def test_raw_diff_is_correct_but_cluttered():
    raw = diff(parse("x^2"), "x")
    assert raw != derivative(parse("x^2"), "x")
    assert to_text(derivative(raw, "x")) == "2"  # (it can be differentiated again)


def test_second_derivative():
    assert to_text(derivative(derivative(parse("x^3"), "x"), "x")) == "3*(2*x)"


# ------------------------------------------------------------------ errors

def test_unsupported_functions():
    with pytest.raises(DiffError, match="step"):
        diff(parse("step(x)"), "x")
    with pytest.raises(DiffError, match="foo"):
        diff(parse("foo(x)"), "x")


# ---------------------------------- random expressions against two oracles

POINTS = {"x": np.array([0.6, 0.9, 1.4, 1.9]), "y": np.array([0.7, 1.1, 1.6, 2.2])}
FUNCS = ["sin", "cos", "tan", "exp", "log", "sqrt", "tanh", "abs"]
CONSTS = [1.0, 2.0, 3.0, 0.5, 1.5, 2.5, 4.0]
EXPONENTS = [2.0, 3.0, 0.5, -1.0, 1.5, 2.5, -2.0]


def random_expr(rng, depth):
    if depth == 0 or rng.random() < 0.25:
        r = rng.random()
        if r < 0.4:
            return Var("x")
        if r < 0.65:
            return Var("y")
        return Num(rng.choice(CONSTS))
    r = rng.random()
    if r < 0.45:
        return BinOp(rng.choice("+-*/"), random_expr(rng, depth - 1), random_expr(rng, depth - 1))
    if r < 0.60:
        exponent = Num(rng.choice(EXPONENTS)) if rng.random() < 0.6 else random_expr(rng, depth - 1)
        return BinOp("^", random_expr(rng, depth - 1), exponent)
    if r < 0.70:
        return Neg(random_expr(rng, depth - 1))
    return Call(rng.choice(FUNCS), random_expr(rng, depth - 1))


def usable(*arrays, limit=1e4):
    return all(np.all(np.isfinite(a)) and np.all(np.abs(a) < limit) for a in arrays)


def collect(n, seed, build):
    """Draw random expressions until `n` of them give a usable test case."""
    rng = random.Random(seed)
    cases = []
    tries = 0
    while len(cases) < n:
        tries += 1
        assert tries < 50 * n, "could not generate enough usable expressions"
        e = random_expr(rng, 3)
        with np.errstate(all="ignore"):
            case = build(e)
        if case is not None:
            cases.append(case)
    return cases


def to_sympy(e, symbols):
    if isinstance(e, Num):
        return sympy.Float(e.value)
    if isinstance(e, Var):
        return symbols[e.name]
    if isinstance(e, Neg):
        return -to_sympy(e.operand, symbols)
    if isinstance(e, Call):
        fn = {"sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan, "exp": sympy.exp,
              "log": sympy.log, "sqrt": sympy.sqrt, "tanh": sympy.tanh, "abs": sympy.Abs}[e.fn]
        return fn(to_sympy(e.arg, symbols))
    a, b = to_sympy(e.left, symbols), to_sympy(e.right, symbols)
    return {"+": a + b, "-": a - b, "*": a * b, "/": a / b, "^": sympy.Pow(a, b)}[e.op]


def test_diff_matches_sympy_on_200_random_expressions():
    symbols = {n: sympy.Symbol(n, real=True) for n in "xy"}
    args = [POINTS["x"], POINTS["y"]]

    def build(e):
        f = compile_expr(e, ["x", "y"])(*args)
        if not usable(np.broadcast_to(f, args[0].shape)):
            return None
        out = []
        for var in "xy":
            ours = compile_expr(derivative(e, var), ["x", "y"])(*args)
            try:
                sym = sympy.diff(to_sympy(e, symbols), symbols[var])
                theirs = sympy.lambdify([symbols["x"], symbols["y"]], sym, "numpy")(*args)
            except Exception:
                return None
            ours, theirs = np.broadcast_to(ours, args[0].shape), np.broadcast_to(theirs, args[0].shape)
            if not usable(ours, theirs) or np.iscomplexobj(theirs):
                return None
            out.append((var, ours, theirs))
        return e, out

    for e, out in collect(200, seed=2024, build=build):
        for var, ours, theirs in out:
            np.testing.assert_allclose(
                ours, theirs, rtol=1e-7, atol=1e-9,
                err_msg=f"d/d{var} of {to_text(e)}",
            )


def test_diff_matches_central_differences_on_200_random_expressions():
    h = 1e-5
    args = [POINTS["x"], POINTS["y"]]

    def build(e):
        f = compile_expr(e, ["x", "y"])
        out = []
        for i, var in enumerate("xy"):
            ours = compile_expr(derivative(e, var), ["x", "y"])(*args)
            plus = [a + h if j == i else a for j, a in enumerate(args)]
            minus = [a - h if j == i else a for j, a in enumerate(args)]
            numeric = (f(*plus) - f(*minus)) / (2 * h)
            shape = args[0].shape
            ours, numeric = np.broadcast_to(ours, shape), np.broadcast_to(numeric, shape)
            if not usable(ours, numeric, np.broadcast_to(f(*args), shape), limit=1e3):
                return None
            out.append((var, ours, numeric))
        return e, out

    for e, out in collect(200, seed=7, build=build):
        for var, ours, numeric in out:
            np.testing.assert_allclose(
                ours, numeric, rtol=1e-4, atol=1e-5,
                err_msg=f"d/d{var} of {to_text(e)}",
            )
