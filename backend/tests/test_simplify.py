import numpy as np
import pytest
from hypothesis import given, settings

from fluxion.ast import BinOp, Call, Neg, Num, Var
from fluxion.codegen import compile_expr
from fluxion.parser import parse
from fluxion.printers import to_text
from fluxion.symbolic import simplify
from strategies import expressions

X = Var("x")


def s(src):
    return to_text(simplify(parse(src)))


# ------------------------------------------------------------- identities

@pytest.mark.parametrize(
    "src, expected",
    [
        ("x + 0", "x"),
        ("0 + x", "x"),
        ("x - 0", "x"),
        ("0 - x", "-x"),
        ("x - x", "0"),
        ("x * 1", "x"),
        ("1 * x", "x"),
        ("x * 0", "0"),
        ("0 * x", "0"),
        ("x / 1", "x"),
        ("0 / x", "0"),
        ("x ^ 1", "x"),
        ("x ^ 0", "1"),
        ("1 ^ x", "1"),
        ("--x", "x"),
        ("-(-x)", "x"),
        ("-1 * x", "-x"),
        ("x * -1", "-x"),
    ],
)
def test_identities(src, expected):
    assert s(src) == expected


def test_negation_is_pulled_out_and_cancels():
    assert s("-x * -y") == "x*y"
    assert s("-x * y") == "-(x*y)"
    assert s("x + -y") == "x - y"
    assert s("x - -y") == "x + y"
    assert s("-x + y") == "y - x"
    assert s("x / -y") == "-(x/y)"


def test_neg_of_number_becomes_negative_number():
    assert simplify(Neg(Num(3.0))) == Num(-3.0)
    assert simplify(Neg(Num(0.0))) == Num(0.0)


# ---------------------------------------------------------- constant folding

@pytest.mark.parametrize(
    "src, expected",
    [
        ("2 + 3", "5"),
        ("2 * 3 + 4", "10"),
        ("10 / 4", "2.5"),
        ("2 ^ 10", "1024"),
        ("(1 + 2) * (3 + 4)", "21"),
        ("sqrt(16)", "4"),
        ("2 - 5", "-3"),
    ],
)
def test_constant_folding(src, expected):
    assert s(src) == expected


def test_folding_is_skipped_when_unsafe():
    assert simplify(parse("1 / 0")) == BinOp("/", Num(1.0), Num(0.0))
    assert simplify(parse("(0 - 8) ^ 0.5")) == BinOp("^", Num(-8.0), Num(0.5))
    assert simplify(parse("log(0)")) == Call("log", Num(0.0))
    assert simplify(parse("exp(1000)")) == Call("exp", Num(1000.0))
    assert simplify(parse("0 / 0")) == BinOp("/", Num(0.0), Num(0.0))


def test_variables_block_folding_but_not_cleanup():
    assert s("x * (2 + 3)") == "x*5"
    assert s("(x + 0) * (1 * y)") == "x*y"


# ------------------------------------------------------------- fixed point

def test_repeats_until_nothing_changes():
    assert s("((x * 1 + 0) * 1 - 0) ^ 1") == "x"
    assert s("(((x + 0) * 1) + (0 * y)) * 1") == "x"


def test_simplify_is_idempotent_on_examples():
    for src in ["x*1 + 0", "-(-(x*y)) - 0", "sin(2*0 + x)^1"]:
        once = simplify(parse(src))
        assert simplify(once) == once


# -------------------------------------------------------- properties

X_POINTS = np.array([0.3, 1.0, 2.5])
Y_POINTS = np.array([0.7, 1.5, 3.0])


@settings(max_examples=300, deadline=None)
@given(expressions)
def test_simplify_is_idempotent(expr):
    once = simplify(expr)
    assert simplify(once) == once


@settings(max_examples=300, deadline=None)
@given(expressions)
def test_simplify_does_not_change_the_value(expr):
    original = compile_expr(expr, ["x", "y"])
    simplified = compile_expr(simplify(expr), ["x", "y"])

    with np.errstate(all="ignore"):
        a = np.broadcast_to(original(X_POINTS, Y_POINTS), X_POINTS.shape)
        b = np.broadcast_to(simplified(X_POINTS, Y_POINTS), X_POINTS.shape)

    # Where the original is a finite number, the simplified one must agree.
    # (x*0 -> 0 is allowed to "repair" a NaN, so NaN points are not compared.)
    ok = np.isfinite(a)
    np.testing.assert_allclose(b[ok], a[ok], rtol=1e-6, atol=1e-9)
