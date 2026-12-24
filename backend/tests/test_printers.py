import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fluxion.ast import BinOp, Call, Neg, Num, Var
from fluxion.lexer import tokenize
from fluxion.parser import parse, parse_expr
from fluxion.printers import to_latex, to_text


# ------------------------------------------------------------------ to_text

@pytest.mark.parametrize(
    "src, expected",
    [
        ("1+2*3", "1 + 2*3"),
        ("(1+2)*3", "(1 + 2)*3"),
        ("a-b-c", "a - b - c"),
        ("a-(b-c)", "a - (b - c)"),
        ("a+(b+c)", "a + (b + c)"),
        ("a/b/c", "a/b/c"),
        ("a/(b*c)", "a/(b*c)"),
        ("2^3^2", "2^3^2"),
        ("(2^3)^2", "(2^3)^2"),
        ("-x^2", "-x^2"),
        ("(-x)^2", "(-x)^2"),
        ("2^(-x)", "2^(-x)"),
        ("2^-x", "2^(-x)"),
        ("-(a+b)", "-(a + b)"),
        ("-(-x)", "-(-x)"),
        ("a - -b", "a - -b"),
        ("-x*y", "-x*y"),
        ("sin(x+1)", "sin(x + 1)"),
        ("sin(cos(x))^2", "sin(cos(x))^2"),
        ("alpha * u_xx", "alpha*u_xx"),
    ],
)
def test_to_text_minimal_parentheses(src, expected):
    assert to_text(parse(src)) == expected


@pytest.mark.parametrize(
    "src, expected",
    [("3", "3"), ("3.0", "3"), ("0.5", "0.5"), (".5", "0.5"), ("1e-3", "0.001"),
     ("2.5E+4", "25000"), ("1e-5", "1e-05"), ("1e20", "1e+20")],
)
def test_number_formatting(src, expected):
    assert to_text(parse(src)) == expected


def test_negative_num_is_printed_like_a_negation():
    # Later passes (constant folding) may build Num(-2). The printer must
    # still produce text that means the same thing.
    assert to_text(Num(-2.0)) == "-2"
    assert to_text(BinOp("^", Num(-2.0), Num(2.0))) == "(-2)^2"
    assert to_text(BinOp("-", Var("a"), Num(-2.0))) == "a - -2"


# ------------------------------------------------- round trip (Hypothesis)

NAMES = ["x", "y", "z", "t", "u", "u_xx", "alpha", "pi", "e", "y1"]
FUNCS = ["sin", "cos", "tan", "exp", "log", "sqrt", "tanh", "abs", "step"]

# Non-negative finite floats only: the parser never produces a negative Num
# (it produces Neg(Num(..))), so Num(-1.0) cannot come back from parsing.
numbers = st.floats(
    min_value=0.0, allow_nan=False, allow_infinity=False
).map(lambda v: Num(abs(v)))
variables = st.sampled_from(NAMES).map(Var)
leaves = st.one_of(numbers, variables)

expressions = st.recursive(
    leaves,
    lambda children: st.one_of(
        st.builds(Neg, children),
        st.builds(BinOp, st.sampled_from(["+", "-", "*", "/", "^"]), children, children),
        st.builds(Call, st.sampled_from(FUNCS), children),
    ),
    max_leaves=12,
)


@settings(max_examples=500, deadline=None)
@given(expressions)
def test_parse_of_to_text_is_identity(expr):
    assert parse_expr(tokenize(to_text(expr))) == expr


@settings(max_examples=200, deadline=None)
@given(expressions)
def test_printing_twice_gives_the_same_text(expr):
    once = to_text(expr)
    assert to_text(parse(once)) == once


# ----------------------------------------------------------------- to_latex

@pytest.mark.parametrize(
    "src, expected",
    [
        ("a/b", r"\frac{a}{b}"),
        ("x^2", r"x^{2}"),
        ("x^(a+b)", r"x^{a + b}"),
        ("sqrt(x)", r"\sqrt{x}"),
        ("pi", r"\pi"),
        ("alpha*u_xx", r"\alpha \cdot u_{xx}"),
        ("2*x", r"2 \cdot x"),
        ("(a+b)*c", r"\left(a + b\right) \cdot c"),
        ("a-(b-c)", r"a - \left(b - c\right)"),
        ("1/(1+x)", r"\frac{1}{1 + x}"),
        ("-x^2", r"-x^{2}"),
        ("(-x)^2", r"\left(-x\right)^{2}"),
        ("sin(x)^2", r"\left(\sin\left(x\right)\right)^{2}"),
        ("exp(-x)", r"\exp\left(-x\right)"),
        ("log(x)", r"\ln\left(x\right)"),
        ("abs(x)", r"\left|x\right|"),
        ("y1", r"y_{1}"),
        ("1e-5", r"1\times 10^{-5}"),
        ("hello", r"\mathrm{hello}"),
        ("foo(x)", r"\mathrm{foo}\left(x\right)"),
    ],
)
def test_to_latex(src, expected):
    assert to_latex(parse(src)) == expected
