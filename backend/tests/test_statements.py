import pytest

from fluxion.ast import (
    BcDecl, BinOp, DomainDecl, Equation, InitDecl, Neg, Num, ParamDecl, RunDecl, Var,
)
from fluxion.parser import ParseError, parse_program


def only(src):
    program = parse_program(src)
    assert len(program.statements) == 1
    return program.statements[0]


def num(v):
    return Num(float(v))


# ---------------------------------------------------------------- each statement

def test_param_with_and_without_a_range():
    assert only("param sigma = 10") == ParamDecl("sigma", num(10))
    assert only("param alpha = 0.1 in [0.01, 1]") == ParamDecl(
        "alpha", num(0.1), num(0.01), num(1)
    )
    assert only("param beta = 8/3") == ParamDecl("beta", BinOp("/", num(8), num(3)))


def test_domain():
    assert only("domain x in [0, 1] n = 200") == DomainDecl("x", num(0), num(1), 200)


def test_domain_bounds_may_be_expressions():
    stmt = only("domain x in [0, 2*pi] n = 64")
    assert stmt.hi == BinOp("*", num(2), Var("pi"))


def test_equations_of_every_form():
    assert only("x' = -x") == Equation("x", 1, Neg(Var("x")))
    assert only("x'' = -x") == Equation("x", 2, Neg(Var("x")))
    assert only("u_t = u_xx") == Equation("u", 1, Var("u_xx"))
    assert only("u_tt = u_xx") == Equation("u", 2, Var("u_xx"))


def test_init_forms():
    assert only("init x = 1") == InitDecl("x", 0, num(1))
    assert only("init x' = 0") == InitDecl("x", 1, num(0))
    assert only("init u_t = 0") == InitDecl("u_t", 0, num(0))  # the semantic pass decides


def test_bc_forms():
    assert only("bc u periodic") == BcDecl("u", "periodic")
    assert only("bc u dirichlet(0)") == BcDecl("u", "dirichlet", num(0))
    assert only("bc u neumann(-1)") == BcDecl("u", "neumann", Neg(num(1)))


def test_run():
    assert only("run t in [0, 40] dt = 0.005") == RunDecl(num(0), num(40), num(0.005))


# --------------------------------------------------------------- whole files

LORENZ = """
# Lorenz
param sigma = 10 in [0, 30]

x' = sigma*(y - x)   # a trailing comment
init x = 1

run t in [0, 40] dt = 0.005
"""


def test_a_whole_file_with_comments_and_blank_lines():
    program = parse_program(LORENZ)
    kinds = [type(s).__name__ for s in program.statements]
    assert kinds == ["ParamDecl", "Equation", "InitDecl", "RunDecl"]


def test_statement_positions_are_recorded():
    program = parse_program(LORENZ)
    assert [(s.line, s.col) for s in program.statements] == [(3, 1), (5, 1), (6, 1), (8, 1)]


def test_names_in_expressions_carry_positions_but_compare_equal():
    eq = only("x' = sigma*(y - x)")
    sigma = eq.rhs.left
    assert (sigma.line, sigma.col) == (1, 6)
    assert sigma == Var("sigma")


def test_t_n_dt_can_be_ordinary_names():
    assert only("x' = sin(t) + n*dt") == Equation(
        "x", 1, BinOp("+", parse_call_sin_t(), BinOp("*", Var("n"), Var("dt")))
    )


def parse_call_sin_t():
    from fluxion.ast import Call
    return Call("sin", Var("t"))


def test_empty_program():
    assert parse_program("").statements == ()
    assert parse_program("\n# nothing\n\n").statements == ()


# -------------------------------------------------------------------- errors

@pytest.mark.parametrize(
    "src, line, col, fragment",
    [
        ("param = 3", 1, 7, "expected a parameter name"),
        ("param a 3", 1, 9, "expected `=`"),
        ("param a = 1 in [0 1]", 1, 19, "expected `,`"),
        ("x = 3", 1, 1, "expected a time derivative on the left of `=`, such as `x'` or `x_t`"),
        ("x''' = 1", 1, 1, "only first and second time derivatives"),
        ("x' 3", 1, 4, "expected `=`"),
        ("domain x in [0, 1] m = 10", 1, 20, "expected `n = "),
        ("domain x in [0, 1] n = 2.5", 1, 24, "whole number"),
        ("domain x [0, 1] n = 10", 1, 10, "expected `in`"),
        ("bc u fancy", 1, 6, "expected `periodic`"),
        ("bc u dirichlet 0", 1, 16, "expected `(`"),
        ("bc u dirichlet(0", 1, 17, "expected `)`"),
        ("run x in [0,1] dt = 1", 1, 5, "expected `t` after `run`"),
        ("run t in [0, 1] step = 1", 1, 17, "expected `dt = "),
        ("x' = 1 2", 1, 8, "unexpected `2` after the statement"),
        ("5 = x", 1, 1, "expected a statement"),
        ("init = 3", 1, 6, "expected a variable name after `init`"),
        ("x' = (1 + 2", 1, 12, "expected `)`"),
    ],
)
def test_statement_errors(src, line, col, fragment):
    with pytest.raises(ParseError) as exc:
        parse_program(src)
    assert (exc.value.line, exc.value.col) == (line, col)
    assert fragment in exc.value.msg


def test_error_on_a_later_line():
    with pytest.raises(ParseError) as exc:
        parse_program("x' = -x\ninit x = \n")
    assert (exc.value.line, exc.value.col) == (2, 10)
