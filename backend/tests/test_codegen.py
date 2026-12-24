import numpy as np
import pytest
from hypothesis import given, settings

from fluxion.ast import BinOp, Call, Neg, Num, Var
from fluxion.codegen import CodegenError, compile_expr, to_source
from fluxion.parser import parse
from strategies import evaluate, expressions


# ------------------------------------------------------------ basic usage

def test_compiles_the_example_from_the_plan():
    f = compile_expr(parse("sin(x)^2 + y"), ["x", "y"])

    assert f(0.5, 2.0) == pytest.approx(np.sin(0.5) ** 2 + 2.0)

    x = np.linspace(0, 3, 50)
    y = np.linspace(1, 2, 50)
    np.testing.assert_allclose(f(x, y), np.sin(x) ** 2 + y)


def test_argument_order_follows_the_variables_list():
    expr = parse("x - y")
    assert compile_expr(expr, ["x", "y"])(5.0, 2.0) == 3.0
    assert compile_expr(expr, ["y", "x"])(5.0, 2.0) == -3.0


def test_every_operator_and_function():
    cases = {
        "x + y": lambda x, y: x + y,
        "x - y": lambda x, y: x - y,
        "x * y": lambda x, y: x * y,
        "x / y": lambda x, y: x / y,
        "x ^ y": lambda x, y: x**y,
        "-x": lambda x, y: -x,
        "sin(x)": lambda x, y: np.sin(x),
        "cos(x)": lambda x, y: np.cos(x),
        "tan(x)": lambda x, y: np.tan(x),
        "exp(x)": lambda x, y: np.exp(x),
        "log(x)": lambda x, y: np.log(x),
        "sqrt(x)": lambda x, y: np.sqrt(x),
        "tanh(x)": lambda x, y: np.tanh(x),
        "abs(x - y)": lambda x, y: np.abs(x - y),
    }
    x, y = np.array([0.5, 1.5, 2.5]), np.array([1.0, 2.0, 0.5])
    for src, reference in cases.items():
        f = compile_expr(parse(src), ["x", "y"])
        np.testing.assert_allclose(f(x, y), reference(x, y), err_msg=src)


def test_constants_pi_and_e():
    f = compile_expr(parse("sin(pi / 2) + e"), [])
    assert f() == pytest.approx(1.0 + np.e)


def test_a_variable_named_pi_overrides_the_constant():
    f = compile_expr(parse("pi * 2"), ["pi"])
    assert f(10.0) == 20.0


def test_step_function():
    f = compile_expr(Call("step", Var("x")), ["x"])
    np.testing.assert_array_equal(f(np.array([-1.0, 0.0, 2.0])), [0.0, 1.0, 1.0])


def test_numbers_are_emitted_with_repr():
    source = to_source(parse("0.1 + 1e-9"), [])
    assert "0.1" in source and "1e-09" in source


# ------------------------------------------------------------ vectorization

def test_works_on_scalars_1d_and_2d_grids():
    f = compile_expr(parse("sin(x) * cos(y) + x"), ["x", "y"])

    assert np.ndim(f(0.5, 0.25)) == 0

    x = np.linspace(0, 1, 64)
    assert f(x, 0.25).shape == (64,)

    X, Y = np.meshgrid(np.linspace(0, 1, 32), np.linspace(0, 2, 16))
    out = f(X, Y)
    assert out.shape == (16, 32)
    np.testing.assert_allclose(out, np.sin(X) * np.cos(Y) + X)


def test_broadcasting_a_column_against_a_row():
    f = compile_expr(parse("x * y"), ["x", "y"])
    out = f(np.arange(3.0).reshape(3, 1), np.arange(4.0).reshape(1, 4))
    assert out.shape == (3, 4)


def test_integer_inputs_are_converted_to_float():
    f = compile_expr(parse("x / 2"), ["x"])
    assert f(np.array([1, 2, 3])).tolist() == [0.5, 1.0, 1.5]
    assert f(3) == 1.5


def test_constant_expression_returns_a_scalar():
    assert compile_expr(Num(2.5), [])() == 2.5
    assert compile_expr(parse("3 * 4"), ["x"])(np.zeros(5)) == 12.0


def test_does_not_modify_its_inputs():
    x = np.array([1.0, 2.0, 3.0])
    before = x.copy()
    compile_expr(parse("-x * 2 + x ^ 2"), ["x"])(x)
    np.testing.assert_array_equal(x, before)


# --------------------------------------------------------- numeric edge cases

def test_division_by_zero_gives_inf_not_an_exception():
    f = compile_expr(parse("1 / x"), ["x"])
    with np.errstate(divide="ignore"):
        assert f(0.0) == np.inf


def test_negative_base_with_fractional_exponent_is_nan_not_complex():
    f = compile_expr(parse("x ^ 0.5"), ["x"])
    with np.errstate(invalid="ignore"):
        result = f(-4.0)
    assert np.isnan(result) and not np.iscomplexobj(result)


# ------------------------------------------------------------------ safety

def test_unknown_function_is_rejected():
    with pytest.raises(CodegenError, match="unknown function `foo`"):
        compile_expr(parse("foo(x)"), ["x"])


def test_init_only_and_unexpanded_functions():
    with pytest.raises(CodegenError):
        compile_expr(parse("lap(x)"), ["x"])  # the semantic pass must expand lap


def test_dangerous_function_names_are_rejected():
    for name in ["__import__", "eval", "exec", "open", "np.sin"]:
        with pytest.raises(CodegenError):
            compile_expr(Call(name, Var("x")), ["x"])


def test_unknown_variable_is_rejected():
    with pytest.raises(CodegenError, match="unknown name `z`"):
        compile_expr(parse("x + z"), ["x"])


def test_duplicate_variables_are_rejected():
    with pytest.raises(CodegenError):
        compile_expr(parse("x"), ["x", "x"])


def test_non_finite_numbers_are_rejected():
    for bad in [float("inf"), float("nan")]:
        with pytest.raises(CodegenError):
            compile_expr(Num(bad), [])


def test_hostile_variable_names_never_reach_the_source():
    evil = '__import__("os").system("echo pwned")'
    f = compile_expr(Var(evil), [evil])
    assert f(7.0) == 7.0
    assert "pwned" not in f.source and "__import__" not in f.source


def test_variable_names_that_are_python_keywords_work():
    f = compile_expr(parse("lambda + print"), ["lambda", "print"])
    assert f(1.0, 2.0) == 3.0


def test_generated_code_has_no_builtins():
    f = compile_expr(parse("x + 1"), ["x"])
    assert f.__globals__["__builtins__"] == {}


# ------------------------------------------------- against a reference interpreter

X_POINTS = np.array([0.3, 1.0, 2.5])
Y_POINTS = np.array([0.7, 1.5, 3.0])


@settings(max_examples=500, deadline=None)
@given(expressions)
def test_compiled_code_matches_the_tree_walking_interpreter(expr):
    f = compile_expr(expr, ["x", "y"])
    with np.errstate(all="ignore"):
        got = f(X_POINTS, Y_POINTS)
        want = evaluate(expr, {"x": X_POINTS, "y": Y_POINTS})
    np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)
