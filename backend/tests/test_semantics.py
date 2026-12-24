from pathlib import Path

import pytest

from fluxion.ast import BinOp, Call, Deriv, Neg, Num, Var
from fluxion.printers import to_text
from fluxion.semantics import BC, SemanticError, analyze_source

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def num(v):
    return Num(float(v))


def rhs_text(problem):
    return {name: to_text(expr) for name, expr in problem.rhs.items()}


def error(src):
    with pytest.raises(SemanticError) as exc:
        analyze_source(src)
    return exc.value


# ------------------------------------------------------------------ ODEs

LORENZ = """
param sigma = 10 in [0, 30]
param rho = 28
param beta = 8/3
x' = sigma*(y - x)
y' = x*(rho - z) - y
z' = x*y - beta*z
init x = 1
init y = 1
init z = 1
run t in [0, 40] dt = 0.005
"""


def test_lorenz_problem():
    p = analyze_source(LORENZ)
    assert p.kind == "ode"
    assert p.state_vars == ["x", "y", "z"]
    assert p.domain == ()
    assert p.linear is False
    assert rhs_text(p) == {
        "x": "sigma*(y - x)",
        "y": "x*(rho - z) - y",
        "z": "x*y - beta*z",
    }
    assert p.params["sigma"].default == 10 and p.params["sigma"].hi == 30
    assert p.params["beta"].default == pytest.approx(8 / 3)
    assert (p.run.t0, p.run.t1, p.run.dt) == (0, 40, 0.005)


def test_parameter_defaults_may_use_earlier_parameters_and_constants():
    p = analyze_source("param a = 2\nparam b = a*pi\nx' = b*x\ninit x = 1")
    assert p.params["b"].default == pytest.approx(2 * 3.141592653589793)


def test_run_is_optional():
    assert analyze_source("x' = -x\ninit x = 1").run is None


# --------------------------------------------------------- order reduction

def test_second_order_ode_becomes_a_first_order_system():
    p = analyze_source("x'' = -x\ninit x = 1\ninit x' = 0")
    assert p.state_vars == ["x", "x_t"]
    assert p.rhs["x"] == Var("x_t")
    assert p.rhs["x_t"] == Neg(Var("x"))
    assert p.init["x_t"] == num(0)
    assert p.second_order == ("x",)


def test_initial_velocity_can_also_be_written_x_t():
    p = analyze_source("x'' = -x\ninit x = 1\ninit x_t = 2")
    assert p.init["x_t"] == num(2)


def test_velocity_can_be_used_on_the_right_hand_side():
    p = analyze_source("param c = 0.1\nx'' = -x - c*x_t\ninit x = 1\ninit x' = 0")
    assert rhs_text(p)["x_t"] == "-x - c*x_t"


def test_two_second_order_variables_keep_their_order():
    p = analyze_source("a'' = -b\nb'' = -a\ninit a = 1\ninit a' = 0\ninit b = 0\ninit b' = 0")
    assert p.state_vars == ["a", "a_t", "b", "b_t"]


# ------------------------------------------------------------------ PDEs

HEAT = """
param alpha = 0.1
domain x in [0, 1] n = 200
u_t = alpha * u_xx
init u = sin(pi*x)
bc u dirichlet(0)
"""


def test_derivative_notation_becomes_a_deriv_node():
    p = analyze_source(HEAT)
    assert p.kind == "pde1d"
    assert p.rhs["u"] == BinOp("*", Var("alpha"), Deriv("u", (("x", 2),)))
    assert p.linear is True
    assert p.bcs == {"u": BC("dirichlet", 0.0)}
    ax = p.domain[0]
    assert (ax.name, ax.lo, ax.hi, ax.n) == ("x", 0.0, 1.0, 200)


def test_mixed_and_first_derivatives():
    src = "domain x in [0,1] n = 10\ndomain y in [0,1] n = 10\nu_t = u_xy + u_x\ninit u = 0\nbc u periodic"
    p = analyze_source(src)
    assert p.kind == "pde2d"
    assert p.rhs["u"] == BinOp(
        "+", Deriv("u", (("x", 1), ("y", 1))), Deriv("u", (("x", 1),))
    )


def test_lap_expands_to_second_derivatives():
    one_d = analyze_source("domain x in [0,1] n = 10\nu_t = lap(u)\ninit u = 0\nbc u periodic")
    assert one_d.rhs["u"] == Deriv("u", (("x", 2),))

    two_d = analyze_source(
        "domain x in [0,1] n = 10\ndomain y in [0,1] n = 10\nu_t = lap(u)\ninit u = 0\nbc u periodic"
    )
    assert two_d.rhs["u"] == BinOp("+", Deriv("u", (("x", 2),)), Deriv("u", (("y", 2),)))


def test_wave_equation_with_velocity_boundary_inheritance():
    p = analyze_source(
        "param c = 1\ndomain x in [0,1] n = 50\nu_tt = c^2*u_xx\n"
        "init u = 0\ninit u_t = 0\nbc u dirichlet(0)"
    )
    assert p.state_vars == ["u", "u_t"]
    assert p.rhs["u"] == Var("u_t")
    assert p.bcs["u_t"] == BC("dirichlet", 0.0)


def test_velocity_inherits_periodic_and_may_be_overridden():
    base = "domain x in [0,1] n = 50\nu_tt = u_xx\ninit u = 0\ninit u_t = 0\n"
    assert analyze_source(base + "bc u periodic").bcs["u_t"] == BC("periodic")
    assert analyze_source(base + "bc u neumann(1)\nbc u_t neumann(2)").bcs["u_t"] == BC("neumann", 2.0)


def test_domain_bounds_can_use_constants_and_parameters():
    p = analyze_source("param L = 3\ndomain x in [0, 2*pi*L] n = 8\nu_t = u_xx\ninit u = 0\nbc u periodic")
    assert p.domain[0].hi == pytest.approx(2 * 3.141592653589793 * 3)


def test_gray_scott_is_a_nonlinear_2d_system():
    p = analyze_source((EXAMPLES / "grayscott.fx").read_text())
    assert p.kind == "pde2d" and p.linear is False
    assert p.state_vars == ["u", "v"]
    assert isinstance(p.init["u"].right.left.left.left.right, Call)  # a step(...) call
    assert "noise" in to_text(p.init["v"])


# ------------------------------------------------------------------ linearity

@pytest.mark.parametrize(
    "rhs, linear",
    [
        ("-x", True), ("2*x + 1", True), ("x/2", True), ("sin(t)*x", True), ("x^1", True),
        ("x^2", False), ("sin(x)", False), ("1/x", False), ("x*x", False), ("2^x", False),
    ],
)
def test_linear_flag(rhs, linear):
    assert analyze_source(f"x' = {rhs}\ninit x = 1").linear is linear


# ------------------------------------------------------------------ examples

@pytest.mark.parametrize(
    "name, kind",
    [("lorenz", "ode"), ("decay", "ode"), ("oscillator", "ode"), ("lotka_volterra", "ode"),
     ("heat", "pde1d"), ("wave", "pde1d"), ("heat2d", "pde2d"), ("grayscott", "pde2d")],
)
def test_every_example_file_analyzes(name, kind):
    p = analyze_source((EXAMPLES / f"{name}.fx").read_text())
    assert p.kind == kind


# ------------------------------------------------------------------ errors

@pytest.mark.parametrize(
    "src, line, col, fragment",
    [
        # names
        ("x' = -xx\ninit x = 1", 1, 7, "undefined name `xx`. Did you mean `x`?"),
        ("x' = foo(x)\ninit x = 1", 1, 6, "unknown function `foo`"),
        ("x' = sine(x)\ninit x = 1", 1, 6, "Did you mean `sin`?"),
        ("param a = b\nx' = a\ninit x = 0", 1, 11, "undefined name `b`"),
        ("param a = t\nx' = a\ninit x = 0", 1, 11, "`t` (time) can only be used in equations"),
        ("x' = 1\ninit x = t", 2, 10, "`t` (time) can only be used in equations"),
        # equations
        ("x' = 1\nx' = 2\ninit x = 0", 2, 1, "`x` already has an equation (line 1)"),
        ("t' = 1\ninit t = 0", 1, 1, "`t` is reserved"),
        ("param a = 1", 1, 1, "there are no equations"),
        ("x'' = 1\nx_t' = 1\ninit x = 0\ninit x' = 0", 2, 1, "velocity of `x`"),
        # init
        ("x' = -x", 1, 1, "missing initial value: add `init x = <value>`"),
        ("x'' = -x\ninit x = 1", 1, 1, "missing initial velocity"),
        ("x' = -x\ninit q = 1\ninit x = 1", 2, 1, "unknown variable `q`"),
        ("x' = -x\ninit x' = 1\ninit x = 1", 2, 1, "first order"),
        ("x' = -x\ninit x = 1\ninit x = 2", 3, 1, "already has an `init`"),
        ("x' = -x\ny' = 1\ninit x = y\ninit y = 0", 3, 10, "the variable `y` cannot be used here"),
        ("x'' = 1\ninit x = 0\ninit x'' = 0", 3, 1, "only an initial value and an initial velocity"),
        # step / noise / lap / derivatives
        ("x' = step(x)\ninit x = 1", 1, 6, "`step` can only be used in `init`"),
        ("x' = noise\ninit x = 1", 1, 6, "`noise` can only be used in `init`"),
        ("u_t = lap(u)\ninit u = 1", 1, 7, "`lap` needs a `domain`"),
        ("domain x in [0,1] n = 5\nu_t = lap(u*2)\ninit u = 0\nbc u periodic", 2, 7, "`lap` takes a state variable"),
        ("u_t = u_xx\ninit u = 1", 1, 7, "no `domain x"),
        ("domain x in [0,1] n = 5\nu_t = u_yy\ninit u = 0\nbc u periodic", 2, 7, "no `domain y"),
        ("x' = x_t\ninit x = 1", 1, 6, "time derivatives belong on the left"),
        ("domain x in [0,1] n = 5\nu_t = u_xxxxx\ninit u = 0\nbc u periodic", 2, 7, "above order 4"),
        # domain
        ("domain z in [0,1] n = 5\nu_t = u\ninit u = 0\nbc u periodic", 1, 1, "must be `x` or `y`"),
        ("domain x in [0,1] n = 5\ndomain x in [0,1] n = 5\nu_t = u_xx\ninit u = 0\nbc u periodic", 2, 1, "declared twice"),
        ("domain y in [0,1] n = 5\nu_t = u_yy\ninit u = 0\nbc u periodic", 1, 1, "needs `domain x`"),
        ("domain x in [1,0] n = 5\nu_t = u_xx\ninit u = 0\nbc u periodic", 1, 1, "lo < hi"),
        ("domain x in [0,1] n = 2\nu_t = u_xx\ninit u = 0\nbc u periodic", 1, 1, "at least 3 grid points"),
        ("domain x in [0,1] n = 5\nx' = 1\ninit x = 0\nbc x periodic", 1, 1, "coordinate"),
        # bc
        ("x' = 1\ninit x = 0\nbc x periodic", 3, 1, "only makes sense with a `domain`"),
        ("domain x in [0,1] n = 5\nu_t = u_xx\ninit u = 0", 2, 1, "missing boundary condition"),
        ("domain x in [0,1] n = 5\nu_t = u_xx\ninit u = 0\nbc w periodic", 4, 1, "unknown variable `w`"),
        ("domain x in [0,1] n = 5\nu_t = u_xx\ninit u = 0\nbc u periodic\nbc u periodic", 5, 1, "already has a `bc`"),
        # parameters and run
        ("param a = 1\nparam a = 2\nx' = a\ninit x = 0", 2, 1, "declared twice"),
        ("param x = 1\nx' = 1\ninit x = 0", 1, 1, "already used as a variable"),
        ("param a = 5 in [0, 1]\nx' = a\ninit x = 0", 1, 1, "outside its range"),
        ("param a = 1 in [2, 1]\nx' = a\ninit x = 0", 1, 1, "lo < hi"),
        ("param a = 1/0\nx' = a\ninit x = 0", 1, 1, "not a finite number"),
        ("x' = 1\ninit x = 0\nrun t in [0, 1] dt = 0", 3, 1, "dt must be positive"),
        ("x' = 1\ninit x = 0\nrun t in [1, 1] dt = 0.1", 3, 1, "start < end"),
        ("x' = 1\ninit x = 0\nrun t in [0, 1] dt = 0.1\nrun t in [0, 2] dt = 0.1", 4, 1, "declared twice"),
    ],
)
def test_semantic_errors(src, line, col, fragment):
    err = error(src)
    assert (err.line, err.col) == (line, col)
    assert fragment in err.msg
