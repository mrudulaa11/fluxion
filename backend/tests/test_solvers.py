import itertools
import math

import numpy as np
import pytest

from fluxion.ode import ODERhs, initial_state, simulate
from fluxion.semantics import analyze_source
from fluxion.solvers import METHODS, euler, rk4
from fluxion.solvers.base import integrate, step_count


def solve(src, method="rk4", dt=0.01, t1=1.0, params=None):
    """Run an ODE source to t1 and return (t, y) at the end."""
    problem = analyze_source(src)
    last = None
    for last in simulate(problem, method, dt=dt, t1=t1, params=params):
        pass
    return last


def observed_orders(errors):
    """p = log2(e_h / e_{h/2}) for consecutive halvings of the step size."""
    return [math.log2(a / b) for a, b in zip(errors, errors[1:])]


# ------------------------------------------------------------ single steps

def test_euler_step():
    assert euler.step(lambda t, y: -y, 0.0, np.array([1.0]), 0.1) == pytest.approx([0.9])


def test_rk4_step_is_exact_for_polynomials_up_to_degree_four_in_t():
    # y' = t^3  ->  y = t^4/4 + c. RK4 integrates this exactly.
    f = lambda t, y: np.array([t**3])
    y1 = rk4.step(f, 1.0, np.array([0.25]), 0.5)
    assert y1 == pytest.approx([1.5**4 / 4])


def test_rk4_step_on_a_linear_ode_matches_the_taylor_polynomial():
    # y' = -y: one RK4 step multiplies y by 1 - h + h^2/2 - h^3/6 + h^4/24
    h = 0.3
    y1 = rk4.step(lambda t, y: -y, 0.0, np.array([1.0]), h)
    assert y1 == pytest.approx([1 - h + h**2 / 2 - h**3 / 6 + h**4 / 24], rel=1e-14)


def test_steps_do_not_modify_their_input():
    y = np.array([1.0, 2.0])
    before = y.copy()
    rk4.step(lambda t, y: -y, 0.0, y, 0.1)
    euler.step(lambda t, y: -y, 0.0, y, 0.1)
    np.testing.assert_array_equal(y, before)


# ------------------------------------------------------------- integrate

def test_integrate_yields_the_start_and_ends_exactly_at_t1():
    states = list(rk4.integrate(lambda t, y: -y, 0.0, [1.0], 1.0, 0.3))
    times = [t for t, _ in states]
    assert times[0] == 0.0 and times[-1] == 1.0
    assert len(states) == 5  # ceil(1/0.3) = 4 steps of size 0.25
    assert times == pytest.approx([0, 0.25, 0.5, 0.75, 1.0])


def test_step_count():
    assert step_count(0, 1, 0.1) == 10
    assert step_count(0, 1, 0.3) == 4
    assert step_count(0, 1, 5) == 1
    assert step_count(0, 40, 0.005) == 8000


def test_integrate_without_an_end_time_runs_forever():
    gen = euler.integrate(lambda t, y: np.array([1.0]), 0.0, [0.0], None, 0.5)
    first = list(itertools.islice(gen, 4))
    assert [t for t, _ in first] == [0.0, 0.5, 1.0, 1.5]
    assert first[-1][1] == pytest.approx([1.5])


def test_initial_state_is_copied():
    y0 = np.array([1.0])
    gen = euler.integrate(lambda t, y: -y, 0.0, y0, 1.0, 0.5)
    next(gen)
    next(gen)
    assert y0[0] == 1.0


@pytest.mark.parametrize("dt", [0, -1])
def test_bad_dt_is_rejected(dt):
    with pytest.raises(ValueError):
        rk4.integrate(lambda t, y: y, 0.0, [1.0], 1.0, dt)


def test_end_before_start_is_rejected():
    with pytest.raises(ValueError):
        rk4.integrate(lambda t, y: y, 1.0, [1.0], 1.0, 0.1)


def test_method_registry():
    assert set(METHODS) == {"euler", "rk4"}


# ------------------------------------------------------ exact solutions

DECAY = "y' = -y\ninit y = 1"
OSC = "x'' = -x\ninit x = 1\ninit x' = 0"


def test_exponential_decay_matches_the_exact_solution():
    t, y = solve(DECAY, "rk4", dt=0.01, t1=1.0)
    assert t == 1.0
    assert y[0] == pytest.approx(math.exp(-1), abs=1e-10)


def test_harmonic_oscillator_matches_cos_and_minus_sin():
    t, y = solve(OSC, "rk4", dt=0.01, t1=10.0)
    assert y[0] == pytest.approx(math.cos(10), abs=1e-6)
    assert y[1] == pytest.approx(-math.sin(10), abs=1e-6)


def test_euler_on_the_oscillator_gains_energy_and_rk4_does_not():
    _, ye = solve(OSC, "euler", dt=0.01, t1=10.0)
    _, yr = solve(OSC, "rk4", dt=0.01, t1=10.0)
    assert ye @ ye > 1.05  # Euler spirals outwards
    assert yr @ yr == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------- order of convergence

def error_at_one(src, method, dt, exact):
    _, y = solve(src, method, dt=dt, t1=1.0)
    return np.linalg.norm(y - exact)


def test_euler_has_observed_order_one():
    dts = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    errors = [error_at_one(DECAY, "euler", dt, [math.exp(-1)]) for dt in dts]
    for p in observed_orders(errors):
        assert 0.9 < p < 1.1


def test_rk4_has_observed_order_four():
    # The observed order approaches 4 from above as dt shrinks (4.15, 4.08, 4.04).
    dts = [0.25, 0.125, 0.0625, 0.03125]
    errors = [error_at_one(DECAY, "rk4", dt, [math.exp(-1)]) for dt in dts]
    for p in observed_orders(errors):
        assert 3.9 < p < 4.2


def test_observed_orders_for_a_system():
    exact = [math.cos(1), -math.sin(1)]
    euler_errors = [error_at_one(OSC, "euler", dt, exact) for dt in [0.02, 0.01, 0.005, 0.0025]]
    rk4_errors = [error_at_one(OSC, "rk4", dt, exact) for dt in [0.5, 0.25, 0.125, 0.0625]]
    assert all(0.9 < p < 1.1 for p in observed_orders(euler_errors))
    assert all(3.9 < p < 4.1 for p in observed_orders(rk4_errors))


def test_rk4_with_a_big_step_beats_euler_with_a_tiny_one():
    e_euler = error_at_one(DECAY, "euler", 0.001, [math.exp(-1)])  # 1000 steps
    e_rk4 = error_at_one(DECAY, "rk4", 0.1, [math.exp(-1)])  # 10 steps
    assert e_rk4 < e_euler / 10


# ------------------------------------------------- Lotka-Volterra invariant

def lv_invariant(y, a=1.5, b=1.0, c=3.0, d=1.0):
    x, p = y
    return d * x - c * math.log(x) + b * p - a * math.log(p)


def lv_drift(method, dt):
    problem = analyze_source(open_example("lotka_volterra"))
    states = list(simulate(problem, method, dt=dt, t1=20.0))
    values = [lv_invariant(y) for _, y in states]
    return max(values) - min(values)


def open_example(name):
    from pathlib import Path
    return (Path(__file__).resolve().parents[2] / "examples" / f"{name}.fx").read_text()


def test_lotka_volterra_conserved_quantity_drifts_little_with_rk4():
    assert lv_drift("rk4", 0.005) < 1e-6
    assert lv_drift("rk4", 0.01) < 1e-5


def test_euler_breaks_the_lotka_volterra_invariant():
    assert lv_drift("euler", 0.01) > 100 * lv_drift("rk4", 0.01)


def test_populations_stay_positive():
    problem = analyze_source(open_example("lotka_volterra"))
    assert all(np.all(y > 0) for _, y in simulate(problem, "rk4", dt=0.01, t1=20.0))


# ------------------------------------------------------------------ Lorenz

def test_lorenz_barely_changes_when_the_step_is_halved():
    # Chaos amplifies errors, so only compare over a short time span.
    a = solve(open_example("lorenz"), "rk4", dt=0.005, t1=5.0)[1]
    b = solve(open_example("lorenz"), "rk4", dt=0.0025, t1=5.0)[1]
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_lorenz_stays_on_the_attractor():
    problem = analyze_source(open_example("lorenz"))
    ys = np.array([y for _, y in simulate(problem, "rk4")])
    assert np.all(np.isfinite(ys))
    assert np.abs(ys[:, 0]).max() < 30 and 0 < ys[:, 2].max() < 60


def test_parameter_override_changes_the_dynamics():
    # rho < 1: the origin is stable and everything decays to it
    y = solve(open_example("lorenz"), dt=0.005, t1=20.0, params={"rho": 0.5})[1]
    assert np.abs(y).max() < 1e-3


# ---------------------------------------------------------- ODERhs / helpers

def test_rhs_evaluates_the_equations():
    rhs = ODERhs(analyze_source(open_example("lorenz")))
    out = rhs(0.0, np.array([1.0, 2.0, 3.0]))
    # sigma*(y-x), x*(rho-z)-y, x*y - beta*z
    np.testing.assert_allclose(out, [10 * (2 - 1), 1 * (28 - 3) - 2, 1 * 2 - (8 / 3) * 3])


def test_rhs_can_depend_on_time():
    rhs = ODERhs(analyze_source("x' = sin(t)\ninit x = 0"))
    assert rhs(math.pi / 2, np.array([0.0]))[0] == pytest.approx(1.0)


def test_parameters_can_be_changed_between_calls():
    rhs = ODERhs(analyze_source(open_example("lorenz")))
    y = np.array([1.0, 2.0, 3.0])
    before = rhs(0.0, y)
    rhs.params["sigma"] = 0.0
    after = rhs(0.0, y)
    assert before[0] != after[0] and after[0] == 0.0


def test_a_constant_equation_works():
    t, y = solve("x' = 2\ninit x = 1", dt=0.1, t1=1.0)
    assert y[0] == pytest.approx(3.0)


def test_unknown_parameter_override_is_rejected():
    with pytest.raises(KeyError):
        ODERhs(analyze_source(DECAY), {"nope": 1})


def test_initial_state_uses_parameters():
    problem = analyze_source("param a = 2\nx' = -x\ninit x = a*3")
    assert initial_state(problem) == pytest.approx([6.0])
    assert initial_state(problem, {"a": 5}) == pytest.approx([15.0])


def test_simulate_needs_a_time_range():
    with pytest.raises(ValueError, match="run"):
        simulate(analyze_source(DECAY))


def test_simulate_rejects_unknown_methods_and_pdes():
    with pytest.raises(ValueError, match="unknown method"):
        simulate(analyze_source(DECAY), "magic", dt=0.1, t1=1.0)
    pde = analyze_source(open_example("heat"))
    with pytest.raises(ValueError):
        simulate(pde, "rk4")
