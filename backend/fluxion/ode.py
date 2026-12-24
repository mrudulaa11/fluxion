"""Turn an ODE Problem into something the solvers can run."""
from __future__ import annotations

import numpy as np

from .codegen import compile_expr
from .semantics import Problem, SemanticError, _Scope, _eval_const, _resolve
from .solvers import METHODS


class ODERhs:
    """The right-hand side f(t, y) of an ODE system, as a callable.

    `params` is a plain dict that you may change between steps (the live
    sliders will do exactly that); the new values are used on the next call.
    """

    def __init__(self, problem: Problem, params: dict | None = None):
        if problem.kind != "ode":
            raise ValueError("ODERhs only handles problems without a domain")
        self.params = problem.param_defaults()
        for name, value in (params or {}).items():
            if name not in self.params:
                raise KeyError(f"unknown parameter `{name}`")
            self.params[name] = float(value)
        self._param_names = list(self.params)
        variables = ["t", *problem.state_vars, *self._param_names]
        self._fns = [compile_expr(problem.rhs[v], variables) for v in problem.state_vars]

    def __call__(self, t, y):
        args = (t, *y, *[self.params[n] for n in self._param_names])
        return np.array([fn(*args) for fn in self._fns], dtype=float)


def initial_state(problem: Problem, params: dict | None = None) -> np.ndarray:
    """Evaluate the `init` expressions of an ODE problem."""
    values = problem.param_defaults()
    values.update({k: float(v) for k, v in (params or {}).items()})
    out = []
    for name in problem.state_vars:
        scope = _Scope("init", [], values, (), (1, 1))
        out.append(_eval_const(_resolve(problem.init[name], scope), values, scope,
                               f"the initial value of `{name}`"))
    return np.array(out, dtype=float)


def simulate(problem: Problem, method: str = "rk4", dt=None, t1=None, params=None):
    """Generator of (t, y) for an ODE problem. dt and t1 default to the `run` line."""
    run = problem.run
    t0 = run.t0 if run else 0.0
    dt = dt if dt is not None else (run.dt if run else None)
    t1 = t1 if t1 is not None else (run.t1 if run else None)
    if dt is None or t1 is None:
        raise ValueError("no `run t in [..] dt = ..` line: pass dt and t1 explicitly")
    if method not in METHODS:
        raise ValueError(f"unknown method `{method}` (choose from {', '.join(METHODS)})")
    rhs = ODERhs(problem, params)
    return METHODS[method].integrate(rhs, t0, initial_state(problem, params), t1, dt)
