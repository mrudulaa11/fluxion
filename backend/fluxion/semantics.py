"""Semantic analysis: from a parsed Program to a validated Problem.

The parser only knows about *syntax*. This pass decides what the names mean:

* which names are state variables, parameters, coordinates or constants;
* that u_xx is the second x-derivative of u (a Deriv node), and lap(u) is
  u_xx + u_yy;
* that `step(...)` and `noise` only appear in `init` expressions;
* that second-order equations (x'' = F) are rewritten as first-order systems.

Every mistake becomes a SemanticError with a line and column.
"""
from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ast import (
    BinOp,
    BcDecl,
    Call,
    Deriv,
    DomainDecl,
    Equation,
    Expr,
    InitDecl,
    Neg,
    Num,
    ParamDecl,
    Program,
    RunDecl,
    Var,
    make_deriv,
)
from .codegen import CodegenError, compile_expr
from .parser import parse_program

KNOWN_FUNCTIONS = ("sin", "cos", "tan", "exp", "log", "sqrt", "tanh", "abs")
CONSTANTS = ("pi", "e")
AXIS_NAMES = ("x", "y")
MAX_DERIVATIVE_ORDER = 4


class SemanticError(Exception):
    def __init__(self, line, col, msg):
        self.line = line
        self.col = col
        self.msg = msg
        super().__init__(f"Line {line}, column {col}: {msg}")


# ------------------------------------------------------------- the result

@dataclass(frozen=True)
class ParamSpec:
    default: float
    lo: Optional[float] = None
    hi: Optional[float] = None


@dataclass(frozen=True)
class Axis:
    name: str
    lo: float
    hi: float
    n: int


@dataclass(frozen=True)
class BC:
    kind: str  # "periodic" | "dirichlet" | "neumann"
    value: float = 0.0


@dataclass(frozen=True)
class RunSpec:
    t0: float
    t1: float
    dt: float


@dataclass
class Problem:
    kind: str  # "ode" | "pde1d" | "pde2d"
    state_vars: list  # in order; includes the velocity variables u_t made by order reduction
    params: dict  # name -> ParamSpec
    rhs: dict  # state var -> Expr for d(var)/dt
    domain: tuple  # Axis objects (empty for an ODE)
    init: dict  # state var -> Expr (numbers, params, coordinates, step, noise)
    bcs: dict  # state var -> BC (PDEs only)
    run: Optional[RunSpec]
    linear: bool  # is every right-hand side affine in the state?
    second_order: tuple = ()  # variables that were reduced from u'' / u_tt

    def param_defaults(self) -> dict:
        return {name: spec.default for name, spec in self.params.items()}


# ------------------------------------------------------------ name scopes

class _Scope:
    """Which names mean what in one kind of expression.

    context is "rhs" (equation right-hand sides), "init" (initial values) or
    "const" (parameter defaults, domain bounds, bc values, run settings).
    """

    def __init__(self, context, state, params, axes, fallback):
        self.context = context
        self.state = set(state)
        self.params = set(params)
        self.axes = tuple(axes)
        self.fallback = fallback  # (line, col) used when a node has no position

    def candidates(self):
        names = set(self.params) | set(CONSTANTS)
        if self.context == "rhs":
            names |= self.state | {"t"}
        if self.context in ("rhs", "init"):
            names |= set(self.axes)
        if self.context == "init":
            names |= {"noise"}
        return sorted(names)


def _error(node, scope, msg):
    line = getattr(node, "line", 0)
    col = getattr(node, "col", 0)
    if not line:
        line, col = scope.fallback
    return SemanticError(line, col, msg)


def _did_you_mean(name, candidates):
    close = difflib.get_close_matches(name, candidates, n=1, cutoff=0.6)
    return f" Did you mean `{close[0]}`?" if close else ""


def _resolve_var(var: Var, scope: _Scope) -> Expr:
    name = var.name

    if name in scope.state:
        if scope.context != "rhs":
            raise _error(var, scope, f"the variable `{name}` cannot be used here; "
                                     "only numbers, parameters and constants are allowed")
        return var
    if name in scope.params:
        return var
    if name == "t":
        if scope.context != "rhs":
            raise _error(var, scope, "`t` (time) can only be used in equations")
        return var
    if name in scope.axes:
        if scope.context == "const":
            raise _error(var, scope, f"the coordinate `{name}` cannot be used here")
        return var
    if name == "noise":
        if scope.context != "init":
            raise _error(var, scope, "`noise` can only be used in `init` expressions")
        return var
    if name in CONSTANTS:
        return var

    # u_xx, u_xy, ... : a derivative of a state variable?
    base, sep, suffix = name.rpartition("_")
    if sep and suffix and set(suffix) <= set("txy") and base in scope.state:
        if scope.context != "rhs":
            raise _error(var, scope, f"the derivative `{name}` cannot be used here")
        counts: dict = {}
        for ch in suffix:
            counts[ch] = counts.get(ch, 0) + 1
        if "t" in counts:
            raise _error(
                var, scope,
                f"`{name}` cannot be used on the right-hand side: time derivatives "
                "belong on the left of `=` (only the velocity `u_t` of a second-order "
                "variable `u_tt = ...` may be used on the right)",
            )
        for axis in counts:
            if axis not in scope.axes:
                raise _error(var, scope, f"`{name}` differentiates with respect to `{axis}`, "
                                         f"but no `domain {axis} in [...] n = ...` is declared")
        if sum(counts.values()) > MAX_DERIVATIVE_ORDER:
            raise _error(var, scope, f"derivatives above order {MAX_DERIVATIVE_ORDER} "
                                     "are not supported")
        return make_deriv(base, counts, var.line, var.col)

    raise _error(var, scope, f"undefined name `{name}`." + _did_you_mean(name, scope.candidates()))


def _resolve(expr: Expr, scope: _Scope) -> Expr:
    if isinstance(expr, Num):
        return expr
    if isinstance(expr, Var):
        return _resolve_var(expr, scope)
    if isinstance(expr, Neg):
        return Neg(_resolve(expr.operand, scope))
    if isinstance(expr, BinOp):
        return BinOp(expr.op, _resolve(expr.left, scope), _resolve(expr.right, scope))
    if isinstance(expr, Call):
        return _resolve_call(expr, scope)
    raise TypeError(f"not an expression node: {expr!r}")


def _resolve_call(call: Call, scope: _Scope) -> Expr:
    if call.fn == "lap":
        if scope.context != "rhs":
            raise _error(call, scope, "`lap` can only be used in equations")
        if not scope.axes:
            raise _error(call, scope, "`lap` needs a `domain` (it is the Laplacian)")
        if not (isinstance(call.arg, Var) and call.arg.name in scope.state):
            raise _error(call, scope, "`lap` takes a state variable, as in `lap(u)`")
        terms = [make_deriv(call.arg.name, {axis: 2}, call.line, call.col) for axis in scope.axes]
        result = terms[0]
        for term in terms[1:]:
            result = BinOp("+", result, term)
        return result

    if call.fn == "step":
        if scope.context != "init":
            raise _error(call, scope, "`step` can only be used in `init` expressions")
        return Call("step", _resolve(call.arg, scope), call.line, call.col)

    if call.fn in KNOWN_FUNCTIONS:
        return Call(call.fn, _resolve(call.arg, scope), call.line, call.col)

    raise _error(call, scope, f"unknown function `{call.fn}`."
                              + _did_you_mean(call.fn, list(KNOWN_FUNCTIONS) + ["lap"]))


def _eval_const(expr: Expr, values: dict, scope: _Scope, what: str) -> float:
    """Evaluate a resolved constant expression (numbers, params, pi, e)."""
    names = list(values)
    try:
        with np.errstate(all="ignore"):  # 1/0 -> inf, reported below instead of warned
            result = float(compile_expr(expr, names)(*[values[n] for n in names]))
    except CodegenError as err:  # pragma: no cover - the resolver should catch these
        raise SemanticError(*scope.fallback, f"{what}: {err}")
    if not math.isfinite(result):
        raise SemanticError(*scope.fallback, f"{what} is not a finite number")
    return result


# ------------------------------------------------------------ linearity

def _degree(e: Expr, state: set) -> int:
    """0 = no state, 1 = affine in the state, 2 = nonlinear."""
    if isinstance(e, Num):
        return 0
    if isinstance(e, Var):
        return 1 if e.name in state else 0
    if isinstance(e, Deriv):
        return 1
    if isinstance(e, Neg):
        return _degree(e.operand, state)
    if isinstance(e, Call):
        return 0 if _degree(e.arg, state) == 0 else 2
    if isinstance(e, BinOp):
        a, b = _degree(e.left, state), _degree(e.right, state)
        if e.op in "+-":
            return max(a, b)
        if e.op == "*":
            return min(2, a + b)
        if e.op == "/":
            return 2 if b > 0 else a
        if e.op == "^":
            if a == 0 and b == 0:
                return 0
            if b == 0 and isinstance(e.right, Num) and e.right.value == 1:
                return a
            return 2
    return 2


# -------------------------------------------------------------- the pass

def analyze(program: Program) -> Problem:
    equations: list = []
    param_decls: list = []
    domain_decls: list = []
    init_decls: list = []
    bc_decls: list = []
    run_decls: list = []
    for st in program.statements:
        {Equation: equations, ParamDecl: param_decls, DomainDecl: domain_decls,
         InitDecl: init_decls, BcDecl: bc_decls, RunDecl: run_decls}[type(st)].append(st)

    if not equations:
        raise SemanticError(1, 1, "there are no equations to solve; "
                                  "write one such as `x' = -x` or `u_t = u_xx`")

    # ---- state variables (and the velocity variables of second-order ones)
    eq_of: dict = {}
    state_vars: list = []
    second_order: list = []
    for eq in equations:
        if eq.var == "t":
            raise SemanticError(eq.line, eq.col, "`t` is reserved for time and cannot be a variable")
        if eq.var in eq_of:
            first = eq_of[eq.var]
            raise SemanticError(eq.line, eq.col,
                                f"`{eq.var}` already has an equation (line {first.line})")
        eq_of[eq.var] = eq
        state_vars.append(eq.var)
        if eq.order == 2:
            second_order.append(eq.var)
            state_vars.append(eq.var + "_t")
    for base in second_order:
        if base + "_t" in eq_of:
            eq = eq_of[base + "_t"]
            raise SemanticError(eq.line, eq.col, f"`{base}_t` is the velocity of `{base}` "
                                                 "and cannot have its own equation")
    pos_of_state = {}
    for eq in equations:
        pos_of_state[eq.var] = (eq.line, eq.col)
        if eq.order == 2:
            pos_of_state[eq.var + "_t"] = (eq.line, eq.col)

    # ---- parameters (each default may use the parameters declared before it)
    params: dict = {}
    values: dict = {}
    for decl in param_decls:
        here = (decl.line, decl.col)
        if decl.name in params:
            raise SemanticError(*here, f"parameter `{decl.name}` is declared twice")
        if decl.name == "t" or decl.name in state_vars:
            raise SemanticError(*here, f"`{decl.name}` is already used as "
                                       + ("time" if decl.name == "t" else "a variable"))
        scope = _Scope("const", [], values, (), here)
        default = _eval_const(_resolve(decl.default, scope), values, scope,
                              f"the default of `{decl.name}`")
        lo = hi = None
        if decl.lo is not None:
            lo = _eval_const(_resolve(decl.lo, scope), values, scope, "the lower bound")
            hi = _eval_const(_resolve(decl.hi, scope), values, scope, "the upper bound")
            if not lo < hi:
                raise SemanticError(*here, f"the range of `{decl.name}` must have lo < hi")
            if not lo <= default <= hi:
                raise SemanticError(*here, f"the default of `{decl.name}` ({default:g}) "
                                           f"is outside its range [{lo:g}, {hi:g}]")
        params[decl.name] = ParamSpec(default, lo, hi)
        values[decl.name] = default

    # ---- domain
    axes: dict = {}
    for decl in domain_decls:
        here = (decl.line, decl.col)
        if decl.axis not in AXIS_NAMES:
            raise SemanticError(*here, f"the axis must be `x` or `y`, not `{decl.axis}`")
        if decl.axis in axes:
            raise SemanticError(*here, f"`domain {decl.axis}` is declared twice")
        if decl.axis in state_vars or decl.axis in params:
            raise SemanticError(*here, f"`{decl.axis}` is used as a coordinate here "
                                       "but also as a variable or parameter")
        scope = _Scope("const", [], values, (), here)
        lo = _eval_const(_resolve(decl.lo, scope), values, scope, "the lower bound")
        hi = _eval_const(_resolve(decl.hi, scope), values, scope, "the upper bound")
        if not lo < hi:
            raise SemanticError(*here, "the domain needs lo < hi")
        if decl.n < 3:
            raise SemanticError(*here, "a domain needs at least 3 grid points")
        axes[decl.axis] = Axis(decl.axis, lo, hi, decl.n)
    if "y" in axes and "x" not in axes:
        raise SemanticError(domain_decls[0].line, domain_decls[0].col,
                            "a 2D domain needs `domain x` as well as `domain y`")
    axis_list = tuple(axes[a] for a in AXIS_NAMES if a in axes)
    axis_names = tuple(a.name for a in axis_list)
    kind = {0: "ode", 1: "pde1d", 2: "pde2d"}[len(axis_list)]

    # ---- right-hand sides (with order reduction)
    rhs: dict = {}
    for eq in equations:
        scope = _Scope("rhs", state_vars, params, axis_names, (eq.line, eq.col))
        resolved = _resolve(eq.rhs, scope)
        if eq.order == 1:
            rhs[eq.var] = resolved
        else:  # u'' = F   ->   u' = v,  v' = F
            rhs[eq.var] = Var(eq.var + "_t")
            rhs[eq.var + "_t"] = resolved

    # ---- initial values
    init: dict = {}
    for decl in init_decls:
        here = (decl.line, decl.col)
        if decl.order > 1:
            raise SemanticError(*here, "only an initial value and an initial velocity can be set")
        target = decl.var if decl.order == 0 else decl.var + "_t"
        if target not in state_vars:
            hint = _did_you_mean(target, state_vars)
            if decl.order == 1 and decl.var in state_vars:
                hint = (f" (`{decl.var}` is first order, so it has no initial velocity;"
                        " use `init " + decl.var + " = ...`)")
            raise SemanticError(*here, f"`init` for the unknown variable `{target}`." + hint)
        if target in init:
            raise SemanticError(*here, f"`{target}` already has an `init`")
        scope = _Scope("init", state_vars, params, axis_names, here)
        init[target] = _resolve(decl.value, scope)
    for name in state_vars:
        if name not in init:
            line, col = pos_of_state[name]
            if name.endswith("_t") and name[:-2] in second_order:
                raise SemanticError(line, col, f"missing initial velocity: add "
                                               f"`init {name} = <value>` (or `init {name[:-2]}' = ...`)")
            raise SemanticError(line, col, f"missing initial value: add `init {name} = <value>`")

    # ---- boundary conditions
    bcs: dict = {}
    if bc_decls and not axis_list:
        raise SemanticError(bc_decls[0].line, bc_decls[0].col,
                            "`bc` only makes sense with a `domain`")
    for decl in bc_decls:
        here = (decl.line, decl.col)
        if decl.var not in state_vars:
            raise SemanticError(*here, f"`bc` for the unknown variable `{decl.var}`."
                                       + _did_you_mean(decl.var, state_vars))
        if decl.var in bcs:
            raise SemanticError(*here, f"`{decl.var}` already has a `bc`")
        value = 0.0
        if decl.value is not None:
            scope = _Scope("const", [], values, (), here)
            value = _eval_const(_resolve(decl.value, scope), values, scope, "the boundary value")
        bcs[decl.var] = BC(decl.kind, value)
    if axis_list:
        for base in second_order:  # the velocity inherits the boundary type of u
            aux = base + "_t"
            if aux not in bcs and base in bcs:
                inherited = bcs[base]
                bcs[aux] = BC(inherited.kind, 0.0)
        for name in state_vars:
            if name not in bcs:
                line, col = pos_of_state[name]
                raise SemanticError(line, col, f"missing boundary condition: add "
                                               f"`bc {name} periodic` (or dirichlet(...), neumann(...))")

    # ---- run settings
    run: Optional[RunSpec] = None
    if len(run_decls) > 1:
        raise SemanticError(run_decls[1].line, run_decls[1].col, "`run` is declared twice")
    if run_decls:
        decl = run_decls[0]
        here = (decl.line, decl.col)
        scope = _Scope("const", [], values, (), here)
        t0 = _eval_const(_resolve(decl.t0, scope), values, scope, "the start time")
        t1 = _eval_const(_resolve(decl.t1, scope), values, scope, "the end time")
        dt = _eval_const(_resolve(decl.dt, scope), values, scope, "dt")
        if not t0 < t1:
            raise SemanticError(*here, "the time range needs start < end")
        if not dt > 0:
            raise SemanticError(*here, "dt must be positive")
        run = RunSpec(t0, t1, dt)

    state = set(state_vars)
    linear = all(_degree(e, state) <= 1 for e in rhs.values())

    return Problem(
        kind=kind,
        state_vars=state_vars,
        params=params,
        rhs=rhs,
        domain=axis_list,
        init=init,
        bcs=bcs,
        run=run,
        linear=linear,
        second_order=tuple(second_order),
    )


def analyze_source(source: str) -> Problem:
    """Parse and analyze a source string in one go."""
    return analyze(parse_program(source))
