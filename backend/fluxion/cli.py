"""Command line interface:  python -m fluxion run examples/lorenz.fx"""
from __future__ import annotations

import argparse
import sys

from .lexer import LexError
from .parser import ParseError
from .printers import to_text
from .semantics import Problem, SemanticError, analyze_source
from .solvers import METHODS
from .solvers.base import step_count


def format_error(path: str, source: str, err) -> str:
    lines = source.splitlines()
    out = [f"{path}:{err.line}:{err.col}: error: {err.msg}"]
    if 1 <= err.line <= len(lines):
        out.append("    " + lines[err.line - 1])
        out.append("    " + " " * (err.col - 1) + "^")
    return "\n".join(out)


def describe_problem(problem: Problem) -> str:
    out = [f"kind: {problem.kind}" + ("   (linear)" if problem.linear else "   (nonlinear)")]
    out.append("state variables: " + ", ".join(problem.state_vars))
    if problem.second_order:
        out.append("reduced from second order: " + ", ".join(problem.second_order))
    for name, spec in problem.params.items():
        rng = f" in [{spec.lo:g}, {spec.hi:g}]" if spec.lo is not None else ""
        out.append(f"param {name} = {spec.default:g}{rng}")
    for axis in problem.domain:
        out.append(f"domain {axis.name} in [{axis.lo:g}, {axis.hi:g}], {axis.n} points")
    for name in problem.state_vars:
        out.append(f"d{name}/dt = {to_text(problem.rhs[name])}")
    for name in problem.state_vars:
        out.append(f"init {name} = {to_text(problem.init[name])}")
    for name, bc in problem.bcs.items():
        extra = "" if bc.kind == "periodic" else f"({bc.value:g})"
        out.append(f"bc {name} {bc.kind}{extra}")
    if problem.run:
        r = problem.run
        out.append(f"run t in [{r.t0:g}, {r.t1:g}] dt = {r.dt:g}")
    return "\n".join(out)


def _load(path: str):
    with open(path, encoding="utf-8") as f:
        source = f.read()
    try:
        return source, analyze_source(source)
    except (LexError, ParseError, SemanticError) as err:
        print(format_error(path, source, err), file=sys.stderr)
        return source, None


def _parse_params(items):
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--param expects NAME=VALUE, got {item!r}")
        out[name.strip()] = float(value)
    return out


def cmd_info(args) -> int:
    _, problem = _load(args.file)
    if problem is None:
        return 1
    print(describe_problem(problem))
    return 0


def cmd_run(args) -> int:
    from .ode import simulate

    _, problem = _load(args.file)
    if problem is None:
        return 1
    if problem.kind != "ode":
        print(f"{args.file}: this is a {problem.kind.upper()}; PDE solving arrives on Day 5. "
              "Use `info` to inspect it.", file=sys.stderr)
        return 2
    try:
        gen = simulate(problem, args.method, args.dt, args.t1, _parse_params(args.param))
    except (ValueError, KeyError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    run = problem.run
    t0 = run.t0 if run else 0.0
    t1 = args.t1 if args.t1 is not None else run.t1
    dt = args.dt if args.dt is not None else run.dt
    total = step_count(t0, t1, dt)
    every = args.every or max(1, total // args.rows)

    print("# t\t" + "\t".join(problem.state_vars))
    last = None
    for k, (t, y) in enumerate(gen):
        last = (t, y)
        if k % every == 0:
            print("\t".join(f"{v:.6g}" for v in (t, *y)))
            last = None
    if last is not None:  # always print the final state
        t, y = last
        print("\t".join(f"{v:.6g}" for v in (t, *y)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fluxion", description="Fluxion equation solver")
    sub = p.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="analyze a file and describe the problem")
    info.add_argument("file")
    info.set_defaults(func=cmd_info)

    run = sub.add_parser("run", help="solve an ODE file and print the trajectory")
    run.add_argument("file")
    run.add_argument("--method", choices=sorted(METHODS), default="rk4")
    run.add_argument("--dt", type=float, help="override the time step")
    run.add_argument("--t1", type=float, help="override the end time")
    run.add_argument("--rows", type=int, default=20, help="about how many rows to print")
    run.add_argument("--every", type=int, help="print every N-th step instead")
    run.add_argument("--param", action="append", metavar="NAME=VALUE",
                     help="override a parameter (repeatable)")
    run.set_defaults(func=cmd_run)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
