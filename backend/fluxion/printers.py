"""Turn an AST back into text (to_text) or LaTeX (to_latex)."""
from __future__ import annotations

import re

from .ast import BinOp, Call, Deriv, Expr, Neg, Num, Var

# Precedence levels. They mirror the parser's binding powers. Atoms (numbers,
# names, calls) never need parentheses.
PREC = {"+": 10, "-": 10, "*": 20, "/": 20, "^": 30}
NEG_PREC = 25
ATOM_PREC = 100


# ---------------------------------------------------------------- numbers
def _num_text(value: float) -> str:
    value = float(value)
    if value < 0:
        return "-" + _num_text(-value)
    if value.is_integer() and value < 1e15:
        return str(int(value))  # 3.0 -> "3"
    return repr(value)  # shortest string that round-trips, e.g. "0.001", "1e-05"


def _is_negative_num(e: Expr) -> bool:
    return isinstance(e, Num) and e.value < 0


# ------------------------------------------------------------------ to_text
def _prec(e: Expr) -> int:
    if isinstance(e, BinOp):
        return PREC[e.op]
    if isinstance(e, Neg) or _is_negative_num(e):
        return NEG_PREC
    return ATOM_PREC


def _deriv_letters(e: Deriv) -> str:
    """u_xx -> "xx", u_xy -> "xy" (axes in alphabetical order)."""
    return "".join(axis * order for axis, order in e.orders)


def _text_child(e: Expr, min_prec: int) -> str:
    """Text for a child, wrapped in parentheses if it binds too loosely."""
    s = to_text(e)
    return f"({s})" if _prec(e) < min_prec else s


def to_text(e: Expr) -> str:
    """Print with the fewest parentheses that still parse back to the same tree."""
    if isinstance(e, Num):
        return _num_text(e.value)
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Deriv):
        return f"{e.var}_{_deriv_letters(e)}"
    if isinstance(e, Neg):
        # the operand must bind tighter than unary minus: -(a+b), -(-x), -x^2
        return "-" + _text_child(e.operand, NEG_PREC + 1)
    if isinstance(e, Call):
        return f"{e.fn}({to_text(e.arg)})"
    if isinstance(e, BinOp):
        p = PREC[e.op]
        if e.op == "^":  # right-associative
            left = _text_child(e.left, p + 1)
            right = _text_child(e.right, p)
        else:  # left-associative
            left = _text_child(e.left, p)
            right = _text_child(e.right, p + 1)
        sep = f" {e.op} " if e.op in "+-" else e.op
        return f"{left}{sep}{right}"
    raise TypeError(f"not an expression node: {e!r}")


# ----------------------------------------------------------------- to_latex
GREEK = {
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "rho", "sigma", "tau",
    "phi", "chi", "psi", "omega",
}

LATEX_FUNCS = {
    "sin": r"\sin",
    "cos": r"\cos",
    "tan": r"\tan",
    "tanh": r"\tanh",
    "exp": r"\exp",
    "log": r"\ln",  # natural log
}


def _paren(s: str) -> str:
    return rf"\left({s}\right)"


def _latex_symbol(s: str) -> str:
    if s in GREEK:
        return "\\" + s
    if len(s) == 1:
        return s
    return rf"\mathrm{{{s}}}"


def _latex_var(name: str) -> str:
    m = re.fullmatch(r"([A-Za-z])(\d+)", name)  # y1 -> y_{1}
    if m:
        return f"{m.group(1)}_{{{m.group(2)}}}"
    base, sep, sub = name.partition("_")  # u_xx -> u_{xx}
    if not base:
        return rf"\mathrm{{{name.replace('_', chr(92) + '_')}}}"
    if not sep or not sub:
        return _latex_symbol(base)
    return f"{_latex_symbol(base)}_{{{sub.replace('_', ',')}}}"


def _latex_num(value: float) -> str:
    text = _num_text(value)
    if "e" in text:  # 1e-05 -> 1\times 10^{-5}
        mantissa, exponent = text.split("e")
        return rf"{mantissa}\times 10^{{{int(exponent)}}}"
    return text


def _lprec(e: Expr) -> int:
    # \frac{..}{..} and function calls delimit themselves, like atoms
    if isinstance(e, BinOp) and e.op == "/":
        return ATOM_PREC
    return _prec(e)


def _latex_child(e: Expr, min_prec: int) -> str:
    s = to_latex(e)
    return _paren(s) if _lprec(e) < min_prec else s


def to_latex(e: Expr) -> str:
    if isinstance(e, Num):
        return _latex_num(e.value)
    if isinstance(e, Var):
        return _latex_var(e.name)
    if isinstance(e, Deriv):
        return f"{_latex_symbol(e.var)}_{{{_deriv_letters(e)}}}"
    if isinstance(e, Neg):
        return "-" + _latex_child(e.operand, NEG_PREC + 1)
    if isinstance(e, Call):
        arg = to_latex(e.arg)
        if e.fn == "sqrt":
            return rf"\sqrt{{{arg}}}"
        if e.fn == "abs":
            return rf"\left|{arg}\right|"
        if e.fn == "lap":
            return rf"\nabla^{{2}}{_paren(arg)}"
        if e.fn in LATEX_FUNCS:
            return LATEX_FUNCS[e.fn] + _paren(arg)
        name = e.fn.replace("_", r"\_")
        return rf"\mathrm{{{name}}}{_paren(arg)}"
    if isinstance(e, BinOp):
        if e.op == "/":
            return rf"\frac{{{to_latex(e.left)}}}{{{to_latex(e.right)}}}"
        if e.op == "^":
            simple = isinstance(e.left, Var) or (
                isinstance(e.left, Num) and e.left.value >= 0
            )
            base = to_latex(e.left) if simple else _paren(to_latex(e.left))
            return f"{base}^{{{to_latex(e.right)}}}"
        p = PREC[e.op]
        left = _latex_child(e.left, p)
        right = _latex_child(e.right, p + 1)
        sep = {"+": " + ", "-": " - ", "*": r" \cdot "}[e.op]
        return f"{left}{sep}{right}"
    raise TypeError(f"not an expression node: {e!r}")
