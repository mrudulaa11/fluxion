import dataclasses

import pytest

from fluxion.ast import BinOp, Call, Neg, Num, Var
from fluxion.lexer import tokenize
from fluxion.parser import ParseError, Parser, parse, parse_expr


def num(v):
    return Num(float(v))


# ---------------------------------------------------------------- the nodes

def test_nodes_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Var("x").name = "y"


def test_nodes_compare_by_structure_and_hash():
    assert BinOp("+", num(1), Var("x")) == BinOp("+", num(1), Var("x"))
    assert len({Var("x"), Var("x"), Var("y")}) == 2


# ------------------------------------------------------------------- atoms

def test_number_and_variable():
    assert parse("3.5") == num(3.5)
    assert parse("x") == Var("x")
    assert parse("u_xx") == Var("u_xx")


def test_t_n_dt_are_ordinary_variables():
    assert parse("t") == Var("t")
    assert parse("n + dt") == BinOp("+", Var("n"), Var("dt"))


# -------------------------------------------------------------- precedence

def test_multiplication_binds_tighter_than_addition():
    assert parse("1+2*3") == BinOp("+", num(1), BinOp("*", num(2), num(3)))


def test_parentheses_override_precedence():
    assert parse("(1+2)*3") == BinOp("*", BinOp("+", num(1), num(2)), num(3))


def test_power_binds_tighter_than_multiplication():
    assert parse("2*3^2") == BinOp("*", num(2), BinOp("^", num(3), num(2)))
    assert parse("2^3*4") == BinOp("*", BinOp("^", num(2), num(3)), num(4))


def test_subtraction_is_left_associative():
    assert parse("a-b-c") == BinOp("-", BinOp("-", Var("a"), Var("b")), Var("c"))


def test_division_is_left_associative():
    assert parse("a/b/c") == BinOp("/", BinOp("/", Var("a"), Var("b")), Var("c"))


def test_power_is_right_associative():
    assert parse("2^3^2") == BinOp("^", num(2), BinOp("^", num(3), num(2)))


def test_mixed_expression():
    # 1 + 2 * 3 ^ 2 ^ 2 - -x
    expected = BinOp(
        "-",
        BinOp("+", num(1), BinOp("*", num(2), BinOp("^", num(3), BinOp("^", num(2), num(2))))),
        Neg(Var("x")),
    )
    assert parse("1 + 2 * 3 ^ 2 ^ 2 - -x") == expected


# ------------------------------------------------------------- unary minus

def test_unary_minus_binds_looser_than_power():
    assert parse("-x^2") == Neg(BinOp("^", Var("x"), num(2)))


def test_parenthesised_negation_is_squared():
    assert parse("(-x)^2") == BinOp("^", Neg(Var("x")), num(2))


def test_unary_minus_binds_tighter_than_multiplication():
    assert parse("-x*y") == BinOp("*", Neg(Var("x")), Var("y"))


def test_negative_exponent():
    assert parse("2^-3") == BinOp("^", num(2), Neg(num(3)))


def test_double_negation_and_minus_minus():
    assert parse("--x") == Neg(Neg(Var("x")))
    assert parse("a - -b") == BinOp("-", Var("a"), Neg(Var("b")))


def test_minus_three_is_neg_of_three():
    assert parse("-3") == Neg(num(3))


# ------------------------------------------------------------------- calls

def test_simple_call():
    assert parse("sin(x)") == Call("sin", Var("x"))


def test_nested_calls():
    assert parse("sin(cos(x))") == Call("sin", Call("cos", Var("x")))


def test_call_with_expression_argument():
    assert parse("sqrt(x^2 + y^2)") == Call(
        "sqrt", BinOp("+", BinOp("^", Var("x"), num(2)), BinOp("^", Var("y"), num(2)))
    )


def test_call_inside_larger_expression():
    assert parse("2*sin(t) + 1") == BinOp(
        "+", BinOp("*", num(2), Call("sin", Var("t"))), num(1)
    )


def test_power_of_a_call_and_negated_call():
    assert parse("sin(x)^2") == BinOp("^", Call("sin", Var("x")), num(2))
    assert parse("-sin(x)") == Neg(Call("sin", Var("x")))


# ---------------------------------------------------- where parsing stops

def test_parse_expr_accepts_trailing_newline_tokens():
    assert parse_expr(tokenize("x + 1\n")) == BinOp("+", Var("x"), num(1))


def test_parser_class_stops_before_a_comma():
    # Day 4 will use this to parse things like "[0, 1]".
    parser = Parser(tokenize("1 + 2, 3"))
    assert parser.parse_expression() == BinOp("+", num(1), num(2))
    assert parser.peek().text == ","


def test_parser_requires_eof_token():
    with pytest.raises(ValueError):
        Parser([])


# ------------------------------------------------------------------ errors

@pytest.mark.parametrize(
    "src, line, col, fragment",
    [
        ("(1+2", 1, 5, "expected `)`"),
        ("1 +", 1, 4, "expected an expression"),
        ("", 1, 1, "expected an expression"),
        ("1 2", 1, 3, "unexpected `2`"),
        (")", 1, 1, "expected an expression, found `)`"),
        ("*2", 1, 1, "found `*`"),
        ("1 + * 2", 1, 5, "found `*`"),
        ("sin(x, y)", 1, 6, "exactly one argument"),
        ("sin(x", 1, 6, "expected `)` after the argument of `sin`"),
        ("f()", 1, 3, "found `)`"),
        ("x'", 1, 2, "unexpected `'`"),
        ("(1 + 2))", 1, 8, "unexpected `)`"),
    ],
)
def test_error_positions_and_messages(src, line, col, fragment):
    with pytest.raises(ParseError) as exc:
        parse(src)

    assert (exc.value.line, exc.value.col) == (line, col)
    assert fragment in exc.value.msg


def test_newline_inside_an_expression_is_an_error():
    # parse_expr treats a newline as the end of the expression.
    with pytest.raises(ParseError) as exc:
        parse("(1 +\n2")

    assert (exc.value.line, exc.value.col) == (1, 5)
    assert "found the end of the line" in exc.value.msg


def test_error_position_on_a_later_line():
    # Consume line 1 by hand, then fail on line 2 ("1 +" -> EOF at column 4).
    parser = Parser(tokenize("x\n1 +"))
    parser.parse_expression()  # x
    parser.advance()  # NEWLINE

    with pytest.raises(ParseError) as exc:
        parser.parse_expression()

    assert (exc.value.line, exc.value.col) == (2, 4)


def test_keyword_is_not_an_expression():
    with pytest.raises(ParseError) as exc:
        parse("in + 1")
    assert "found `in`" in exc.value.msg
