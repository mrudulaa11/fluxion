import pytest

from fluxion.lexer import LexError, Tokentype, tokenize


def types(source):
    """Token types for a source string, without the final EOF."""
    return [t.type for t in tokenize(source)[:-1]]


def texts(source):
    """Token texts for a source string, without the final EOF."""
    return [t.text for t in tokenize(source)[:-1]]


# ---------------------------------------------------------------- basic tokens

def test_single_character_tokens():
    tokens = tokenize("+ - * / ^ ( ) [ ] , = '")

    expected = [
        Tokentype.PLUS,
        Tokentype.MINUS,
        Tokentype.STAR,
        Tokentype.SLASH,
        Tokentype.CARET,
        Tokentype.LPAREN,
        Tokentype.RPAREN,
        Tokentype.LBRACKET,
        Tokentype.RBRACKET,
        Tokentype.COMMA,
        Tokentype.EQUALS,
        Tokentype.PRIME,
        Tokentype.EOF,
    ]

    assert [t.type for t in tokens] == expected


def test_identifiers():
    tokens = tokenize("x y1 u_xx hello_world")

    identifiers = [t.text for t in tokens if t.type == Tokentype.IDENT]

    assert identifiers == ["x", "y1", "u_xx", "hello_world"]


def test_statement_keywords():
    assert types("param domain init bc run in") == [
        Tokentype.PARAM,
        Tokentype.DOMAIN,
        Tokentype.INIT,
        Tokentype.BC,
        Tokentype.RUN,
        Tokentype.IN,
    ]


def test_n_dt_t_are_plain_identifiers():
    # The parser, not the lexer, decides what these mean.
    assert types("n dt t") == [Tokentype.IDENT] * 3


def test_prime_and_negative_expression():
    tokens = tokenize("x' = -y")

    expected = [
        (Tokentype.IDENT, "x"),
        (Tokentype.PRIME, "'"),
        (Tokentype.EQUALS, "="),
        (Tokentype.MINUS, "-"),
        (Tokentype.IDENT, "y"),
        (Tokentype.EOF, ""),
    ]

    assert [(t.type, t.text) for t in tokens] == expected


def test_double_prime():
    assert types("x''") == [Tokentype.IDENT, Tokentype.PRIME, Tokentype.PRIME]


def test_equation_with_expression():
    assert texts("x' = sigma*(y - x)") == [
        "x", "'", "=", "sigma", "*", "(", "y", "-", "x", ")"
    ]


# --------------------------------------------------------------------- numbers

def test_numbers():
    tokens = tokenize("3 3.14 .5 1e-3 2.5E+4")

    numbers = [t for t in tokens if t.type == Tokentype.NUMBER]

    assert [t.text for t in numbers] == ["3", "3.14", ".5", "1e-3", "2.5E+4"]


@pytest.mark.parametrize(
    "src",
    ["0", "7", "10", "123", "007", "3.14", ".5", ".55", "1e3", "1e-3",
     "1e-10", "2.5E+4", "0.001"],
)
def test_number_is_one_token(src):
    tokens = tokenize(src)

    assert [t.type for t in tokens] == [Tokentype.NUMBER, Tokentype.EOF]
    assert tokens[0].text == src


def test_number_followed_by_operator():
    # The sign after a number must not be swallowed unless it follows an 'e'.
    assert texts("3+4") == ["3", "+", "4"]
    assert texts("1e-3+2") == ["1e-3", "+", "2"]


def test_invalid_exponent_is_not_consumed():
    assert texts("2exp(x)") == ["2", "exp", "(", "x", ")"]
    assert texts("2e") == ["2", "e"]
    assert texts("2e+") == ["2", "e", "+"]


def test_second_dot_starts_a_new_number():
    assert texts(".5.3") == [".5", ".3"]
    assert texts("1.5.2") == ["1.5", ".2"]


def test_number_then_identifier():
    assert types("2x") == [Tokentype.NUMBER, Tokentype.IDENT]


def test_decimal_followed_by_identifier():
    # "3." is not a valid number in Fluxion, and a lone '.' is not a token.
    with pytest.raises(LexError) as exc:
        tokenize("3.x")

    assert exc.value.line == 1
    assert exc.value.col == 2


# ----------------------------------------------------- comments, newlines, etc.

def test_comments():
    tokens = tokenize("x = 5 # this is a comment")

    assert [t.text for t in tokens] == ["x", "=", "5", ""]


def test_comment_only_line_produces_no_tokens():
    assert texts("# just a comment\nx") == ["x"]


def test_blank_lines_collapse_to_one_newline():
    assert types("x\n\n\ny") == [Tokentype.IDENT, Tokentype.NEWLINE, Tokentype.IDENT]


def test_leading_newlines_are_skipped():
    assert types("\n\nx") == [Tokentype.IDENT]


def test_crlf_line_endings():
    tokens = tokenize("x\r\ny")
    y = next(t for t in tokens if t.text == "y")

    assert types("x\r\ny") == [Tokentype.IDENT, Tokentype.NEWLINE, Tokentype.IDENT]
    assert (y.line, y.col) == (2, 1)


def test_newlines_and_positions():
    source = "x = 5\ny = 10\nz = 15"
    tokens = tokenize(source)

    y_token = next(t for t in tokens if t.text == "y")
    z_token = next(t for t in tokens if t.text == "z")

    assert (y_token.line, y_token.col) == (2, 1)
    assert (z_token.line, z_token.col) == (3, 1)


def test_positions_with_indentation():
    tokens = tokenize("x'\n  y")
    y = next(t for t in tokens if t.text == "y")

    assert (y.line, y.col) == (2, 3)


def test_eof_position():
    tokens = tokenize("x = 5")

    eof = tokens[-1]

    assert eof.type == Tokentype.EOF
    assert (eof.line, eof.col) == (1, 6)


# ---------------------------------------------------------------------- errors

def test_unknown_character():
    with pytest.raises(LexError) as exc:
        tokenize("x = @")

    assert exc.value.line == 1
    assert exc.value.col == 5


@pytest.mark.parametrize("src", ["\u00b2", "\u03c0", "x\u00e9"])
def test_non_ascii_is_rejected(src):
    with pytest.raises(LexError):
        tokenize(src)
