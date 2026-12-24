from dataclasses import dataclass
from enum import Enum, auto


class Tokentype(Enum):
    NUMBER = auto()
    IDENT = auto()

    PLUS = auto()
    MINUS = auto()
    STAR = auto()
    SLASH = auto()
    CARET = auto()

    LPAREN = auto()
    RPAREN = auto()
    LBRACKET = auto()
    RBRACKET = auto()

    COMMA = auto()
    EQUALS = auto()
    PRIME = auto()

    NEWLINE = auto()
    EOF = auto()

    # Statement keywords. Words like n, dt and t are NOT keywords: they lex as
    # IDENT, and the parser decides what they mean from context.
    PARAM = auto()
    DOMAIN = auto()
    INIT = auto()
    BC = auto()
    RUN = auto()
    IN = auto()


@dataclass
class Token:
    type: Tokentype
    text: str
    line: int
    col: int


class LexError(Exception):
    def __init__(self, line, col, msg):
        self.line = line
        self.col = col
        self.msg = msg
        super().__init__(f"Line {line}, column {col}: {msg}")


KEYWORDS = {
    "param": Tokentype.PARAM,
    "domain": Tokentype.DOMAIN,
    "init": Tokentype.INIT,
    "bc": Tokentype.BC,
    "run": Tokentype.RUN,
    "in": Tokentype.IN,
}

SINGLE_CHAR_TOKENS = {
    "+": Tokentype.PLUS,
    "-": Tokentype.MINUS,
    "*": Tokentype.STAR,
    "/": Tokentype.SLASH,
    "^": Tokentype.CARET,
    "(": Tokentype.LPAREN,
    ")": Tokentype.RPAREN,
    "[": Tokentype.LBRACKET,
    "]": Tokentype.RBRACKET,
    ",": Tokentype.COMMA,
    "=": Tokentype.EQUALS,
    "'": Tokentype.PRIME,
}


# ASCII-only character classes. (str.isdigit()/isalpha() also accept things
# like '²' and 'π', which we do not want.) These are plain module-level
# functions, not methods, so they are called as is_digit(c).
def is_digit(c):
    return "0" <= c <= "9"


def is_alpha(c):
    return "a" <= c <= "z" or "A" <= c <= "Z" or c == "_"


def is_alnum(c):
    return is_alpha(c) or is_digit(c)


class Lexer:
    def __init__(self, source):
        self.source = source
        self.pos = 0
        self.line = 1
        self.col = 1

    def is_at_end(self):
        return self.pos >= len(self.source)

    def peek(self):
        if self.is_at_end():
            return "\0"
        return self.source[self.pos]

    def peek_next(self):
        if self.pos + 1 >= len(self.source):
            return "\0"
        return self.source[self.pos + 1]

    def advance(self):
        char = self.source[self.pos]
        self.pos += 1

        if char == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return char

    def add_token(self, tokens, kind, text, line, col):
        tokens.append(Token(kind, text, line, col))

    def scan_number(self, tokens, line, col):
        start = self.pos

        if self.peek() == ".":                  # numbers like .5
            self.advance()
            while is_digit(self.peek()):
                self.advance()
        else:
            while is_digit(self.peek()):        # integer part
                self.advance()
            if self.peek() == "." and is_digit(self.peek_next()):
                self.advance()                  # the dot
                while is_digit(self.peek()):    # fractional part, e.g. 3.14
                    self.advance()

        if self.peek() in ("e", "E"):           # exponent, e.g. 1e-3
            saved_pos, saved_col = self.pos, self.col
            self.advance()
            if self.peek() in ("+", "-"):
                self.advance()
            if is_digit(self.peek()):
                while is_digit(self.peek()):
                    self.advance()
            else:                               # not an exponent: undo
                self.pos, self.col = saved_pos, saved_col

        text = self.source[start:self.pos]
        self.add_token(tokens, Tokentype.NUMBER, text, line, col)

    def scan_identifier(self, tokens, line, col):
        start = self.pos
        while is_alnum(self.peek()):
            self.advance()
        text = self.source[start:self.pos]
        kind = KEYWORDS.get(text, Tokentype.IDENT)
        self.add_token(tokens, kind, text, line, col)

    def scan_tokens(self):
        tokens = []

        while not self.is_at_end():
            char = self.peek()
            # where this token starts
            line = self.line
            col = self.col

            # whitespace
            if char in (" ", "\t", "\r"):
                self.advance()
                continue

            # newline (collapse blank lines and skip leading ones)
            if char == "\n":
                self.advance()
                if tokens and tokens[-1].type != Tokentype.NEWLINE:
                    self.add_token(tokens, Tokentype.NEWLINE, "\n", line, col)
                continue

            # comments run to the end of the line
            if char == "#":
                while self.peek() != "\n" and not self.is_at_end():
                    self.advance()
                continue

            # numbers
            if is_digit(char) or (char == "." and is_digit(self.peek_next())):
                self.scan_number(tokens, line, col)
                continue

            # identifiers and keywords
            if is_alpha(char):
                self.scan_identifier(tokens, line, col)
                continue

            # single-character tokens
            if char in SINGLE_CHAR_TOKENS:
                self.advance()
                self.add_token(tokens, SINGLE_CHAR_TOKENS[char], char, line, col)
                continue

            raise LexError(line, col, f"Unexpected character: {char!r}")

        tokens.append(Token(Tokentype.EOF, "", self.line, self.col))
        return tokens


def tokenize(source):
    return Lexer(source).scan_tokens()
