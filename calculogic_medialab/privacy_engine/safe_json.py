"""Bounded reading and parsing of JSON reports and definitions (format section 4, clarification P-C1).

The read is bounded first: at most the limit plus one byte is ever read, so a larger file is rejected without
being read whole. Parsing rejects repeated keys, non-finite numbers and over-long number literals through the
parser's hooks. Python's parser has no hook for arrays or strings, so depth, value count and string lengths are
checked after parsing, in a bounded iterative walk; the bounded read is what limits the parsing cost, and a
recursion error while parsing is a depth violation.
"""
import json
import math
from dataclasses import dataclass

from .findings import FindingKind

_CHUNK = 1 << 16
MAX_NUMBER_LITERAL = 64  # characters of a non-integer number literal; an engine rule, not a definition limit


@dataclass(frozen=True)
class Limits:
    max_bytes: int
    max_depth: int
    max_items: int
    max_string_length: int
    max_integer_digits: int

    FIELDS = ('max_bytes', 'max_depth', 'max_items', 'max_string_length', 'max_integer_digits')

    def within(self, ceiling):
        return all(1 <= getattr(self, name) <= getattr(ceiling, name) for name in self.FIELDS)


ENGINE_MAXIMUMS = Limits(max_bytes=64 * 1024 * 1024, max_depth=64, max_items=5_000_000,
                         max_string_length=1_048_576, max_integer_digits=100)
DEFINITION_LIMITS = Limits(max_bytes=1024 * 1024, max_depth=32, max_items=20_000, max_string_length=4096,
                           max_integer_digits=20)


class NumberText:
    """A number's exact literal text, kept when a copy must repeat it unchanged (format section 4, P-I4)."""
    __slots__ = ('text',)

    def __init__(self, text):
        self.text = text


class ReadingStop(Exception):
    """Reading or parsing stopped with one finding kind. It never carries report text."""

    def __init__(self, kind):
        super().__init__(kind.value)
        self.kind = kind


def read_bounded_stream(stream, max_bytes):
    """Read at most max_bytes + 1 bytes from a binary stream; reject more than max_bytes."""
    chunks, total = [], 0
    while total <= max_bytes:
        chunk = stream.read(min(_CHUNK, max_bytes + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > max_bytes:
        raise ReadingStop(FindingKind.FILE_TOO_LARGE)
    return b''.join(chunks)


def read_bounded(path, max_bytes):
    """Unbuffered at the file boundary (PR #46 review P-I5): a buffered reader would fetch a whole buffer from
    the file underneath, more than the limit plus one byte."""
    try:
        with open(path, 'rb', buffering=0) as stream:
            return read_bounded_stream(stream, max_bytes)
    except OSError:
        raise ReadingStop(FindingKind.NOT_READABLE) from None


def _reject_constant(_text):
    raise ReadingStop(FindingKind.NON_FINITE_NUMBER)


def _unique_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ReadingStop(FindingKind.DUPLICATE_KEY)
    return result


def parse(data, limits, keep_number_text=False):
    """Parse bytes under limits; return the value or raise ReadingStop. With keep_number_text, every number is a
    NumberText holding its literal, for a sanitized copy; checks always use the values."""
    if data.startswith(b'\xef\xbb\xbf'):
        raise ReadingStop(FindingKind.NOT_UTF8)
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        raise ReadingStop(FindingKind.NOT_UTF8) from None

    def parse_int(literal):
        if len(literal) - literal.startswith('-') > limits.max_integer_digits:
            raise ReadingStop(FindingKind.NUMBER_TOO_LONG)
        return NumberText(literal) if keep_number_text else int(literal)

    def parse_float(literal):
        if len(literal) > MAX_NUMBER_LITERAL:
            raise ReadingStop(FindingKind.NUMBER_TOO_LONG)
        value = float(literal)
        if not math.isfinite(value):
            raise ReadingStop(FindingKind.NON_FINITE_NUMBER)
        return NumberText(literal) if keep_number_text else value

    try:
        value = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant,
                           parse_int=parse_int, parse_float=parse_float)
    except RecursionError:
        raise ReadingStop(FindingKind.DEPTH_LIMIT) from None
    except ValueError:  # json.JSONDecodeError and any other malformed input
        raise ReadingStop(FindingKind.INVALID_JSON) from None
    check_structure(value, limits)
    return value


def check_structure(value, limits):
    """Check depth, value count and string lengths with an explicit stack; stop at the first violation."""
    stack, items = [(value, 1)], 0
    while stack:
        current, depth = stack.pop()
        items += 1
        if items > limits.max_items:
            raise ReadingStop(FindingKind.ITEM_LIMIT)
        if depth > limits.max_depth:
            raise ReadingStop(FindingKind.DEPTH_LIMIT)
        if type(current) is str:
            if len(current) > limits.max_string_length:
                raise ReadingStop(FindingKind.STRING_LIMIT)
        elif type(current) is dict:
            for key, child in current.items():
                if len(key) > limits.max_string_length:
                    raise ReadingStop(FindingKind.STRING_LIMIT)
                stack.append((child, depth + 1))
        elif type(current) is list:
            stack.extend((child, depth + 1) for child in current)
