"""Finding kinds, their fixed explanations, and findings with safe locations.

A finding never carries report text into ordinary output: its location is built only from declared names,
indexes and counters (format section 9), and its explanation is fixed per kind. The offending text, when there is
one, is kept only for the explicit reveal option, out of repr and comparison so it cannot leak by accident.
"""
from dataclasses import dataclass, field
from enum import Enum


class Group(Enum):
    READING = 'Reading'
    DEFINITIONS = 'Definitions'
    RECOGNITION = 'Recognition'
    STRUCTURE = 'Structure'
    PRIVACY = 'Privacy'
    ENGINE = 'Engine'


class FindingKind(Enum):
    """Each member's value is its code; group and explanation are fixed with it (format section 10)."""

    def __new__(cls, code, group, explanation):
        member = object.__new__(cls)
        member._value_ = code
        member.group = group
        member.explanation = explanation
        return member

    NOT_READABLE = ('not_readable', Group.READING, 'The report could not be read.')
    FILE_TOO_LARGE = ('file_too_large', Group.READING, 'The file is larger than the size limit; it was not read in full.')
    NOT_UTF8 = ('not_utf8', Group.READING, 'The file is not UTF-8 text without a byte order mark.')
    INVALID_JSON = ('invalid_json', Group.READING, 'The file is not valid JSON.')
    DUPLICATE_KEY = ('duplicate_key', Group.READING, 'An object repeats a key.')
    NON_FINITE_NUMBER = ('non_finite_number', Group.READING, 'A number is not finite (NaN, Infinity or out of range).')
    NUMBER_TOO_LONG = ('number_too_long', Group.READING, 'A number literal is longer than the limit.')
    DEPTH_LIMIT = ('depth_limit', Group.READING, 'Nesting is deeper than the limit.')
    ITEM_LIMIT = ('item_limit', Group.READING, 'The file holds more values than the limit.')
    STRING_LIMIT = ('string_limit', Group.READING, 'A string or key is longer than the limit.')
    DEFINITION_INVALID = ('definition_invalid', Group.DEFINITIONS,
                          'A trusted rule definition is invalid, so no result can be clean.')
    DEFINITIONS_AMBIGUOUS = ('definitions_ambiguous', Group.DEFINITIONS,
                             'More than one trusted rule definition matches this report.')
    NOT_RECOGNIZED = ('not_recognized', Group.RECOGNITION,
                      'The report kind and revision match no trusted rule definition.')
    UNDECLARED_KEY = ('undeclared_key', Group.STRUCTURE, 'A key that the definition does not declare.')
    MISSING_KEY = ('missing_key', Group.STRUCTURE, 'A required key is missing.')
    WRONG_TYPE = ('wrong_type', Group.STRUCTURE, 'A value has another type than the definition declares.')
    OUT_OF_CATEGORY = ('out_of_category', Group.STRUCTURE, 'Text is outside its permitted values.')
    OUT_OF_RANGE = ('out_of_range', Group.STRUCTURE, 'A number or length is outside its permitted range.')
    NO_PERMITTED_FORM = ('no_permitted_form', Group.STRUCTURE, 'A value matches none of its permitted forms.')
    PATH_LIKE_TEXT = ('path_like_text', Group.PRIVACY, 'Text looks like a file path, URL or environment reference.')
    LOCAL_NAME = ('local_name', Group.PRIVACY, 'Text contains one of the local names supplied for this check.')
    CHECK_FAILED = ('check_failed', Group.ENGINE, 'The check stopped on an unexpected internal error.')


@dataclass(frozen=True)
class Remedy:
    """An authorized sanitization action for one string (format section 11). `path` is the real key and index
    path from the root; it is report data, used only to edit an in-memory copy, never shown."""
    action: str  # 'replace' or 'omit'
    path: tuple
    replacement: object = None


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    location: str
    detail: object = field(default=None, repr=False, compare=False)  # offending text, for the reveal option only
    remedy: object = field(default=None, repr=False, compare=False)  # a Remedy, for privacy findings only

    @property
    def group(self):
        return self.kind.group

    @property
    def explanation(self):
        return self.kind.explanation
