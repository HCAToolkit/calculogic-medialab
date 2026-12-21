"""Loading and validating trusted rule definitions (format sections 2 and 5 to 7, 11).

A definition is data read only from the consumer's trusted directory. Any invalid file makes every result not
clean. The reason a file is invalid is kept on DefinitionError for the definition's authors and tests; ordinary
output shows only the fixed definition_invalid finding.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from . import safe_json
from .path_rules import path_like
from .safe_json import DEFINITION_LIMITS, ENGINE_MAXIMUMS, Limits

FORMAT = 'calculogic-privacy-rule-definition'
FORMAT_REVISION = 1
_NAME = re.compile(r'[a-z0-9][a-z0-9-]{0,63}')
_IDENTIFIER = re.compile(r'[a-z][a-z0-9_]{0,63}')
_SUFFIX = re.compile(r'\.[A-Za-z0-9._-]{5,63}')
_MAX_PATTERN = 512
_MAX_CATEGORY_LENGTH = 4096
_MAX_ENUMERATION = 1024
_MAX_RECOGNITION = 8
_ALLOWED_ESCAPES = frozenset('dDwWsS.\\/-[](){}|?*+^$nt')


class DefinitionError(Exception):
    """A definition is invalid. The message names the rule broken, for authors; it is never printed by the
    check's ordinary output."""


@dataclass(frozen=True)
class Category:
    name: str
    pattern: object = None  # compiled, ASCII semantics
    max_length: int = 0
    values: frozenset = None
    free_text: bool = False

    def matches(self, text):
        if self.values is not None:
            return text in self.values
        return len(text) <= self.max_length and self.pattern.fullmatch(text) is not None


@dataclass(frozen=True)
class NullSchema:
    pass


@dataclass(frozen=True)
class BooleanSchema:
    pass


@dataclass(frozen=True)
class IntegerSchema:
    minimum: object = None
    maximum: object = None


@dataclass(frozen=True)
class NumberSchema:
    pass


@dataclass(frozen=True)
class StringSchema:
    category: Category
    replace_with: object = None


@dataclass(frozen=True)
class ObjectSchema:
    properties: dict
    optional: frozenset
    omit_when_sanitizing: frozenset


@dataclass(frozen=True)
class MapSchema:
    keys: Category
    values: object
    max_entries: object = None


@dataclass(frozen=True)
class ArraySchema:
    items: object
    max_items: object = None


@dataclass(frozen=True)
class OneOfSchema:
    options: tuple


@dataclass(frozen=True, eq=False)
class RefSchema:
    name: str
    table: dict  # the definition's named types, filled once all are built

    def resolve(self):
        return self.table[self.name]


@dataclass(frozen=True)
class Sanitized:
    marker_key: str
    marker_value: str
    file_suffix: str


@dataclass(frozen=True, eq=False)
class Definition:
    name: str
    recognition: tuple  # ((key, value), ...)
    limits: Limits
    root: ObjectSchema
    sanitized: object  # Sanitized or None

    def recognizes(self, report):
        return type(report) is dict and all(
            key in report and type(report[key]) is type(value) and report[key] == value
            for key, value in self.recognition)


def _fail(message):
    raise DefinitionError(message)


def _keys(raw, required, optional=(), where='definition'):
    if type(raw) is not dict:
        _fail(f'{where} must be an object')
    missing = [key for key in required if key not in raw]
    extra = [key for key in raw if key not in required and key not in optional]
    if missing:
        _fail(f'{where} lacks {missing[0]}')
    if extra:
        _fail(f'{where} has an unknown key')


def _integer(value, where, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        _fail(f'{where} must be an integer' + (f' of at least {minimum}' if minimum is not None else ''))
    return value


def _check_pattern(pattern, where):
    if type(pattern) is not str or not 1 <= len(pattern) <= _MAX_PATTERN:
        _fail(f'{where}: a pattern is text of 1 to {_MAX_PATTERN} characters')
    if '(?' in pattern:
        _fail(f'{where}: a pattern must not use (?')
    escaped = False
    for character in pattern:
        if escaped:
            if character not in _ALLOWED_ESCAPES:
                _fail(f'{where}: a pattern uses an escape outside the common subset')
            escaped = False
        elif character == '\\':
            escaped = True
    if escaped:
        _fail(f'{where}: a pattern ends with a backslash')
    try:
        return re.compile(pattern, re.ASCII)
    except (re.error, OverflowError, RecursionError, ValueError):  # e.g. a repetition count too large for re
        _fail(f'{where}: a pattern does not compile')


def _category(name, raw):
    where = f'category {name}'
    if type(raw) is dict and 'values' in raw:
        _keys(raw, ('values',), where=where)
        values = raw['values']
        if (type(values) is not list or not 1 <= len(values) <= _MAX_ENUMERATION
                or any(type(v) is not str or not 1 <= len(v) <= 256 for v in values)
                or len(set(values)) != len(values)):
            _fail(f'{where}: values are 1 to {_MAX_ENUMERATION} distinct texts of 1 to 256 characters')
        return Category(name, values=frozenset(values))
    _keys(raw, ('pattern', 'max_length', 'free_text'), where=where)
    pattern = _check_pattern(raw['pattern'], where)
    max_length = _integer(raw['max_length'], f'{where} max_length', 1)
    if max_length > _MAX_CATEGORY_LENGTH:
        _fail(f'{where}: max_length is at most {_MAX_CATEGORY_LENGTH}')
    if type(raw['free_text']) is not bool:
        _fail(f'{where}: free_text must be true or false')
    return Category(name, pattern=pattern, max_length=max_length, free_text=raw['free_text'])


class _Builder:
    def __init__(self, categories, type_names):
        self.categories = categories
        self.table = {}
        self.type_names = type_names

    def category(self, name, where):
        if type(name) is not str or name not in self.categories:
            _fail(f'{where}: unknown category')
        return self.categories[name]

    def schema(self, raw, where):
        if type(raw) is dict and 'ref' in raw:
            _keys(raw, ('ref',), where=where)
            if type(raw['ref']) is not str or raw['ref'] not in self.type_names:
                _fail(f'{where}: unknown type reference')
            return RefSchema(raw['ref'], self.table)
        if type(raw) is not dict or 'type' not in raw:
            _fail(f'{where}: a schema is an object with a type or a ref')
        kind = raw['type']
        if kind in ('null', 'boolean', 'number'):
            _keys(raw, ('type',), where=where)
            return {'null': NullSchema, 'boolean': BooleanSchema, 'number': NumberSchema}[kind]()
        if kind == 'integer':
            _keys(raw, ('type',), ('minimum', 'maximum'), where)
            minimum = _integer(raw['minimum'], f'{where} minimum') if 'minimum' in raw else None
            maximum = _integer(raw['maximum'], f'{where} maximum') if 'maximum' in raw else None
            if minimum is not None and maximum is not None and minimum > maximum:
                _fail(f'{where}: minimum is greater than maximum')
            return IntegerSchema(minimum, maximum)
        if kind == 'string':
            _keys(raw, ('type', 'category'), ('replace_with',), where)
            category = self.category(raw['category'], where)
            replace_with = raw.get('replace_with')
            if 'replace_with' in raw:
                if type(replace_with) is not str or not category.matches(replace_with) or path_like(replace_with):
                    _fail(f'{where}: replace_with must be in its category and not path-like')
            return StringSchema(category, replace_with)
        if kind == 'object':
            _keys(raw, ('type', 'properties'), ('optional', 'omit_when_sanitizing'), where)
            properties = raw['properties']
            if type(properties) is not dict:
                _fail(f'{where}: properties must be an object')
            built = {name: self.schema(value, f'{where}.{name}') for name, value in properties.items()}
            optional = self._names(raw.get('optional', []), built, f'{where} optional')
            omit = self._names(raw.get('omit_when_sanitizing', []), built, f'{where} omit_when_sanitizing')
            if not omit <= optional:
                _fail(f'{where}: omit_when_sanitizing names must be optional')
            return ObjectSchema(built, optional, omit)
        if kind == 'map':
            _keys(raw, ('type', 'keys', 'values'), ('max_entries',), where)
            max_entries = _integer(raw['max_entries'], f'{where} max_entries', 0) if 'max_entries' in raw else None
            return MapSchema(self.category(raw['keys'], where), self.schema(raw['values'], f'{where}.values'),
                             max_entries)
        if kind == 'array':
            _keys(raw, ('type', 'items'), ('max_items',), where)
            max_items = _integer(raw['max_items'], f'{where} max_items', 0) if 'max_items' in raw else None
            return ArraySchema(self.schema(raw['items'], f'{where}[]'), max_items)
        if kind == 'one_of':
            _keys(raw, ('type', 'options'), where=where)
            options = raw['options']
            if type(options) is not list or not 2 <= len(options) <= 16:
                _fail(f'{where}: one_of has 2 to 16 options')
            return OneOfSchema(tuple(self.schema(option, f'{where}|{i}') for i, option in enumerate(options)))
        _fail(f'{where}: unknown schema type')

    @staticmethod
    def _names(raw, properties, where):
        if type(raw) is not list or any(type(n) is not str or n not in properties for n in raw) \
                or len(set(raw)) != len(raw):
            _fail(f'{where}: must list distinct declared properties')
        return frozenset(raw)


def _check_reference_cycles(table):
    """Reject a cycle of references and one_of options that passes through no container: it would recurse
    without consuming any report depth."""
    def edges(schema):
        if type(schema) is RefSchema:
            return [schema.resolve()]
        if type(schema) is OneOfSchema:
            return list(schema.options)
        return []

    for name, start in table.items():
        seen, stack = set(), [start]
        while stack:
            node = stack.pop()
            for target in edges(node):
                if target is start:
                    _fail(f'type {name}: a reference cycle passes through no container')
                if id(target) not in seen:
                    seen.add(id(target))
                    stack.append(target)


def build_definition(raw):
    """Validate one parsed definition and build it; raise DefinitionError."""
    _keys(raw, ('format', 'format_revision', 'name', 'recognition', 'limits', 'categories', 'types', 'root'),
          ('sanitized',))
    if raw['format'] != FORMAT or type(raw['format_revision']) is not int or raw['format_revision'] != FORMAT_REVISION:
        _fail('unsupported format or format revision')
    name = raw['name']
    if type(name) is not str or not _NAME.fullmatch(name):
        _fail('name does not match its pattern')
    recognition = raw['recognition']
    if type(recognition) is not dict or not 1 <= len(recognition) <= _MAX_RECOGNITION \
            or any(type(v) not in (str, int) for v in recognition.values()):
        _fail(f'recognition holds 1 to {_MAX_RECOGNITION} keys with text or integer values')
    _keys(raw['limits'], Limits.FIELDS, where='limits')
    limits = Limits(**{field: _integer(raw['limits'][field], f'limits {field}', 1) for field in Limits.FIELDS})
    if not limits.within(ENGINE_MAXIMUMS):
        _fail('a limit exceeds the engine maximum')
    if type(raw['categories']) is not dict or type(raw['types']) is not dict:
        _fail('categories and types must be objects')
    for group in ('categories', 'types'):
        if any(not _IDENTIFIER.fullmatch(n) for n in raw[group]):
            _fail(f'a name in {group} does not match its pattern')
    categories = {n: _category(n, value) for n, value in raw['categories'].items()}
    builder = _Builder(categories, frozenset(raw['types']))
    built = {n: builder.schema(value, f'type {n}') for n, value in raw['types'].items()}
    builder.table.update(built)
    _check_reference_cycles(builder.table)
    root = builder.schema(raw['root'], 'root')
    if type(root) is not ObjectSchema:
        _fail('root must be an object schema')
    sanitized = None
    if 'sanitized' in raw:
        _keys(raw['sanitized'], ('marker_key', 'marker_value', 'file_suffix'), where='sanitized')
        marker_key, marker_value, suffix = (raw['sanitized'][k] for k in ('marker_key', 'marker_value', 'file_suffix'))
        if type(suffix) is not str or not _SUFFIX.fullmatch(suffix):
            _fail('sanitized file_suffix does not match its pattern')
        marker = root.properties.get(marker_key) if type(marker_key) is str else None
        if (type(marker_value) is not str or type(marker) is not StringSchema
                or marker.category.values != frozenset([marker_value])
                or marker_key not in root.optional):
            _fail('the sanitized marker must be an optional root string in a one-value enumeration of its value')
        sanitized = Sanitized(marker_key, marker_value, suffix)
    return Definition(name, tuple(recognition.items()), limits, root, sanitized)


def validate_definition_file(path):
    """Read, parse and build one definition file under the engine's definition limits."""
    try:
        data = safe_json.read_bounded(path, DEFINITION_LIMITS.max_bytes)
        raw = safe_json.parse(data, DEFINITION_LIMITS)
    except safe_json.ReadingStop as stop:
        raise DefinitionError(f'the file could not be read within limits ({stop.kind.value})') from None
    return build_checked(raw)


def build_checked(raw):
    """build_definition with every failure normalized to DefinitionError (PR #46 review P-I1): the specific
    checks above name the rule broken; anything they did not foresee is still an invalid definition, never an
    exception that escapes the check, and its message is not kept."""
    try:
        return build_definition(raw)
    except DefinitionError:
        raise
    except Exception:
        raise DefinitionError('the definition could not be validated') from None


def load_definitions(directory):
    """Load every *.json definition in the trusted directory, in file-name order; raise DefinitionError if
    there is none, if any is invalid, or if two share a name."""
    try:
        files = sorted(p for p in Path(directory).iterdir() if p.suffix == '.json' and p.is_file())
    except OSError:
        raise DefinitionError('the trusted directory could not be listed') from None
    if not files:
        _fail('the trusted directory holds no definition')
    definitions = tuple(validate_definition_file(p) for p in files)
    if len({d.name for d in definitions}) != len(definitions):
        _fail('two definitions share a name')
    return definitions
