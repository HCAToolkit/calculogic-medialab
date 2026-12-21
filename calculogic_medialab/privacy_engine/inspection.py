"""Structure, category and privacy checks of a parsed report against one definition (format sections 7 to 9).

The checks walk the report and the schema together. A `one_of` tries its options in order in trial mode, which
stops at the first structure finding, and continues under the first option that matches with none. Privacy
findings never decide an option; they are collected with the option that is chosen. Text that matched a category
that is not free text is not scanned for path-like content (P-R1); local names are looked for in every string
and every key.
"""
from .definition import (ArraySchema, BooleanSchema, MapSchema, NullSchema, NumberSchema, ObjectSchema,
                         OneOfSchema, RefSchema, StringSchema)
from .findings import Finding, FindingKind, Remedy
from .path_rules import path_like


class _Mismatch(Exception):
    """Raised in trial mode at the first structure finding."""


class _Collector:
    __slots__ = ('trial', 'structure', 'privacy')

    def __init__(self, trial):
        self.trial = trial
        self.structure = []
        self.privacy = []

    def add_structure(self, kind, location):
        if self.trial:
            raise _Mismatch()
        self.structure.append(Finding(kind, location))

    def merge(self, other):
        self.structure.extend(other.structure)
        self.privacy.extend(other.privacy)


def _child(location, name):
    return f'{location}.{name}'


class Inspection:
    """The findings of one report under one definition, in document order: structure, then privacy."""

    def __init__(self, structure, privacy):
        self.structure = tuple(structure)
        self.privacy = tuple(privacy)


def inspect(report, definition, names):
    collector = _Collector(trial=False)
    _Inspector(names).validate(report, definition.root, '$', (), None, collector)
    privacy, seen = [], set()
    for finding in collector.privacy:  # one finding per kind and location
        if (finding.kind, finding.location) not in seen:
            seen.add((finding.kind, finding.location))
            privacy.append(finding)
    return Inspection(collector.structure, privacy)


class _Inspector:
    def __init__(self, names):
        self.names = names

    def validate(self, value, schema, location, path, omit, out):
        """`omit` is a Remedy for removing the enclosing optional property, when the definition authorizes it;
        it applies to a string that is that property's direct value, through references and options."""
        while type(schema) is RefSchema:
            schema = schema.resolve()
        kind = type(schema)
        if kind is OneOfSchema:
            return self._one_of(value, schema, location, path, omit, out)
        if kind is StringSchema:
            return self._string(value, schema, location, path, omit, out)
        if kind is ObjectSchema:
            return self._object(value, schema, location, path, out)
        if kind is MapSchema:
            return self._map(value, schema, location, path, out)
        if kind is ArraySchema:
            return self._array(value, schema, location, path, out)
        if kind is NullSchema:
            ok = value is None
        elif kind is BooleanSchema:
            ok = type(value) is bool
        elif kind is NumberSchema:
            ok = type(value) in (int, float)
        else:  # the remaining schema type, IntegerSchema
            ok = type(value) is int
            if ok and ((schema.minimum is not None and value < schema.minimum)
                       or (schema.maximum is not None and value > schema.maximum)):
                out.add_structure(FindingKind.OUT_OF_RANGE, location)
                return
        if not ok:
            out.add_structure(FindingKind.WRONG_TYPE, location)
            self.scan_unvalidated(value, location, out)

    def _one_of(self, value, schema, location, path, omit, out):
        for option in schema.options:
            trial = _Collector(trial=True)
            try:
                self.validate(value, option, location, path, omit, trial)
            except _Mismatch:
                continue
            out.merge(trial)
            return
        out.add_structure(FindingKind.NO_PERMITTED_FORM, location)
        self.scan_unvalidated(value, location, out)

    def _string(self, value, schema, location, path, omit, out):
        if type(value) is not str:
            out.add_structure(FindingKind.WRONG_TYPE, location)
            self.scan_unvalidated(value, location, out)
            return
        matched = schema.category.matches(value)
        if not matched:
            out.add_structure(FindingKind.OUT_OF_CATEGORY, location)
        if schema.replace_with is not None:
            remedy = Remedy('replace', path, schema.replace_with)
        else:
            remedy = omit
        self._scan_text(value, location, out, scan_paths=not matched or schema.category.free_text, remedy=remedy)

    def _object(self, value, schema, location, path, out):
        if type(value) is not dict:
            out.add_structure(FindingKind.WRONG_TYPE, location)
            self.scan_unvalidated(value, location, out)
            return
        undeclared = [key for key in value if key not in schema.properties]
        for number, key in enumerate(undeclared, 1):
            out.add_structure(FindingKind.UNDECLARED_KEY, f'<undeclared key #{number} under {location}>')
        for number, name in enumerate(schema.properties, 1):
            if name not in value and name not in schema.optional:  # no place in the report: definition order
                where, _ = self._declared_location(location, name, lambda: f'<missing property #{number}>')
                out.add_structure(FindingKind.MISSING_KEY, where)
        for number, key in enumerate(undeclared, 1):
            where = f'<undeclared key #{number} under {location}>'
            self._scan_text(key, where, out, scan_paths=True, remedy=None)
            self.scan_unvalidated(value[key], where, out)
        for name, child_schema in schema.properties.items():
            if name in value:
                where, withheld = self._declared_location(
                    location, name, lambda: f'<key #{list(value).index(name) + 1}>')
                if withheld:
                    out.privacy.append(Finding(FindingKind.LOCAL_NAME, where, detail=name))
                omit = Remedy('omit', path + (name,)) if name in schema.omit_when_sanitizing else None
                self.validate(value[name], child_schema, where, path + (name,), omit, out)

    def _declared_location(self, location, name, reference):
        """The one rule for a declared property's location, present or missing (format section 9, P-I3): its
        declared name, unless the name holds a local name; then `reference()`, an ordinal that discloses nothing.
        Returns the location and whether the name was withheld."""
        if self.names.found_in(name):
            return f'{location}.{reference()}', True
        return _child(location, name), False

    def _map(self, value, schema, location, path, out):
        if type(value) is not dict:
            out.add_structure(FindingKind.WRONG_TYPE, location)
            self.scan_unvalidated(value, location, out)
            return
        if schema.max_entries is not None and len(value) > schema.max_entries:
            out.add_structure(FindingKind.OUT_OF_RANGE, location)
        for number, (key, child) in enumerate(value.items(), 1):
            matched = schema.keys.matches(key)
            # Only a key fixed by an enumeration is definition text; a pattern-matched key is report data (P-I3).
            safe = matched and schema.keys.values is not None and not self.names.found_in(key)
            where = _child(location, key) if safe else f'{location}.<key #{number}>'
            if not matched:
                out.add_structure(FindingKind.OUT_OF_CATEGORY, where)
            self._scan_text(key, where, out, scan_paths=not matched or schema.keys.free_text, remedy=None)
            self.validate(child, schema.values, where, path + (key,), None, out)

    def _array(self, value, schema, location, path, out):
        if type(value) is not list:
            out.add_structure(FindingKind.WRONG_TYPE, location)
            self.scan_unvalidated(value, location, out)
            return
        if schema.max_items is not None and len(value) > schema.max_items:
            out.add_structure(FindingKind.OUT_OF_RANGE, location)
        for index, child in enumerate(value):
            self.validate(child, schema.items, f'{location}[{index}]', path + (index,), None, out)

    def _scan_text(self, text, location, out, scan_paths, remedy):
        if scan_paths and path_like(text):
            out.privacy.append(Finding(FindingKind.PATH_LIKE_TEXT, location, detail=text, remedy=remedy))
        if self.names.found_in(text):
            out.privacy.append(Finding(FindingKind.LOCAL_NAME, location, detail=text, remedy=remedy))

    def scan_unvalidated(self, value, location, out):
        """Privacy scan of content no schema accepted: every key and string, all reported at `location`."""
        stack = [value]
        while stack:
            current = stack.pop()
            if type(current) is str:
                self._scan_text(current, location, out, scan_paths=True, remedy=None)
            elif type(current) is dict:
                for key, child in current.items():
                    self._scan_text(key, location, out, scan_paths=True, remedy=None)
                    stack.append(child)
            elif type(current) is list:
                stack.extend(current)
