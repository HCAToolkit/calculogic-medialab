"""One privacy check of one report's exact bytes (format sections 4, 5 and 10; clarification P-C3).

The report is read once; its digest, parsing and every check use those same bytes, and the result applies only to
the bytes with that digest. The check fails closed: a clean result needs valid trusted definitions, a report read
and parsed within limits, exactly one matching definition and no finding. An unexpected internal error becomes the
fixed check_failed finding; its message is never shown.
"""
import hashlib
from dataclasses import dataclass

from . import safe_json
from .definition import DefinitionError, load_definitions
from .findings import Finding, FindingKind
from .inspection import inspect
from .local_names import LocalNames
from .safe_json import Limits, ReadingStop


@dataclass(frozen=True)
class CheckResult:
    digest: object  # SHA-256 hex of the checked bytes, or None when they were not read in full
    definition: object  # the recognized definition's name, or None
    recognized: bool
    structure_checked: bool
    privacy_checked: bool
    findings: tuple
    local_name_count: int

    @property
    def clean(self):
        return self.recognized and self.structure_checked and self.privacy_checked and not self.findings

    def in_group(self, group):
        return tuple(f for f in self.findings if f.group is group)


@dataclass(frozen=True)
class _Outcome:
    """A result with what sanitization needs; internal to the engine."""
    result: CheckResult
    report: object = None
    definition: object = None
    data: bytes = None  # the exact bytes checked


def _stopped(kind, names, digest=None):
    return _Outcome(CheckResult(digest, None, False, False, False, (Finding(kind, '$'),), len(names)))


def read_limit(definitions):
    return max(d.limits.max_bytes for d in definitions)


def _parse_limits(definitions):
    """The most permissive limits among the trusted definitions, used before recognition."""
    return Limits(**{name: max(getattr(d.limits, name) for d in definitions) for name in Limits.FIELDS})


def inspect_bytes(data, definitions, names):
    """Check bytes already read once under the trusted definitions; return an _Outcome."""
    digest = hashlib.sha256(data).hexdigest()
    try:
        try:
            report = safe_json.parse(data, _parse_limits(definitions))
        except ReadingStop as stop:
            return _stopped(stop.kind, names, digest)
        matches = [d for d in definitions if d.recognizes(report)]
        if not matches:
            return _stopped(FindingKind.NOT_RECOGNIZED, names, digest)
        if len(matches) > 1:
            return _stopped(FindingKind.DEFINITIONS_AMBIGUOUS, names, digest)
        definition = matches[0]
        try:  # the recognized definition's own limits
            if len(data) > definition.limits.max_bytes:
                raise ReadingStop(FindingKind.FILE_TOO_LARGE)
            safe_json.parse(data, definition.limits)
        except ReadingStop as stop:
            result = CheckResult(digest, definition.name, True, False, False, (Finding(stop.kind, '$'),), len(names))
            return _Outcome(result)
        inspection = inspect(report, definition, names)
        result = CheckResult(digest, definition.name, True, True, True,
                             inspection.structure + inspection.privacy, len(names))
        return _Outcome(result, report, definition, data)
    except Exception:  # fail closed; the message may hold report text and is never shown
        return _stopped(FindingKind.CHECK_FAILED, names, digest)


def check_bytes(data, definitions, names=None):
    return inspect_bytes(data, definitions, names or LocalNames()).result


def load_trusted(definitions_dir):
    """The trusted definitions, or None when any is invalid (the result is then never clean)."""
    try:
        return load_definitions(definitions_dir)
    except DefinitionError:
        return None
    except Exception:  # a last boundary (P-I1): never a traceback or an exception message
        return None


def inspect_file(path, definitions, names):
    """Read the report once, bounded, and check it; `definitions` is None when any trusted one is invalid."""
    if definitions is None:
        return _stopped(FindingKind.DEFINITION_INVALID, names)
    try:
        data = safe_json.read_bounded(path, read_limit(definitions))
    except ReadingStop as stop:
        return _stopped(stop.kind, names)
    return inspect_bytes(data, definitions, names)


def check_file(path, definitions_dir, names=None):
    """Check one report file against the definitions in the consumer's trusted directory."""
    return inspect_file(path, load_trusted(definitions_dir), names or LocalNames()).result

