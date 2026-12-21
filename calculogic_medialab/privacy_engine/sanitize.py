"""Sanitized copies, published only after their exact bytes pass a recheck (format section 11; P-R4, P-C2).

Only privacy findings can be resolved, and only by the action the definition authorizes for that string. The
copy carries the definition's declared marker; it is serialized, written to a new temporary file beside its
destination, read back and checked again from those bytes, and only a clean recheck lets it be linked under the
destination name. An existing destination is never replaced. On any finding or error the temporary file is
removed, so no file appears under the destination name. The original report is never modified.
"""
import copy
import json
import os
import secrets
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from . import safe_json
from .check import inspect_bytes, inspect_file, load_trusted, read_limit
from .findings import Group
from .local_names import LocalNames


class Refusal(Enum):
    def __new__(cls, code, explanation):
        member = object.__new__(cls)
        member._value_ = code
        member.explanation = explanation
        return member

    NOT_CHECKED = ('not_checked', 'the report was not recognized and checked under a valid trusted definition.')
    NO_REPRESENTATION = ('no_representation', 'the definition declares no sanitized representation.')
    UNRESOLVED = ('unresolved', 'some findings have no authorized sanitization action.')
    DESTINATION_NAME = ('destination_name', 'the destination name does not end with the declared suffix.')
    DESTINATION_EXISTS = ('destination_exists', 'the destination already exists; it is never replaced.')
    RECHECK = ('recheck', 'the sanitized bytes did not pass the recheck.')
    WRITE_FAILED = ('write_failed', 'the copy could not be written and published at the destination.')


@dataclass(frozen=True)
class SanitizeOutcome:
    original: object  # the CheckResult of the original report
    published: bool
    refusal: object = None  # a Refusal when not published
    unresolved: tuple = ()  # findings that blocked the copy, by safe location
    changes: tuple = ()  # (location, 'replaced' | 'omitted')
    recheck: object = None  # the CheckResult of the copy's bytes


def _apply(report, remedies):
    copied = copy.deepcopy(report)
    for remedy in remedies:
        parent = copied
        for step in remedy.path[:-1]:
            parent = parent[step]
        if remedy.action == 'replace':
            parent[remedy.path[-1]] = remedy.replacement
        else:
            parent.pop(remedy.path[-1], None)
    return copied


def _dump(value, level, out):
    """JSON with two-space indentation, ASCII escapes, and every number as its original literal text (P-I4).
    The depth is bounded by the definition's limits."""
    if type(value) is safe_json.NumberText:
        out.append(value.text)
    elif value is None or type(value) in (bool, str):
        out.append(json.dumps(value, ensure_ascii=True))
    elif type(value) in (dict, list):
        pairs = list(value.items()) if type(value) is dict else [(None, item) for item in value]
        opening, closing = ('{', '}') if type(value) is dict else ('[', ']')
        if not pairs:
            out.append(opening + closing)
            return
        inner = '  ' * (level + 1)
        out.append(opening + '\n')
        for position, (key, item) in enumerate(pairs):
            out.append(inner + ('' if key is None else json.dumps(key, ensure_ascii=True) + ': '))
            _dump(item, level + 1, out)
            out.append(',\n' if position < len(pairs) - 1 else '\n')
        out.append('  ' * level + closing)
    else:  # only parsed JSON values and the definition's replacement texts reach here
        raise TypeError('not a JSON value')


def _serialize(report):
    out = []
    _dump(report, 0, out)
    return (''.join(out) + '\n').encode('ascii')


def _remove(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def sanitize_file(path, destination, definitions_dir, names=None):
    names = names or LocalNames()
    definitions = load_trusted(definitions_dir)  # loaded once: the original and the copy use the same ones
    outcome = inspect_file(path, definitions, names)
    original = outcome.result
    if outcome.definition is None:
        return SanitizeOutcome(original, False, Refusal.NOT_CHECKED)
    sanitized = outcome.definition.sanitized
    if sanitized is None:
        return SanitizeOutcome(original, False, Refusal.NO_REPRESENTATION)
    destination = Path(destination)
    if not destination.name.endswith(sanitized.file_suffix):
        return SanitizeOutcome(original, False, Refusal.DESTINATION_NAME)
    if os.path.lexists(destination):
        return SanitizeOutcome(original, False, Refusal.DESTINATION_EXISTS)
    unresolved = tuple(f for f in original.findings if f.group is not Group.PRIVACY or f.remedy is None)
    if unresolved:
        return SanitizeOutcome(original, False, Refusal.UNRESOLVED, unresolved)

    remedies, changes, seen = [], [], set()
    for finding in original.findings:
        if finding.remedy.path not in seen:
            seen.add(finding.remedy.path)
            remedies.append(finding.remedy)
            changes.append((finding.location, 'replaced' if finding.remedy.action == 'replace' else 'omitted'))
    # The copy starts from the exact bytes checked, parsed with every number's literal text kept, so no value
    # changes except by an authorized action (P-I4). The structure is the same as the checked report's.
    try:
        exact = safe_json.parse(outcome.data, outcome.definition.limits, keep_number_text=True)
    except safe_json.ReadingStop:
        return SanitizeOutcome(original, False, Refusal.NOT_CHECKED)
    copied = _apply(exact, remedies)
    copied[sanitized.marker_key] = sanitized.marker_value
    data = _serialize(copied)

    temporary = destination.parent / f'.{destination.name}.partial-{secrets.token_hex(8)}'
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o666)
    except OSError:
        return SanitizeOutcome(original, False, Refusal.WRITE_FAILED, changes=tuple(changes))
    try:
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            written = safe_json.read_bounded(temporary, read_limit(definitions))
        except (OSError, safe_json.ReadingStop):
            return SanitizeOutcome(original, False, Refusal.WRITE_FAILED, changes=tuple(changes))
        recheck = inspect_bytes(written, definitions, names).result
        if not recheck.clean or recheck.definition != original.definition:
            return SanitizeOutcome(original, False, Refusal.RECHECK, recheck.findings, tuple(changes), recheck)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            return SanitizeOutcome(original, False, Refusal.DESTINATION_EXISTS, changes=tuple(changes))
        except OSError:
            return SanitizeOutcome(original, False, Refusal.WRITE_FAILED, changes=tuple(changes))
        return SanitizeOutcome(original, True, changes=tuple(changes), recheck=recheck)
    finally:
        _remove(temporary)
