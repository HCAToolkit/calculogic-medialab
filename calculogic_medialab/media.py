"""Inspect a local source without modifying it; owns source-file and probe-value validation."""
import errno
import json
import os
import re
import stat
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from .identity import FileLocator, SizeMtimeEvidence


def _is_legacy_symlink_loop(exc):
    """True only for CPython's pre-3.13 Path.resolve diagnostic: RuntimeError("Symlink loop from ...")."""
    return (sys.version_info < (3, 13) and type(exc) is RuntimeError
            and str(exc).startswith('Symlink loop from '))


def resolve_source_file(source):
    """Resolve a media source path; the source must be an existing regular file."""
    unresolved = Path(source)
    try:
        path = unresolved.resolve(strict=True)
    except RuntimeError as exc:
        # Before Python 3.13 a symbolic-link loop is reported as RuntimeError; report it as the
        # OSError (ELOOP) that 3.13+ raises (issue #22). Any other RuntimeError propagates.
        if not _is_legacy_symlink_loop(exc):
            raise
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(unresolved)) from exc
    if not path.is_file():
        raise ValueError(f'Expected a media file, not a directory or special file: {path}')
    return path


def inspect_media(source):
    path = resolve_source_file(source)
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


# Accepted FFprobe value representations; see docs/ARCHITECTURE.md (media.py).
# [0-9] rather than \d: only ASCII digits, as FFprobe emits.
_RATIONAL = re.compile(r'[+-]?[0-9]+/[0-9]+')
_DECIMAL = re.compile(r'[+-]?[0-9]+(?:\.[0-9]+)?')


def probe_value(stream, field, default=None, *, label=None):
    """Parse an FFprobe rational or decimal field exactly.

    Accepts only rational ('30000/1001') or decimal ('-0.021000') strings and
    non-bool ints. Anything else, including '0/0', 'N/A', floats and other
    types, raises ValueError naming the field and its owner (`label`, default
    'Stream <index>'). Well-formed does not mean eligible: callers apply their
    own constraints.
    """
    raw = stream.get(field, default)
    where = label or f'Stream {stream.get("index", "?")}'
    if raw is None:
        raise ValueError(f'{where} has no {field} metadata')
    if type(raw) is int:
        return Fraction(raw)
    if isinstance(raw, str) and _DECIMAL.fullmatch(raw):
        return Fraction(raw)
    if isinstance(raw, str) and _RATIONAL.fullmatch(raw) and int(raw.split('/')[1]) != 0:
        return Fraction(raw)
    raise ValueError(f'{where} has invalid {field} metadata: {raw!r}')


def source_signature(source):
    stat = Path(source).stat()
    return {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def observe_regular_file(path):
    """Weak revision evidence from one stat of `path`, taken only if that same stat shows a regular file.
    Coherent, not immutable: the file can change right after the stat."""
    result = os.stat(path)  # follows symbolic links; OSError (for example a vanished file) propagates
    if not stat.S_ISREG(result.st_mode):
        raise ValueError(f'Expected a media file, not a directory or special file: {path}')
    return SizeMtimeEvidence(result.st_size, result.st_mtime_ns)


def observe_file_evidence(locator):
    """Weak revision evidence for the file at `locator` now, or None if its stat fails or does not show a
    regular file (missing, vanished, a symbolic-link loop, a directory or a special file). The locator is
    already absolute and the stat follows links, so it is not resolved. Comparing evidence belongs to identity.py."""
    if not isinstance(locator, FileLocator):
        raise ValueError(f'Expected a FileLocator, not {locator!r}')
    try:
        return observe_regular_file(locator.path)
    except (OSError, ValueError):
        return None
