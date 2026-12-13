"""Inspect a local source without modifying it; owns source-file and probe-value validation."""
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def resolve_source_file(source):
    """Resolve a media source path; the source must be an existing regular file."""
    path = Path(source).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'Expected a media file, not a directory or special file: {path}')
    return path


def inspect_media(source):
    path = resolve_source_file(source)
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def probe_value(stream, field, default=None):
    """Parse an FFprobe rational or decimal field exactly.

    Malformed or undefined values (for example '0/0' or 'N/A') raise ValueError
    naming the field, so callers never see ZeroDivisionError from Fraction.
    Well-formed does not mean eligible: callers apply their own constraints.
    """
    raw = stream.get(field, default)
    if raw is None:
        raise ValueError(f'Stream {stream.get("index", "?")} has no {field} metadata')
    try:
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f'Stream {stream.get("index", "?")} has invalid {field} metadata: {raw!r}') from None


def source_signature(source):
    stat = Path(source).stat()
    return {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
