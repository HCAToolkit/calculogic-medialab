"""Inspect a local source without modifying it."""
import json
import subprocess
from pathlib import Path


def inspect_media(source):
    path = Path(source).resolve(strict=True)
    if not path.is_file():
        raise ValueError('Expected a file')
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def source_signature(source):
    stat = Path(source).stat()
    return {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
