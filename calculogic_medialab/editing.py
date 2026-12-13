"""Versioned edit intent; independent of render command construction."""
from dataclasses import asdict, dataclass
from pathlib import Path
from .temporal import SourceRange
from .media import resolve_source_file, source_signature


@dataclass(frozen=True)
class EditPlan:
    source: str
    size_bytes: int
    mtime_ns: int
    keep: tuple[SourceRange, ...]

    def __post_init__(self):
        if not Path(self.source).is_absolute():
            raise ValueError('Source path must be absolute')
        if not 1 <= len(self.keep) <= 32:
            raise ValueError('Expected 1–32 keep ranges')
        for r in self.keep:
            r.frame_bounds_30()
        if any(a.end_ms > b.start_ms for a, b in zip(self.keep, self.keep[1:])):
            raise ValueError('Ranges must be ordered and non-overlapping')

    @property
    def duration_ms(self):
        return sum(r.duration_ms for r in self.keep)

    def to_dict(self):
        return {'version': 1, 'time_domain': 'source_ms', 'source': self.source,
                'size_bytes': self.size_bytes, 'mtime_ns': self.mtime_ns,
                'keep': [asdict(r) for r in self.keep]}

    @classmethod
    def from_dict(cls, data):
        if data['version'] != 1 or data['time_domain'] != 'source_ms':
            raise ValueError('Unsupported edit plan contract')
        return cls(data['source'], data['size_bytes'], data['mtime_ns'], tuple(SourceRange(**r) for r in data['keep']))


def create_plan(source, ranges):
    path = resolve_source_file(source)
    return EditPlan(str(path), **source_signature(path), keep=tuple(ranges))
