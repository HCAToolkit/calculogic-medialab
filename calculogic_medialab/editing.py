"""Versioned edit intent; independent of render command construction."""
from dataclasses import asdict, dataclass
from pathlib import Path
from .identity import FileLocator, SizeMtimeEvidence, SourceBinding
from .mapping import MappingSegment, TranslationMapping
from .temporal import DomainKey, DomainKind, OperationScope, SourceRange, TimeRange, ms_to_seconds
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


# Read-only adaptation (issue #24, S5d); docs/ARCHITECTURE.md (editing.py). Edit plan v1 is unchanged.

def _edit_plan(plan):
    if not isinstance(plan, EditPlan):
        raise ValueError(f'Expected an EditPlan, not {type(plan).__name__}')
    return plan


def plan_source_binding(plan):
    """What the plan recorded about its source: a locator and weak evidence. No identity is assigned."""
    plan = _edit_plan(plan)
    return SourceBinding(FileLocator(plan.source), SizeMtimeEvidence(plan.size_bytes, plan.mtime_ns))


def edit_mapping(plan, scope=None):
    """Source -> edited mapping of the keep ranges, laid end to end from edited 0 in plan order; keep range n is
    occurrence kn. Edit intent, not render realization: no probe, grid quantization or output frame is involved.
    Without a scope a new OperationScope is made, so two adaptations never share domains by accident."""
    plan = _edit_plan(plan)
    if scope is None:
        scope = OperationScope('edit plan v1')
    source, edited = DomainKey(DomainKind.SOURCE, scope), DomainKey(DomainKind.EDITED, scope)
    segments, cursor = [], ms_to_seconds(0)
    for n, keep in enumerate(plan.keep, start=1):
        start, end = ms_to_seconds(keep.start_ms), ms_to_seconds(keep.end_ms)
        segments.append(MappingSegment(f'k{n}', TimeRange(source, start, end), TimeRange(edited, cursor, cursor + end - start)))
        cursor += end - start
    return TranslationMapping(source, edited, tuple(segments))
