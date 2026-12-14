"""Media identity values; see docs/ARCHITECTURE.md (identity.py) and docs/TEMPORAL_AND_MEDIA_IDENTITY.md section 5.

Pure values with no I/O and no dependency on temporal values. Collecting evidence is media.py's job.
Deliberately absent: asset and revision identifiers (U4), hashing (U5) and a registry (U6).
"""
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePath
from typing import ClassVar


@dataclass(frozen=True)
class FileLocator:
    """Where a revision can be read on this machine now. Machine-local, never committed, never an identity."""
    path: str

    def __post_init__(self):
        if type(self.path) is not str or not PurePath(self.path).is_absolute():
            raise ValueError(f'Expected an absolute path string as a file locator, not {self.path!r}')


def _int(value, what, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f'Expected {what}, not {value!r}')
    return value


@dataclass(frozen=True)
class SizeMtimeEvidence:
    """Weak revision evidence: detects changes, does not identify content. Content can change while both
    values are kept, and copying or a coarser filesystem can change mtime_ns without changing content."""
    KIND: ClassVar[str] = 'size_mtime'
    STRENGTH: ClassVar[str] = 'weak'
    size_bytes: int
    mtime_ns: int

    def __post_init__(self):
        _int(self.size_bytes, 'a nonnegative integer size in bytes', minimum=0)
        _int(self.mtime_ns, 'an integer modification time in nanoseconds')

    def to_dict(self):
        return {'kind': self.KIND, 'size_bytes': self.size_bytes, 'mtime_ns': self.mtime_ns}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != {'kind', 'mtime_ns', 'size_bytes'} or data['kind'] != cls.KIND:
            raise ValueError(f'Expected {cls.KIND} evidence with kind, size_bytes and mtime_ns, not {data!r}')
        return cls(data['size_bytes'], data['mtime_ns'])


class EvidenceOutcome(Enum):
    INSUFFICIENT = 'insufficient'  # nothing recorded: reading the locator cannot help
    UNAVAILABLE = 'unavailable'    # the locator gives no evidence now
    MISMATCH = 'mismatch'          # content or only metadata changed
    MATCH = 'match'                # evidence agrees; with weak evidence, not proof of identical content


def _outcome_for(recorded, observed):
    """The one outcome rule, in order: insufficient, unavailable, mismatch, match."""
    for value in (recorded, observed):
        if value is not None and not isinstance(value, SizeMtimeEvidence):
            raise ValueError(f'Expected SizeMtimeEvidence or None, not {value!r}')
    if recorded is None:
        return EvidenceOutcome.INSUFFICIENT
    if observed is None:
        return EvidenceOutcome.UNAVAILABLE
    return EvidenceOutcome.MISMATCH if recorded != observed else EvidenceOutcome.MATCH


@dataclass(frozen=True)
class EvidenceCheck:
    """An outcome with the evidence it was decided from. It binds, rebinds and rewrites nothing.
    Constructing one directly is checked against the same rule as check_evidence."""
    outcome: EvidenceOutcome
    recorded: SizeMtimeEvidence
    observed: SizeMtimeEvidence

    def __post_init__(self):
        if not isinstance(self.outcome, EvidenceOutcome):
            raise ValueError(f'Expected an EvidenceOutcome, not {self.outcome!r}')
        expected = _outcome_for(self.recorded, self.observed)
        if self.outcome is not expected:
            raise ValueError(f'Outcome {self.outcome.value} contradicts the evidence, which gives {expected.value}')


def check_evidence(recorded, observed):
    """Compare recorded evidence with evidence observed at a locator now (None: the locator gave none)."""
    return EvidenceCheck(_outcome_for(recorded, observed), recorded, observed)


@dataclass(frozen=True)
class SourceBinding:
    """What an artifact recorded about its source. No revision identity: the identifier scheme (U4) is
    undecided, so none is assigned or fabricated. Evidence is None when none was recorded."""
    locator: FileLocator
    evidence: SizeMtimeEvidence = None

    def __post_init__(self):
        if not isinstance(self.locator, FileLocator):
            raise ValueError(f'Expected a FileLocator, not {self.locator!r}')
        if self.evidence is not None and not isinstance(self.evidence, SizeMtimeEvidence):
            raise ValueError(f'Expected SizeMtimeEvidence or None, not {self.evidence!r}')

    def to_dict(self):
        return {'locator': self.locator.path, 'evidence': None if self.evidence is None else self.evidence.to_dict()}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != {'evidence', 'locator'}:
            raise ValueError(f'Expected a source binding with locator and evidence, not {data!r}')
        evidence = None if data['evidence'] is None else SizeMtimeEvidence.from_dict(data['evidence'])
        return cls(FileLocator(data['locator']), evidence)
