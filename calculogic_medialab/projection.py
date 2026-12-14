"""Read-only transcript projection onto an edit plan's edited timeline; see docs/ARCHITECTURE.md (projection.py).

Pure: no file is read. The caller observes current evidence through media.observe_file_evidence.
The binding policy here (P1-P3) is proposed in issue #24 and awaits owner approval.
No status or basis establishes asset identity, revision identity or extraction provenance; nothing is
rebound, stored or written back. Transcript text is never split: segment timing cannot say which words survive.
"""
from dataclasses import dataclass
from enum import Enum
from .editing import EditPlan, edit_mapping, plan_source_binding
from .identity import EvidenceOutcome, SizeMtimeEvidence, SourceBinding, check_evidence
from .mapping import RangeFragment, RangeProjection, TranslationMapping
from .temporal import TimeRange, ms_to_seconds
from .transcription import (TranscriptObservation, TranscriptProvenance, transcript_observations,
                            transcript_provenance, transcript_source_binding)


class LocatorRelation(Enum):
    SAME = 'same'            # the same recorded string: not proof of the same file
    DIFFERENT = 'different'  # different strings: not proof of different files (copies, hard links, moves)


class BindingStatus(Enum):
    CORROBORATED = 'corroborated'  # same locator and matching recorded weak evidence: agreement, not identity
    UNVERIFIED = 'unverified'      # nothing recorded contradicts it, and nothing corroborates it
    CONTRADICTED = 'contradicted'  # the recorded evidence differs


class ProjectionBasis(Enum):
    CORROBORATED = 'corroborated'  # projected on a corroborated binding
    ASSERTED = 'asserted'          # projected on the caller's explicit statement only


class Retention(Enum):
    RETAINED = 'retained'
    PARTIALLY_RETAINED = 'partially_retained'  # the whole text is context: which words survived is unknown
    REMOVED = 'removed'


@dataclass(frozen=True)
class BindingAssessment:
    """P1: the recorded bindings and the evidence observed now at the plan's locator (None: none was given).
    Every fact and the status (P2) are derived, so an assessment cannot contradict its own inputs."""
    plan_binding: SourceBinding
    transcript_binding: SourceBinding
    current: SizeMtimeEvidence

    def __post_init__(self):
        for binding in (self.plan_binding, self.transcript_binding):
            if not isinstance(binding, SourceBinding):
                raise ValueError(f'Expected a SourceBinding, not {binding!r}')
        if self.plan_binding.evidence is None:
            raise ValueError('An edit plan binding always records evidence')
        if self.current is not None and not isinstance(self.current, SizeMtimeEvidence):
            raise ValueError(f'Expected current evidence as SizeMtimeEvidence or None, not {self.current!r}')

    @property
    def locator_relation(self):
        same = self.plan_binding.locator == self.transcript_binding.locator
        return LocatorRelation.SAME if same else LocatorRelation.DIFFERENT

    @property
    def recorded(self):
        """The transcript's recorded evidence against the plan's: insufficient (v1), mismatch or match."""
        return check_evidence(self.transcript_binding.evidence, self.plan_binding.evidence)

    @property
    def current_check(self):
        """The plan's evidence against the current observation. Reported only: it never changes the status."""
        return check_evidence(self.plan_binding.evidence, self.current)

    @property
    def status(self):
        outcome = self.recorded.outcome
        if outcome is EvidenceOutcome.MISMATCH:
            return BindingStatus.CONTRADICTED
        if outcome is EvidenceOutcome.MATCH and self.locator_relation is LocatorRelation.SAME:
            return BindingStatus.CORROBORATED
        return BindingStatus.UNVERIFIED


def assess_transcript_binding(plan, document, current):
    """Assess whether a v1 or v2 transcript's source is the plan's source, from what both recorded."""
    if not isinstance(plan, EditPlan):
        raise ValueError(f'Expected an EditPlan, not {type(plan).__name__}')
    return BindingAssessment(plan_source_binding(plan), transcript_source_binding(document), current)


@dataclass(frozen=True)
class TranscriptFragment:
    """One mapped fragment of an observation: references the observation and the mapping occurrence. No text."""
    observation: TranscriptObservation
    fragment: RangeFragment


@dataclass(frozen=True)
class ObservationProjection:
    observation: TranscriptObservation
    projection: RangeProjection

    @property
    def fragments(self):
        return tuple(TranscriptFragment(self.observation, f) for f in self.projection.fragments)

    @property
    def unmapped(self):
        return self.projection.unmapped

    @property
    def retention(self):
        if not self.projection.fragments:
            return Retention.REMOVED
        return Retention.PARTIALLY_RETAINED if self.projection.unmapped else Retention.RETAINED


@dataclass(frozen=True)
class TranscriptProjection:
    assessment: BindingAssessment
    basis: ProjectionBasis
    provenance: TranscriptProvenance
    mapping: TranslationMapping
    observations: tuple

    @property
    def fragments(self):
        """Every fragment, ordered by observation, then segment order."""
        return tuple(f for o in self.observations for f in o.fragments)


def _basis(assessment, assert_same_source):
    """P3: corroborated projects as such; any other status needs the caller's explicit assertion."""
    if type(assert_same_source) is not bool:
        raise ValueError(f'Expected assert_same_source as a bool, not {assert_same_source!r}')
    if assessment.status is BindingStatus.CORROBORATED:
        return ProjectionBasis.CORROBORATED
    if assert_same_source:
        return ProjectionBasis.ASSERTED
    raise ValueError(f'Transcript source binding is {assessment.status.value}; projecting it needs an explicit '
                     'assertion that its source times are times in the plan\'s source')


def project_transcript(plan, document, assessment, assert_same_source=False):
    """Project every observation's source range through the plan's source -> edited mapping. Read-only."""
    if not isinstance(assessment, BindingAssessment):
        raise ValueError(f'Expected a BindingAssessment, not {assessment!r}')
    if assess_transcript_binding(plan, document, assessment.current) != assessment:
        raise ValueError('The assessment was made for another plan or transcript')
    basis = _basis(assessment, assert_same_source)
    provenance, observations = transcript_provenance(document), transcript_observations(document)
    mapping = edit_mapping(plan)
    projected = tuple(ObservationProjection(o, mapping.project(TimeRange(
        mapping.from_domain, ms_to_seconds(o.source_range.start_ms), ms_to_seconds(o.source_range.end_ms))))
        for o in observations)
    return TranscriptProjection(assessment, basis, provenance, mapping, projected)
