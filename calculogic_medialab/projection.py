"""Read-only transcript projection onto an edit plan's edited timeline; see docs/ARCHITECTURE.md (projection.py).

Pure: no file is read. The caller observes current evidence through media.observe_file_evidence.
The binding policy here (P1-P3) was approved by the owner on PR #25 (issue #24). It authorizes read-only historical
projection only, not automatic rebinding, content identity verification, extraction provenance or render eligibility.
No status or basis establishes asset identity, revision identity or extraction provenance; nothing is
rebound, stored or written back. Transcript text is never split: segment timing cannot say which words survive.
"""
from dataclasses import dataclass
from enum import Enum
from .editing import EditPlan, edit_mapping, plan_source_binding
from .identity import EvidenceOutcome, SizeMtimeEvidence, SourceBinding, check_evidence
from .mapping import RangeFragment, RangeProjection, TranslationMapping
from .temporal import DomainKind, TimeRange, ms_to_seconds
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


class CurrentEvidence(Enum):
    NOT_CHECKED = 'not_checked'  # no observation of the plan's locator was attempted


NOT_CHECKED = CurrentEvidence.NOT_CHECKED


class Retention(Enum):
    RETAINED = 'retained'
    PARTIALLY_RETAINED = 'partially_retained'  # the whole text is context: which words survived is unknown
    REMOVED = 'removed'


@dataclass(frozen=True)
class BindingAssessment:
    """P1: a comparison of two recorded source bindings, the plan's and the transcript's, not of whole artifacts.
    `current` is what an attempted observation of the plan's locator returned (None: no evidence) or NOT_CHECKED.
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
        if self.current is not NOT_CHECKED and self.current is not None and not isinstance(self.current, SizeMtimeEvidence):
            raise ValueError(f'Expected current evidence as SizeMtimeEvidence, None or NOT_CHECKED, not {self.current!r}')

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
        """The plan's evidence against the current observation, or None when NOT_CHECKED. Reported only: it never
        changes the status."""
        if self.current is NOT_CHECKED:
            return None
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
    """Compare the source bindings a plan and a v1 or v2 transcript recorded. `current` is required: evidence or
    None from an attempted observation of the plan's locator, or NOT_CHECKED. No I/O happens here."""
    if not isinstance(plan, EditPlan):
        raise ValueError(f'Expected an EditPlan, not {type(plan).__name__}')
    return BindingAssessment(plan_source_binding(plan), transcript_source_binding(document), current)


def _seconds(source_range):
    return ms_to_seconds(source_range.start_ms), ms_to_seconds(source_range.end_ms)


def _source_to_edited(from_domain, to_domain, what):
    """Standalone kind check only; whether the domains are one plan's mapping's is TranscriptProjection's check."""
    if (from_domain.kind, to_domain.kind) != (DomainKind.SOURCE, DomainKind.EDITED):
        raise ValueError(f'Expected {what} from a source domain to an edited domain')


@dataclass(frozen=True)
class TranscriptFragment:
    """One mapped fragment of an observation: references the observation and the mapping occurrence. No text."""
    observation: TranscriptObservation
    fragment: RangeFragment

    def __post_init__(self):
        if not isinstance(self.observation, TranscriptObservation) or not isinstance(self.fragment, RangeFragment):
            raise ValueError('Expected a TranscriptObservation and a RangeFragment')
        _source_to_edited(self.fragment.from_range.domain, self.fragment.to_range.domain, 'a fragment')
        start, end = _seconds(self.observation.source_range)
        if not start <= self.fragment.from_range.start < self.fragment.from_range.end <= end:
            raise ValueError("A fragment must lie within its observation's source range")


@dataclass(frozen=True)
class ObservationProjection:
    """An observation and the projection of exactly its own source range."""
    observation: TranscriptObservation
    projection: RangeProjection

    def __post_init__(self):
        if not isinstance(self.observation, TranscriptObservation) or not isinstance(self.projection, RangeProjection):
            raise ValueError('Expected a TranscriptObservation and a RangeProjection')
        _source_to_edited(self.projection.query.domain, self.projection.to_domain, 'a projection')
        if (self.projection.query.start, self.projection.query.end) != _seconds(self.observation.source_range):
            raise ValueError("The projection's query must be the observation's source range")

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
    """A projection result. It cannot claim a basis its own assessment contradicts, but it is not proof that a
    caller made an assertion."""
    assessment: BindingAssessment
    basis: ProjectionBasis
    provenance: TranscriptProvenance
    mapping: TranslationMapping
    observations: tuple

    def __post_init__(self):
        if not isinstance(self.assessment, BindingAssessment) or not isinstance(self.basis, ProjectionBasis):
            raise ValueError('Expected a BindingAssessment and a ProjectionBasis')
        corroborated = self.assessment.status is BindingStatus.CORROBORATED
        if (self.basis is ProjectionBasis.CORROBORATED) != corroborated:
            raise ValueError(f'Basis {self.basis.value} contradicts binding status {self.assessment.status.value}')
        if not isinstance(self.provenance, TranscriptProvenance) or not isinstance(self.mapping, TranslationMapping):
            raise ValueError('Expected a TranscriptProvenance and a TranslationMapping')
        if (self.mapping.from_domain.kind, self.mapping.to_domain.kind) != (DomainKind.SOURCE, DomainKind.EDITED):
            raise ValueError('Expected a source -> edited mapping')
        if type(self.observations) is not tuple or not all(isinstance(o, ObservationProjection) for o in self.observations):
            raise ValueError('Expected observations as a tuple of ObservationProjection')
        offset = self.provenance.sample_offset_ms
        for position, item in enumerate(self.observations):
            observation, projection = item.observation, item.projection
            if observation.index != position:
                raise ValueError('Observations must be every segment, in document order')
            sample, source = observation.sample_range, observation.source_range
            if (sample.start_ms + offset, sample.end_ms + offset) != (source.start_ms, source.end_ms):
                raise ValueError(f'Observation {position}: sample times plus sample_offset_ms differ from its source range')
            if projection.query.domain != self.mapping.from_domain or projection != self.mapping.project(projection.query):
                raise ValueError(f'Observation {position}: the projection does not agree with the mapping')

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
        raise ValueError("The assessment compared another recorded source binding than this plan's or transcript's")
    basis = _basis(assessment, assert_same_source)
    provenance, observations = transcript_provenance(document), transcript_observations(document)
    mapping = edit_mapping(plan)
    projected = tuple(ObservationProjection(o, mapping.project(TimeRange(
        mapping.from_domain, ms_to_seconds(o.source_range.start_ms), ms_to_seconds(o.source_range.end_ms))))
        for o in observations)
    return TranscriptProjection(assessment, basis, provenance, mapping, projected)
