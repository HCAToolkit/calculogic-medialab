"""Source time origin, offsets and presentation extents derived from one observation set (slice B2).

This implements TEMPORAL_AND_MEDIA_IDENTITY.md 3.3.1 and 3.3.2: zero is the anchor video stream's first decoded
presented pts, and each stream's decoded presentation positions map by t_source = p_s * b_s - p_a * b_a, exactly.

The derivation is pure. It reads one `StreamTimingObservations` and returns either an `OriginIndeterminate` or a
`SourceTimeDerivation`; it runs no provider, renders nothing, reads no plan and serializes nothing. Observation
wrappers (`Measured`, `Inferred`, `Reported`, `Unknown`) are kept unchanged: they own qualifications and
coordinates, and nothing derived here upgrades them.
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .identity import EvidenceOutcome
from .media_observations import (
    CoordinateSystem, DecodeSelection, DecodedInclusion, FramePassCoverage, Inferred, Measured,
    ObservationOperation, PassExecution, PassKind, PassRef, Quantity, Reported, StreamRef, StreamTimingObservations,
    TimeBase, Unknown)
from .temporal import DomainKey, DomainKind, MediaTime, OperationScope


class SourceTimeOutcome(Enum):
    """The named indeterminate outcomes of 3.3.1, spelled as there."""
    NO_CANDIDATE_ANCHOR = 'no_candidate_anchor'
    AMBIGUOUS_ANCHOR = 'ambiguous_anchor'
    INVALID_ANCHOR_SELECTION = 'invalid_anchor_selection'
    ANCHOR_EXCLUDED = 'anchor_excluded'
    ANCHOR_PASS_INCOMPLETE = 'anchor_pass_incomplete'
    ANCHOR_EMPTY = 'anchor_empty'
    ANCHOR_PTS_UNAVAILABLE = 'anchor_pts_unavailable'
    TIME_BASE_UNUSABLE = 'time_base_unusable'
    STREAM_UNAVAILABLE = 'stream_unavailable'
    FIRST_UNAVAILABLE = 'first_unavailable'
    TERMINAL_UNAVAILABLE = 'terminal_unavailable'
    NEGATIVE_OBSERVED_DIFFERENCE = 'negative_observed_difference'


O = SourceTimeOutcome
ORIGIN_OUTCOMES = frozenset((
    O.NO_CANDIDATE_ANCHOR, O.AMBIGUOUS_ANCHOR, O.INVALID_ANCHOR_SELECTION, O.ANCHOR_EXCLUDED,
    O.ANCHOR_PASS_INCOMPLETE, O.ANCHOR_EMPTY, O.ANCHOR_PTS_UNAVAILABLE, O.TIME_BASE_UNUSABLE))
# Outcomes that stand for a whole stream: every position of that stream carries the same one.
STREAM_LEVEL_OUTCOMES = frozenset((O.STREAM_UNAVAILABLE, O.TIME_BASE_UNUSABLE))
FIRST_OUTCOMES = STREAM_LEVEL_OUTCOMES | {O.FIRST_UNAVAILABLE}
TERMINAL_OUTCOMES = STREAM_LEVEL_OUTCOMES | {O.TERMINAL_UNAVAILABLE}
# Origin outcomes that concern one named stream (the anchor or the rejected selection).
_ORIGIN_STREAM_OUTCOMES = ORIGIN_OUTCOMES - {O.NO_CANDIDATE_ANCHOR, O.AMBIGUOUS_ANCHOR}

# The mapped quantities (B2-D4) and the observation wrapper each must arrive in.
MAPPED_QUANTITIES = {
    Quantity.FIRST_PRESENTED_PTS: Measured,
    Quantity.MIN_PRESENTED_PTS: Measured,
    Quantity.MAX_PRESENTED_END: Inferred,
}
_CAUSE_TYPES = (Unknown, Reported, Measured, PassExecution, FramePassCoverage, DecodedInclusion, DecodeSelection,
                StreamRef)


def _fail(message):
    raise ValueError(message)


def _exact(value, what):
    if type(value) is not Fraction:
        _fail(f'Expected an exact Fraction for {what}, not {value!r}')
    return value


class AnchorSelection(Enum):
    SINGLE_CANDIDATE = 'single_candidate'  # a structural count, not a stream role (U8)
    EXPLICIT = 'explicit'                  # an operation-local reference, never a persistent identity (U4, U8)


class Tier(Enum):
    MEASURED = 'measured'
    INFERRED = 'inferred'


@dataclass(frozen=True)
class Indeterminate:
    """A named outcome in place of a value, with the observations that caused it, kept unchanged. `stream` is the
    stream it concerns, or None for an origin outcome that concerns no single stream."""
    outcome: SourceTimeOutcome
    stream: StreamRef = None
    causes: tuple = ()

    def __post_init__(self):
        if not isinstance(self.outcome, SourceTimeOutcome):
            _fail(f'Expected a SourceTimeOutcome, not {self.outcome!r}')
        if self.stream is not None and not isinstance(self.stream, StreamRef):
            _fail('Expected a StreamRef or None for the stream an outcome concerns')
        if type(self.causes) is not tuple or not all(isinstance(cause, _CAUSE_TYPES) for cause in self.causes):
            _fail('Expected a tuple of observations as the causes of an outcome')
        if self.stream is None and self.outcome not in {O.NO_CANDIDATE_ANCHOR, O.AMBIGUOUS_ANCHOR}:
            _fail(f'{self.outcome.value} concerns one stream, which must be named')
        if self.stream is not None and self.outcome in {O.NO_CANDIDATE_ANCHOR, O.AMBIGUOUS_ANCHOR}:
            _fail(f'{self.outcome.value} concerns no single stream')


@dataclass(frozen=True)
class MissingEnds:
    """Why a difference or span has no value: the outcome of each missing end, first then terminal. When both are
    missing both are kept; no precedence discards either (B2-R3)."""
    ends: tuple

    def __post_init__(self):
        if type(self.ends) is not tuple or not 1 <= len(self.ends) <= 2 \
                or not all(isinstance(end, Indeterminate) for end in self.ends):
            _fail('Expected one or two Indeterminate ends')
        if len({end.stream for end in self.ends}) != 1:
            _fail('Missing ends belong to one stream')


@dataclass(frozen=True)
class DerivationContext:
    """What every derived value carries from the observation set: the operation, the observing tool version
    (text, or the Unknown that Provenance permits), the evidence outcome as given, and the decoded pass's selection,
    execution and coverage, so that their limits stay visible on the result. `match` means only that size and
    modification time agreed before and after the passes (B-C3)."""
    operation: ObservationOperation
    tool_version: object
    evidence_outcome: EvidenceOutcome
    decode_selection: DecodeSelection
    decoded_execution: PassExecution = None
    decoded_coverage: FramePassCoverage = None

    def __post_init__(self):
        if not isinstance(self.operation, ObservationOperation):
            _fail('Expected an ObservationOperation for a derivation context')
        version = self.tool_version
        if not ((type(version) is str and version)
                or (isinstance(version, Unknown) and version.quantity is Quantity.TOOL_VERSION)):
            _fail('Expected nonempty text or an Unknown tool_version as a tool version')
        if not isinstance(self.evidence_outcome, EvidenceOutcome):
            _fail('Expected an EvidenceOutcome')
        if not isinstance(self.decode_selection, DecodeSelection):
            _fail('Expected a DecodeSelection')
        decoded = PassRef(self.operation, PassKind.DECODED)
        if self.decoded_execution is not None and (
                not isinstance(self.decoded_execution, PassExecution) or self.decoded_execution.pass_ref != decoded):
            _fail("Expected this operation's decoded PassExecution or None")
        if self.decoded_coverage is not None and (
                not isinstance(self.decoded_coverage, FramePassCoverage) or self.decoded_coverage.pass_ref != decoded):
            _fail("Expected this operation's FramePassCoverage or None")

    @classmethod
    def of(cls, observations):
        return cls(observations.operation, observations.provenance.tool_version, observations.evidence_outcome,
                   observations.decode_selection, observations.decoded_execution, observations.decoded_coverage)


def _check_position_observation(observation, quantity, stream, what):
    """B2-C1: the wrapper is the expected kind of observation of the expected quantity, on the expected stream's
    decoded presentation timeline, with a usable time base."""
    expected = MAPPED_QUANTITIES.get(quantity)
    if expected is None:
        _fail(f'{quantity!r} is not a mapped quantity')
    if not isinstance(observation, expected) or observation.quantity is not quantity:
        _fail(f'Expected a {expected.__name__} {quantity.label} for {what}')
    coordinate = observation.coordinate
    if coordinate.system is not CoordinateSystem.DECODED_PRESENTATION or coordinate.stream != stream:
        _fail(f'{what} belongs to another stream or coordinate system')
    if not observation.value.usable:
        _fail(f'{what} has no usable time base')


@dataclass(frozen=True)
class SourceOrigin:
    """Zero of one derivation's source coordinate: the anchor's first decoded presented pts. `domain` is fresh for
    each derivation (B2-D2), so two derivations never share a domain, even with the same anchor; the operation and
    the anchor stay as provenance. The domain's scope is never serialized and is no asset, revision or stream
    identity."""
    domain: DomainKey
    operation: ObservationOperation
    anchor: StreamRef
    selection: AnchorSelection
    anchor_first: Measured

    def __post_init__(self):
        if not isinstance(self.domain, DomainKey) or self.domain.kind is not DomainKind.SOURCE:
            _fail('Expected a source DomainKey for an origin')
        if not isinstance(self.operation, ObservationOperation):
            _fail('Expected an ObservationOperation for an origin')
        if self.domain.scope is self.operation.scope:
            _fail("An origin's domain has its own scope, not the observation operation's")
        if not isinstance(self.anchor, StreamRef) or self.anchor.operation != self.operation:
            _fail("Expected an anchor StreamRef of the origin's operation")
        if not isinstance(self.selection, AnchorSelection):
            _fail('Expected an AnchorSelection')
        _check_position_observation(self.anchor_first, Quantity.FIRST_PRESENTED_PTS, self.anchor,
                                    "the anchor's first presentation")

    @property
    def zero_seconds(self):
        """p_a * b_a, exactly."""
        return self.anchor_first.value.seconds


@dataclass(frozen=True)
class SourcePosition:
    """One decoded presentation position mapped into its origin's source domain. The observation is kept as
    recorded (`Ticks` or `RationalTicks` inside its Measured or Inferred wrapper); `time` is exact rational
    seconds, t_source = p_s * b_s - p_a * b_a, never a provider tick type."""
    origin: SourceOrigin
    stream: StreamRef
    quantity: Quantity
    observation: object
    time: MediaTime

    def __post_init__(self):
        if not isinstance(self.origin, SourceOrigin):
            _fail('Expected a SourceOrigin for a source position')
        if not isinstance(self.stream, StreamRef) or self.stream.operation != self.origin.operation:
            _fail("Expected a StreamRef of the origin's operation for a source position")
        _check_position_observation(self.observation, self.quantity, self.stream, 'a source position')
        if not isinstance(self.time, MediaTime) or self.time.domain != self.origin.domain:
            _fail("A source position is a MediaTime in its origin's domain")
        if self.time.seconds != self.observation.value.seconds - self.origin.zero_seconds:
            _fail('A source position is its observation minus the origin, exactly')

    @property
    def tier(self):
        """Inferred when the observation is inferred; nothing derived here is upgraded."""
        return Tier.INFERRED if isinstance(self.observation, Inferred) else Tier.MEASURED


def _check_slot(value, origin, stream, quantity, outcomes, what, *, allow_unknown=False):
    if isinstance(value, SourcePosition):
        if value.origin is not origin or value.stream != stream or value.quantity is not quantity:
            _fail(f'{what} belongs to another origin, stream or quantity')
    elif isinstance(value, Indeterminate):
        if value.stream != stream or value.outcome not in outcomes:
            _fail(f'{what} carries an outcome of another stream or kind')
    elif allow_unknown and isinstance(value, Unknown):
        if value.quantity is not quantity or (value.coordinate is not None and value.coordinate.stream != stream):
            _fail(f'{what} keeps an unknown of another quantity or stream')
    else:
        _fail(f'Expected a SourcePosition or Indeterminate for {what}')


@dataclass(frozen=True)
class StreamSourceTime:
    """One stream's positions in a determinate origin's domain (3.3.2).
    - `first` and `terminal` are each a position or their own outcome (B-C1); `minimum` is a position, the
      observation's own Unknown, or a stream-level outcome.
    - `observed_difference` is terminal minus first in exact seconds, signed; a negative value is kept as a
      diagnostic (B2-D7). Without both ends it is the `MissingEnds`.
    - `span` is the difference when it is zero or positive; `negative_observed_difference` when it is negative;
      otherwise the `MissingEnds`. It is not the stream's complete bounds and establishes no coverage.
    - `reported_duration` is the stream's reported `duration` wrapper, unchanged. `duration_comparison` is
      `reported_duration_minus_span` (signed; a negative value is a valid discrepancy, B2-C3) when both exist, the
      reason no valid span exists when the duration is reported but the span is not, and None when no usable
      duration was reported. A reported end is not observed, so no position comparison exists."""
    origin: SourceOrigin
    stream: StreamRef
    first: object
    minimum: object
    terminal: object
    observed_difference: object
    span: object
    reported_duration: object
    duration_comparison: object

    def __post_init__(self):
        origin, stream = self.origin, self.stream
        if not isinstance(origin, SourceOrigin):
            _fail('Expected a SourceOrigin for stream source time')
        if not isinstance(stream, StreamRef) or stream.operation != origin.operation:
            _fail("Expected a StreamRef of the origin's operation")
        _check_slot(self.first, origin, stream, Quantity.FIRST_PRESENTED_PTS, FIRST_OUTCOMES, 'first')
        _check_slot(self.terminal, origin, stream, Quantity.MAX_PRESENTED_END, TERMINAL_OUTCOMES, 'terminal')
        _check_slot(self.minimum, origin, stream, Quantity.MIN_PRESENTED_PTS, STREAM_LEVEL_OUTCOMES, 'minimum',
                    allow_unknown=True)
        self._check_stream_level()
        self._check_difference()
        self._check_duration()

    def _check_stream_level(self):
        """A stream-level outcome stands for every position of the stream at once."""
        slots = (self.first, self.minimum, self.terminal)
        levels = {slot.outcome for slot in slots if isinstance(slot, Indeterminate)
                  and slot.outcome in STREAM_LEVEL_OUTCOMES}
        if levels and not all(isinstance(slot, Indeterminate) and slot.outcome in levels for slot in slots):
            _fail('A stream-level outcome applies to every position of the stream')
        if len(levels) > 1:
            _fail('A stream has at most one stream-level outcome')

    def _check_difference(self):
        first, terminal = self.first, self.terminal
        if isinstance(first, SourcePosition) and isinstance(terminal, SourcePosition):
            difference = _exact(self.observed_difference, 'an observed difference')
            if difference != terminal.time.seconds - first.time.seconds:
                _fail('The observed difference is terminal minus first, exactly')
            if difference >= 0:
                if self.span != difference or type(self.span) is not Fraction:
                    _fail('A non-negative observed difference is the span')
            elif not (isinstance(self.span, Indeterminate) and self.span.stream == self.stream
                      and self.span.outcome is O.NEGATIVE_OBSERVED_DIFFERENCE):
                _fail('A negative observed difference leaves the span negative_observed_difference')
            return
        missing = MissingEnds(tuple(end for end in (first, terminal) if isinstance(end, Indeterminate)))
        if self.observed_difference != missing or self.span != missing:
            _fail('Without both ends, the difference and span are the missing ends, first then terminal')

    def _check_duration(self):
        reported = self.reported_duration
        if not (isinstance(reported, (Reported, Unknown)) and reported.quantity is Quantity.DURATION):
            _fail("Expected the stream's reported duration wrapper (Reported or Unknown)")
        if isinstance(reported, Unknown):
            expected = None
        elif type(self.span) is Fraction:
            expected = reported.value - self.span
        else:
            expected = self.span
        if self.duration_comparison != expected or type(self.duration_comparison) is not type(expected):
            _fail('The duration comparison is reported duration minus a valid span, or why no valid span exists')

    @property
    def offset(self):
        """The signed offset from the anchor in exact seconds (the first presentation's source time), or the first
        presentation's Indeterminate when it is unavailable (B2-C2). Derived, never stored."""
        return self.first.time.seconds if isinstance(self.first, SourcePosition) else self.first


@dataclass(frozen=True)
class OriginIndeterminate:
    """No origin: an origin outcome, with no domain and no mapped positions (B2-R3)."""
    context: DerivationContext
    outcome: Indeterminate

    def __post_init__(self):
        if not isinstance(self.context, DerivationContext):
            _fail('Expected a DerivationContext')
        if not isinstance(self.outcome, Indeterminate) or self.outcome.outcome not in ORIGIN_OUTCOMES:
            _fail('Expected an origin outcome')
        if self.outcome.stream is not None and self.outcome.stream.operation != self.context.operation \
                and self.outcome.outcome is not O.INVALID_ANCHOR_SELECTION:
            _fail("An origin outcome names a stream of the context's operation")


@dataclass(frozen=True)
class SourceTimeDerivation:
    """A determinate origin and one `StreamSourceTime` per stream of the operation, in index order."""
    context: DerivationContext
    origin: SourceOrigin
    streams: tuple

    def __post_init__(self):
        if not isinstance(self.context, DerivationContext):
            _fail('Expected a DerivationContext')
        if not isinstance(self.origin, SourceOrigin) or self.origin.operation != self.context.operation:
            _fail("Expected a SourceOrigin of the context's operation")
        if type(self.streams) is not tuple:
            _fail('Expected a tuple of StreamSourceTime')
        previous = -1
        for item in self.streams:
            if not isinstance(item, StreamSourceTime) or item.origin is not self.origin:
                _fail("Expected StreamSourceTime items of this derivation's origin")
            if item.stream.index <= previous:
                _fail('Expected streams with unique indexes in increasing order')
            previous = item.stream.index
        anchor = next((item for item in self.streams if item.stream == self.origin.anchor), None)
        if anchor is None:
            _fail('The anchor is one of the derivation\'s streams')
        if not isinstance(anchor.first, SourcePosition) or anchor.first.time.seconds != 0:
            _fail("The anchor's own first presentation is at zero")

    def get(self, stream):
        for item in self.streams:
            if item.stream == stream:
                return item
        raise KeyError(stream)


# --- Derivation ----------------------------------------------------------------------------------------------

def _codec_type(stream):
    return stream.get(Quantity.CODEC_TYPE)


def _is_candidate(stream):
    """A candidate anchor: a stream whose reported codec_type is video. An unknown codec_type is not a candidate;
    attached pictures cannot be told apart from video in the observations (recorded limit, 3.3.1)."""
    codec_type = _codec_type(stream)
    return isinstance(codec_type, Reported) and codec_type.value == 'video'


def _select_anchor(observations, anchor):
    """(anchor stream observation, AnchorSelection) or an origin Indeterminate."""
    streams = observations.streams
    if anchor is not None:
        if not isinstance(anchor, StreamRef):
            raise TypeError(f'Expected a StreamRef or None as an explicit anchor, not {anchor!r}')
        match = next((stream for stream in streams if stream.stream == anchor), None)
        if match is None:
            return Indeterminate(O.INVALID_ANCHOR_SELECTION, anchor)
        if not _is_candidate(match):
            return Indeterminate(O.INVALID_ANCHOR_SELECTION, anchor, (_codec_type(match),))
        return match, AnchorSelection.EXPLICIT
    candidates = [stream for stream in streams if _is_candidate(stream)]
    if not candidates:
        return Indeterminate(O.NO_CANDIDATE_ANCHOR, None, tuple(_codec_type(stream) for stream in streams))
    if len(candidates) > 1:
        return Indeterminate(O.AMBIGUOUS_ANCHOR, None, tuple(stream.stream for stream in candidates))
    return candidates[0], AnchorSelection.SINGLE_CANDIDATE


def _pass_limits(context):
    """The decoded pass's execution and coverage where they make the pass incomplete (B2-D5), else (). Streams
    deliberately not decoded (`records_not_included`) do not make it incomplete."""
    execution, coverage = context.decoded_execution, context.decoded_coverage
    if execution is None or coverage is None:
        return (context.decode_selection,)
    limits = ()
    if not execution.completed:
        limits += (execution,)
    if coverage.incomplete_record_discarded or any(getattr(coverage, name) for name in (
            'records_malformed', 'records_without_stream_index', 'records_malformed_stream_index',
            'records_unassigned')):
        limits += (coverage,)
    return limits


def _excluded(stream):
    return stream.decoded_inclusion is not DecodedInclusion.INCLUDED


def _empty(stream):
    """The frame count when the included stream has no decoded frames (reading it is necessary, B2-C2), else None."""
    count = stream.get(Quantity.FRAME_COUNT)
    if isinstance(count, Unknown) or count.value == 0:
        return count
    return None


def _check_anchor(context, stream):
    ref = stream.stream
    if context.decode_selection is DecodeSelection.OFF or _excluded(stream):
        return Indeterminate(O.ANCHOR_EXCLUDED, ref, (context.decode_selection, stream.decoded_inclusion))
    limits = _pass_limits(context)
    if limits:
        return Indeterminate(O.ANCHOR_PASS_INCOMPLETE, ref, limits)
    count = _empty(stream)
    if count is not None:
        return Indeterminate(O.ANCHOR_EMPTY, ref, (count,))
    if not isinstance(stream.time_base, TimeBase):
        return Indeterminate(O.TIME_BASE_UNUSABLE, ref, (stream.time_base,))
    first = stream.get(Quantity.FIRST_PRESENTED_PTS)
    if isinstance(first, Unknown) or not first.value.usable:
        return Indeterminate(O.ANCHOR_PTS_UNAVAILABLE, ref, (first,))
    return None


def _position(origin, stream, quantity, outcome):
    observation = stream.get(quantity)
    if isinstance(observation, Unknown):
        return observation if outcome is None else Indeterminate(outcome, stream.stream, (observation,))
    return SourcePosition(origin, stream.stream, quantity, observation,
                          MediaTime(origin.domain, observation.value.seconds - origin.zero_seconds))


def _stream_source_time(origin, stream):
    """One stream's positions. The anchor's checks have passed, so the shared decoded pass is complete."""
    ref = stream.stream
    reported = stream.get(Quantity.DURATION)
    whole = None
    if _excluded(stream):  # no decoded quantity exists for an excluded stream, so none is read
        whole = Indeterminate(O.STREAM_UNAVAILABLE, ref, (stream.decoded_inclusion,))
    elif _empty(stream) is not None:
        whole = Indeterminate(O.STREAM_UNAVAILABLE, ref, (_empty(stream),))
    elif not isinstance(stream.time_base, TimeBase):
        whole = Indeterminate(O.TIME_BASE_UNUSABLE, ref, (stream.time_base,))
    if whole is not None:
        first = minimum = terminal = whole
    else:
        first = _position(origin, stream, Quantity.FIRST_PRESENTED_PTS, O.FIRST_UNAVAILABLE)
        minimum = _position(origin, stream, Quantity.MIN_PRESENTED_PTS, None)
        terminal = _position(origin, stream, Quantity.MAX_PRESENTED_END, O.TERMINAL_UNAVAILABLE)
    if isinstance(first, SourcePosition) and isinstance(terminal, SourcePosition):
        difference = terminal.time.seconds - first.time.seconds
        span = difference if difference >= 0 else Indeterminate(O.NEGATIVE_OBSERVED_DIFFERENCE, ref)
    else:
        difference = span = MissingEnds(tuple(end for end in (first, terminal) if isinstance(end, Indeterminate)))
    if isinstance(reported, Unknown):
        comparison = None
    else:
        comparison = reported.value - span if type(span) is Fraction else span
    return StreamSourceTime(origin, ref, first, minimum, terminal, difference, span, reported, comparison)


def derive_source_time(observations, anchor=None):
    """Derive the source origin and each stream's positions from one observation set (3.3.1, 3.3.2).

    `anchor` is an optional operation-local StreamRef selecting the anchor among several video streams. The result
    is an `OriginIndeterminate` (no domain, no positions) or a `SourceTimeDerivation` in a fresh source domain:
    calling this twice, even with the same anchor, gives two domains whose positions never compare."""
    if not isinstance(observations, StreamTimingObservations):
        raise TypeError('Expected StreamTimingObservations')
    context = DerivationContext.of(observations)
    selected = _select_anchor(observations, anchor)
    if isinstance(selected, Indeterminate):
        return OriginIndeterminate(context, selected)
    stream, selection = selected
    problem = _check_anchor(context, stream)
    if problem is not None:
        return OriginIndeterminate(context, problem)
    domain = DomainKey(DomainKind.SOURCE, OperationScope('source time'))
    origin = SourceOrigin(domain, observations.operation, stream.stream, selection,
                          stream.get(Quantity.FIRST_PRESENTED_PTS))
    return SourceTimeDerivation(context, origin,
                                tuple(_stream_source_time(origin, item) for item in observations.streams))
