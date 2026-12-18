"""Source time origin, offsets and presentation extents derived from one observation set (slice B2).

This implements TEMPORAL_AND_MEDIA_IDENTITY.md 3.3.1 and 3.3.2: zero is the anchor video stream's first decoded
presented pts, and each stream's decoded presentation positions map by t_source = p_s * b_s - p_a * b_a, exactly.

The derivation is pure. It reads one `StreamTimingObservations` and returns either an `OriginIndeterminate` or a
`SourceTimeDerivation`; it runs no provider, renders nothing, reads no plan and serializes nothing. Observation
wrappers (`Measured`, `Inferred`, `Reported`, `Unknown`) are kept unchanged: they own qualifications and
coordinates, and nothing derived here upgrades them.

Result types keep immutable references to the observation set they were derived from, and compute every derived
value from it at construction. A result therefore cannot hold a value that its own evidence contradicts: a position
of another stream, a duration of another operation, or an origin whose decoded pass was incomplete (PR #43 review,
B2-I1 and B2-I2). Error messages are fixed text and never echo a rejected value (B2-I3).
"""
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction

from .media_observations import (
    DecodeSelection, DecodedInclusion, FramePassCoverage, Inferred, Measured, PassExecution, Quantity, Reported,
    StreamObservation, StreamRef, StreamTimingObservations, TimeBase, Unknown)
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


def _derived(**kwargs):
    """A field computed at construction from the retained observations; never supplied by a caller."""
    return field(init=False, **kwargs)


class AnchorSelection(Enum):
    SINGLE_CANDIDATE = 'single_candidate'  # a structural count, not a stream role (U8)
    EXPLICIT = 'explicit'                  # an operation-local reference, never a persistent identity (U4, U8)


class Tier(Enum):
    MEASURED = 'measured'
    INFERRED = 'inferred'


@dataclass(frozen=True)
class Indeterminate:
    """A named outcome in place of a value, with the observations that caused it, kept unchanged. `stream` is the
    stream it concerns, or None for an origin outcome that concerns no single stream. The derivation builds these
    from its own observation set; a result type never accepts one from a caller."""
    outcome: SourceTimeOutcome
    stream: StreamRef = None
    causes: tuple = ()

    def __post_init__(self):
        if not isinstance(self.outcome, SourceTimeOutcome):
            _fail('Expected a SourceTimeOutcome')
        if self.stream is not None and not isinstance(self.stream, StreamRef):
            _fail('Expected a StreamRef or None for the stream an outcome concerns')
        if type(self.causes) is not tuple or not all(isinstance(cause, _CAUSE_TYPES) for cause in self.causes):
            _fail('Expected a tuple of observations as the causes of an outcome')
        if self.stream is None and self.outcome not in {O.NO_CANDIDATE_ANCHOR, O.AMBIGUOUS_ANCHOR}:
            _fail('This outcome concerns one stream, which must be named')
        if self.stream is not None and self.outcome in {O.NO_CANDIDATE_ANCHOR, O.AMBIGUOUS_ANCHOR}:
            _fail('This outcome concerns no single stream')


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


@dataclass(frozen=True, eq=False)
class DerivationContext:
    """The observation set a derivation reads, retained by reference (never copied). Everything a derived value
    carries from it is read through it: the operation, the observing tool version (text, or the Unknown that
    Provenance permits), the evidence outcome as given, and the decoded pass's selection, execution and coverage.
    `match` means only that size and modification time agreed before and after the passes (B-C3). Equal only to
    itself."""
    observations: StreamTimingObservations = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.observations, StreamTimingObservations):
            _fail('Expected StreamTimingObservations for a derivation context')

    operation = property(lambda self: self.observations.operation)
    tool_version = property(lambda self: self.observations.provenance.tool_version)
    evidence_outcome = property(lambda self: self.observations.evidence_outcome)
    decode_selection = property(lambda self: self.observations.decode_selection)
    decoded_execution = property(lambda self: self.observations.decoded_execution)
    decoded_coverage = property(lambda self: self.observations.decoded_coverage)

    def owns(self, observed):
        """True when `observed` is one of this observation set's own stream observations (by identity)."""
        return any(stream is observed for stream in self.observations.streams)


@dataclass(frozen=True)
class SourceOrigin:
    """Zero of one derivation's source coordinate: the anchor's first decoded presented pts. `domain` is fresh for
    each derivation (B2-D2), so two derivations never share a domain, even with the same anchor; the context and
    the anchor stay as provenance. The domain's scope is never serialized and is no asset, revision or stream
    identity. Construction re-runs the anchor selection and checks on the context, so an origin exists only where
    its own evidence gives one (B2-I1)."""
    domain: DomainKey
    context: DerivationContext
    anchor: StreamRef
    selection: AnchorSelection
    anchor_stream: StreamObservation = _derived(repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.domain, DomainKey) or self.domain.kind is not DomainKind.SOURCE:
            _fail('Expected a source DomainKey for an origin')
        if not isinstance(self.context, DerivationContext):
            _fail('Expected a DerivationContext for an origin')
        if self.domain.scope is self.context.operation.scope:
            _fail("An origin's domain has its own scope, not the observation operation's")
        if not isinstance(self.anchor, StreamRef):
            _fail('Expected a StreamRef as the anchor')
        if not isinstance(self.selection, AnchorSelection):
            _fail('Expected an AnchorSelection')
        requested = self.anchor if self.selection is AnchorSelection.EXPLICIT else None
        resolved = _resolve_origin(self.context, requested)
        if isinstance(resolved, Indeterminate) or resolved != (self._find(), self.selection):
            _fail("The context's observations do not give this origin")
        object.__setattr__(self, 'anchor_stream', resolved[0])

    def _find(self):
        return next((stream for stream in self.context.observations.streams if stream.stream == self.anchor), None)

    @property
    def operation(self):
        return self.context.operation

    @property
    def anchor_first(self):
        """The anchor's own Measured first presented pts, unchanged."""
        return self.anchor_stream.get(Quantity.FIRST_PRESENTED_PTS)

    @property
    def zero_seconds(self):
        """p_a * b_a, exactly."""
        return self.anchor_first.value.seconds


def _check_member(origin, observed, what):
    if not isinstance(origin, SourceOrigin):
        _fail(f'Expected a SourceOrigin for {what}')
    if not isinstance(observed, StreamObservation) or not origin.context.owns(observed):
        _fail(f"Expected a stream observation of the origin's own observation set for {what}")


@dataclass(frozen=True)
class SourcePosition:
    """One decoded presentation position mapped into its origin's source domain, computed from the stream's own
    observation of `quantity` (B2-C1: nothing can be substituted). The observation is kept as recorded (`Ticks` or
    `RationalTicks` inside its Measured or Inferred wrapper); `time` is exact rational seconds,
    t_source = p_s * b_s - p_a * b_a, never a provider tick type."""
    origin: SourceOrigin
    observed: StreamObservation = field(repr=False)
    quantity: Quantity
    observation: object = _derived()
    time: MediaTime = _derived()

    def __post_init__(self):
        _check_member(self.origin, self.observed, 'a source position')
        expected = MAPPED_QUANTITIES.get(self.quantity)
        if expected is None:
            _fail('Expected a mapped quantity for a source position')
        if self.observed.decoded_inclusion is not DecodedInclusion.INCLUDED:
            _fail('A stream that is not decoded has no source position')
        observation = self.observed.get(self.quantity)
        if not isinstance(observation, expected) or not observation.value.usable:
            _fail('The stream has no usable value of this quantity')
        object.__setattr__(self, 'observation', observation)
        object.__setattr__(self, 'time', MediaTime(self.origin.domain,
                                                   observation.value.seconds - self.origin.zero_seconds))

    @property
    def stream(self):
        return self.observed.stream

    @property
    def tier(self):
        """Inferred when the observation is inferred; nothing derived here is upgraded."""
        return Tier.INFERRED if isinstance(self.observation, Inferred) else Tier.MEASURED


@dataclass(frozen=True)
class StreamSourceTime:
    """One stream's positions in a determinate origin's domain (3.3.2), all computed from the stream's own
    observations at construction.
    - `first` and `terminal` are each a position or their own outcome (B-C1); `minimum` is a position, the
      observation's own Unknown, or a stream-level outcome.
    - `observed_difference` is terminal minus first in exact seconds, signed; a negative value is kept as a
      diagnostic (B2-D7). Without both ends it is the `MissingEnds`.
    - `span` is the difference when it is zero or positive; `negative_observed_difference` when it is negative;
      otherwise the `MissingEnds`. It is not the stream's complete bounds and establishes no coverage.
    - `reported_duration` is this stream's own reported `duration` wrapper, unchanged. `duration_comparison` is
      `reported_duration_minus_span` (signed; a negative value is a valid discrepancy, B2-C3) when both exist, the
      reason no valid span exists when the duration is reported but the span is not, and None when no usable
      duration was reported. A reported end is not observed, so no position comparison exists."""
    origin: SourceOrigin
    observed: StreamObservation = field(repr=False)
    first: object = _derived()
    minimum: object = _derived()
    terminal: object = _derived()
    observed_difference: object = _derived()
    span: object = _derived()
    reported_duration: object = _derived()
    duration_comparison: object = _derived()

    def __post_init__(self):
        _check_member(self.origin, self.observed, 'stream source time')
        for name, value in _stream_slots(self.origin, self.observed).items():
            object.__setattr__(self, name, value)

    @property
    def stream(self):
        return self.observed.stream

    @property
    def offset(self):
        """The signed offset from the anchor in exact seconds (the first presentation's source time), or the first
        presentation's Indeterminate when it is unavailable (B2-C2). Derived, never stored."""
        return self.first.time.seconds if isinstance(self.first, SourcePosition) else self.first


@dataclass(frozen=True)
class OriginIndeterminate:
    """No origin: the origin outcome its context's observations give for the requested anchor (None when none was
    requested), with no domain and no mapped positions (B2-R3). Construction re-runs the selection and checks."""
    context: DerivationContext
    requested_anchor: StreamRef = None
    outcome: Indeterminate = _derived()

    def __post_init__(self):
        if not isinstance(self.context, DerivationContext):
            _fail('Expected a DerivationContext')
        resolved = _resolve_origin(self.context, self.requested_anchor)
        if not isinstance(resolved, Indeterminate):
            _fail("The context's observations give a determinate origin")
        object.__setattr__(self, 'outcome', resolved)


@dataclass(frozen=True)
class SourceTimeDerivation:
    """A determinate origin and one `StreamSourceTime` per stream of its observation set, in index order, computed at
    construction: no stream can be left out, added or replaced (B2-I2)."""
    origin: SourceOrigin
    streams: tuple = _derived()

    def __post_init__(self):
        if not isinstance(self.origin, SourceOrigin):
            _fail('Expected a SourceOrigin')
        object.__setattr__(self, 'streams', tuple(
            StreamSourceTime(self.origin, observed) for observed in self.origin.context.observations.streams))

    @property
    def context(self):
        return self.origin.context

    def get(self, stream):
        for item in self.streams:
            if item.stream == stream:
                return item
        raise KeyError('No stream of this derivation has that reference')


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
            raise TypeError('Expected a StreamRef or None as an explicit anchor')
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


def _time_base_unusable(stream):
    """The stream's own time_base wrapper when it is not a usable TimeBase, else None."""
    return None if isinstance(stream.time_base, TimeBase) else stream.get(Quantity.TIME_BASE)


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
    time_base = _time_base_unusable(stream)
    if time_base is not None:
        return Indeterminate(O.TIME_BASE_UNUSABLE, ref, (time_base,))
    first = stream.get(Quantity.FIRST_PRESENTED_PTS)
    if isinstance(first, Unknown) or not first.value.usable:
        return Indeterminate(O.ANCHOR_PTS_UNAVAILABLE, ref, (first,))
    return None


def _resolve_origin(context, anchor):
    """The one origin rule, shared by the derivation and by result construction: (anchor stream observation,
    AnchorSelection) when the origin is determinate, else the origin Indeterminate."""
    selected = _select_anchor(context.observations, anchor)
    if isinstance(selected, Indeterminate):
        return selected
    problem = _check_anchor(context, selected[0])
    return selected if problem is None else problem


def _position(origin, stream, quantity, outcome):
    observation = stream.get(quantity)
    if isinstance(observation, Unknown):
        return observation if outcome is None else Indeterminate(outcome, stream.stream, (observation,))
    return SourcePosition(origin, stream, quantity)


def _stream_slots(origin, stream):
    """One stream's derived fields. The origin exists, so the shared decoded pass is complete."""
    ref = stream.stream
    reported = stream.get(Quantity.DURATION)
    whole = None
    if _excluded(stream):  # no decoded quantity exists for an excluded stream, so none is read
        whole = Indeterminate(O.STREAM_UNAVAILABLE, ref, (stream.decoded_inclusion,))
    elif _empty(stream) is not None:
        whole = Indeterminate(O.STREAM_UNAVAILABLE, ref, (_empty(stream),))
    elif _time_base_unusable(stream) is not None:
        whole = Indeterminate(O.TIME_BASE_UNUSABLE, ref, (_time_base_unusable(stream),))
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
    return {'first': first, 'minimum': minimum, 'terminal': terminal, 'observed_difference': difference,
            'span': span, 'reported_duration': reported, 'duration_comparison': comparison}


def derive_source_time(observations, anchor=None):
    """Derive the source origin and each stream's positions from one observation set (3.3.1, 3.3.2).

    `anchor` is an optional operation-local StreamRef selecting the anchor among several video streams. The result
    is an `OriginIndeterminate` (no domain, no positions) or a `SourceTimeDerivation` in a fresh source domain:
    calling this twice, even with the same anchor, gives two domains whose positions never compare."""
    if not isinstance(observations, StreamTimingObservations):
        raise TypeError('Expected StreamTimingObservations')
    context = DerivationContext(observations)
    resolved = _resolve_origin(context, anchor)
    if isinstance(resolved, Indeterminate):
        return OriginIndeterminate(context, anchor)
    stream, selection = resolved
    domain = DomainKey(DomainKind.SOURCE, OperationScope('source time'))
    return SourceTimeDerivation(SourceOrigin(domain, context, stream.stream, selection))
