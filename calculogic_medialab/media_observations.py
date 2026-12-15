"""Provider-neutral stream timing observation contracts; see docs/ARCHITECTURE.md (media_observations.py).

Issue #29 (PO-1) and issue #33 (PO-2, decoded presentation). Pure values with no I/O. They record what a
provider reported, measured or inferred about a media file, independently of how Media Lab interprets or
uses it: no source origin (U2), duration fallback, stream identity (U4), stream role (U8), editing or renderer
eligibility is decided here.

Construction validates every field, the kind rules, ownership (every embedded reference belongs to one
operation) and the consistency relationships each container defines. Nothing here is serialized (U1).
Errors name fields and kinds only; they never quote a rejected value.
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from .identity import EvidenceCheck, EvidenceOutcome, FileLocator, SizeMtimeEvidence, check_evidence
from .temporal import OperationScope


class ObservationError(ValueError):
    """A failure raised by the observation boundary. Its message names fields, stream indexes, pass kinds and
    exit statuses only; it never holds provider output, rejected values, command lines or paths."""


def _fail(message):
    """Raise ObservationError outside any handler, so it has no cause and no context."""
    raise ObservationError(message)


# --- Vocabulary -------------------------------------------------------------------------------------------

class CoordinateSystem(Enum):
    """Whose timeline a position is on. PO-1 produces values only in DEMUXED_PACKET and PO-2 only in
    DECODED_PRESENTATION; CONTAINER_NATIVE is declared so that a later slice labels values consistently, and has
    no placeholders."""
    CONTAINER_NATIVE = 'container_native'
    DEMUXED_PACKET = 'demuxed_packet'
    DECODED_PRESENTATION = 'decoded_presentation'


class PassKind(Enum):
    METADATA = 'metadata'
    PACKETS = 'packets'
    DECODED = 'decoded'


class QuantityKind(Enum):
    POSITION = 'position'    # a point on a timeline
    LENGTH = 'length'        # an interval length, not a point
    TIME_BASE = 'time_base'  # seconds per tick
    RATE = 'rate'            # per second
    COUNT = 'count'          # records or samples
    TEXT = 'text'            # validated provider text


class Quantity(Enum):
    """Every observed quantity, declared once with its kind. The member value is the quantity's name."""
    # Reported stream fields (metadata pass).
    CODEC_TYPE = ('codec_type', QuantityKind.TEXT)
    CODEC_NAME = ('codec_name', QuantityKind.TEXT)
    TIME_BASE = ('time_base', QuantityKind.TIME_BASE)
    START_PTS = ('start_pts', QuantityKind.POSITION)
    START_TIME = ('start_time', QuantityKind.POSITION)
    DURATION_TS = ('duration_ts', QuantityKind.LENGTH)
    DURATION = ('duration', QuantityKind.LENGTH)
    NB_FRAMES = ('nb_frames', QuantityKind.COUNT)
    R_FRAME_RATE = ('r_frame_rate', QuantityKind.RATE)
    AVG_FRAME_RATE = ('avg_frame_rate', QuantityKind.RATE)
    SAMPLE_RATE = ('sample_rate', QuantityKind.RATE)
    CHANNELS = ('channels', QuantityKind.COUNT)
    INITIAL_PADDING = ('initial_padding', QuantityKind.COUNT)
    DURATION_TAG = ('duration_tag', QuantityKind.TEXT)
    # Reported format fields (metadata pass); START_TIME and DURATION are shared with streams.
    FORMAT_NAME = ('format_name', QuantityKind.TEXT)
    NB_STREAMS = ('nb_streams', QuantityKind.COUNT)
    # Packet observations (packet pass).
    FIRST_ENCOUNTERED_PTS = ('first_encountered_pts', QuantityKind.POSITION)
    LAST_ENCOUNTERED_PTS = ('last_encountered_pts', QuantityKind.POSITION)
    MIN_PTS = ('min_pts', QuantityKind.POSITION)
    MAX_PTS = ('max_pts', QuantityKind.POSITION)
    FIRST_ENCOUNTERED_DTS = ('first_encountered_dts', QuantityKind.POSITION)
    MIN_DTS = ('min_dts', QuantityKind.POSITION)
    MAX_DTS = ('max_dts', QuantityKind.POSITION)
    PACKET_COUNT = ('packet_count', QuantityKind.COUNT)
    NON_INCREASING_PTS_COUNT = ('non_increasing_pts_count', QuantityKind.COUNT)
    TESTED_PTS_PAIRS = ('tested_pts_pairs', QuantityKind.COUNT)
    NON_INCREASING_DTS_COUNT = ('non_increasing_dts_count', QuantityKind.COUNT)
    TESTED_DTS_PAIRS = ('tested_dts_pairs', QuantityKind.COUNT)
    MAX_OBSERVED_PACKET_END = ('max_observed_packet_end', QuantityKind.POSITION)
    SKIP_SAMPLES_PACKETS = ('skip_samples_packets', QuantityKind.COUNT)
    DISCARD_PADDING_PACKETS = ('discard_padding_packets', QuantityKind.COUNT)
    SIDE_DATA_CONFLICTS = ('side_data_conflicts', QuantityKind.COUNT)
    SIDE_DATA_MALFORMED = ('side_data_malformed', QuantityKind.COUNT)
    # Decoded presentation (decoded pass, PO-2): every included stream.
    FRAME_COUNT = ('frame_count', QuantityKind.COUNT)
    FIRST_PRESENTED_PTS = ('first_presented_pts', QuantityKind.POSITION)
    LAST_PRESENTED_PTS = ('last_presented_pts', QuantityKind.POSITION)
    MIN_PRESENTED_PTS = ('min_presented_pts', QuantityKind.POSITION)
    MAX_PRESENTED_PTS = ('max_presented_pts', QuantityKind.POSITION)
    NON_INCREASING_PRESENTED_PTS_COUNT = ('non_increasing_presented_pts_count', QuantityKind.COUNT)
    TESTED_PRESENTED_PTS_PAIRS = ('tested_presented_pts_pairs', QuantityKind.COUNT)
    BEST_EFFORT_DIFFERS_COUNT = ('best_effort_differs_count', QuantityKind.COUNT)
    MAX_PRESENTED_END = ('max_presented_end', QuantityKind.POSITION)
    # Decoded presentation: audio streams only.
    DECODED_SAMPLE_COUNT = ('decoded_sample_count', QuantityKind.COUNT)
    CONTINUITY_TESTED_BOUNDARIES = ('continuity_tested_boundaries', QuantityKind.COUNT)
    CONTINUITY_UNTESTED_BOUNDARIES = ('continuity_untested_boundaries', QuantityKind.COUNT)
    CONTINUITY_BREAKS = ('continuity_breaks', QuantityKind.COUNT)
    # One packet's pts, used only by side-data examples.
    PACKET_PTS = ('packet_pts', QuantityKind.POSITION)
    # The provider's reduced tool version (provenance).
    TOOL_VERSION = ('tool_version', QuantityKind.TEXT)

    @property
    def label(self):
        return self.value[0]

    @property
    def kind(self):
        return self.value[1]


# Quantity groups, in their canonical (deterministic) order.
STREAM_METADATA_QUANTITIES = (
    Quantity.CODEC_TYPE, Quantity.CODEC_NAME, Quantity.TIME_BASE, Quantity.START_PTS, Quantity.START_TIME,
    Quantity.DURATION_TS, Quantity.DURATION, Quantity.NB_FRAMES, Quantity.R_FRAME_RATE, Quantity.AVG_FRAME_RATE,
    Quantity.SAMPLE_RATE, Quantity.CHANNELS, Quantity.INITIAL_PADDING, Quantity.DURATION_TAG)
FORMAT_QUANTITIES = (Quantity.START_TIME, Quantity.DURATION, Quantity.FORMAT_NAME, Quantity.NB_STREAMS)
PACKET_QUANTITIES = (
    Quantity.FIRST_ENCOUNTERED_PTS, Quantity.LAST_ENCOUNTERED_PTS, Quantity.MIN_PTS, Quantity.MAX_PTS,
    Quantity.FIRST_ENCOUNTERED_DTS, Quantity.MIN_DTS, Quantity.MAX_DTS, Quantity.PACKET_COUNT,
    Quantity.NON_INCREASING_PTS_COUNT, Quantity.TESTED_PTS_PAIRS, Quantity.NON_INCREASING_DTS_COUNT,
    Quantity.TESTED_DTS_PAIRS, Quantity.MAX_OBSERVED_PACKET_END, Quantity.SKIP_SAMPLES_PACKETS,
    Quantity.DISCARD_PADDING_PACKETS, Quantity.SIDE_DATA_CONFLICTS, Quantity.SIDE_DATA_MALFORMED)
DECODED_QUANTITIES = (
    Quantity.FRAME_COUNT, Quantity.FIRST_PRESENTED_PTS, Quantity.LAST_PRESENTED_PTS, Quantity.MIN_PRESENTED_PTS,
    Quantity.MAX_PRESENTED_PTS, Quantity.NON_INCREASING_PRESENTED_PTS_COUNT, Quantity.TESTED_PRESENTED_PTS_PAIRS,
    Quantity.BEST_EFFORT_DIFFERS_COUNT, Quantity.MAX_PRESENTED_END)
DECODED_AUDIO_QUANTITIES = DECODED_QUANTITIES + (
    Quantity.DECODED_SAMPLE_COUNT, Quantity.CONTINUITY_TESTED_BOUNDARIES, Quantity.CONTINUITY_UNTESTED_BOUNDARIES,
    Quantity.CONTINUITY_BREAKS)
# Decoded counts read directly from attributed records: available whenever records were attributed.
DIRECT_DECODED_COUNTS = frozenset((
    Quantity.FRAME_COUNT, Quantity.NON_INCREASING_PRESENTED_PTS_COUNT, Quantity.TESTED_PRESENTED_PTS_PAIRS,
    Quantity.BEST_EFFORT_DIFFERS_COUNT, Quantity.DECODED_SAMPLE_COUNT, Quantity.CONTINUITY_TESTED_BOUNDARIES,
    Quantity.CONTINUITY_UNTESTED_BOUNDARIES))
CONTINUITY_QUANTITIES = (
    Quantity.CONTINUITY_TESTED_BOUNDARIES, Quantity.CONTINUITY_UNTESTED_BOUNDARIES, Quantity.CONTINUITY_BREAKS)
# The declared reported inputs of the input-dependent decoded quantities (the audio end and continuity), in their
# fixed order. A value of such a quantity that lacks an input names exactly the unknown ones (Unknown.missing_inputs).
DECODED_INPUTS = (Quantity.SAMPLE_RATE, Quantity.TIME_BASE)
INPUT_DEPENDENT_QUANTITIES = frozenset((Quantity.CONTINUITY_BREAKS, Quantity.MAX_PRESENTED_END))


class UnknownReason(Enum):
    NOT_ATTEMPTED = 'not_attempted'                # the supplying pass was not attempted (not expected in PO-1)
    NOT_REPORTED = 'not_reported'                  # the provider did not state the field
    MALFORMED = 'malformed'                        # stated in a form failing its parse or constraints; text not kept
    UNSUPPORTED = 'unsupported'                    # present but meaningless for this stream kind (unused in PO-1)
    INSUFFICIENT_RECORDS = 'insufficient_records'  # the pass completed; no usable record supplied it
    FAILED = 'failed'                              # the pass did not complete; no usable record supplied it
    INPUT_UNAVAILABLE = 'input_unavailable'        # records supplied it; a required reported input is unknown


class SkipReason(Enum):
    """Why an attributed record could not supply a quantity. One record can have several."""
    MISSING_PTS = 'missing_pts'
    MALFORMED_PTS = 'malformed_pts'
    MISSING_DTS = 'missing_dts'
    MALFORMED_DTS = 'malformed_dts'
    MISSING_DURATION = 'missing_duration'
    MALFORMED_DURATION = 'malformed_duration'
    # Decoded frames (PO-2).
    MISSING_BEST_EFFORT = 'missing_best_effort'
    MALFORMED_BEST_EFFORT = 'malformed_best_effort'
    MISSING_SAMPLES = 'missing_samples'
    MALFORMED_SAMPLES = 'malformed_samples'
    FIRST_FRAME = 'first_frame'                                              # no incoming continuity boundary
    BOUNDARY_PREVIOUS_PTS_UNUSABLE = 'boundary_previous_pts_unusable'
    BOUNDARY_PREVIOUS_SAMPLES_UNUSABLE = 'boundary_previous_samples_unusable'
    BOUNDARY_AFTER_REJECTED_RECORD = 'boundary_after_rejected_record'        # attributable to the stream
    BOUNDARY_INPUTS_UNAVAILABLE = 'boundary_inputs_unavailable'              # eligible; an input is unknown


class InferenceMethod(Enum):
    """Each method is valid only for the rows of the closed inference table (`Inferred`)."""
    MAX_PTS_PLUS_DURATION = 'max_pts_plus_duration'
    MAX_PTS_PLUS_SAMPLES = 'max_pts_plus_samples'


class DecodeSelection(Enum):
    """Which streams the decoded pass decodes. One stream specifier per pass; no arbitrary selection."""
    OFF = 'off'                  # no decoded pass (the default)
    AUDIO_ONLY = 'audio_only'
    ALL = 'all'


class DecodedInclusion(Enum):
    """Whether PO-2 defines decoded observations for a stream, kept apart from what was requested."""
    NOT_REQUESTED = 'not_requested'                  # the selection is off
    UNDETERMINED = 'undetermined'                    # the reported codec_type is unknown
    EXCLUDED_BY_SELECTION = 'excluded_by_selection'  # audio_only, and the stream is not audio
    NOT_APPLICABLE = 'not_applicable'                # subtitle, data or attachment
    INCLUDED = 'included'                            # audio, or video under all


class StopReason(Enum):
    NO = 'no'
    MALFORMED_STRUCTURE = 'malformed_structure'
    LINE_TOO_LONG = 'line_too_long'


class RawMarker(Enum):
    """A reported value that arrived as a JSON number: the parser already normalized its text, so none is kept."""
    JSON_INTEGER = 'json_integer'


JSON_INTEGER = RawMarker.JSON_INTEGER


# --- Field validation helpers --------------------------------------------------------------------------

def _member(value, enum, what):
    if not isinstance(value, enum):
        _fail(f'Expected {what} ({enum.__name__})')
    return value


def _integer(value, what, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        bound = '' if minimum is None else f' >= {minimum}'
        _fail(f'Expected {what} as an integer{bound}')
    return value


def _boolean(value, what):
    if type(value) is not bool:
        _fail(f'Expected {what} as a bool')
    return value


def _fraction(value, what):
    """Exact rational: int (not bool) or Fraction, as a Fraction. Floats are never accepted."""
    if isinstance(value, Fraction) or type(value) is int:
        return Fraction(value)
    _fail(f'Expected {what} as an exact rational (int or Fraction)')


def _text(value, what):
    if type(value) is not str or not value:
        _fail(f'Expected {what} as nonempty text')
    return value


def _tuple(value, what):
    if type(value) is not tuple:
        _fail(f'Expected {what} as a tuple')
    return value


# --- Operation and references ------------------------------------------------------------------------------

@dataclass(frozen=True)
class ObservationOperation:
    """One call that observes one source. Equal only to itself (through its OperationScope); never serialized."""
    scope: OperationScope

    def __post_init__(self):
        if not isinstance(self.scope, OperationScope):
            _fail('Expected an OperationScope for an observation operation')

    @classmethod
    def new(cls):
        return cls(OperationScope('stream timing observation'))


def _operation(value, what):
    if not isinstance(value, ObservationOperation):
        _fail(f'Expected an ObservationOperation for {what}')
    return value


@dataclass(frozen=True)
class StreamRef:
    """The provider's stream index within one operation: evidence for a stream key, not a stream identity."""
    operation: ObservationOperation
    index: int

    def __post_init__(self):
        _operation(self.operation, 'a stream reference')
        _integer(self.index, 'a stream index', minimum=0)


@dataclass(frozen=True)
class PassRef:
    operation: ObservationOperation
    kind: PassKind

    def __post_init__(self):
        _operation(self.operation, 'a pass reference')
        _member(self.kind, PassKind, 'a pass kind')


@dataclass(frozen=True)
class CoordinateRef:
    """A timeline within one operation and coordinate system, optionally for one stream."""
    operation: ObservationOperation
    system: CoordinateSystem
    stream: StreamRef = None

    def __post_init__(self):
        _operation(self.operation, 'a coordinate reference')
        _member(self.system, CoordinateSystem, 'a coordinate system')
        if self.stream is not None:
            if not isinstance(self.stream, StreamRef):
                _fail('Expected a StreamRef or None as a coordinate stream')
            if self.stream.operation != self.operation:
                _fail('A coordinate stream belongs to another operation')


# --- Values ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TimeBase:
    """Seconds per tick: a strictly positive exact rational."""
    value: Fraction

    def __post_init__(self):
        value = _fraction(self.value, 'a time base')
        if value <= 0:
            _fail('Expected a strictly positive time base')
        object.__setattr__(self, 'value', value)


@dataclass(frozen=True)
class Unknown:
    """An unavailable value; the quantity it was meant to be is kept. Positions may keep their coordinate.
    `missing_inputs` is carried only by `input_unavailable`: references to the declared inputs that are unknown,
    in their declared order. The original reason is read from the referenced input; it is never copied here."""
    quantity: Quantity
    reason: UnknownReason
    coordinate: CoordinateRef = None
    pass_ref: PassRef = None
    missing_inputs: tuple = ()

    def __post_init__(self):
        _member(self.quantity, Quantity, 'a quantity')
        _member(self.reason, UnknownReason, 'an unknown reason')
        _check_coordinate(self.quantity, self.coordinate, required=False)
        if self.pass_ref is not None and not isinstance(self.pass_ref, PassRef):
            _fail('Expected a PassRef or None for an unknown value')
        if self.coordinate is not None and self.pass_ref is not None and \
                self.coordinate.operation != self.pass_ref.operation:
            _fail(f'{self.quantity.label} has a coordinate and a pass of different operations')
        if self.pass_ref is not None:
            _check_pass_coordinate(self.quantity, self.coordinate, self.pass_ref)
        self._check_missing_inputs()

    def _check_missing_inputs(self):
        references = _tuple(self.missing_inputs, 'missing inputs')
        if self.reason is not UnknownReason.INPUT_UNAVAILABLE:
            if references:
                _fail('Only input_unavailable carries missing inputs')
            return
        if self.quantity not in INPUT_DEPENDENT_QUANTITIES:
            _fail(f'{self.quantity.label} has no declared inputs, so it cannot be input_unavailable')
        if not references:
            _fail('input_unavailable names at least one missing input')
        previous = -1
        for item in references:
            if type(item) is not tuple or len(item) != 2 or not isinstance(item[0], StreamRef) \
                    or item[1] not in DECODED_INPUTS:
                _fail('Expected each missing input as a (StreamRef, declared input Quantity) pair')
            order = DECODED_INPUTS.index(item[1])
            if order <= previous:
                _fail('Missing inputs must be unique and in their declared order')
            previous = order
        streams = {stream for stream, _ in references}
        if len(streams) != 1:
            _fail('Missing inputs name one stream')
        stream = references[0][0]
        for ref in (self.coordinate, self.pass_ref):
            if ref is not None and ref.operation != stream.operation:
                _fail(f'{self.quantity.label} names a missing input of another operation')
        if self.coordinate is not None and self.coordinate.stream is not None and self.coordinate.stream != stream:
            _fail(f'{self.quantity.label} names a missing input of a stream other than its coordinate')


@dataclass(frozen=True)
class Ticks:
    """Integer ticks exactly as the provider gave them, with the stream's time base or Unknown.
    Not a MediaTime: provider ticks have no source domain (U2)."""
    value: int
    time_base: object

    def __post_init__(self):
        _integer(self.value, 'ticks')
        if not isinstance(self.time_base, TimeBase) and not (
                isinstance(self.time_base, Unknown) and self.time_base.quantity is Quantity.TIME_BASE):
            _fail('Expected a TimeBase or an Unknown time base for ticks')

    @property
    def usable(self):
        return isinstance(self.time_base, TimeBase)

    @property
    def seconds(self):
        """The exact value in seconds; raises when the time base is unusable. The ticks stay available."""
        if not self.usable:
            _fail('Ticks have no usable time base, so they have no value in seconds')
        return self.value * self.time_base.value


@dataclass(frozen=True)
class RationalTicks:
    """An exact rational position in ticks that need not be integral, with the stream's time base or Unknown.
    It exists only as an inferred value (for example an audio end, pts + nb_samples / (sample_rate * time_base));
    its type follows the inference method, never whether the result happens to be integral. Not a MediaTime (U2)."""
    value: Fraction
    time_base: object

    def __post_init__(self):
        if type(self.value) is not Fraction:
            _fail('Expected an exact Fraction (not an int, float or bool) for rational ticks')
        if not isinstance(self.time_base, TimeBase) and not (
                isinstance(self.time_base, Unknown) and self.time_base.quantity is Quantity.TIME_BASE):
            _fail('Expected a TimeBase or an Unknown time base for rational ticks')

    @property
    def usable(self):
        return isinstance(self.time_base, TimeBase)

    @property
    def seconds(self):
        """The exact value in seconds; raises when the time base is unusable."""
        if not self.usable:
            _fail('Rational ticks have no usable time base, so they have no value in seconds')
        return self.value * self.time_base.value


@dataclass(frozen=True)
class ProviderText:
    """A provider string kept as written, beside its parsed value; retained only after validation."""
    text: str

    def __post_init__(self):
        _text(self.text, 'provider text')


def _check_value(quantity, value, *, reported, inferred=False):
    """The kind rule: which value types each kind accepts. Lengths and counts are non-negative. RationalTicks is
    accepted only for an inferred position."""
    kind = quantity.kind
    if kind is QuantityKind.POSITION:
        ok = isinstance(value, Ticks) or (reported and isinstance(value, Fraction)) or (
            inferred and isinstance(value, RationalTicks))
    elif kind is QuantityKind.LENGTH:
        ok = (isinstance(value, Ticks) and value.value >= 0) or (
            isinstance(value, Fraction) and value >= 0)
    elif kind is QuantityKind.TIME_BASE:
        ok = isinstance(value, TimeBase)
    elif kind is QuantityKind.RATE:
        ok = isinstance(value, Fraction) and value > 0
    elif kind is QuantityKind.COUNT:
        ok = type(value) is int and value >= 0
    else:
        ok = type(value) is str and bool(value)
    if not ok:
        _fail(f'Value does not satisfy the {kind.value} kind of {quantity.label}')


# The one populated coordinate system of each pass that supplies positions (PO2-I2). The metadata pass supplies no
# coordinate, and `container_native` is vocabulary only: no pass may place a value on it.
_PASS_COORDINATE_SYSTEMS = {PassKind.PACKETS: CoordinateSystem.DEMUXED_PACKET,
                            PassKind.DECODED: CoordinateSystem.DECODED_PRESENTATION}


def _check_pass_coordinate(quantity, coordinate, pass_ref):
    """A position's coordinate system is the one its supplying pass populates, so relabeling cannot move a value
    to another timeline, even outside a stream observation."""
    if coordinate is None or pass_ref is None:
        return
    if coordinate.system is not _PASS_COORDINATE_SYSTEMS.get(pass_ref.kind):
        _fail(f'{quantity.label} from the {pass_ref.kind.value} pass cannot be on the '
              f'{coordinate.system.value} timeline')


def _check_coordinate(quantity, coordinate, *, required):
    if coordinate is not None and not isinstance(coordinate, CoordinateRef):
        _fail(f'Expected a CoordinateRef or None for {quantity.label}')
    if quantity.kind is not QuantityKind.POSITION and coordinate is not None:
        _fail(f'Only positions have a coordinate; {quantity.label} is a {quantity.kind.value}')
    if required and quantity.kind is QuantityKind.POSITION and coordinate is None:
        _fail(f'A measured or inferred position needs a coordinate: {quantity.label}')


@dataclass(frozen=True)
class Qualification:
    """How many records a measured or inferred quantity rests on. Every considered record is either
    contributing or skipped; skip reasons are per field and may overlap, so only `records_skipped` is a total."""
    pass_ref: PassRef
    records_considered: int
    records_contributing: int
    records_skipped: int
    skip_reasons: tuple = ()

    def __post_init__(self):
        if not isinstance(self.pass_ref, PassRef):
            _fail('Expected a PassRef for a qualification')
        for name in ('records_considered', 'records_contributing', 'records_skipped'):
            _integer(getattr(self, name), name, minimum=0)
        if self.records_considered != self.records_contributing + self.records_skipped:
            _fail('Expected records_considered = records_contributing + records_skipped')
        reasons = _tuple(self.skip_reasons, 'skip reasons')
        previous = None
        for item in reasons:
            if type(item) is not tuple or len(item) != 2:
                _fail('Expected each skip reason as a (SkipReason, count) pair')
            reason, count = item
            _member(reason, SkipReason, 'a skip reason')
            _integer(count, 'a skip reason count', minimum=1)
            if count > self.records_skipped:
                _fail('A skip reason counts more records than were skipped')
            if previous is not None and list(SkipReason).index(reason) <= list(SkipReason).index(previous):
                _fail('Skip reasons must be unique and in declaration order')
            previous = reason
        if self.records_skipped and sum(count for _, count in reasons) < self.records_skipped:
            _fail('Every skipped record needs at least one skip reason')


@dataclass(frozen=True)
class Reported:
    """The provider states it. No coordinate: a reported start is not placed on the measured packet timeline."""
    quantity: Quantity
    value: object
    raw: object
    field: str
    pass_ref: PassRef

    def __post_init__(self):
        _member(self.quantity, Quantity, 'a quantity')
        _check_value(self.quantity, self.value, reported=True)
        if not isinstance(self.raw, ProviderText) and self.raw is not JSON_INTEGER:
            _fail('Expected ProviderText or JSON_INTEGER as the raw form of a reported value')
        _text(self.field, 'a provider field name')
        if not isinstance(self.pass_ref, PassRef):
            _fail('Expected a PassRef for a reported value')


@dataclass(frozen=True)
class Measured:
    """Read from actual records."""
    quantity: Quantity
    value: object
    pass_ref: PassRef
    qualification: Qualification
    coordinate: CoordinateRef = None

    def __post_init__(self):
        _member(self.quantity, Quantity, 'a quantity')
        _check_value(self.quantity, self.value, reported=False)
        _check_coordinate(self.quantity, self.coordinate, required=True)
        if not isinstance(self.pass_ref, PassRef) or not isinstance(self.qualification, Qualification):
            _fail('Expected a PassRef and a Qualification for a measured value')
        if self.qualification.pass_ref != self.pass_ref:
            _fail('A measured value and its qualification name different passes')
        if self.coordinate is not None and self.coordinate.operation != self.pass_ref.operation:
            _fail(f'{self.quantity.label} has a coordinate and a pass of different operations')
        _check_pass_coordinate(self.quantity, self.coordinate, self.pass_ref)


@dataclass(frozen=True)
class ContributingRecord:
    """Bounded record evidence: one packet record's ordinal, stream and the ticks it supplied."""
    stream: StreamRef
    ordinal: int
    pts: Ticks
    duration: Ticks

    def __post_init__(self):
        if not isinstance(self.stream, StreamRef):
            _fail('Expected a StreamRef for a contributing record')
        _integer(self.ordinal, 'a record ordinal', minimum=0)
        if not isinstance(self.pts, Ticks) or not isinstance(self.duration, Ticks):
            _fail('Expected Ticks for a contributing record')
        if self.duration.value < 0:
            _fail('Expected a non-negative duration for a contributing record')

    @property
    def operation(self):
        return self.stream.operation


@dataclass(frozen=True)
class ContributingFrame:
    """Bounded record evidence: one decoded frame's ordinal, stream, pts and provider duration (non-audio ends)."""
    stream: StreamRef
    ordinal: int
    pts: Ticks
    duration: Ticks

    def __post_init__(self):
        if not isinstance(self.stream, StreamRef):
            _fail('Expected a StreamRef for a contributing frame')
        _integer(self.ordinal, 'a frame ordinal', minimum=0)
        if not isinstance(self.pts, Ticks) or not isinstance(self.duration, Ticks):
            _fail('Expected Ticks for a contributing frame')
        if self.duration.value < 0:
            _fail('Expected a non-negative duration for a contributing frame')

    @property
    def operation(self):
        return self.stream.operation


@dataclass(frozen=True)
class ContributingAudioFrame:
    """Bounded record evidence: one decoded audio frame's ordinal, stream, pts and sample count (audio ends)."""
    stream: StreamRef
    ordinal: int
    pts: Ticks
    nb_samples: int

    def __post_init__(self):
        if not isinstance(self.stream, StreamRef):
            _fail('Expected a StreamRef for a contributing audio frame')
        _integer(self.ordinal, 'a frame ordinal', minimum=0)
        if not isinstance(self.pts, Ticks):
            _fail('Expected Ticks for a contributing audio frame')
        _integer(self.nb_samples, 'nb_samples', minimum=1)

    @property
    def operation(self):
        return self.stream.operation


_RECORD_EVIDENCE = (ContributingRecord, ContributingFrame, ContributingAudioFrame)


@dataclass(frozen=True)
class Inferred:
    """Derived by a named method from at most four inputs. The closed inference table, one check per row:
    - max_pts_plus_duration, max_observed_packet_end, packets pass: one ContributingRecord; Ticks (PO-1);
    - max_pts_plus_duration, max_presented_end (non-audio), decoded pass: one ContributingFrame; Ticks;
    - max_pts_plus_samples, max_presented_end (audio), decoded pass: one ContributingAudioFrame, then the stream's
      reported sample_rate; RationalTicks with a usable time base.
    Every row's arithmetic is checked exactly. Whether the stream is audio, and whether the sample_rate is the
    stream's own, are checked by StreamObservation."""
    quantity: Quantity
    value: object
    method: InferenceMethod
    inputs: tuple
    qualification: Qualification
    coordinate: CoordinateRef = None

    def __post_init__(self):
        _member(self.quantity, Quantity, 'a quantity')
        _check_value(self.quantity, self.value, reported=False, inferred=True)
        _member(self.method, InferenceMethod, 'an inference method')
        inputs = _tuple(self.inputs, 'inference inputs')
        if not 1 <= len(inputs) <= 4:
            _fail('Expected one to four inference inputs')
        for item in inputs:
            if not isinstance(item, _RECORD_EVIDENCE + (Reported, Measured, Inferred, Unknown)):
                _fail('Expected observed values or bounded record evidence as inference inputs')
        _check_coordinate(self.quantity, self.coordinate, required=True)
        if not isinstance(self.qualification, Qualification):
            _fail('Expected a Qualification for an inferred value')
        operation = self.qualification.pass_ref.operation
        if self.coordinate is not None and self.coordinate.operation != operation:
            _fail(f'{self.quantity.label} has a coordinate and a qualification of different operations')
        _check_pass_coordinate(self.quantity, self.coordinate, self.qualification.pass_ref)
        for item in inputs:
            if isinstance(item, _RECORD_EVIDENCE):
                if item.operation != operation:
                    _fail(f'{self.quantity.label} rests on a record of another operation')
                if self.coordinate is not None and self.coordinate.stream is not None and \
                        item.stream != self.coordinate.stream:
                    _fail(f'{self.quantity.label} rests on a record of a stream other than its coordinate')
            elif any(op != operation for op in _value_operations(item)):
                _fail(f'{self.quantity.label} has an input of another operation')
        if self.method is InferenceMethod.MAX_PTS_PLUS_DURATION:
            if self.quantity is Quantity.MAX_PRESENTED_END:
                self._check_frame_duration_end(inputs)
            else:
                self._check_max_pts_plus_duration(inputs)
        elif self.method is InferenceMethod.MAX_PTS_PLUS_SAMPLES:
            self._check_max_pts_plus_samples(inputs)

    def _check_max_pts_plus_duration(self, inputs):
        """The PO-1 row: its checks and messages are unchanged; the value must be Ticks."""
        if (len(inputs) != 1 or not isinstance(inputs[0], ContributingRecord)
                or self.quantity is not Quantity.MAX_OBSERVED_PACKET_END):
            _fail('max_pts_plus_duration infers max_observed_packet_end from one contributing record')
        if not isinstance(self.value, Ticks):
            _fail('max_pts_plus_duration infers an end in Ticks')
        record = inputs[0]
        if record.pts.time_base != self.value.time_base or record.duration.time_base != self.value.time_base:
            _fail('A contributing record and the inferred end use different time bases')
        if self.value.value != record.pts.value + record.duration.value:
            _fail('The inferred end is not the contributing record pts + duration')
        if self.qualification.pass_ref.kind is not PassKind.PACKETS:
            _fail('max_pts_plus_duration depends on the packets pass')

    def _check_frame_duration_end(self, inputs):
        if len(inputs) != 1 or not isinstance(inputs[0], ContributingFrame):
            _fail('max_pts_plus_duration infers max_presented_end from one contributing frame')
        if not isinstance(self.value, Ticks):
            _fail('max_pts_plus_duration infers an end in Ticks')
        frame = inputs[0]
        if frame.pts.time_base != self.value.time_base or frame.duration.time_base != self.value.time_base:
            _fail('A contributing frame and the inferred end use different time bases')
        if self.value.value != frame.pts.value + frame.duration.value:
            _fail('The inferred end is not the contributing frame pts + duration')
        if self.qualification.pass_ref.kind is not PassKind.DECODED:
            _fail('max_presented_end depends on the decoded pass')

    def _check_max_pts_plus_samples(self, inputs):
        if (self.quantity is not Quantity.MAX_PRESENTED_END or len(inputs) != 2
                or not isinstance(inputs[0], ContributingAudioFrame)
                or not isinstance(inputs[1], Reported) or inputs[1].quantity is not Quantity.SAMPLE_RATE):
            _fail('max_pts_plus_samples infers max_presented_end from one contributing audio frame and the '
                  'reported sample_rate')
        if not isinstance(self.value, RationalTicks):
            _fail('max_pts_plus_samples infers an end in RationalTicks')
        frame, sample_rate = inputs
        if frame.pts.time_base != self.value.time_base:
            _fail('A contributing audio frame and the inferred end use different time bases')
        if not self.value.usable:
            _fail('An audio end needs a usable time base')
        extent = Fraction(frame.nb_samples) / (sample_rate.value * self.value.time_base.value)
        if self.value.value != frame.pts.value + extent:
            _fail('The inferred end is not the contributing audio frame pts + nb_samples / (sample_rate * time_base)')
        if self.qualification.pass_ref.kind is not PassKind.DECODED:
            _fail('max_presented_end depends on the decoded pass')


OBSERVED_VALUES = (Reported, Measured, Inferred, Unknown)


def _observed(value, what):
    if not isinstance(value, OBSERVED_VALUES):
        _fail(f'Expected an observed value (Reported, Measured, Inferred or Unknown) for {what}')
    return value


def _value_pass_ref(value):
    if isinstance(value, Inferred):
        return value.qualification.pass_ref
    return value.pass_ref


def _value_ticks(value):
    """Every Ticks or RationalTicks inside an observed value, including record evidence."""
    found = []
    if isinstance(value, (Reported, Measured, Inferred)) and isinstance(value.value, (Ticks, RationalTicks)):
        found.append(value.value)
    if isinstance(value, Inferred):
        for item in value.inputs:
            if isinstance(item, (ContributingRecord, ContributingFrame)):
                found.extend((item.pts, item.duration))
            elif isinstance(item, ContributingAudioFrame):
                found.append(item.pts)
            elif isinstance(item, OBSERVED_VALUES):
                found.extend(_value_ticks(item))
    return found


def _value_operations(value):
    """Every operation referenced by an observed value (ownership invariant)."""
    found = []
    for ref in (getattr(value, 'coordinate', None), _value_pass_ref(value)):
        if ref is not None:
            found.append(ref.operation)
    if isinstance(value, Unknown):
        found.extend(stream.operation for stream, _ in value.missing_inputs)
    if isinstance(value, (Measured, Inferred)):
        found.append(value.qualification.pass_ref.operation)
    if isinstance(value, Inferred):
        for item in value.inputs:
            found.extend([item.operation] if isinstance(item, _RECORD_EVIDENCE) else _value_operations(item))
    return found


def _check_group(values, expected, what):
    values = _tuple(values, what)
    if tuple(getattr(v, 'quantity', None) for v in values) != expected:
        _fail(f'Expected exactly the {what} quantities, once each, in canonical order')
    for value in values:
        _observed(value, what)
    return values


# --- Side data and stream / format observations ------------------------------------------------------------

@dataclass(frozen=True)
class SideDataExample:
    """One of the first three packets carrying a valid value for a side-data key (0 included)."""
    ordinal: int
    pts: object
    value: int

    def __post_init__(self):
        _integer(self.ordinal, 'a record ordinal', minimum=0)
        if not isinstance(self.pts, Ticks) and not (
                isinstance(self.pts, Unknown) and self.pts.quantity is Quantity.PACKET_PTS):
            _fail('Expected Ticks or an Unknown packet_pts as a side-data example pts')
        if isinstance(self.pts, Unknown) and (self.pts.coordinate is not None or self.pts.pass_ref is not None):
            _fail('An unknown side-data example pts carries no references; its stream and pass hold them')
        _integer(self.value, 'a side-data value', minimum=0)


MAX_SIDE_DATA_EXAMPLES = 3
_METADATA_UNKNOWN_REASONS = frozenset((UnknownReason.NOT_REPORTED, UnknownReason.MALFORMED, UnknownReason.UNSUPPORTED))
_PACKET_UNKNOWN_REASONS = frozenset((UnknownReason.INSUFFICIENT_RECORDS, UnknownReason.FAILED))
_DECODED_UNKNOWN_REASONS = frozenset((
    UnknownReason.INSUFFICIENT_RECORDS, UnknownReason.FAILED, UnknownReason.INPUT_UNAVAILABLE))


@dataclass(frozen=True)
class ContinuityExample:
    """One of the first three continuity breaks of an audio stream: the ordinal and pts of the boundary's later
    frame, and the signed gap in exact ticks (negative: overlap; positive: gap). No cause is assigned."""
    ordinal: int
    pts: Ticks
    gap: Fraction

    def __post_init__(self):
        _integer(self.ordinal, 'a frame ordinal', minimum=0)
        if not isinstance(self.pts, Ticks):
            _fail('Expected Ticks as a continuity example pts')
        if type(self.gap) is not Fraction:
            _fail('Expected an exact Fraction as a continuity gap')
        if abs(self.gap) < 1:
            _fail('A continuity break has a gap of at least one tick')


MAX_CONTINUITY_EXAMPLES = 3
_NOT_APPLICABLE_CODEC_TYPES = frozenset(('subtitle', 'data', 'attachment'))


def decoded_inclusion(selection, codec_type):
    """The decoded inclusion of a stream, by the first matching row, from the decode selection and the stream's
    codec_type observation (Reported or Unknown). The one owner of this table: producers and the observation set's
    construction check both use it."""
    _member(selection, DecodeSelection, 'a decode selection')
    if selection is DecodeSelection.OFF:
        return DecodedInclusion.NOT_REQUESTED
    if not isinstance(codec_type, Reported):
        return DecodedInclusion.UNDETERMINED
    if selection is DecodeSelection.AUDIO_ONLY and codec_type.value != 'audio':
        return DecodedInclusion.EXCLUDED_BY_SELECTION
    if codec_type.value in _NOT_APPLICABLE_CODEC_TYPES:
        return DecodedInclusion.NOT_APPLICABLE
    return DecodedInclusion.INCLUDED


def _check_examples(examples, what):
    examples = _tuple(examples, what)
    if len(examples) > MAX_SIDE_DATA_EXAMPLES:
        _fail(f'Expected at most {MAX_SIDE_DATA_EXAMPLES} {what}')
    previous = -1
    for example in examples:
        if not isinstance(example, SideDataExample):
            _fail(f'Expected SideDataExample items as {what}')
        if example.ordinal <= previous:
            _fail(f'Expected {what} in increasing record order')
        previous = example.ordinal
    return examples


@dataclass(frozen=True)
class StreamObservation:
    """What one stream of one operation reported (metadata pass), what its packets showed (packet pass) and, when
    included, what the decoder presented (decoded pass)."""
    stream: StreamRef
    metadata: tuple
    packets: tuple
    skip_samples_examples: tuple = ()
    discard_padding_examples: tuple = ()
    decoded_inclusion: DecodedInclusion = DecodedInclusion.NOT_REQUESTED
    decoded: tuple = ()
    continuity_examples: tuple = ()

    def __post_init__(self):
        if not isinstance(self.stream, StreamRef):
            _fail('Expected a StreamRef for a stream observation')
        _check_group(self.metadata, STREAM_METADATA_QUANTITIES, 'stream metadata')
        _check_group(self.packets, PACKET_QUANTITIES, 'packet')
        _check_examples(self.skip_samples_examples, 'skip_samples examples')
        _check_examples(self.discard_padding_examples, 'discard_padding examples')
        _member(self.decoded_inclusion, DecodedInclusion, 'a decoded inclusion')
        self._check_decoded_shape()
        self._check_consistency()
        self._check_variants()
        self._check_decoded()

    def get(self, quantity):
        for value in self.metadata + self.packets + self.decoded:
            if value.quantity is quantity:
                return value
        raise KeyError(quantity.label)

    @property
    def is_audio(self):
        """True when the reported codec_type is audio."""
        codec_type = self.get(Quantity.CODEC_TYPE)
        return isinstance(codec_type, Reported) and codec_type.value == 'audio'

    @property
    def time_base(self):
        """The stream's reported TimeBase, or the Unknown that stands for it."""
        value = self.metadata[STREAM_METADATA_QUANTITIES.index(Quantity.TIME_BASE)]
        return value.value if isinstance(value, Reported) else Unknown(Quantity.TIME_BASE, value.reason)

    def _check_variants(self):
        """Which variants and unknown reasons each group can hold, and the availability rule within a stream."""
        for value in self.metadata:
            if not isinstance(value, (Reported, Unknown)):
                _fail(f'Stream metadata {value.quantity.label} is reported or unknown')
            if isinstance(value, Unknown) and value.reason not in _METADATA_UNKNOWN_REASONS:
                _fail(f'Stream metadata {value.quantity.label} cannot be unknown as {value.reason.value}')
        counts = []
        for value in self.packets:
            quantity = value.quantity
            allowed = Inferred if quantity is Quantity.MAX_OBSERVED_PACKET_END else Measured
            if not isinstance(value, (allowed, Unknown)):
                _fail(f'Packet {quantity.label} is {allowed.__name__.lower()} or unknown')
            if isinstance(value, Unknown) and value.reason not in _PACKET_UNKNOWN_REASONS:
                _fail(f'Packet {quantity.label} cannot be unknown as {value.reason.value}')
            if quantity.kind is QuantityKind.POSITION:
                if value.coordinate is None or value.coordinate.system is not CoordinateSystem.DEMUXED_PACKET:
                    _fail(f'Packet {quantity.label} is a position on the demuxed packet timeline')
            else:
                counts.append(value)
        if any(isinstance(v, Unknown) for v in counts):
            # No records in a pass that did not complete: every count and position is unknown as failed.
            if not all(isinstance(v, Unknown) and v.reason is UnknownReason.FAILED for v in self.packets):
                _fail('Packet counts are unknown only together, as failed, with every packet position')
            return
        packet_count = self.get(Quantity.PACKET_COUNT).value
        for value in self.packets:
            if isinstance(value, (Measured, Inferred)) and value.qualification.records_considered != packet_count:
                _fail(f'{value.quantity.label} considers a number of records other than the packet count')

    def _check_decoded_shape(self):
        """Which decoded quantities exist: none unless included; the audio group for an audio stream."""
        _tuple(self.decoded, 'decoded values')
        examples = _tuple(self.continuity_examples, 'continuity examples')
        for example in examples:
            if not isinstance(example, ContinuityExample):
                _fail('Expected ContinuityExample items as continuity examples')
        if self.decoded_inclusion is not DecodedInclusion.INCLUDED:
            if self.decoded or examples:
                _fail('A stream that is not included has no decoded values or continuity examples')
            return
        codec_type = self.get(Quantity.CODEC_TYPE)
        if not isinstance(codec_type, Reported) or codec_type.value not in ('audio', 'video'):
            _fail('Only an audio or video stream can be included in the decoded pass')
        _check_group(self.decoded, DECODED_AUDIO_QUANTITIES if self.is_audio else DECODED_QUANTITIES, 'decoded')

    def _missing_inputs(self):
        """References to this stream's declared decoded inputs that are unknown, in their declared order."""
        return tuple((self.stream, quantity) for quantity in DECODED_INPUTS
                     if not isinstance(self.get(quantity), Reported))

    def _check_decoded(self):
        """Decoded variants, availability within the stream, continuity and its examples (PO-2, section 3.9)."""
        if self.decoded_inclusion is not DecodedInclusion.INCLUDED:
            return
        audio = self.is_audio
        for value in self.decoded:
            quantity = value.quantity
            allowed = Inferred if quantity is Quantity.MAX_PRESENTED_END else Measured
            if not isinstance(value, (allowed, Unknown)):
                _fail(f'Decoded {quantity.label} is {allowed.__name__.lower()} or unknown')
            if isinstance(value, Unknown):
                if value.reason not in _DECODED_UNKNOWN_REASONS:
                    _fail(f'Decoded {quantity.label} cannot be unknown as {value.reason.value}')
                if value.reason is UnknownReason.INPUT_UNAVAILABLE and not (
                        quantity is Quantity.CONTINUITY_BREAKS or (quantity is Quantity.MAX_PRESENTED_END and audio)):
                    _fail(f'Decoded {quantity.label} has no declared inputs, so it cannot be input_unavailable')
            if quantity.kind is QuantityKind.POSITION:
                if value.coordinate is None or value.coordinate.system is not CoordinateSystem.DECODED_PRESENTATION:
                    _fail(f'Decoded {quantity.label} is a position on the decoded presentation timeline')
        direct = [value for value in self.decoded if value.quantity in DIRECT_DECODED_COUNTS]
        if any(isinstance(value, Unknown) for value in direct):
            # No frames in a pass that did not complete: every decoded value is unknown as failed.
            if not all(isinstance(v, Unknown) and v.reason is UnknownReason.FAILED for v in self.decoded):
                _fail('Decoded counts are unknown only together, as failed, with every decoded value')
            if self.continuity_examples:
                _fail('A stream without decoded counts has no continuity examples')
            return
        frame_count = self.get(Quantity.FRAME_COUNT).value
        for value in self.decoded:
            if isinstance(value, (Measured, Inferred)) and value.qualification.records_considered != frame_count:
                _fail(f'{value.quantity.label} considers a number of records other than the frame count')
        missing = self._missing_inputs() if audio else ()
        for value in self.decoded:
            if isinstance(value, Unknown) and value.reason is UnknownReason.INPUT_UNAVAILABLE \
                    and value.missing_inputs != missing:
                _fail(f'{value.quantity.label} must name exactly the unknown declared inputs of its stream')
        if frame_count == 0:
            # An empty included stream (its pass completed; the set checks that): the whole no-frame row.
            for value in self.decoded:
                if value.quantity.kind is QuantityKind.COUNT:
                    if not isinstance(value, Measured) or value.value != 0:
                        _fail(f'Decoded {value.quantity.label} of a stream without frames is Measured(0)')
                elif not isinstance(value, Unknown) or value.reason is not UnknownReason.INSUFFICIENT_RECORDS:
                    _fail(f'Decoded {value.quantity.label} of a stream without frames is insufficient_records')
        else:
            breaks = self.get(Quantity.CONTINUITY_BREAKS) if audio else None
            if isinstance(breaks, Unknown) and breaks.reason is not UnknownReason.INPUT_UNAVAILABLE:
                _fail('continuity_breaks of a stream with frames is measured or input_unavailable')
        end = self.get(Quantity.MAX_PRESENTED_END)
        if isinstance(end, Inferred):
            if not audio and end.method is not InferenceMethod.MAX_PTS_PLUS_DURATION:
                _fail('A non-audio max_presented_end is inferred by max_pts_plus_duration')
            if audio and end.method is not InferenceMethod.MAX_PTS_PLUS_SAMPLES:
                _fail('An audio max_presented_end is inferred by max_pts_plus_samples')
            if audio and end.inputs[1] != self.get(Quantity.SAMPLE_RATE):
                _fail('An audio max_presented_end rests on a sample_rate other than its stream\'s reported value')
        if audio:
            self._check_continuity(frame_count, missing)
        elif self.continuity_examples:
            _fail('Only an audio stream has continuity examples')

    def _check_continuity(self, frame_count, missing):
        tested, untested, breaks = (self.get(quantity) for quantity in CONTINUITY_QUANTITIES)
        if tested.value + untested.value != max(frame_count - 1, 0):
            _fail('Tested and untested boundaries do not account for every boundary between consecutive frames')
        for value in (tested, untested, breaks):
            if isinstance(value, Measured) and value.qualification.records_contributing != tested.value:
                _fail(f'{value.quantity.label} counts contributing frames other than the tested boundaries')
        if missing and tested.value:
            _fail('No boundary is tested without a usable sample_rate and time_base')
        # The retained qualification records eligible boundaries left untested for unknown inputs (PO2-I3).
        inputs_unavailable = dict(tested.qualification.skip_reasons).get(SkipReason.BOUNDARY_INPUTS_UNAVAILABLE, 0)
        if inputs_unavailable and not missing:
            _fail('boundary_inputs_unavailable needs an unknown sample_rate or time_base')
        if isinstance(breaks, Measured) and inputs_unavailable:
            _fail('continuity_breaks is input_unavailable when an eligible boundary was left untested')
        if isinstance(breaks, Unknown) and not inputs_unavailable:
            _fail('continuity_breaks is input_unavailable only when an eligible boundary was left untested')
        expected = 0
        if isinstance(breaks, Measured):
            if breaks.value > tested.value:
                _fail('continuity_breaks exceeds the tested boundaries')
            expected = min(MAX_CONTINUITY_EXAMPLES, breaks.value)
        examples = self.continuity_examples
        if len(examples) != expected:
            _fail(f'Expected the first {expected} continuity examples')
        previous = -1
        for example in examples:
            if example.ordinal <= previous:
                _fail('Expected continuity examples in increasing frame order')
            previous = example.ordinal
            if not example.pts.usable or example.pts.time_base != self.time_base:
                _fail('A continuity example has ticks outside the stream\'s usable time base')

    def _check_consistency(self):
        operation = self.stream.operation
        expected_tb = self.time_base
        for group, kind in ((self.metadata, PassKind.METADATA), (self.packets, PassKind.PACKETS),
                            (self.decoded, PassKind.DECODED)):
            for value in group:
                if any(op != operation for op in _value_operations(value)):
                    _fail(f'{value.quantity.label} references another operation')
                ref = _value_pass_ref(value)
                if ref is not None and ref.kind is not kind:
                    _fail(f'{value.quantity.label} names the {ref.kind.value} pass, not the {kind.value} pass')
                if isinstance(value, (Measured, Inferred)) and value.qualification.pass_ref.kind is not kind:
                    _fail(f'{value.quantity.label} is qualified by the wrong pass')
                coordinate = getattr(value, 'coordinate', None)
                if coordinate is not None and coordinate.stream != self.stream:
                    _fail(f'{value.quantity.label} has a coordinate for another stream')
                if isinstance(value, Inferred):
                    for item in value.inputs:
                        if isinstance(item, _RECORD_EVIDENCE) and item.stream != self.stream:
                            _fail(f'{value.quantity.label} rests on a record of another stream')
                for ticks in _value_ticks(value):
                    if ticks.time_base != expected_tb:
                        _fail(f'{value.quantity.label} has ticks in a time base other than the stream time base')
        for key, examples in ((Quantity.SKIP_SAMPLES_PACKETS, self.skip_samples_examples),
                              (Quantity.DISCARD_PADDING_PACKETS, self.discard_padding_examples)):
            count = self.get(key)
            expected = min(MAX_SIDE_DATA_EXAMPLES, count.value) if isinstance(count, Measured) else 0
            if len(examples) != expected:
                _fail(f'Expected the first {expected} examples for {key.label}')
            for example in examples:
                if isinstance(example.pts, Ticks) and example.pts.time_base != expected_tb:
                    _fail('A side-data example has ticks in a time base other than the stream time base')


@dataclass(frozen=True)
class FormatObservation:
    """Reported format fields only. A format duration is never used as a stream duration."""
    operation: ObservationOperation
    values: tuple

    def __post_init__(self):
        _operation(self.operation, 'a format observation')
        _check_group(self.values, FORMAT_QUANTITIES, 'format')
        for value in self.values:
            if not isinstance(value, (Reported, Unknown)):
                _fail('Format quantities are reported or unknown')
            if getattr(value, 'coordinate', None) is not None:
                _fail(f'Format {value.quantity.label} is reported, so it has no coordinate')
            if isinstance(value, Unknown) and value.reason not in _METADATA_UNKNOWN_REASONS:
                _fail(f'Format {value.quantity.label} cannot be unknown as {value.reason.value}')
            ref = _value_pass_ref(value)
            if ref is not None and (ref.operation != self.operation or ref.kind is not PassKind.METADATA):
                _fail(f'{value.quantity.label} names a pass other than this operation\'s metadata pass')

    def get(self, quantity):
        for value in self.values:
            if value.quantity is quantity:
                return value
        raise KeyError(quantity.label)


# --- Pass execution and coverage -------------------------------------------------------------------------

@dataclass(frozen=True)
class PassExecution:
    """How one provider pass ran. `completed` means the process reported success and its output ended
    cleanly; it does not establish that every record of the file was exposed. Standard-error lines are
    counted beside it and do not affect it. `exit_status` is None exactly when the process did not start."""
    pass_ref: PassRef
    attempted: bool
    started: bool
    exit_status: object
    stderr_line_count: int
    stopped: StopReason
    structurally_complete_end: bool

    def __post_init__(self):
        if not isinstance(self.pass_ref, PassRef):
            _fail('Expected a PassRef for a pass execution')
        _boolean(self.attempted, 'attempted')
        _boolean(self.started, 'started')
        _integer(self.stderr_line_count, 'stderr_line_count', minimum=0)
        _member(self.stopped, StopReason, 'a stop reason')
        _boolean(self.structurally_complete_end, 'structurally_complete_end')
        if self.started:
            _integer(self.exit_status, 'an exit status')
            if not self.attempted:
                _fail('A pass that started was attempted')
        elif self.exit_status is not None or self.stderr_line_count or self.stopped is not StopReason.NO \
                or self.structurally_complete_end:
            _fail('A pass that did not start has no exit status, output or stop')
        if self.structurally_complete_end and self.stopped is not StopReason.NO:
            _fail('A stopped pass did not reach a structurally complete end')

    @property
    def completed(self):
        return self.started and self.exit_status == 0 and self.structurally_complete_end


def _check_coverage(coverage, kind, what):
    """The accounting identity shared by packet and frame coverage: every encountered record is in one part."""
    if not isinstance(coverage.pass_ref, PassRef) or coverage.pass_ref.kind is not kind:
        _fail(f'Expected the {kind.value} PassRef for {what} coverage')
    _integer(coverage.records_encountered, 'records_encountered', minimum=0)
    for name in coverage.PARTS:
        _integer(getattr(coverage, name), name, minimum=0)
    _boolean(coverage.incomplete_record_discarded, 'incomplete_record_discarded')
    if coverage.records_encountered != sum(getattr(coverage, name) for name in coverage.PARTS):
        _fail(f'{what.capitalize()} coverage does not account for every encountered record')


@dataclass(frozen=True)
class PacketPassCoverage:
    """Where every packet record went. Construction checks:
    records_encountered = records_malformed + records_without_stream_index + records_malformed_stream_index
                          + records_unassigned + records_attributed."""
    pass_ref: PassRef
    records_encountered: int
    records_malformed: int
    records_without_stream_index: int
    records_malformed_stream_index: int
    records_unassigned: int
    records_attributed: int
    incomplete_record_discarded: bool

    PARTS = ('records_malformed', 'records_without_stream_index', 'records_malformed_stream_index',
             'records_unassigned', 'records_attributed')

    def __post_init__(self):
        _check_coverage(self, PassKind.PACKETS, 'packet')


@dataclass(frozen=True)
class FramePassCoverage:
    """Where every decoded frame record went. Construction checks:
    records_encountered = records_malformed + records_without_stream_index + records_malformed_stream_index
                          + records_unassigned + records_not_included + records_attributed.
    `records_malformed` counts rejected records whether or not they are attributable to a stream: a conservative
    coverage limit, an upper bound on the rejected records continuity could not place, never their count.
    `subtitle_sections` counts completed top-level subtitle sections and `ignored_lines` the lines inside
    non-frame sections; neither is a frame record, and no text of either is kept."""
    pass_ref: PassRef
    records_encountered: int
    records_malformed: int
    records_without_stream_index: int
    records_malformed_stream_index: int
    records_unassigned: int
    records_not_included: int
    records_attributed: int
    incomplete_record_discarded: bool
    subtitle_sections: int
    ignored_lines: int

    PARTS = ('records_malformed', 'records_without_stream_index', 'records_malformed_stream_index',
             'records_unassigned', 'records_not_included', 'records_attributed')

    def __post_init__(self):
        _check_coverage(self, PassKind.DECODED, 'frame')
        _integer(self.subtitle_sections, 'subtitle_sections', minimum=0)
        _integer(self.ignored_lines, 'ignored_lines', minimum=0)


# --- Provenance, observation set, local context, result ------------------------------------------------------

@dataclass(frozen=True)
class PassSelection:
    """The fixed field selection a pass requested (no source path or other arguments), and its provider stream
    specifier, or None when the pass selects no streams."""
    kind: PassKind
    writer: str
    entries: str
    stream_specifier: object = None

    def __post_init__(self):
        _member(self.kind, PassKind, 'a pass kind')
        _text(self.writer, 'a writer name')
        _text(self.entries, 'an entry selection')
        # Bounded (PO2-I3): only a decoded pass selects streams, and only audio ('a', for audio_only).
        if self.stream_specifier is not None and (self.kind is not PassKind.DECODED or self.stream_specifier != 'a'):
            _fail('Expected no stream specifier, or a for an audio-only decoded pass')


@dataclass(frozen=True)
class Provenance:
    provider: str
    tool_version: object
    passes: tuple

    def __post_init__(self):
        _text(self.provider, 'a provider name')
        version = self.tool_version
        if type(version) is not str and not (
                isinstance(version, Unknown) and version.quantity is Quantity.TOOL_VERSION
                and version.coordinate is None and version.pass_ref is None):
            _fail('Expected validated text, or an Unknown tool_version without references, as a tool version')
        if type(version) is str and not version:
            _fail('Expected a nonempty tool version')
        for selection in _tuple(self.passes, 'pass selections'):
            if not isinstance(selection, PassSelection):
                _fail('Expected PassSelection items as provenance passes')


@dataclass(frozen=True)
class StreamTimingObservations:
    """The shareable observation set of one operation: technical observations and the evidence outcome only.
    It holds no path, file name, title, non-allowlisted tag, standard-error text, rejected text or exception text."""
    operation: ObservationOperation
    streams: tuple
    format: FormatObservation
    metadata_execution: PassExecution
    packet_execution: PassExecution
    packet_coverage: PacketPassCoverage
    evidence_outcome: EvidenceOutcome
    provenance: Provenance
    decode_selection: DecodeSelection = DecodeSelection.OFF
    decoded_execution: PassExecution = None
    decoded_coverage: FramePassCoverage = None

    def __post_init__(self):
        operation = _operation(self.operation, 'an observation set')
        previous = -1
        for stream in _tuple(self.streams, 'streams'):
            if not isinstance(stream, StreamObservation):
                _fail('Expected StreamObservation items as streams')
            if stream.stream.operation != operation:
                _fail('A stream observation belongs to another operation')
            if stream.stream.index <= previous:
                _fail('Expected streams with unique indexes in increasing order')
            previous = stream.stream.index
        if not isinstance(self.format, FormatObservation) or self.format.operation != operation:
            _fail('Expected this operation\'s FormatObservation')
        for name, kind in (('metadata_execution', PassKind.METADATA), ('packet_execution', PassKind.PACKETS)):
            execution = getattr(self, name)
            if not isinstance(execution, PassExecution) or execution.pass_ref != PassRef(operation, kind):
                _fail(f'Expected this operation\'s {kind.value} PassExecution as {name}')
        if not isinstance(self.packet_coverage, PacketPassCoverage) or \
                self.packet_coverage.pass_ref != PassRef(operation, PassKind.PACKETS):
            _fail('Expected this operation\'s PacketPassCoverage')
        _member(self.evidence_outcome, EvidenceOutcome, 'an evidence outcome')
        if not isinstance(self.provenance, Provenance):
            _fail('Expected Provenance')
        attributed = 0
        for stream in self.streams:
            count = stream.get(Quantity.PACKET_COUNT)
            if isinstance(count, Measured):
                attributed += count.value
            elif count.reason is not UnknownReason.FAILED:
                _fail('An unavailable packet count is unknown only because its pass failed')
        if attributed != self.packet_coverage.records_attributed:
            _fail('Attributed records do not equal the sum of the streams\' packet counts')
        if not self.packet_execution.started and self.packet_coverage.records_encountered:
            _fail('A packet pass that did not start encountered no records')
        if self.packet_execution.structurally_complete_end and self.packet_coverage.incomplete_record_discarded:
            _fail('A structurally complete end leaves no incomplete record to discard')
        if not self.metadata_execution.completed:
            _fail('Observations exist only after a completed metadata pass')
        # The availability rule: FAILED only when the packet pass did not complete, INSUFFICIENT_RECORDS only
        # when it did.
        excluded = UnknownReason.FAILED if self.packet_execution.completed else UnknownReason.INSUFFICIENT_RECORDS
        for stream in self.streams:
            for value in stream.packets:
                if isinstance(value, Unknown) and value.reason is excluded:
                    _fail(f'{value.quantity.label} is {excluded.value} although the packet pass '
                          f'{"completed" if self.packet_execution.completed else "did not complete"}')
        # Zero counts need a completed pass: an empty stream of an incomplete pass is Unknown(failed). The set is
        # the narrowest owner that holds both the stream and the packet pass execution (issue #31).
        if not self.packet_execution.completed:
            for stream in self.streams:
                count = stream.get(Quantity.PACKET_COUNT)
                if isinstance(count, Measured) and count.value == 0:
                    _fail(f'Stream {stream.stream.index}: a packet_count of 0 needs a completed packet pass')
        self._check_decoded()

    def _check_decoded(self):
        """The decoded pass (PO-2): selection, inclusion, execution, coverage and availability across the set."""
        operation = self.operation
        selection = _member(self.decode_selection, DecodeSelection, 'a decode selection')
        decoded_selections = [p for p in self.provenance.passes if p.kind is PassKind.DECODED]
        for stream in self.streams:
            if stream.decoded_inclusion is not decoded_inclusion(selection, stream.get(Quantity.CODEC_TYPE)):
                _fail(f'Stream {stream.stream.index}: the decoded inclusion contradicts the selection and codec_type')
        if selection is DecodeSelection.OFF:
            if self.decoded_execution is not None or self.decoded_coverage is not None or decoded_selections:
                _fail('Without decoding there is no decoded execution, coverage or selection')
            return
        execution, coverage = self.decoded_execution, self.decoded_coverage
        if not isinstance(execution, PassExecution) or execution.pass_ref != PassRef(operation, PassKind.DECODED):
            _fail('Expected this operation\'s decoded PassExecution as decoded_execution')
        if not isinstance(coverage, FramePassCoverage) or coverage.pass_ref != PassRef(operation, PassKind.DECODED):
            _fail('Expected this operation\'s FramePassCoverage as decoded_coverage')
        if len(decoded_selections) != 1:
            _fail('Provenance lists the requested decoded selection once')
        if decoded_selections[0].stream_specifier != ('a' if selection is DecodeSelection.AUDIO_ONLY else None):
            _fail('The decoded selection\'s stream specifier contradicts the decode selection')
        attributed = 0
        for stream in self.streams:
            if stream.decoded_inclusion is DecodedInclusion.INCLUDED:
                count = stream.get(Quantity.FRAME_COUNT)
                attributed += count.value if isinstance(count, Measured) else 0
        if attributed != coverage.records_attributed:
            _fail('Attributed frames do not equal the sum of the streams\' frame counts')
        if not execution.started and (coverage.records_encountered or coverage.subtitle_sections
                                      or coverage.ignored_lines):
            _fail('A decoded pass that did not start encountered no records or sections')
        if execution.structurally_complete_end and coverage.incomplete_record_discarded:
            _fail('A structurally complete end leaves no incomplete record to discard')
        if selection is DecodeSelection.AUDIO_ONLY and coverage.subtitle_sections:
            _fail('Audio-only decoding writes no subtitle sections')
        completed = execution.completed
        if not completed:  # checked first: the rule of #31, stated before the reasons it implies
            for stream in self.streams:
                count = stream.get(Quantity.FRAME_COUNT) if stream.decoded else None
                if isinstance(count, Measured) and count.value == 0:
                    _fail(f'Stream {stream.stream.index}: a frame_count of 0 needs a completed decoded pass')
        excluded = UnknownReason.FAILED if completed else UnknownReason.INSUFFICIENT_RECORDS
        for stream in self.streams:
            for value in stream.decoded:
                if isinstance(value, Unknown) and value.reason is excluded:
                    _fail(f'{value.quantity.label} is {excluded.value} although the decoded pass '
                          f'{"completed" if completed else "did not complete"}')

    def stream(self, index):
        for stream in self.streams:
            if stream.stream.index == index:
                return stream
        raise KeyError(index)


@dataclass(frozen=True)
class LocalObservationContext:
    """Machine-local context of one operation: never shared or committed."""
    operation: ObservationOperation
    locator: FileLocator
    initial_evidence: SizeMtimeEvidence
    final_evidence: object
    evidence_check: EvidenceCheck

    def __post_init__(self):
        _operation(self.operation, 'a local observation context')
        if not isinstance(self.locator, FileLocator):
            _fail('Expected a FileLocator in a local observation context')
        if not isinstance(self.initial_evidence, SizeMtimeEvidence):
            _fail('Expected initial SizeMtimeEvidence')
        if self.final_evidence is not None and not isinstance(self.final_evidence, SizeMtimeEvidence):
            _fail('Expected final SizeMtimeEvidence or None')
        if not isinstance(self.evidence_check, EvidenceCheck) or \
                self.evidence_check != check_evidence(self.initial_evidence, self.final_evidence):
            _fail('The evidence check contradicts the context\'s own evidence')


@dataclass(frozen=True)
class ObservationResult:
    """The pair one observation call returns. Only `observations` is shareable; `local`, and so this result
    as a whole, is machine-local."""
    observations: StreamTimingObservations
    local: LocalObservationContext

    def __post_init__(self):
        if not isinstance(self.observations, StreamTimingObservations) or \
                not isinstance(self.local, LocalObservationContext):
            _fail('Expected StreamTimingObservations and a LocalObservationContext')
        if self.observations.operation != self.local.operation:
            _fail('The shareable observations and the local context belong to different operations')
        if self.observations.evidence_outcome is not self.local.evidence_check.outcome:
            _fail('The shareable observations and the local context disagree on the evidence outcome')


# --- Supported comparisons -----------------------------------------------------------------------------------

def _comparable_seconds(a, b):
    """Exact seconds of two positions that may be compared, or raise. Only measured and inferred positions
    have a coordinate; reported positions and unknowns are rejected even when their values are exact."""
    for value in (a, b):
        if not isinstance(value, (Measured, Inferred)) or value.quantity.kind is not QuantityKind.POSITION:
            _fail('Only measured or inferred positions can be compared')
        if not value.value.usable:
            _fail(f'{value.quantity.label} has no usable time base')
    if a.coordinate.operation != b.coordinate.operation:
        _fail('Positions of different operations are not comparable')
    if a.coordinate.system is not b.coordinate.system:
        _fail('Positions in different coordinate systems are not comparable')
    return a.value.seconds, b.value.seconds


def position_difference(a, b):
    """a - b in exact seconds. Between streams this is a difference of demuxer-exposed (packet) or presented
    (decoded) values, not evidence that their content is synchronized. Packet and decoded positions never
    compare, even on one stream with equal numbers. A caller that extracts raw ticks can still subtract them
    unguarded."""
    first, second = _comparable_seconds(a, b)
    return first - second


def compare_positions(a, b):
    """-1, 0 or 1 as a is before, at or after b."""
    first, second = _comparable_seconds(a, b)
    return (first > second) - (first < second)


def positions_equal(a, b):
    first, second = _comparable_seconds(a, b)
    return first == second

