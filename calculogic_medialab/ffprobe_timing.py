"""FFprobe-specific interpretation for stream timing observations; see docs/ARCHITECTURE.md (ffprobe_timing.py).

Issue #29 (PO-1), issue #33 (PO-2) and issue #35 (PO-3, wiring only). No I/O: this module consumes FFprobe output that media.py has already
read (metadata JSON bytes, packet and frame lines) and never starts a process. It owns the exact numeric parser
(`probe_value`, moved unchanged from media.py, which re-exports it), the field selections of every pass, field
constraints, text validation, the packet and frame record grammars and incremental per-stream aggregation. The
frame reader and the decoded aggregator are separate units joined by one internal record type, `FrameRecord`.
Results are the provider-neutral values of media_observations.py.

Failures it raises name fields, stream indexes and pass kinds only, and are raised outside any exception
handler, so they carry no cause or context. Provider text that fails validation is never kept in any form.
"""
import json
import re
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from .media_observations import (
    DECODED_INPUTS, DRIFT_QUANTITIES, FORMAT_QUANTITIES, GridRateSource, JSON_INTEGER, MAX_CONTINUITY_EXAMPLES, MAX_SIDE_DATA_EXAMPLES,
    STREAM_METADATA_QUANTITIES, ContinuityExample, ContributingAudioFrame, ContributingFrame, ContributingRecord,
    CoordinateRef, CoordinateSystem, DecodedInclusion, DecodeSelection, FormatObservation, FramePassCoverage,
    InferenceMethod, Inferred, Measured, ObservationError, PacketPassCoverage, PassKind, PassRef, PassSelection,
    Provenance, ProviderText, Qualification, Quantity, RationalTickLength, RationalTicks, Reported, SideDataExample, SkipReason,
    StopReason, StreamObservation, StreamRef, StreamTimingObservations, Ticks, TimeBase, Unknown, UnknownReason,
    decoded_inclusion)
from .presentation_cadence import CadenceAccumulator, cadence_observations


# --- Exact numeric parser (moved unchanged from media.py) ---------------------------------------------------

# Accepted FFprobe value representations; see docs/ARCHITECTURE.md (ffprobe_timing.py).
# [0-9] rather than \d: only ASCII digits, as FFprobe emits.
_RATIONAL = re.compile(r'[+-]?[0-9]+/[0-9]+')
_DECIMAL = re.compile(r'[+-]?[0-9]+(?:\.[0-9]+)?')


def probe_value(stream, field, default=None, *, label=None):
    """Parse an FFprobe rational or decimal field exactly.

    Accepts only rational ('30000/1001') or decimal ('-0.021000') strings and
    non-bool ints. Anything else, including '0/0', 'N/A', floats and other
    types, raises ValueError naming the field and its owner (`label`, default
    'Stream <index>'). Well-formed does not mean eligible: callers apply their
    own constraints.
    """
    raw = stream.get(field, default)
    where = label or f'Stream {stream.get("index", "?")}'
    if raw is None:
        raise ValueError(f'{where} has no {field} metadata')
    if type(raw) is int:
        return Fraction(raw)
    if isinstance(raw, str) and _DECIMAL.fullmatch(raw):
        return Fraction(raw)
    if isinstance(raw, str) and _RATIONAL.fullmatch(raw) and int(raw.split('/')[1]) != 0:
        return Fraction(raw)
    raise ValueError(f'{where} has invalid {field} metadata: {raw!r}')


# --- Pass selections ---------------------------------------------------------------------------------------

PROVIDER = 'ffprobe'
MAX_LINE_LENGTH = 4096  # characters per output line, excluding the line ending

STREAM_FIELDS = ('index', 'codec_type', 'codec_name', 'time_base', 'start_pts', 'start_time', 'duration_ts',
                 'duration', 'nb_frames', 'r_frame_rate', 'avg_frame_rate', 'sample_rate', 'channels',
                 'initial_padding')
FORMAT_FIELDS = ('start_time', 'duration', 'format_name', 'nb_streams')
METADATA_SELECTION = PassSelection(
    PassKind.METADATA, 'json',
    'program_version=version:stream=' + ','.join(STREAM_FIELDS) + ':stream_tags=DURATION:format='
    + ','.join(FORMAT_FIELDS))
# Only the two side-data fields are requested, so other side-data types never reach the reader.
PACKET_SELECTION = PassSelection(
    PassKind.PACKETS, 'default',
    'packet=stream_index,pts,dts,duration:packet_side_data=skip_samples,discard_padding')


# The decoded pass (PO-2): one frame selection, with a stream specifier for audio-only decoding. No side-data,
# tag, log or subtitle field is requested, nor pkt_duration (absent from FFprobe 7 on). No tested version writes
# a frame-level sample rate.
FRAME_FIELDS = ('stream_index', 'pts', 'best_effort_timestamp', 'duration', 'nb_samples')
_FRAME_ENTRIES = 'frame=' + ','.join(FRAME_FIELDS)
DECODED_SELECTIONS = {
    DecodeSelection.AUDIO_ONLY: PassSelection(PassKind.DECODED, 'default', _FRAME_ENTRIES, 'a'),
    DecodeSelection.ALL: PassSelection(PassKind.DECODED, 'default', _FRAME_ENTRIES),
}


def pass_arguments(selection):
    """FFprobe arguments for a pass, without the program name or the source path."""
    streams = () if selection.stream_specifier is None else ('-select_streams', selection.stream_specifier)
    return ('-v', 'error', *streams, '-show_entries', selection.entries, '-of', selection.writer)


# --- Text validation (the only retained provider text) ------------------------------------------------------

_CODEC_TYPES = frozenset(('video', 'audio', 'subtitle', 'data', 'attachment'))
_IDENTIFIER = re.compile(r'[a-z0-9_]{1,32}')
_FORMAT_NAME = re.compile(r'[a-z0-9_]{1,32}(?:,[a-z0-9_]{1,32}){0,7}')
_DURATION_TAG = re.compile(r'[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?')
_TOOL_VERSION = re.compile(r'[0-9]+(?:\.[0-9]+){1,3}')
_INTEGER = re.compile(r'[+-]?[0-9]+')
_UNSIGNED_RATIONAL = re.compile(r'[0-9]+/[0-9]+')
_INTEGER_BYTES = re.compile(rb'[+-]?[0-9]+')
_KEY_BYTES = re.compile(rb'[A-Za-z0-9_]+')


def reduce_tool_version(version):
    """The leading numeric version (for example '6.1.1' from '6.1.1-3ubuntu5'), or None."""
    if type(version) is not str:
        return None
    match = _TOOL_VERSION.match(version)
    return match.group(0) if match else None


def _to_int(text):
    """int of ASCII integer text, or None (also for text beyond Python's digit limit)."""
    try:
        return int(text)
    except ValueError:
        return None


def _to_fraction(text):
    """Fraction of decimal text already matched by _DECIMAL, or None when conversion fails (for example beyond
    Python's integer digit limit). The failure stays a field-level result; no exception escapes."""
    try:
        return Fraction(text)
    except ValueError:
        return None


class _Unconvertible:
    """A JSON integer literal Python cannot convert (beyond its digit limit). It is not an int, so the field
    that holds it is malformed; as a stream index it fails the operation like any other invalid index."""
    __slots__ = ()


_UNCONVERTIBLE = _Unconvertible()


def _json_integer(text):
    value = _to_int(text)
    return _UNCONVERTIBLE if value is None else value


# --- Metadata field contracts --------------------------------------------------------------------------------

class _Rejected:
    """A field that has no usable value: why, as an UnknownReason."""
    __slots__ = ('reason',)

    def __init__(self, reason):
        self.reason = reason


_NOT_REPORTED = _Rejected(UnknownReason.NOT_REPORTED)
_MALFORMED = _Rejected(UnknownReason.MALFORMED)


def _json_int(minimum=None, exclusive=False):
    def parse(raw, time_base):
        if type(raw) is not int or (minimum is not None and (raw <= minimum if exclusive else raw < minimum)):
            return _MALFORMED
        return raw, JSON_INTEGER
    return parse


def _json_ticks(minimum=None):
    def parse(raw, time_base):
        if type(raw) is not int or (minimum is not None and raw < minimum):
            return _MALFORMED
        return Ticks(raw, time_base), JSON_INTEGER
    return parse


def _string_decimal(minimum=None):
    def parse(raw, time_base):
        if type(raw) is not str or not _DECIMAL.fullmatch(raw):
            return _MALFORMED
        value = _to_fraction(raw)
        if value is None or (minimum is not None and value < minimum):
            return _MALFORMED
        return value, ProviderText(raw)
    return parse


def _string_integer(minimum, exclusive=False, as_rate=False):
    def parse(raw, time_base):
        if type(raw) is not str or not _INTEGER.fullmatch(raw):
            return _MALFORMED
        value = _to_int(raw)
        if value is None or (value <= minimum if exclusive else value < minimum):
            return _MALFORMED
        return (Fraction(value) if as_rate else value), ProviderText(raw)
    return parse


def _string_rational_rate(raw, time_base):
    if type(raw) is not str:
        return _MALFORMED
    if raw == '0/0':  # FFprobe's unset rate (every audio stream reports it)
        return _NOT_REPORTED
    if not _UNSIGNED_RATIONAL.fullmatch(raw):
        return _MALFORMED
    numerator, denominator = (_to_int(part) for part in raw.split('/'))
    if not numerator or not denominator:
        return _MALFORMED
    return Fraction(numerator, denominator), ProviderText(raw)


def _string_time_base(raw, time_base):
    if type(raw) is not str or not _UNSIGNED_RATIONAL.fullmatch(raw):
        return _MALFORMED
    numerator, denominator = (_to_int(part) for part in raw.split('/'))
    if not numerator or not denominator:
        return _MALFORMED
    return TimeBase(Fraction(numerator, denominator)), ProviderText(raw)


def _text_matching(accept):
    def parse(raw, time_base):
        if type(raw) is not str or not accept(raw):
            return _MALFORMED
        return raw, ProviderText(raw)
    return parse


_STREAM_FIELD_CONTRACTS = {
    Quantity.CODEC_TYPE: ('codec_type', _text_matching(_CODEC_TYPES.__contains__)),
    Quantity.CODEC_NAME: ('codec_name', _text_matching(_IDENTIFIER.fullmatch)),
    Quantity.TIME_BASE: ('time_base', _string_time_base),
    Quantity.START_PTS: ('start_pts', _json_ticks()),
    Quantity.START_TIME: ('start_time', _string_decimal()),
    Quantity.DURATION_TS: ('duration_ts', _json_ticks(minimum=0)),
    Quantity.DURATION: ('duration', _string_decimal(minimum=0)),
    Quantity.NB_FRAMES: ('nb_frames', _string_integer(0)),
    Quantity.R_FRAME_RATE: ('r_frame_rate', _string_rational_rate),
    Quantity.AVG_FRAME_RATE: ('avg_frame_rate', _string_rational_rate),
    Quantity.SAMPLE_RATE: ('sample_rate', _string_integer(0, exclusive=True, as_rate=True)),
    Quantity.CHANNELS: ('channels', _json_int(0, exclusive=True)),
    Quantity.INITIAL_PADDING: ('initial_padding', _json_int(0)),
    Quantity.DURATION_TAG: ('tags.DURATION', _text_matching(_DURATION_TAG.fullmatch)),
}
_FORMAT_FIELD_CONTRACTS = {
    Quantity.START_TIME: ('start_time', _string_decimal()),
    Quantity.DURATION: ('duration', _string_decimal(minimum=0)),
    Quantity.FORMAT_NAME: ('format_name', _text_matching(_FORMAT_NAME.fullmatch)),
    Quantity.NB_STREAMS: ('nb_streams', _json_int(0)),
}


def _observe_field(container, quantity, field, parse, pass_ref, time_base, *, prefix=''):
    if field.startswith('tags.'):
        tags = container.get('tags')
        if tags is None:
            return Unknown(quantity, UnknownReason.NOT_REPORTED, pass_ref=pass_ref)
        if type(tags) is not dict:
            return Unknown(quantity, UnknownReason.MALFORMED, pass_ref=pass_ref)
        container, key = tags, field[len('tags.'):]
    else:
        key = field
    if key not in container:
        return Unknown(quantity, UnknownReason.NOT_REPORTED, pass_ref=pass_ref)
    parsed = parse(container[key], time_base)
    if isinstance(parsed, _Rejected):
        return Unknown(quantity, parsed.reason, pass_ref=pass_ref)
    value, raw = parsed
    return Reported(quantity, value, raw, prefix + field, pass_ref)


class MetadataInterpretation:
    """Interpreted metadata pass: per-stream reported values by index, the format observation and the
    reduced tool version. An intermediate of one operation; not itself an observation."""

    def __init__(self, operation, streams, format_observation, tool_version):
        self.operation = operation
        self.streams = streams  # tuple of (index, metadata values), increasing index
        self.format = format_observation
        self.tool_version = tool_version

    @property
    def indexes(self):
        return tuple(index for index, _ in self.streams)

    def time_base(self, index):
        values = dict(self.streams)[index]
        value = values[STREAM_METADATA_QUANTITIES.index(Quantity.TIME_BASE)]
        return value.value if isinstance(value, Reported) else Unknown(Quantity.TIME_BASE, value.reason)


def _parse_json(output):
    try:
        return json.loads(output, parse_int=_json_integer)
    except (ValueError, RecursionError):  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        pass
    return _INVALID


_INVALID = object()


def _metadata_document(output):
    document = _parse_json(output)
    if document is _INVALID:
        _fail_metadata('is not valid JSON')
    if type(document) is not dict:
        _fail_metadata('is not a JSON object')
    streams = document.get('streams')
    if type(streams) is not list or any(type(stream) is not dict for stream in streams):
        _fail_metadata('has no streams list of objects')
    if 'format' in document and type(document['format']) is not dict:
        _fail_metadata('has a format member that is not an object')
    return document, streams


def _fail_metadata(problem):
    raise ObservationError(f'FFprobe metadata output {problem}')


def interpret_metadata(output, operation):
    """Interpret the metadata pass's JSON output (bytes or text). Structural failures raise ObservationError."""
    document, streams = _metadata_document(output)
    pass_ref = PassRef(operation, PassKind.METADATA)
    seen = set()
    observed = []
    for position, stream in enumerate(streams):
        index = stream.get('index')
        if type(index) is not int or index < 0:
            raise ObservationError(f'FFprobe metadata stream at position {position} has no valid index')
        if index in seen:
            raise ObservationError(f'FFprobe metadata declares stream {index} more than once')
        seen.add(index)
        time_base_value = _observe_field(stream, Quantity.TIME_BASE, 'time_base', _string_time_base, pass_ref, None)
        time_base = (time_base_value.value if isinstance(time_base_value, Reported)
                     else Unknown(Quantity.TIME_BASE, time_base_value.reason))
        values = tuple(
            time_base_value if quantity is Quantity.TIME_BASE
            else _observe_field(stream, quantity, *_STREAM_FIELD_CONTRACTS[quantity], pass_ref, time_base)
            for quantity in STREAM_METADATA_QUANTITIES)
        observed.append((index, values))
    observed.sort(key=lambda item: item[0])
    if 'format' in document:
        fmt = document['format']
        format_values = tuple(
            _observe_field(fmt, quantity, *_FORMAT_FIELD_CONTRACTS[quantity], pass_ref, None, prefix='format.')
            for quantity in FORMAT_QUANTITIES)
    else:  # stream descriptors suffice to interpret packets, so a missing format member is not a failure
        format_values = tuple(Unknown(q, UnknownReason.NOT_REPORTED, pass_ref=pass_ref) for q in FORMAT_QUANTITIES)
    format_observation = FormatObservation(operation, format_values)
    program = document.get('program_version')
    version = program.get('version') if type(program) is dict else None
    reduced = reduce_tool_version(version)
    if reduced is not None:
        tool_version = reduced
    else:
        reason = UnknownReason.NOT_REPORTED if version is None else UnknownReason.MALFORMED
        tool_version = Unknown(Quantity.TOOL_VERSION, reason)
    return MetadataInterpretation(operation, tuple(observed), format_observation, tool_version)


# --- Packet record grammar and aggregation -------------------------------------------------------------------

_PACKET_KEYS = frozenset((b'stream_index', b'pts', b'dts', b'duration'))
_SIDE_DATA_KEYS = (b'skip_samples', b'discard_padding')
_SIDE_DATA_KEY_SET = frozenset(_SIDE_DATA_KEYS)
_OUTSIDE, _IN_PACKET, _IN_SIDE_DATA = 0, 1, 2


class FieldDefect(Enum):
    """Why a packet or frame field has no usable value."""
    MISSING = 'missing'      # absent, or N/A
    MALFORMED = 'malformed'  # present but failing its syntax or constraint


_ABSENT, _BAD = FieldDefect.MISSING, FieldDefect.MALFORMED  # field outcomes besides an int value


def _packet_int(raw):
    """A packet field's int, or _ABSENT (missing or N/A), or _BAD (not integer syntax)."""
    if raw is None or raw == b'N/A':
        return _ABSENT
    if not _INTEGER_BYTES.fullmatch(raw):
        return _BAD
    value = _to_int(raw)
    return _BAD if value is None else value


class _Series:
    """First, last, minimum, maximum and non-increasing pairs of one timestamp field of one stream."""
    __slots__ = ('first', 'last', 'minimum', 'maximum', 'usable', 'missing', 'malformed', 'pairs', 'non_increasing')

    def __init__(self):
        self.first = self.last = self.minimum = self.maximum = None
        self.usable = self.missing = self.malformed = self.pairs = self.non_increasing = 0

    def add(self, value):
        if value is _ABSENT:
            self.missing += 1
        elif value is _BAD:
            self.malformed += 1
        else:
            if self.last is None:
                self.first = self.minimum = self.maximum = value
            else:
                self.pairs += 1
                if value <= self.last:
                    self.non_increasing += 1
                if value < self.minimum:
                    self.minimum = value
                if value > self.maximum:
                    self.maximum = value
            self.last = value
            self.usable += 1


class _SideDataField:
    """One side-data key's state within one packet, across all its sections: absent (no valid value yet),
    one valid value, conflict (a second, different valid value) or malformed (any section's value fails its
    constraint). Malformed takes precedence over conflict. Constant size however many sections a packet has:
    no value beyond the first is retained."""
    __slots__ = ('value', 'conflict', 'malformed')

    def __init__(self):
        self.value = None
        self.conflict = self.malformed = False

    def add(self, raw):
        value = _packet_int(raw)
        if value is _ABSENT:
            return
        if value is _BAD or value < 0:
            self.malformed = True
        elif self.value is None:
            self.value = value
        elif value != self.value:
            self.conflict = True


class _SideData:
    """Per-key side-data aggregates of one stream."""
    __slots__ = ('packets', 'examples')

    def __init__(self):
        self.packets = 0
        self.examples = []  # (ordinal, pts outcome, value), at most MAX_SIDE_DATA_EXAMPLES


class _StreamAggregate:
    __slots__ = ('count', 'pts', 'dts', 'end', 'end_contributing', 'end_missing_pts', 'end_malformed_pts',
                 'end_missing_duration', 'end_malformed_duration', 'side', 'conflicts', 'side_malformed')

    def __init__(self):
        self.count = 0
        self.pts, self.dts = _Series(), _Series()
        self.end = None  # (end, ordinal, pts, duration)
        self.end_contributing = 0
        self.end_missing_pts = self.end_malformed_pts = 0
        self.end_missing_duration = self.end_malformed_duration = 0
        self.side = {key: _SideData() for key in _SIDE_DATA_KEYS}
        self.conflicts = self.side_malformed = 0

    def add(self, ordinal, fields, side_values):
        self.count += 1
        pts = _packet_int(fields.get(b'pts'))
        self.pts.add(pts)
        self.dts.add(_packet_int(fields.get(b'dts')))
        duration = _packet_int(fields.get(b'duration'))
        if type(duration) is int and duration < 0:
            duration = _BAD
        pts_ok, duration_ok = type(pts) is int, type(duration) is int
        if pts_ok and duration_ok:
            self.end_contributing += 1
            end = pts + duration
            if self.end is None or end > self.end[0]:  # ties keep the first encountered
                self.end = (end, ordinal, pts, duration)
        else:
            if not pts_ok:
                if pts is _ABSENT:
                    self.end_missing_pts += 1
                else:
                    self.end_malformed_pts += 1
            if not duration_ok:
                if duration is _ABSENT:
                    self.end_missing_duration += 1
                else:
                    self.end_malformed_duration += 1
        conflict = malformed = False
        for key in _SIDE_DATA_KEYS:
            field = side_values.get(key)
            if field is None:
                continue
            if field.malformed:
                malformed = True
            elif field.conflict:
                conflict = True
            elif field.value is not None:
                side = self.side[key]
                side.packets += 1
                if len(side.examples) < MAX_SIDE_DATA_EXAMPLES:
                    side.examples.append((ordinal, pts, field.value))
        self.conflicts += conflict
        self.side_malformed += malformed


class PacketAggregator:
    """Incremental reader of the packet pass's default-writer output, one line at a time.

    Lines are bytes without their line ending. `feed` returns False when the pass must stop (malformed
    structure); `line_too_long` records the reader's stop for an over-long line; `end_of_output` records a
    physical end of output. Retained state is bounded by the number of declared streams, not the number of
    packets: counters, extremes, one contributing record and at most three side-data examples per key.
    """

    def __init__(self, declared):
        """`declared`: the stream indexes the metadata pass declared."""
        self._streams = {index: _StreamAggregate() for index in declared}
        self._state = _OUTSIDE
        self._next_ordinal = 0
        self._ordinal = None
        self._fields = None
        self._section = None
        self._side_values = None
        self._record_malformed = False
        self.stopped = StopReason.NO
        self.structurally_complete_end = False
        self.incomplete_record_discarded = False
        self.encountered = self.malformed = self.without_stream_index = 0
        self.malformed_stream_index = self.unassigned = self.attributed = 0

    # Grammar ------------------------------------------------------------------------------------------------

    def feed(self, line):
        if self.stopped is not StopReason.NO or self.structurally_complete_end:
            raise ObservationError('The packet pass has already ended')
        state = self._state
        if line == b'[PACKET]':
            if state != _OUTSIDE:
                return self._stop(StopReason.MALFORMED_STRUCTURE)
            self._ordinal, self._next_ordinal = self._next_ordinal, self._next_ordinal + 1
            self._fields, self._side_values, self._record_malformed = {}, {}, False
            self._state = _IN_PACKET
        elif line == b'[/PACKET]':
            if state != _IN_PACKET:
                return self._stop(StopReason.MALFORMED_STRUCTURE)
            self._close_record()
            self._state = _OUTSIDE
        elif line == b'[SIDE_DATA]':
            if state != _IN_PACKET:
                return self._stop(StopReason.MALFORMED_STRUCTURE)
            self._section = {}
            self._state = _IN_SIDE_DATA
        elif line == b'[/SIDE_DATA]':
            if state != _IN_SIDE_DATA:
                return self._stop(StopReason.MALFORMED_STRUCTURE)
            self._close_section()
            self._state = _IN_PACKET
        else:
            key, separator, value = line.partition(b'=')
            if not separator or state == _OUTSIDE or not _KEY_BYTES.fullmatch(key):
                return self._stop(StopReason.MALFORMED_STRUCTURE)
            if state == _IN_PACKET:
                if key in _PACKET_KEYS:
                    if key in self._fields:
                        self._record_malformed = True  # repeated packet key
                    self._fields[key] = value
                elif key in _SIDE_DATA_KEY_SET:
                    self._record_malformed = True  # side-data key directly in the packet
            else:
                if key in _SIDE_DATA_KEY_SET:
                    if key in self._section:
                        self._record_malformed = True  # repeated within one side-data section
                    self._section[key] = value
                elif key in _PACKET_KEYS:
                    self._record_malformed = True  # packet key inside a side-data section
        return True

    def line_too_long(self):
        self._stop(StopReason.LINE_TOO_LONG)

    def end_of_output(self):
        if self.stopped is not StopReason.NO:
            return
        if self._state != _OUTSIDE:
            self._discard_open_record()
        else:
            self.structurally_complete_end = True

    def _stop(self, reason):
        self.stopped = reason
        if self._state != _OUTSIDE:
            self._discard_open_record()
        return False

    def _discard_open_record(self):
        self.incomplete_record_discarded = True
        self._state = _OUTSIDE
        self._fields = self._section = self._side_values = None

    def _close_section(self):
        for key, raw in self._section.items():
            field = self._side_values.get(key)
            if field is None:
                field = self._side_values[key] = _SideDataField()
            field.add(raw)
        self._section = None

    def _close_record(self):
        self.encountered += 1
        fields, side_values, ordinal = self._fields, self._side_values, self._ordinal
        self._fields = self._side_values = None
        if self._record_malformed:
            self.malformed += 1
            return
        index = _packet_int(fields.get(b'stream_index'))
        if index is _ABSENT:
            self.without_stream_index += 1
            return
        if index is _BAD or index < 0:
            self.malformed_stream_index += 1
            return
        stream = self._streams.get(index)
        if stream is None:
            self.unassigned += 1
            return
        self.attributed += 1
        stream.add(ordinal, fields, side_values)

    # Results -------------------------------------------------------------------------------------------------

    def coverage(self, operation):
        return PacketPassCoverage(
            PassRef(operation, PassKind.PACKETS), self.encountered, self.malformed, self.without_stream_index,
            self.malformed_stream_index, self.unassigned, self.attributed, self.incomplete_record_discarded)

    def stream_packets(self, stream_ref, time_base, completed):
        """The packet quantities and side-data examples of one declared stream, by the availability rule."""
        aggregate = self._streams[stream_ref.index]
        return _packet_values(aggregate, stream_ref, time_base, completed)


def _reasons(*pairs):
    return tuple((reason, count) for reason, count in pairs if count)


def _packet_values(agg, stream_ref, time_base, completed):
    operation = stream_ref.operation
    pass_ref = PassRef(operation, PassKind.PACKETS)
    coordinate = CoordinateRef(operation, CoordinateSystem.DEMUXED_PACKET, stream_ref)
    count = agg.count
    no_records_failed = count == 0 and not completed
    absent = UnknownReason.INSUFFICIENT_RECORDS if completed else UnknownReason.FAILED

    def qualification(contributing, *reasons):
        return Qualification(pass_ref, count, contributing, count - contributing, _reasons(*reasons))

    def counted(quantity, value, contributing=None, *reasons):
        if no_records_failed:
            return Unknown(quantity, UnknownReason.FAILED, pass_ref=pass_ref)
        contributing = count if contributing is None else contributing
        return Measured(quantity, value, pass_ref, qualification(contributing, *reasons))

    def position(quantity, value, series_qualification):
        if value is None:
            return Unknown(quantity, absent, coordinate, pass_ref)
        return Measured(quantity, Ticks(value, time_base), pass_ref, series_qualification, coordinate)

    pts, dts = agg.pts, agg.dts
    pts_reasons = ((SkipReason.MISSING_PTS, pts.missing), (SkipReason.MALFORMED_PTS, pts.malformed))
    dts_reasons = ((SkipReason.MISSING_DTS, dts.missing), (SkipReason.MALFORMED_DTS, dts.malformed))
    pts_q = qualification(pts.usable, *pts_reasons)
    dts_q = qualification(dts.usable, *dts_reasons)
    if agg.end is None:
        end = Unknown(Quantity.MAX_OBSERVED_PACKET_END, absent, coordinate, pass_ref)
    else:
        value, ordinal, end_pts, end_duration = agg.end
        record = ContributingRecord(stream_ref, ordinal, Ticks(end_pts, time_base), Ticks(end_duration, time_base))
        end = Inferred(
            Quantity.MAX_OBSERVED_PACKET_END, Ticks(value, time_base), InferenceMethod.MAX_PTS_PLUS_DURATION,
            (record,), qualification(
                agg.end_contributing,
                (SkipReason.MISSING_PTS, agg.end_missing_pts), (SkipReason.MALFORMED_PTS, agg.end_malformed_pts),
                (SkipReason.MISSING_DURATION, agg.end_missing_duration),
                (SkipReason.MALFORMED_DURATION, agg.end_malformed_duration)),
            coordinate)
    skip, discard = agg.side[b'skip_samples'], agg.side[b'discard_padding']
    packets = (
        position(Quantity.FIRST_ENCOUNTERED_PTS, pts.first, pts_q),
        position(Quantity.LAST_ENCOUNTERED_PTS, pts.last, pts_q),
        position(Quantity.MIN_PTS, pts.minimum, pts_q),
        position(Quantity.MAX_PTS, pts.maximum, pts_q),
        position(Quantity.FIRST_ENCOUNTERED_DTS, dts.first, dts_q),
        position(Quantity.MIN_DTS, dts.minimum, dts_q),
        position(Quantity.MAX_DTS, dts.maximum, dts_q),
        counted(Quantity.PACKET_COUNT, count),
        counted(Quantity.NON_INCREASING_PTS_COUNT, pts.non_increasing, pts.usable, *pts_reasons),
        counted(Quantity.TESTED_PTS_PAIRS, pts.pairs, pts.usable, *pts_reasons),
        counted(Quantity.NON_INCREASING_DTS_COUNT, dts.non_increasing, dts.usable, *dts_reasons),
        counted(Quantity.TESTED_DTS_PAIRS, dts.pairs, dts.usable, *dts_reasons),
        end,
        counted(Quantity.SKIP_SAMPLES_PACKETS, skip.packets),
        counted(Quantity.DISCARD_PADDING_PACKETS, discard.packets),
        counted(Quantity.SIDE_DATA_CONFLICTS, agg.conflicts),
        counted(Quantity.SIDE_DATA_MALFORMED, agg.side_malformed),
    )
    return packets, _examples(skip, time_base), _examples(discard, time_base)


def _examples(side, time_base):
    examples = []
    for ordinal, pts, value in side.examples:
        if type(pts) is int:
            pts_value = Ticks(pts, time_base)
        else:
            reason = UnknownReason.NOT_REPORTED if pts is _ABSENT else UnknownReason.MALFORMED
            pts_value = Unknown(Quantity.PACKET_PTS, reason)
        examples.append(SideDataExample(ordinal, pts_value, value))
    return tuple(examples)


# --- Frame record grammar (decoded pass, PO-2) -----------------------------------------------------------------

# The sections FFprobe 6.1.1, 7.1.1 and 9.1 declare for decoded frames (`ffprobe -sections`), each with the one
# section it may appear in directly (None: top level). The default writer prints names in upper case and no array
# wrappers. Only [FRAME] owns keys; the contents of every other section are counted, never read.
_FRAME_SECTIONS = {
    b'FRAME': None, b'SUBTITLE': None, b'SIDE_DATA': b'FRAME', b'TIMECODE': b'SIDE_DATA',
    b'COMPONENT': b'SIDE_DATA', b'PIECE': b'COMPONENT'}
_FRAME_KEYS = tuple(field.encode() for field in FRAME_FIELDS)
_SECTION_LINE = re.compile(rb'\[(/?)([A-Z_]+)\]')


def _frame_int(raw, minimum=None, exclusive=False):
    """A frame field's int under its constraint, or a FieldDefect."""
    value = _packet_int(raw)
    if type(value) is int and minimum is not None and (value <= minimum if exclusive else value < minimum):
        return _BAD
    return value


@dataclass(frozen=True)
class FrameRecord:
    """One decoded frame record as the reader read it: the seam between the frame reader and its consumers
    (the decoded aggregator now, a timestamp-sequence consumer in PO-3). Internal to the provider; not an
    observation. Each owned field is its int value or a FieldDefect: MISSING when absent or N/A, MALFORMED when
    its text fails its constraint or the key occurred more than once. `rejected` records a repeated owned key: no
    field of a rejected record is used, and it is attributable to a stream only when `stream_index` is an int
    (it occurred once and is valid)."""
    ordinal: int
    stream_index: object
    rejected: bool
    pts: object
    best_effort_timestamp: object
    duration: object
    nb_samples: object

    @property
    def attributable_index(self):
        """The stream index of a rejected record that names one validly, else None."""
        return self.stream_index if self.rejected and type(self.stream_index) is int else None


class FrameReader:
    """Incremental reader of the decoded pass's default-writer output, one line at a time. It hands each
    completed [FRAME] to `consume` as a FrameRecord.

    Same consumer protocol as PacketAggregator: `feed` returns False when the pass must stop (malformed
    structure); `line_too_long` records the reader's stop for an over-long line; `end_of_output` records a
    physical end of output. Retained state: the open section path (at most 4 names, bounded by the section
    table), the open record's owned fields and the counters below, however many sections or subtitle events occur.
    """

    def __init__(self, consume, *, subtitle_sections_allowed):
        self._consume = consume
        # FFprobe writes [SUBTITLE] sections only when subtitle streams are decoded (`all`); under audio_only one is
        # unexpected output, a structural failure of the pass (PO2-I1).
        self._subtitle_sections_allowed = subtitle_sections_allowed
        self._path = []
        self._next_ordinal = 0
        self._ordinal = None
        self._fields = None    # owned key -> raw value, for the open frame
        self._repeated = None  # owned keys that occurred more than once in the open frame
        self.stopped = StopReason.NO
        self.structurally_complete_end = False
        self.incomplete_record_discarded = False
        self.subtitle_sections = 0  # completed [SUBTITLE] sections only
        self.ignored_lines = 0      # key=value lines inside non-frame sections; never read

    def feed(self, line):
        if self.stopped is not StopReason.NO or self.structurally_complete_end:
            raise ObservationError('The decoded pass has already ended')
        section = _SECTION_LINE.fullmatch(line)
        if section is not None:
            closing, name = section.groups()
            return self._close(name) if closing else self._open(name)
        key, separator, value = line.partition(b'=')
        if not separator or not self._path or not _KEY_BYTES.fullmatch(key):
            return self._stop(StopReason.MALFORMED_STRUCTURE)
        if self._path[-1] == b'FRAME':
            if key in _FRAME_KEYS:  # an unowned key directly in a frame is ignored, as PO-1 ignores unselected keys
                if key in self._fields:
                    self._repeated.add(key)
                self._fields[key] = value
        else:
            self.ignored_lines += 1
        return True

    def line_too_long(self):
        self._stop(StopReason.LINE_TOO_LONG)

    def end_of_output(self):
        if self.stopped is not StopReason.NO:
            return
        if self._path:  # inside a section: structurally incomplete
            self._abandon_open_sections()
        else:
            self.structurally_complete_end = True

    def _open(self, name):
        if name not in _FRAME_SECTIONS or _FRAME_SECTIONS[name] != (self._path[-1] if self._path else None):
            return self._stop(StopReason.MALFORMED_STRUCTURE)
        if name == b'SUBTITLE' and not self._subtitle_sections_allowed:
            return self._stop(StopReason.MALFORMED_STRUCTURE)
        self._path.append(name)
        if name == b'FRAME':
            self._ordinal, self._next_ordinal = self._next_ordinal, self._next_ordinal + 1
            self._fields, self._repeated = {}, set()
        return True

    def _close(self, name):
        if not self._path or self._path[-1] != name:
            return self._stop(StopReason.MALFORMED_STRUCTURE)
        self._path.pop()
        if name == b'FRAME':
            self._emit()
        elif name == b'SUBTITLE':
            self.subtitle_sections += 1
        return True

    def _stop(self, reason):
        self.stopped = reason
        if self._path:
            self._abandon_open_sections()
        return False

    def _abandon_open_sections(self):
        """An open frame is discarded; an unfinished subtitle section discards no frame and is not counted."""
        if b'FRAME' in self._path:
            self.incomplete_record_discarded = True
        self._path = []
        self._fields = self._repeated = None

    def _field(self, key, minimum=None, exclusive=False):
        if key in self._repeated:
            return _BAD
        return _frame_int(self._fields.get(key), minimum, exclusive)

    def _emit(self):
        record = FrameRecord(
            self._ordinal, self._field(b'stream_index', 0), bool(self._repeated), self._field(b'pts'),
            self._field(b'best_effort_timestamp'), self._field(b'duration', 0), self._field(b'nb_samples', 0, True))
        self._fields = self._repeated = None
        self._consume(record)


# --- Decoded aggregation (PO-2) --------------------------------------------------------------------------------

class _Counts:
    """Per-reason skip counts, kept only for the reasons a quantity can have."""
    __slots__ = ('counts',)

    def __init__(self):
        self.counts = {}

    def add(self, reason):
        self.counts[reason] = self.counts.get(reason, 0) + 1

    def pairs(self):
        return tuple((reason, self.counts[reason]) for reason in SkipReason if reason in self.counts)


def _defect_reason(value, missing, malformed):
    return missing if value is _ABSENT else malformed


class _DecodedStream:
    """Bounded aggregates of one included stream: counters, extremes, one end candidate, the previous attributed
    frame's pts and nb_samples, the pending rejected-record flag and at most three continuity examples."""
    __slots__ = ('audio', 'ticks_per_sample', 'cadence', 'count', 'pts', 'best_effort_differs', 'best_effort_contributing',
                 'best_effort_skips', 'samples', 'samples_contributing', 'samples_skips', 'end', 'end_contributing',
                 'end_skips', 'has_previous', 'previous_pts', 'previous_samples', 'rejected_since_previous',
                 'tested', 'untested', 'eligible_untested', 'breaks', 'examples', 'continuity_skips', 'drift',
                 'drift_min', 'drift_max')

    def __init__(self, audio, ticks_per_sample, cadence=None):
        self.audio = audio
        self.ticks_per_sample = ticks_per_sample  # 1 / (sample_rate * time_base), or None when an input is unknown
        self.cadence = cadence  # the stream's PO-3 CadenceAccumulator, for an included video stream only
        self.count = 0
        self.pts = _Series()
        self.best_effort_differs = self.best_effort_contributing = 0
        self.best_effort_skips = _Counts()
        self.samples = self.samples_contributing = 0
        self.samples_skips = _Counts()
        self.end = None  # (end, ordinal, pts, extent)
        self.end_contributing = 0
        self.end_skips = _Counts()
        self.has_previous = False
        self.previous_pts = self.previous_samples = None
        self.rejected_since_previous = False
        self.tested = self.untested = self.eligible_untested = self.breaks = 0
        self.examples = []  # (ordinal, pts, gap), at most MAX_CONTINUITY_EXAMPLES
        self.continuity_skips = _Counts()
        self.drift = self.drift_min = self.drift_max = 0  # cumulative signed gap and its extrema, D_0 = 0 included

    def add(self, record):
        self.count += 1
        pts, best_effort = record.pts, record.best_effort_timestamp
        pts_ok, best_effort_ok = type(pts) is int, type(best_effort) is int
        pts_reason = None if pts_ok else _defect_reason(pts, SkipReason.MISSING_PTS, SkipReason.MALFORMED_PTS)
        self.pts.add(pts)
        if pts_ok or best_effort_ok:
            self.best_effort_contributing += 1
            if not (pts_ok and best_effort_ok) or pts != best_effort:
                self.best_effort_differs += 1
        else:  # neither usable: skipped, never counted as agreement
            self.best_effort_skips.add(pts_reason)
            self.best_effort_skips.add(_defect_reason(
                best_effort, SkipReason.MISSING_BEST_EFFORT, SkipReason.MALFORMED_BEST_EFFORT))
        if self.cadence is not None:  # PO-3: the normalized pts, or its PO-2 skip reason
            self.cadence.add(record.ordinal, pts if pts_ok else pts_reason)
        if self.audio:
            self._add_audio(record.ordinal, pts, pts_ok, pts_reason, record.nb_samples)
        else:
            self._add_end(record.ordinal, pts, pts_ok, pts_reason, record.duration, pts + record.duration
                          if pts_ok and type(record.duration) is int else None,
                          SkipReason.MISSING_DURATION, SkipReason.MALFORMED_DURATION)

    def _add_end(self, ordinal, pts, pts_ok, pts_reason, extent, end, missing, malformed):
        if end is not None:
            self.end_contributing += 1
            if self.end is None or end > self.end[0]:  # ties keep the first encountered
                self.end = (end, ordinal, pts, extent)
            return
        if not pts_ok:
            self.end_skips.add(pts_reason)
        if type(extent) is not int:
            self.end_skips.add(_defect_reason(extent, missing, malformed))

    def _add_audio(self, ordinal, pts, pts_ok, pts_reason, samples):
        samples_ok = type(samples) is int
        if samples_ok:
            self.samples += samples
            self.samples_contributing += 1
        else:
            self.samples_skips.add(_defect_reason(samples, SkipReason.MISSING_SAMPLES, SkipReason.MALFORMED_SAMPLES))
        if pts_ok and samples_ok and self.ticks_per_sample is None:
            self.end_contributing += 1  # the evidence exists; the end needs the unknown inputs
        else:
            end = pts + samples * self.ticks_per_sample if pts_ok and samples_ok else None
            self._add_end(ordinal, pts, pts_ok, pts_reason, samples, end,
                          SkipReason.MISSING_SAMPLES, SkipReason.MALFORMED_SAMPLES)
        self._add_boundary(ordinal, pts, pts_ok, pts_reason, samples if samples_ok else None)

    def _add_boundary(self, ordinal, pts, pts_ok, pts_reason, samples):
        """The boundary rule: the boundary into this frame from the previous attributed frame of the stream."""
        skips = self.continuity_skips
        if not self.has_previous:
            skips.add(SkipReason.FIRST_FRAME)
        else:
            reasons = []
            if not pts_ok:
                reasons.append(pts_reason)
            if self.previous_pts is None:
                reasons.append(SkipReason.BOUNDARY_PREVIOUS_PTS_UNUSABLE)
            if self.previous_samples is None:
                reasons.append(SkipReason.BOUNDARY_PREVIOUS_SAMPLES_UNUSABLE)
            if self.rejected_since_previous:
                reasons.append(SkipReason.BOUNDARY_AFTER_REJECTED_RECORD)
            if not reasons and self.ticks_per_sample is None:
                self.eligible_untested += 1
                reasons.append(SkipReason.BOUNDARY_INPUTS_UNAVAILABLE)
            if reasons:
                self.untested += 1
                for reason in reasons:
                    skips.add(reason)
            else:
                self.tested += 1
                gap = pts - (self.previous_pts + self.previous_samples * self.ticks_per_sample)
                self.drift += gap
                self.drift_min = min(self.drift_min, self.drift)
                self.drift_max = max(self.drift_max, self.drift)
                if abs(gap) >= 1:
                    self.breaks += 1
                    if len(self.examples) < MAX_CONTINUITY_EXAMPLES:
                        self.examples.append((ordinal, pts, gap))
        self.has_previous = True
        self.previous_pts = pts if pts_ok else None
        self.previous_samples = samples
        self.rejected_since_previous = False


class DecodedAggregator:
    """Incremental consumer of FrameRecords: frame coverage, and per included stream the bounded aggregates of
    `_DecodedStream`. Retained state is bounded by the number of declared streams, not the number of frames."""

    def __init__(self, declared, included):
        """`declared`: the stream indexes the metadata pass declared. `included`: index -> (audio, ticks per
        sample or None, CadenceAccumulator or None) for the included streams; the accumulator exists for included
        video streams only (PO-3)."""
        self._declared = frozenset(declared)
        self._streams = {index: _DecodedStream(audio, ticks_per_sample, cadence)
                         for index, (audio, ticks_per_sample, cadence) in included.items()}
        self.encountered = self.malformed = self.without_stream_index = self.malformed_stream_index = 0
        self.unassigned = self.not_included = self.attributed = 0

    def add(self, record):
        self.encountered += 1
        index = record.stream_index
        if record.rejected:
            self.malformed += 1
            stream = self._streams.get(record.attributable_index)
            if stream is not None:
                stream.rejected_since_previous = True  # breaks continuity adjacency for that stream
                if stream.cadence is not None:
                    stream.cadence.break_adjacency()  # and presentation cadence adjacency (PO-3)
            return
        if index is _ABSENT:
            self.without_stream_index += 1
        elif index is _BAD:
            self.malformed_stream_index += 1
        elif index not in self._declared:
            self.unassigned += 1
        elif index not in self._streams:
            self.not_included += 1
        else:
            self.attributed += 1
            self._streams[index].add(record)

    def stream_decoded(self, stream_ref, time_base, sample_rate, completed):
        """The decoded quantities and continuity examples of one included stream, by the availability rule."""
        return _decoded_values(self._streams[stream_ref.index], stream_ref, time_base, sample_rate, completed)

    def stream_cadence(self, stream_ref, time_base, completed):
        """The cadence values, step table and grid tests of one included stream: all empty unless it is video."""
        cadence = self._streams[stream_ref.index].cadence
        if cadence is None:
            return (), (), ()
        return cadence_observations(cadence, stream_ref, time_base, completed)


def _decoded_values(agg, stream_ref, time_base, sample_rate, completed):
    operation = stream_ref.operation
    pass_ref = PassRef(operation, PassKind.DECODED)
    coordinate = CoordinateRef(operation, CoordinateSystem.DECODED_PRESENTATION, stream_ref)
    count = agg.count
    no_records_failed = count == 0 and not completed
    absent = UnknownReason.INSUFFICIENT_RECORDS if completed else UnknownReason.FAILED
    inputs = {Quantity.SAMPLE_RATE: sample_rate, Quantity.TIME_BASE: time_base}
    missing = tuple((stream_ref, quantity) for quantity in DECODED_INPUTS
                    if not isinstance(inputs[quantity], (Reported, TimeBase))) if agg.audio else ()

    def qualification(contributing, reasons=()):
        return Qualification(pass_ref, count, contributing, count - contributing, reasons)

    def counted(quantity, value, contributing=None, reasons=()):
        if no_records_failed:
            return Unknown(quantity, UnknownReason.FAILED, pass_ref=pass_ref)
        return Measured(quantity, value, pass_ref, qualification(count if contributing is None else contributing,
                                                                 reasons))

    def position(quantity, value, series_qualification):
        if value is None:
            return Unknown(quantity, absent, coordinate, pass_ref)
        return Measured(quantity, Ticks(value, time_base), pass_ref, series_qualification, coordinate)

    pts = agg.pts
    pts_reasons = _reasons((SkipReason.MISSING_PTS, pts.missing), (SkipReason.MALFORMED_PTS, pts.malformed))
    pts_q = qualification(pts.usable, pts_reasons)
    end_q = qualification(agg.end_contributing, agg.end_skips.pairs())
    if agg.end_contributing == 0:
        end = Unknown(Quantity.MAX_PRESENTED_END, absent, coordinate, pass_ref)
    elif agg.audio and missing:
        end = Unknown(Quantity.MAX_PRESENTED_END, UnknownReason.INPUT_UNAVAILABLE, coordinate, pass_ref, missing)
    elif agg.audio:
        value, ordinal, end_pts, samples = agg.end
        frame = ContributingAudioFrame(stream_ref, ordinal, Ticks(end_pts, time_base), samples)
        end = Inferred(Quantity.MAX_PRESENTED_END, RationalTicks(value, time_base),
                       InferenceMethod.MAX_PTS_PLUS_SAMPLES, (frame, sample_rate), end_q, coordinate)
    else:
        value, ordinal, end_pts, duration = agg.end
        frame = ContributingFrame(stream_ref, ordinal, Ticks(end_pts, time_base), Ticks(duration, time_base))
        end = Inferred(Quantity.MAX_PRESENTED_END, Ticks(value, time_base), InferenceMethod.MAX_PTS_PLUS_DURATION,
                       (frame,), end_q, coordinate)
    decoded = (
        counted(Quantity.FRAME_COUNT, count),
        position(Quantity.FIRST_PRESENTED_PTS, pts.first, pts_q),
        position(Quantity.LAST_PRESENTED_PTS, pts.last, pts_q),
        position(Quantity.MIN_PRESENTED_PTS, pts.minimum, pts_q),
        position(Quantity.MAX_PRESENTED_PTS, pts.maximum, pts_q),
        counted(Quantity.NON_INCREASING_PRESENTED_PTS_COUNT, pts.non_increasing, pts.usable, pts_reasons),
        counted(Quantity.TESTED_PRESENTED_PTS_PAIRS, pts.pairs, pts.usable, pts_reasons),
        counted(Quantity.BEST_EFFORT_DIFFERS_COUNT, agg.best_effort_differs, agg.best_effort_contributing,
                agg.best_effort_skips.pairs()),
        end,
    )
    if not agg.audio:
        return decoded, ()
    continuity_reasons = agg.continuity_skips.pairs()
    if missing and agg.eligible_untested and not no_records_failed:
        breaks = Unknown(Quantity.CONTINUITY_BREAKS, UnknownReason.INPUT_UNAVAILABLE, pass_ref=pass_ref,
                         missing_inputs=missing)
    else:
        breaks = counted(Quantity.CONTINUITY_BREAKS, agg.breaks, agg.tested, continuity_reasons)
    decoded += (
        counted(Quantity.DECODED_SAMPLE_COUNT, agg.samples, agg.samples_contributing, agg.samples_skips.pairs()),
        counted(Quantity.CONTINUITY_TESTED_BOUNDARIES, agg.tested, agg.tested, continuity_reasons),
        counted(Quantity.CONTINUITY_UNTESTED_BOUNDARIES, agg.untested, agg.tested, continuity_reasons),
        breaks,
    )
    decoded += _drift_values(agg, count, completed, missing, pts.usable, pass_ref, qualification, time_base)
    examples = () if not isinstance(breaks, Measured) else tuple(
        ContinuityExample(ordinal, Ticks(example_pts, time_base), gap) for ordinal, example_pts, gap in agg.examples)
    return decoded, examples


def _drift_values(agg, count, completed, missing, usable_pts, pass_ref, qualification, time_base):
    """The drift extrema by their availability mapping (slice C, issue #44, C-C2), checked in this order."""
    if not completed:
        reason, inputs = UnknownReason.FAILED, ()
    elif count == 0:
        reason, inputs = UnknownReason.INSUFFICIENT_RECORDS, ()
    elif missing:
        reason, inputs = UnknownReason.INPUT_UNAVAILABLE, missing
    elif agg.untested or agg.samples_contributing != count or usable_pts != count:
        reason, inputs = UnknownReason.INSUFFICIENT_RECORDS, ()
    else:
        whole = qualification(count)
        return tuple(Measured(quantity, RationalTickLength(Fraction(value), time_base), pass_ref, whole)
                     for quantity, value in zip(DRIFT_QUANTITIES, (-agg.drift_min, agg.drift_max)))
    return tuple(Unknown(quantity, reason, pass_ref=pass_ref, missing_inputs=inputs) for quantity in DRIFT_QUANTITIES)


class DecodedPass:
    """The decoded pass of one operation: its selection, the inclusion of every declared stream, and the frame
    reader feeding the decoded aggregator. `reader` is the line consumer media.py drives."""

    def __init__(self, metadata, selection):
        if selection not in DECODED_SELECTIONS:
            raise ObservationError('A decoded pass needs the audio_only or all decode selection')
        self.selection = selection
        self.pass_selection = DECODED_SELECTIONS[selection]
        codec_type_at = STREAM_METADATA_QUANTITIES.index(Quantity.CODEC_TYPE)
        sample_rate_at = STREAM_METADATA_QUANTITIES.index(Quantity.SAMPLE_RATE)
        rate_at = {source: STREAM_METADATA_QUANTITIES.index(source.quantity) for source in GridRateSource}
        self.inclusions, included = {}, {}
        for index, values in metadata.streams:
            codec_type = values[codec_type_at]
            inclusion = self.inclusions[index] = decoded_inclusion(selection, codec_type)
            if inclusion is DecodedInclusion.INCLUDED:
                audio = codec_type.value == 'audio'
                sample_rate, time_base = values[sample_rate_at], metadata.time_base(index)
                usable = isinstance(sample_rate, Reported) and isinstance(time_base, TimeBase)
                cadence = None if audio else CadenceAccumulator(
                    time_base, {source: values[at] for source, at in rate_at.items()})
                included[index] = (audio, 1 / (sample_rate.value * time_base.value) if audio and usable else None,
                                   cadence)
        self.aggregator = DecodedAggregator(metadata.indexes, included)
        self.reader = FrameReader(self.aggregator.add,
                                  subtitle_sections_allowed=selection is DecodeSelection.ALL)

    def coverage(self, operation):
        a, r = self.aggregator, self.reader
        return FramePassCoverage(
            PassRef(operation, PassKind.DECODED), a.encountered, a.malformed, a.without_stream_index,
            a.malformed_stream_index, a.unassigned, a.not_included, a.attributed, r.incomplete_record_discarded,
            r.subtitle_sections, r.ignored_lines)


# --- Assembly ------------------------------------------------------------------------------------------------

def assemble_observations(metadata, aggregator, metadata_execution, packet_execution, evidence_outcome,
                          decoded=None, decoded_execution=None):
    """The shareable observation set of one operation from its interpreted passes. `decoded` is the operation's
    DecodedPass, with its `decoded_execution`, or None when decoding was off."""
    operation = metadata.operation
    completed = packet_execution.completed
    decoded_completed = decoded_execution is not None and decoded_execution.completed
    sample_rate_at = STREAM_METADATA_QUANTITIES.index(Quantity.SAMPLE_RATE)
    streams = []
    for index, values in metadata.streams:
        stream_ref = StreamRef(operation, index)
        time_base = metadata.time_base(index)
        packets, skip_examples, discard_examples = aggregator.stream_packets(stream_ref, time_base, completed)
        inclusion, decoded_values, continuity_examples = DecodedInclusion.NOT_REQUESTED, (), ()
        cadence = presented_steps = grid_tests = ()
        if decoded is not None:
            inclusion = decoded.inclusions[index]
            if inclusion is DecodedInclusion.INCLUDED:
                decoded_values, continuity_examples = decoded.aggregator.stream_decoded(
                    stream_ref, time_base, values[sample_rate_at], decoded_completed)
                cadence, presented_steps, grid_tests = decoded.aggregator.stream_cadence(
                    stream_ref, time_base, decoded_completed)
        streams.append(StreamObservation(stream_ref, values, packets, skip_examples, discard_examples, inclusion,
                                         decoded_values, continuity_examples, cadence, presented_steps, grid_tests))
    selections = (METADATA_SELECTION, PACKET_SELECTION)
    if decoded is None:
        provenance = Provenance(PROVIDER, metadata.tool_version, selections)
        return StreamTimingObservations(
            operation, tuple(streams), metadata.format, metadata_execution, packet_execution,
            aggregator.coverage(operation), evidence_outcome, provenance)
    provenance = Provenance(PROVIDER, metadata.tool_version, selections + (decoded.pass_selection,))
    return StreamTimingObservations(
        operation, tuple(streams), metadata.format, metadata_execution, packet_execution,
        aggregator.coverage(operation), evidence_outcome, provenance, decoded.selection, decoded_execution,
        decoded.coverage(operation))
