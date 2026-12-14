"""FFprobe-specific interpretation for stream timing observations; see docs/ARCHITECTURE.md (ffprobe_timing.py).

Issue #29 (PO-1). No I/O: this module consumes FFprobe output that media.py has already read (metadata JSON
bytes, packet lines) and never starts a process. It owns the exact numeric parser (`probe_value`, moved
unchanged from media.py, which re-exports it), the field selections of both passes, field constraints, text
validation, the packet record grammar and incremental per-stream aggregation. Results are the provider-neutral
values of media_observations.py.

Failures it raises name fields, stream indexes and pass kinds only, and are raised outside any exception
handler, so they carry no cause or context. Provider text that fails validation is never kept in any form.
"""
import json
import re
from fractions import Fraction
from .media_observations import (
    FORMAT_QUANTITIES, JSON_INTEGER, MAX_SIDE_DATA_EXAMPLES, STREAM_METADATA_QUANTITIES, ContributingRecord,
    CoordinateRef, CoordinateSystem, FormatObservation, InferenceMethod, Inferred, Measured, ObservationError,
    PacketPassCoverage, PassKind, PassRef, PassSelection, Provenance, ProviderText, Qualification, Quantity,
    Reported, SideDataExample, SkipReason, StopReason, StreamObservation, StreamRef, StreamTimingObservations, Ticks,
    TimeBase, Unknown, UnknownReason)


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


def pass_arguments(selection):
    """FFprobe arguments for a pass, without the program name or the source path."""
    return ('-v', 'error', '-show_entries', selection.entries, '-of', selection.writer)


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
_ABSENT, _BAD = object(), object()  # field outcomes besides an int value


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


# --- Assembly ------------------------------------------------------------------------------------------------

def assemble_observations(metadata, aggregator, metadata_execution, packet_execution, evidence_outcome):
    """The shareable observation set of one operation from its interpreted passes."""
    operation = metadata.operation
    completed = packet_execution.completed
    streams = []
    for index, values in metadata.streams:
        stream_ref = StreamRef(operation, index)
        packets, skip_examples, discard_examples = aggregator.stream_packets(
            stream_ref, metadata.time_base(index), completed)
        streams.append(StreamObservation(stream_ref, values, packets, skip_examples, discard_examples))
    provenance = Provenance(PROVIDER, metadata.tool_version, (METADATA_SELECTION, PACKET_SELECTION))
    return StreamTimingObservations(
        operation, tuple(streams), metadata.format, metadata_execution, packet_execution,
        aggregator.coverage(operation), evidence_outcome, provenance)
