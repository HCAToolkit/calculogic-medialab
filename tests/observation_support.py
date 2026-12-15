"""Synthetic FFprobe inputs and test-only helpers for stream timing observation tests (issue #29).

Everything here is generated: no media, no real paths. `observation_content` is the identity-independent
content comparison the specification keeps out of the public API (it replaces every operation with one
placeholder), so it cannot become an early serialization contract before U1.
"""
import dataclasses
import enum
import json
from fractions import Fraction
from calculogic_medialab import ffprobe_timing
from calculogic_medialab.identity import EvidenceOutcome
from calculogic_medialab.media_observations import (
    ObservationOperation, PassExecution, PassKind, PassRef, StopReason)


def stream(index, codec_type='video', codec_name='h264', time_base='1/1000', **fields):
    """A metadata stream object; pass a field as None to omit it."""
    data = {'index': index, 'codec_type': codec_type, 'codec_name': codec_name, 'time_base': time_base}
    data.update(fields)
    return {key: value for key, value in data.items() if value is not None}


def metadata_json(*streams, fmt=None, version='6.1.1-3ubuntu5', omit_format=False):
    document = {'program_version': {'version': version}, 'programs': [], 'streams': list(streams)}
    if not omit_format:
        document['format'] = fmt if fmt is not None else {
            'nb_streams': len(streams), 'format_name': 'matroska,webm', 'start_time': '0.000000',
            'duration': '2.000000'}
    return json.dumps(document).encode()


def packet(stream_index, pts='N/A', dts='N/A', duration='N/A', side=(), extra=()):
    """Default-writer lines of one packet record. `side` is a sequence of side-data sections, each a sequence
    of (key, value) pairs; `extra` adds raw lines inside the packet before its end."""
    lines = [b'[PACKET]']
    if stream_index is not None:
        lines.append(b'stream_index=' + str(stream_index).encode())
    lines += [b'pts=' + str(pts).encode(), b'dts=' + str(dts).encode(), b'duration=' + str(duration).encode()]
    for section in side:
        lines.append(b'[SIDE_DATA]')
        lines += [key.encode() + b'=' + str(value).encode() for key, value in section]
        lines.append(b'[/SIDE_DATA]')
    lines += [line if isinstance(line, bytes) else line.encode() for line in extra]
    lines.append(b'[/PACKET]')
    return lines


def packets(*records):
    return [line for record in records for line in record]


def execution(operation, kind, *, started=True, exit_status=0, stderr=0, stopped=StopReason.NO, complete=True):
    if not started:
        return PassExecution(PassRef(operation, kind), True, False, None, 0, StopReason.NO, False)
    return PassExecution(PassRef(operation, kind), True, True, exit_status, stderr, stopped, complete)


def observe(metadata, lines, *, exit_status=0, end=True, packet_started=True, outcome=EvidenceOutcome.MATCH,
            operation=None):
    """Run interpretation, aggregation and assembly over synthetic output, as media.py would.
    `end=False` simulates a pass that stopped reading before the physical end (no end_of_output)."""
    operation = operation or ObservationOperation.new()
    interpreted = ffprobe_timing.interpret_metadata(metadata, operation)
    aggregator = ffprobe_timing.PacketAggregator(interpreted.indexes)
    if packet_started:
        for line in lines:
            if not aggregator.feed(line):
                break
        else:
            if end:
                aggregator.end_of_output()
        packet_execution = execution(operation, PassKind.PACKETS, exit_status=exit_status,
                                     stopped=aggregator.stopped, complete=aggregator.structurally_complete_end)
    else:
        packet_execution = execution(operation, PassKind.PACKETS, started=False)
    return ffprobe_timing.assemble_observations(
        interpreted, aggregator, execution(operation, PassKind.METADATA), packet_execution, outcome)


_OPERATION = '<operation>'


def observation_content(value):
    """Identity-independent content of an observation value: dataclass fields in order, with every
    ObservationOperation replaced by one placeholder. Test helper only."""
    if isinstance(value, ObservationOperation):
        return _OPERATION
    if dataclasses.is_dataclass(value):
        return (type(value).__name__,) + tuple(
            (field.name, observation_content(getattr(value, field.name))) for field in dataclasses.fields(value))
    if isinstance(value, tuple):
        return tuple(observation_content(item) for item in value)
    if isinstance(value, (enum.Enum, int, str, Fraction, type(None))):
        return value
    raise TypeError(f'Unexpected content type {type(value).__name__}')


def all_text(value):
    """repr of an object plus every string reachable through dataclass fields and tuples."""
    parts = [repr(value)]

    def walk(item):
        if dataclasses.is_dataclass(item):
            for field in dataclasses.fields(item):
                walk(getattr(item, field.name))
        elif isinstance(item, tuple):
            for element in item:
                walk(element)
        elif isinstance(item, str):
            parts.append(item)
    walk(value)
    return '\n'.join(parts)


def frame(stream_index, pts='N/A', duration='N/A', nb_samples=None, best_effort=None, sections=(), extra=()):
    """Default-writer lines of one decoded frame record (issue #33, PO-2). `best_effort` defaults to pts;
    `nb_samples=None` omits the key. `sections` adds nested lines (raw, already bracketed) before the end;
    `extra` adds raw lines directly inside the frame."""
    lines = [b'[FRAME]']
    if stream_index is not None:
        lines.append(b'stream_index=' + str(stream_index).encode())
    lines.append(b'pts=' + str(pts).encode())
    lines.append(b'best_effort_timestamp=' + str(pts if best_effort is None else best_effort).encode())
    lines.append(b'duration=' + str(duration).encode())
    if nb_samples is not None:
        lines.append(b'nb_samples=' + str(nb_samples).encode())
    lines += [line if isinstance(line, bytes) else line.encode() for line in extra]
    lines += [line if isinstance(line, bytes) else line.encode() for line in sections]
    lines.append(b'[/FRAME]')
    return lines


def subtitle(*inner):
    return [b'[SUBTITLE]'] + [line if isinstance(line, bytes) else line.encode() for line in inner] + [b'[/SUBTITLE]']


def observe_decoded(metadata, frame_lines, selection, *, packet_lines=(), exit_status=0, end=True, started=True,
                    outcome=EvidenceOutcome.MATCH, operation=None):
    """`observe` plus a decoded pass over synthetic frame lines, as media.py would run it. Returns the observation
    set and the DecodedPass (for its reader and aggregator)."""
    operation = operation or ObservationOperation.new()
    interpreted = ffprobe_timing.interpret_metadata(metadata, operation)
    aggregator = ffprobe_timing.PacketAggregator(interpreted.indexes)
    for line in packet_lines:
        aggregator.feed(line)
    aggregator.end_of_output()
    packet_execution = execution(operation, PassKind.PACKETS, complete=aggregator.structurally_complete_end)
    decoded = ffprobe_timing.DecodedPass(interpreted, selection)
    if started:
        reader = decoded.reader
        for line in frame_lines:
            if not reader.feed(line):
                break
        else:
            if end:
                reader.end_of_output()
        decoded_execution = execution(operation, PassKind.DECODED, exit_status=exit_status, stopped=reader.stopped,
                                      complete=reader.structurally_complete_end)
    else:
        decoded_execution = execution(operation, PassKind.DECODED, started=False)
    observations = ffprobe_timing.assemble_observations(
        interpreted, aggregator, execution(operation, PassKind.METADATA), packet_execution, outcome, decoded,
        decoded_execution)
    return observations, decoded


# The PO-2 fields `po1_content` drops, by owning class and field name (criterion 12). Any other field it does not
# know fails, so a new field cannot slip into or out of the PO-1 projection silently.
PO2_FIELDS = {
    'StreamObservation': frozenset(('decoded_inclusion', 'decoded', 'continuity_examples')),
    'StreamTimingObservations': frozenset(('decode_selection', 'decoded_execution', 'decoded_coverage')),
    'Unknown': frozenset(('missing_inputs',)),
    'PassSelection': frozenset(('stream_specifier',)),
}
PO1_FIELDS = {
    'StreamTimingObservations': ('operation', 'streams', 'format', 'metadata_execution', 'packet_execution',
                                 'packet_coverage', 'evidence_outcome', 'provenance'),
    'StreamObservation': ('stream', 'metadata', 'packets', 'skip_samples_examples', 'discard_padding_examples'),
    'Unknown': ('quantity', 'reason', 'coordinate', 'pass_ref'),
    'PassSelection': ('kind', 'writer', 'entries'),
}


def po1_content(value):
    """`observation_content` projected onto PO-1's fields: the PO-2 fields above are dropped by name, at any depth;
    a class listed in PO1_FIELDS must have exactly its PO-1 fields plus its named PO-2 fields. Test helper only."""
    if isinstance(value, ObservationOperation):
        return _OPERATION
    if dataclasses.is_dataclass(value):
        name = type(value).__name__
        names = tuple(field.name for field in dataclasses.fields(value))
        dropped = PO2_FIELDS.get(name, frozenset())
        kept = tuple(field for field in names if field not in dropped)
        if name in PO1_FIELDS and (kept != PO1_FIELDS[name] or set(names) - set(kept) != dropped):
            raise TypeError(f'Unexpected fields on {name}: {names}')
        if name not in PO1_FIELDS and dropped:
            raise TypeError(f'Unexpected PO-2 class {name}')
        return (name,) + tuple((field, po1_content(getattr(value, field))) for field in kept)
    if isinstance(value, tuple):
        return tuple(po1_content(item) for item in value)
    if isinstance(value, (enum.Enum, int, str, Fraction, type(None))):
        return value
    raise TypeError(f'Unexpected content type {type(value).__name__}')
