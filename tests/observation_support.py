"""Synthetic FFprobe inputs and test-only helpers for stream timing observation tests (issues #29, #33, #35).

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


# The PO-2 fields `po1_content` drops, by owning class and field name (criterion 12).
PO2_FIELDS = {
    'StreamObservation': ('decoded_inclusion', 'decoded', 'continuity_examples'),
    'StreamTimingObservations': ('decode_selection', 'decoded_execution', 'decoded_coverage'),
    'Unknown': ('missing_inputs',),
    'PassSelection': ('stream_specifier',),
}
# The PO-3 fields both projections drop, by owning class and field name (issue #35, criteria 6 and 7).
PO3_FIELDS = {
    'StreamObservation': ('cadence', 'presented_steps', 'grid_tests'),
}
# Every dataclass a PO-1 observation set can hold, with its PO-1 fields in order, as PO-1 (merge 981ee43) declared
# them. ObservationOperation is replaced by a placeholder before its fields are read. Any other dataclass, and any
# field neither listed here nor named above, fails the projection (PO2-I4).
PO1_FIELDS = {
    'StreamTimingObservations': ('operation', 'streams', 'format', 'metadata_execution', 'packet_execution',
                                 'packet_coverage', 'evidence_outcome', 'provenance'),
    'StreamObservation': ('stream', 'metadata', 'packets', 'skip_samples_examples', 'discard_padding_examples'),
    'FormatObservation': ('operation', 'values'),
    'Reported': ('quantity', 'value', 'raw', 'field', 'pass_ref'),
    'Measured': ('quantity', 'value', 'pass_ref', 'qualification', 'coordinate'),
    'Inferred': ('quantity', 'value', 'method', 'inputs', 'qualification', 'coordinate'),
    'Unknown': ('quantity', 'reason', 'coordinate', 'pass_ref'),
    'ContributingRecord': ('stream', 'ordinal', 'pts', 'duration'),
    'Qualification': ('pass_ref', 'records_considered', 'records_contributing', 'records_skipped', 'skip_reasons'),
    'SideDataExample': ('ordinal', 'pts', 'value'),
    'Ticks': ('value', 'time_base'),
    'TimeBase': ('value',),
    'ProviderText': ('text',),
    'StreamRef': ('operation', 'index'),
    'PassRef': ('operation', 'kind'),
    'CoordinateRef': ('operation', 'system', 'stream'),
    'PassExecution': ('pass_ref', 'attempted', 'started', 'exit_status', 'stderr_line_count', 'stopped',
                      'structurally_complete_end'),
    'PacketPassCoverage': ('pass_ref', 'records_encountered', 'records_malformed', 'records_without_stream_index',
                           'records_malformed_stream_index', 'records_unassigned', 'records_attributed',
                           'incomplete_record_discarded'),
    'Provenance': ('provider', 'tool_version', 'passes'),
    'PassSelection': ('kind', 'writer', 'entries'),
}
# The frozen PO-2 inventory (merge 6aa62f7): every dataclass a PO-2 observation set can hold, with its fields in
# order. Written out rather than derived, so that a later change to the contracts cannot widen it silently.
PO2_INVENTORY = {
    'StreamTimingObservations': ('operation', 'streams', 'format', 'metadata_execution', 'packet_execution',
                                 'packet_coverage', 'evidence_outcome', 'provenance', 'decode_selection',
                                 'decoded_execution', 'decoded_coverage'),
    'StreamObservation': ('stream', 'metadata', 'packets', 'skip_samples_examples', 'discard_padding_examples',
                          'decoded_inclusion', 'decoded', 'continuity_examples'),
    'FormatObservation': ('operation', 'values'),
    'Reported': ('quantity', 'value', 'raw', 'field', 'pass_ref'),
    'Measured': ('quantity', 'value', 'pass_ref', 'qualification', 'coordinate'),
    'Inferred': ('quantity', 'value', 'method', 'inputs', 'qualification', 'coordinate'),
    'Unknown': ('quantity', 'reason', 'coordinate', 'pass_ref', 'missing_inputs'),
    'ContributingRecord': ('stream', 'ordinal', 'pts', 'duration'),
    'ContributingFrame': ('stream', 'ordinal', 'pts', 'duration'),
    'ContributingAudioFrame': ('stream', 'ordinal', 'pts', 'nb_samples'),
    'Qualification': ('pass_ref', 'records_considered', 'records_contributing', 'records_skipped', 'skip_reasons'),
    'SideDataExample': ('ordinal', 'pts', 'value'),
    'ContinuityExample': ('ordinal', 'pts', 'gap'),
    'Ticks': ('value', 'time_base'),
    'RationalTicks': ('value', 'time_base'),
    'TimeBase': ('value',),
    'ProviderText': ('text',),
    'StreamRef': ('operation', 'index'),
    'PassRef': ('operation', 'kind'),
    'CoordinateRef': ('operation', 'system', 'stream'),
    'PassExecution': ('pass_ref', 'attempted', 'started', 'exit_status', 'stderr_line_count', 'stopped',
                      'structurally_complete_end'),
    'PacketPassCoverage': ('pass_ref', 'records_encountered', 'records_malformed', 'records_without_stream_index',
                           'records_malformed_stream_index', 'records_unassigned', 'records_attributed',
                           'incomplete_record_discarded'),
    'FramePassCoverage': ('pass_ref', 'records_encountered', 'records_malformed', 'records_without_stream_index',
                          'records_malformed_stream_index', 'records_unassigned', 'records_not_included',
                          'records_attributed', 'incomplete_record_discarded', 'subtitle_sections', 'ignored_lines'),
    'Provenance': ('provider', 'tool_version', 'passes'),
    'PassSelection': ('kind', 'writer', 'entries', 'stream_specifier'),
}
_CONTRACTS_MODULE = 'calculogic_medialab.media_observations'


def _dropped(*tables):
    merged = {}
    for table in tables:
        for name, fields in table.items():
            merged[name] = merged.get(name, ()) + fields
    return merged


_PO1_DROPPED = _dropped(PO2_FIELDS, PO3_FIELDS)


def _projection(value, inventory, dropped, what):
    """`observation_content` projected onto an inventory: the dropped fields are removed by name, at any depth.
    Every dataclass must be a contract class of the inventory whose fields are exactly its inventory fields with
    its dropped fields interleaved as declared; anything else raises TypeError."""
    if isinstance(value, ObservationOperation):
        return _OPERATION
    if dataclasses.is_dataclass(value):
        cls = type(value)
        name = cls.__name__
        if cls.__module__ != _CONTRACTS_MODULE or name not in inventory:
            raise TypeError(f'Unexpected dataclass {cls.__module__}.{name} in a {what} projection')
        names = tuple(field.name for field in dataclasses.fields(value))
        drop = dropped.get(name, ())
        kept = tuple(field for field in names if field not in drop)
        if kept != inventory[name] or tuple(field for field in names if field in drop) != drop:
            raise TypeError(f'Unexpected fields on {name}: {names}')
        return (name,) + tuple((field, _projection(getattr(value, field), inventory, dropped, what))
                               for field in kept)
    if isinstance(value, tuple):
        return tuple(_projection(item, inventory, dropped, what) for item in value)
    if isinstance(value, (enum.Enum, int, str, Fraction, type(None))):
        return value
    raise TypeError(f'Unexpected content type {type(value).__name__}')


def po1_content(value):
    """`observation_content` projected onto PO-1's fields: the PO-2 and PO-3 fields above are dropped by name, at
    any depth. Every dataclass must be a contract class of PO1_FIELDS with exactly its PO-1 fields and its named
    later fields interleaved as declared; anything else raises TypeError. Test helper only."""
    return _projection(value, PO1_FIELDS, _PO1_DROPPED, 'PO-1')


def po2_content(value):
    """`observation_content` projected onto the frozen PO-2 inventory: exactly the PO-3 fields are dropped by name.
    Any other dataclass or field raises TypeError. Test helper only (issue #35, criterion 7)."""
    return _projection(value, PO2_INVENTORY, PO3_FIELDS, 'PO-2')
