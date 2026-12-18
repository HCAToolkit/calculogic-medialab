"""Inspect a local source without modifying it: source-file resolution, revision evidence collection and
FFprobe process execution. FFprobe interpretation belongs to ffprobe_timing.py."""
import errno
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path
from . import ffprobe_timing
from .identity import FileLocator, SizeMtimeEvidence, check_evidence
from .media_observations import (
    DecodeSelection, LocalObservationContext, ObservationError, ObservationOperation, ObservationResult,
    PassExecution, PassKind, PassRef, StopReason, _member)


def _is_legacy_symlink_loop(exc):
    """True only for CPython's pre-3.13 Path.resolve diagnostic: RuntimeError("Symlink loop from ...")."""
    return (sys.version_info < (3, 13) and type(exc) is RuntimeError
            and str(exc).startswith('Symlink loop from '))


def resolve_source_file(source):
    """Resolve a media source path; the source must be an existing regular file."""
    unresolved = Path(source)
    try:
        path = unresolved.resolve(strict=True)
    except RuntimeError as exc:
        # Before Python 3.13 a symbolic-link loop is reported as RuntimeError; report it as the
        # OSError (ELOOP) that 3.13+ raises (issue #22). Any other RuntimeError propagates.
        if not _is_legacy_symlink_loop(exc):
            raise
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(unresolved)) from exc
    if not path.is_file():
        raise ValueError(f'Expected a media file, not a directory or special file: {path}')
    return path


def inspect_media(source):
    path = resolve_source_file(source)
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


# The exact FFprobe value parser is owned by ffprobe_timing.py (issue #29); re-exported here unchanged.
probe_value = ffprobe_timing.probe_value


def inspect_video_times(path):
    """Exact presentation times in seconds of every packet of the first video stream of a rendered file, sorted by
    presentation (slice C, C-D9 and C-C1). Used for output verification only, on a file this process rendered;
    a missing or malformed time base or pts raises ValueError with fixed text."""
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                             'stream=time_base:packet=pts', '-of', 'json', str(path)],
                            capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    streams, packets = data.get('streams'), data.get('packets', [])
    if not isinstance(streams, list) or len(streams) != 1 or not isinstance(packets, list):
        raise ValueError('Output video timestamps are unavailable')
    time_base = probe_value(streams[0], 'time_base', label='Output video')
    if any(not isinstance(p, dict) or type(p.get('pts')) is not int for p in packets):
        raise ValueError('Output video packet without a presentation timestamp')
    return tuple(sorted(p['pts'] * time_base for p in packets))


def source_signature(source):
    stat = Path(source).stat()
    return {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def observe_regular_file(path):
    """Weak revision evidence from one stat of `path`, taken only if that same stat shows a regular file.
    Coherent, not immutable: the file can change right after the stat."""
    result = os.stat(path)  # follows symbolic links; OSError (for example a vanished file) propagates
    if not stat.S_ISREG(result.st_mode):
        raise ValueError(f'Expected a media file, not a directory or special file: {path}')
    return SizeMtimeEvidence(result.st_size, result.st_mtime_ns)


def observe_file_evidence(locator):
    """Weak revision evidence for the file at `locator` now, or None if its stat fails or does not show a
    regular file (missing, vanished, a symbolic-link loop, a directory or a special file). The locator is
    already absolute and the stat follows links, so it is not resolved. Comparing evidence belongs to identity.py."""
    if not isinstance(locator, FileLocator):
        raise ValueError(f'Expected a FileLocator, not {locator!r}')
    try:
        return observe_regular_file(locator.path)
    except (OSError, ValueError):
        return None


# --- Stream timing observation (issue #29, PO-1) -------------------------------------------------------------

_FFPROBE_COMMAND = ('ffprobe',)  # the provider program; tests substitute a fake provider
_METADATA_OUTPUT_LIMIT = 16 * 1024 * 1024  # bytes; the metadata pass's output grows only with stream count
_TOO_LONG = object()


def _bounded_lines(stream):
    """Yield each line of a binary stream without its line ending, never reading more than one bounded line
    at a time. An over-long line yields _TOO_LONG once and ends the iteration."""
    limit = ffprobe_timing.MAX_LINE_LENGTH
    while True:
        line = stream.readline(limit + 2)  # room for the line ending, so a line at the cap is whole
        if not line:
            return
        if line.endswith(b'\n'):
            line = line[:-2] if line.endswith(b'\r\n') else line[:-1]
        if len(line) > limit:
            yield _TOO_LONG
            return
        yield line


class _StderrCounter(threading.Thread):
    """Drains a binary stream concurrently and only counts its lines; text is never kept. Reads are bounded,
    so an over-long line costs one bounded buffer and counts as one line."""

    def __init__(self, stream):
        super().__init__(name='ffprobe-stderr-counter', daemon=True)
        self.stream = stream
        self.count = 0

    def run(self):
        partial = False
        limit = ffprobe_timing.MAX_LINE_LENGTH + 2
        while True:
            chunk = self.stream.readline(limit)
            if not chunk:
                break
            partial = not chunk.endswith(b'\n')
            if not partial:
                self.count += 1
        if partial:
            self.count += 1


def _read_limited(stream, limit):
    """Read a binary stream to its end in bounded chunks: (data, False), or (partial data, True) as soon as it
    exceeds `limit`. Memory follows the output's actual size, not the limit."""
    chunks, size = [], 0
    while True:
        chunk = stream.read1(65536)
        if not chunk:
            return b''.join(chunks), False
        size += len(chunk)
        if size > limit:
            return b'', True
        chunks.append(chunk)


def _start(selection, path):
    """Start an FFprobe pass reading `path`; OSError propagates when it cannot be started."""
    arguments = (*_FFPROBE_COMMAND, *ffprobe_timing.pass_arguments(selection), str(path))
    return subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _start_counter(process):
    counter = _StderrCounter(process.stderr)
    counter.start()
    return counter


def _finish(process, counter, terminate):
    """Terminate (when asked and still running), reap the child and join the stderr reader if it started.
    Runs on every exit path from the moment the child exists, including a failure to create or start the
    stderr reader, a consumer exception and KeyboardInterrupt."""
    try:
        if terminate and process.poll() is None:
            process.kill()
    finally:
        process.stdout.close()
        process.wait()
        if counter is not None and counter.ident is not None:
            counter.join()
        process.stderr.close()


def _run_metadata_pass(path, pass_ref):
    process = _start(ffprobe_timing.METADATA_SELECTION, path)
    counter, normal, too_large = None, False, False
    try:  # the child is owned from here: every exit path below reaps it
        counter = _start_counter(process)
        output, too_large = _read_limited(process.stdout, _METADATA_OUTPUT_LIMIT)
        normal = True
    finally:
        _finish(process, counter, terminate=not normal or too_large)
    if too_large:
        raise ObservationError('FFprobe metadata output exceeds its size limit')
    if process.returncode != 0:
        raise ObservationError(f'FFprobe metadata pass exited with status {process.returncode}')
    return output, PassExecution(pass_ref, True, True, 0, counter.count, StopReason.NO, True)


def _run_streaming_pass(path, selection, consumer, pass_ref):
    """Run one line-streaming pass (packets or decoded frames) into `consumer`, which has `feed`, `line_too_long`,
    `end_of_output`, `stopped` and `structurally_complete_end`. A pass that cannot start is recorded, not raised,
    so the earlier passes' observations are still returned. The child is owned from the moment it exists."""
    try:
        process = _start(selection, path)
    except OSError:
        process = None
    if process is None:
        return PassExecution(pass_ref, True, False, None, 0, StopReason.NO, False)
    counter, normal = None, False
    try:  # the child is owned from here: every exit path below reaps it
        counter = _start_counter(process)
        for line in _bounded_lines(process.stdout):
            if line is _TOO_LONG:
                consumer.line_too_long()
                break
            if not consumer.feed(line):
                break
        else:
            consumer.end_of_output()
        normal = True
    finally:
        _finish(process, counter, terminate=not normal or consumer.stopped is not StopReason.NO)
    return PassExecution(pass_ref, True, True, process.returncode, counter.count, consumer.stopped,
                         consumer.structurally_complete_end)


def _run_packet_pass(path, aggregator, pass_ref):
    return _run_streaming_pass(path, ffprobe_timing.PACKET_SELECTION, aggregator, pass_ref)


def observe_stream_timing(source, *, decode=DecodeSelection.OFF):
    """Observe one source's stream timing read only, with one metadata pass, one streaming packet pass and, when
    `decode` is `audio_only` or `all`, one streaming decoded pass (issue #33, PO-2). Decoding reads and decodes
    every selected stream in full; video decoding, under `all`, dominates its cost.

    Returns an ObservationResult: `result.observations` is shareable; `result.local` (and so the result as a
    whole) is machine-local. The passes are bracketed by revision evidence, and only its outcome is shared.
    """
    _member(decode, DecodeSelection, 'a decode selection')
    path = resolve_source_file(source)
    initial = observe_regular_file(path)
    operation = ObservationOperation.new()
    output, metadata_execution = _run_metadata_pass(path, PassRef(operation, PassKind.METADATA))
    metadata = ffprobe_timing.interpret_metadata(output, operation)
    aggregator = ffprobe_timing.PacketAggregator(metadata.indexes)
    packet_execution = _run_packet_pass(path, aggregator, PassRef(operation, PassKind.PACKETS))
    decoded, decoded_execution = None, None
    if decode is not DecodeSelection.OFF:
        decoded = ffprobe_timing.DecodedPass(metadata, decode)
        decoded_execution = _run_streaming_pass(
            path, decoded.pass_selection, decoded.reader, PassRef(operation, PassKind.DECODED))
    locator = FileLocator(str(path))
    final = observe_file_evidence(locator)
    evidence_check = check_evidence(initial, final)
    observations = ffprobe_timing.assemble_observations(
        metadata, aggregator, metadata_execution, packet_execution, evidence_check.outcome, decoded,
        decoded_execution)
    return ObservationResult(observations, LocalObservationContext(operation, locator, initial, final, evidence_check))
