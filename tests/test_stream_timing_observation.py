"""The media.py observation entry point (observe_stream_timing, issue #29 PO-1; decoded pass, issue #33 PO-2).

A fake FFprobe provider (a generated Python script driven by a scenario) covers acceptance criteria 5
(execution, availability and coverage), 6 (evidence bracket), 9 (privacy across the boundary) and 10b/10c
(bounded memory, cleanup). Real lavfi fixtures, generated at test time and skipped without FFmpeg, cover
criteria 2 (fixture-specified values), 7 (determinism) and 8 (read only). For PO-2 the same two means cover its
criteria 2, 4 (selection), 5 (provider failures and aborts), 6, 7, 8, 9, 10b and the off part of 12. For PO-3
(issue #35, presentation cadence and timestamp grids) they cover its criteria 2 (real fixtures), 9, 10 and 11b.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import tracemalloc
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock
from calculogic_medialab import ffprobe_timing, media
from calculogic_medialab.identity import EvidenceOutcome
from calculogic_medialab.media_observations import (
    ContinuityExample, DecodedInclusion, DecodeSelection, GridExampleKind, GridRateSource, InferenceMethod, Inferred,
    MAX_GRID_EXAMPLES_PER_KIND, MAX_STEP_TABLE_ENTRIES, Measured, ObservationError,
    ObservationOperation, ObservationResult, PassKind, PassSelection, Quantity, RationalTicks, Reported, SkipReason, StopReason,
    StreamTimingObservations, Unknown, UnknownReason)
from calculogic_medialab.presentation_cadence import (
    EvidenceLimit, GridDeparture, GridPlacement, IndeterminateSequence, assess_grid)
from calculogic_medialab.temporal import TickGrid
from observation_support import (
    all_text, frame, metadata_json, observation_content, packet, packets, po1_content, stream, subtitle)

Q = Quantity
SECRET = 'jdoe-private-diary'

FAKE_FFPROBE = r'''
import json, os, sys
scenario = json.load(open(os.environ['FAKE_FFPROBE_SCENARIO']))
if sys.argv[sys.argv.index('-of') + 1] == 'json':
    kind = 'metadata'
else:
    kind = 'frames' if any(argument.startswith('frame=') for argument in sys.argv) else 'packets'
spec = scenario.get(kind, {})
if scenario.get('log'):
    with open(scenario['log'], 'a') as handle:
        handle.write(json.dumps([kind] + sys.argv[1:-1]) + '\n')
source = sys.argv[-1]
out, err = sys.stdout.buffer, sys.stderr.buffer
if spec.get('append_to_source'):
    with open(source, 'ab') as handle:
        handle.write(b'changed')
if spec.get('delete_source'):
    os.remove(source)
err.write(spec.get('stderr', '').encode())
out.write(spec.get('stdout', '').encode('latin-1'))
repeat = spec.get('repeat')
if repeat:
    template, every = repeat['template'], repeat.get('stderr_every', 0)
    n = 0
    while repeat.get('forever') or n < repeat['count']:
        out.write(template.replace('{n}', str(n)).encode())
        if every and n % every == 0:
            err.write(b'warning: packet %d\n' % n)
        n += 1
out.flush()
err.flush()
sys.exit(spec.get('exit', 0))
'''


def lines_text(lines):
    return ''.join(line.decode('latin-1') + '\n' for line in lines)


VIDEO_AUDIO = metadata_json(stream(0), stream(1, 'audio', 'aac', sample_rate='48000', channels=2)).decode()
GOOD_PACKETS = lines_text(packets(packet(0, 0, 0, 33), packet(1, -21, -21, 21), packet(0, 33, 33, 33)))
GOOD_FRAMES = lines_text(packets(frame(0, 0, 33), frame(1, -21, nb_samples=1024), frame(0, 33, 33),
                                 frame(1, 0, nb_samples=1024)))
FRAME_TEMPLATE = '[FRAME]\nstream_index=1\npts={n}\nnb_samples=1\n[/FRAME]\n'
AUDIO, ALL = DecodeSelection.AUDIO_ONLY, DecodeSelection.ALL


class FakeProviderTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.script = self.directory / 'fake_ffprobe.py'
        self.script.write_text(FAKE_FFPROBE)
        self.source = self.directory / 'source.mkv'
        self.source.write_bytes(b'not media; the fake provider never reads it')
        command = mock.patch.object(media, '_FFPROBE_COMMAND', (sys.executable, str(self.script)))
        command.start()
        self.addCleanup(command.stop)

    def run_scenario(self, metadata=None, packets_=None, frames_=None, decode=None):
        scenario = self.directory / 'scenario.json'
        self.log = self.directory / 'invocations.jsonl'
        scenario.write_text(json.dumps({
            'metadata': metadata if metadata is not None else {'stdout': VIDEO_AUDIO},
            'packets': packets_ if packets_ is not None else {'stdout': GOOD_PACKETS},
            'frames': frames_ if frames_ is not None else {'stdout': GOOD_FRAMES},
            'log': str(self.log)}))
        with mock.patch.dict(os.environ, {'FAKE_FFPROBE_SCENARIO': str(scenario)}):
            if decode is None:
                return media.observe_stream_timing(self.source)
            return media.observe_stream_timing(self.source, decode=decode)

    def invocations(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def assert_clean_failure(self, error):
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        text = str(error) + repr(error.args)
        for leaked in (SECRET, str(self.script), str(self.source), '-show_entries', 'fake_ffprobe'):
            self.assertNotIn(leaked, text)


class ExecutionTests(FakeProviderTestCase):
    """Criterion 5: execution, availability and coverage are independent records."""

    def test_successful_operation(self):
        result = self.run_scenario()
        self.assertIsInstance(result, ObservationResult)
        o = result.observations
        self.assertTrue(o.metadata_execution.completed and o.packet_execution.completed)
        self.assertEqual(o.stream(1).get(Q.MIN_PTS).value.seconds, Fraction(-21, 1000))
        self.assertEqual(o.packet_coverage.records_attributed, 3)
        self.assertEqual(o.provenance.tool_version, '6.1.1')
        self.assertEqual(o.evidence_outcome, EvidenceOutcome.MATCH)

    def test_exit_2_after_usable_records_is_qualified_partial(self):
        o = self.run_scenario(packets_={'stdout': GOOD_PACKETS, 'exit': 2}).observations
        self.assertEqual((o.packet_execution.exit_status, o.packet_execution.completed), (2, False))
        self.assertTrue(o.packet_execution.structurally_complete_end)
        self.assertIsInstance(o.stream(0).get(Q.MIN_PTS), Measured)
        self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).value, 2)

    def test_stderr_with_exit_0_is_counted_and_completed(self):
        o = self.run_scenario(packets_={'stdout': GOOD_PACKETS, 'stderr': 'a\nb\nc'}).observations
        self.assertTrue(o.packet_execution.completed)
        self.assertEqual(o.packet_execution.stderr_line_count, 3)

    def test_exit_0_with_packets_lacking_pts(self):
        o = self.run_scenario(packets_={'stdout': lines_text(packets(packet(0), packet(0)))}).observations
        self.assertTrue(o.packet_execution.completed)
        self.assertEqual(o.stream(0).get(Q.MIN_PTS).reason, UnknownReason.INSUFFICIENT_RECORDS)
        self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).value, 2)
        self.assertEqual(o.stream(1).get(Q.PACKET_COUNT).value, 0)

    def test_malformed_record_is_skipped_and_counted(self):
        stdout = lines_text(packets(packet(0, 1, extra=['pts=2']), packet(0, 3, 3, 1)))
        o = self.run_scenario(packets_={'stdout': stdout}).observations
        self.assertTrue(o.packet_execution.completed)
        self.assertEqual((o.packet_coverage.records_malformed, o.packet_coverage.records_attributed), (1, 1))

    def test_malformed_structure_stops_keeps_earlier_records_and_reaps(self):
        stdout = GOOD_PACKETS + 'garbage\n'
        o = self.run_scenario(packets_={'stdout': stdout, 'repeat': {
            'template': lines_text(packet(0, 9)), 'forever': True}}).observations
        self.assertIs(o.packet_execution.stopped, StopReason.MALFORMED_STRUCTURE)
        self.assertFalse(o.packet_execution.completed)
        self.assertEqual(o.packet_coverage.records_attributed, 3)
        self.assertIsInstance(o.stream(0).get(Q.MAX_PTS), Measured)

    def test_over_long_stdout_line_stops_before_allocating_it(self):
        stdout = GOOD_PACKETS + '[PACKET]\nside_data_type=' + 'x' * 200_000 + '\n[/PACKET]\n'
        o = self.run_scenario(packets_={'stdout': stdout}).observations
        self.assertIs(o.packet_execution.stopped, StopReason.LINE_TOO_LONG)
        self.assertTrue(o.packet_coverage.incomplete_record_discarded)
        self.assertEqual(o.packet_coverage.records_attributed, 3)

    def test_line_at_the_cap_is_accepted(self):
        filler = 'x' * (ffprobe_timing.MAX_LINE_LENGTH - len('y='))
        stdout = lines_text(packets(packet(0, 1, extra=['y=' + filler]))).replace('\n', '\r\n')
        o = self.run_scenario(packets_={'stdout': stdout}).observations
        self.assertTrue(o.packet_execution.completed)
        self.assertEqual(o.stream(0).get(Q.MIN_PTS).value.value, 1)

    def test_over_long_stderr_line_does_not_stop_the_operation(self):
        o = self.run_scenario(
            metadata={'stdout': VIDEO_AUDIO, 'stderr': 'm' * 300_000 + '\n'},
            packets_={'stdout': GOOD_PACKETS, 'stderr': 'e' * 300_000}).observations
        self.assertTrue(o.packet_execution.completed)
        self.assertEqual((o.metadata_execution.stderr_line_count, o.packet_execution.stderr_line_count), (1, 1))

    def test_packet_pass_that_cannot_start(self):
        real_start = media._start

        def start(selection, path):
            if selection is ffprobe_timing.PACKET_SELECTION:
                raise FileNotFoundError(2, 'No such file or directory')
            return real_start(selection, path)
        with mock.patch.object(media, '_start', start):
            o = self.run_scenario().observations
        self.assertFalse(o.packet_execution.started)
        self.assertIsNone(o.packet_execution.exit_status)
        self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).reason, UnknownReason.FAILED)
        self.assertEqual(o.stream(0).get(Q.MIN_PTS).reason, UnknownReason.FAILED)
        self.assertIsInstance(o.stream(0).get(Q.CODEC_NAME), Reported)

    def test_exit_1_after_closing_output_without_records(self):
        o = self.run_scenario(packets_={'stdout': '', 'exit': 1}).observations
        self.assertTrue(o.packet_execution.structurally_complete_end)
        self.assertFalse(o.packet_execution.completed)
        for s in o.streams:
            self.assertEqual(s.get(Q.PACKET_COUNT).reason, UnknownReason.FAILED)
            self.assertEqual(s.get(Q.MAX_OBSERVED_PACKET_END).reason, UnknownReason.FAILED)

    def test_undeclared_stream_index_is_unassigned(self):
        o = self.run_scenario(packets_={'stdout': GOOD_PACKETS + lines_text(packet(7, 1))}).observations
        self.assertEqual((o.packet_coverage.records_unassigned, o.packet_coverage.records_attributed), (1, 3))

    def test_metadata_failures_fail_the_operation(self):
        bad_documents = ['{"streams": [{"index": 0, "codec_name": "' + SECRET + '"}', '{"streams": [{}]}',
                         '{"streams": [{"index": -1}]}', '{"streams": [{"index": "0"}]}',
                         '{"streams": [{"index": 0}, {"index": 0}]}']
        for document in bad_documents:
            with self.subTest(document=document):
                with self.assertRaises(ObservationError) as caught:
                    self.run_scenario(metadata={'stdout': document})
                self.assert_clean_failure(caught.exception)
        with self.assertRaises(ObservationError) as caught:
            self.run_scenario(metadata={'stdout': VIDEO_AUDIO, 'stderr': SECRET + '\n', 'exit': 1})
        self.assertIn('status 1', str(caught.exception))
        self.assert_clean_failure(caught.exception)

    def test_oversized_metadata_output_fails(self):
        with mock.patch.object(media, '_METADATA_OUTPUT_LIMIT', 4096):
            with self.assertRaises(ObservationError) as caught:
                self.run_scenario(metadata={'stdout': VIDEO_AUDIO + ' ' * 5000})
        self.assert_clean_failure(caught.exception)

    def test_metadata_pass_that_cannot_start_raises_the_existing_boundary_error(self):
        with mock.patch.object(media, '_FFPROBE_COMMAND', (str(self.directory / 'missing-ffprobe'),)):
            with self.assertRaises(FileNotFoundError):
                self.run_scenario()


class EvidenceBracketTests(FakeProviderTestCase):
    """Criterion 6: evidence before the first pass and after the last; only the outcome is shared."""

    def assert_agreement(self, result, outcome):
        self.assertIs(result.observations.evidence_outcome, outcome)
        self.assertIs(result.local.evidence_check.outcome, outcome)
        self.assertEqual(result.observations.operation, result.local.operation)

    def test_unchanged_source_matches(self):
        self.assert_agreement(self.run_scenario(), EvidenceOutcome.MATCH)

    def test_change_between_passes_is_a_mismatch(self):
        result = self.run_scenario(packets_={'stdout': GOOD_PACKETS, 'append_to_source': True})
        self.assert_agreement(result, EvidenceOutcome.MISMATCH)

    def test_failed_final_stat_is_unavailable_never_a_match(self):
        result = self.run_scenario(packets_={'stdout': GOOD_PACKETS, 'delete_source': True})
        self.assert_agreement(result, EvidenceOutcome.UNAVAILABLE)
        self.assertIsNone(result.local.final_evidence)

    def test_initial_stat_failure_fails_the_operation(self):
        with mock.patch.object(media, 'observe_regular_file', side_effect=PermissionError(13, 'Permission denied')):
            with mock.patch.object(media, '_start') as start:
                with self.assertRaises(PermissionError):
                    self.run_scenario()
        start.assert_not_called()


class ReviewLifecycleTests(FakeProviderTestCase):
    """PO1-R4: the child is owned from the moment it exists; exception context is precise."""

    def assert_reaped_after_counter_failure(self, fail_on_call):
        processes, real_start = [], media._start

        def start(selection, path):
            process = real_start(selection, path)
            processes.append(process)
            return process
        calls = []
        real_counter = media._start_counter

        def start_counter(process):
            calls.append(None)
            if len(calls) == fail_on_call:
                raise RuntimeError('cannot start thread')
            return real_counter(process)
        endless = {'repeat': {'template': '[PACKET]\nstream_index=0\npts={n}\n[/PACKET]\n', 'forever': True}}
        with mock.patch.object(media, '_start', start), mock.patch.object(media, '_start_counter', start_counter):
            with self.assertRaisesRegex(RuntimeError, 'cannot start thread'):
                self.run_scenario(packets_=endless)
        self.assertEqual(len(processes), fail_on_call)
        self.assertTrue(all(process.returncode is not None for process in processes))
        self.assertFalse([t for t in threading.enumerate() if t.name == 'ffprobe-stderr-counter' and t.is_alive()])

    def test_stderr_reader_failure_in_the_metadata_pass_reaps_the_child(self):
        self.assert_reaped_after_counter_failure(1)

    def test_stderr_reader_failure_in_the_packet_pass_reaps_the_child(self):
        self.assert_reaped_after_counter_failure(2)

    def test_boundary_errors_attach_no_exception_of_their_own(self):
        cases = [{'stdout': '{"streams": [{}]}'}, {'stdout': 'not json ' + SECRET}, {'stdout': VIDEO_AUDIO, 'exit': 1}]
        for metadata in cases:
            with self.subTest(metadata=metadata):
                with self.assertRaises(ObservationError) as caught:
                    self.run_scenario(metadata=metadata)
                self.assertIsNone(caught.exception.__context__)
                try:
                    raise LookupError('the caller\'s own exception')
                except LookupError as active:
                    caller = active  # the except clause unbinds its own name on exit
                    with self.assertRaises(ObservationError) as caught:
                        self.run_scenario(metadata=metadata)
                # Called inside the caller's handler, Python links the caller's own active exception, and
                # only that: nothing the boundary caught or created is attached.
                self.assertIs(caught.exception.__context__, caller)
                self.assertIsNone(caller.__context__)
                self.assertIsNone(caught.exception.__cause__)
                self.assert_clean_failure_message(caught.exception)

    def assert_clean_failure_message(self, error):
        text = str(error) + repr(error.args)
        for leaked in (SECRET, str(self.script), str(self.source), '-show_entries', 'fake_ffprobe'):
            self.assertNotIn(leaked, text)


class BoundaryPrivacyTests(FakeProviderTestCase):
    """Criterion 9 across the boundary: stderr is counted, never kept; the locator stays local."""

    def test_shareable_observations_hold_no_locator_or_stderr(self):
        result = self.run_scenario(packets_={'stdout': GOOD_PACKETS, 'stderr': SECRET + ' ' + str(self.source)})
        shared = all_text(result.observations)
        for leaked in (SECRET, str(self.source), self.source.name, str(self.directory)):
            self.assertNotIn(leaked, shared)
        self.assertIn(str(self.source.resolve()), repr(result.local))
        self.assertIsInstance(result.observations, StreamTimingObservations)

    def test_existing_messages_are_unchanged_not_sanitized(self):
        with self.assertRaisesRegex(ValueError, 'Expected a media file, not a directory or special file: .*'):
            media.observe_stream_timing(self.directory)


class StreamingTests(FakeProviderTestCase):
    """Criterion 10b and 10c: bounded memory along the streaming path; cleanup on every exit path."""

    def test_peak_memory_is_independent_of_record_count(self):
        template = '[PACKET]\nstream_index=0\npts={n}\n[/PACKET]\n'
        tracemalloc.start()
        try:
            o = self.run_scenario(packets_={'repeat': {'template': template, 'count': 1_000_000,
                                                       'stderr_every': 10}}).observations
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(o.packet_execution.completed)
        self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).value, 1_000_000)
        self.assertEqual(o.packet_execution.stderr_line_count, 100_000)
        self.assertLess(peak, 512 * 1024)  # measured about 114 KB at both 10,000 and 1,000,000 records

    def started_processes(self):
        processes, real_start = [], media._start

        def start(selection, path):
            process = real_start(selection, path)
            processes.append(process)
            return process
        return processes, mock.patch.object(media, '_start', start)

    def assert_cleanup_on(self, exception):
        processes, patch = self.started_processes()
        real_feed, calls = ffprobe_timing.PacketAggregator.feed, []

        def feed(aggregator, line):
            calls.append(None)
            if len(calls) == 5000:
                raise exception
            return real_feed(aggregator, line)
        endless = {'repeat': {'template': '[PACKET]\nstream_index=0\npts={n}\n[/PACKET]\n', 'forever': True,
                              'stderr_every': 1}}
        with patch, mock.patch.object(ffprobe_timing.PacketAggregator, 'feed', feed):
            with self.assertRaises(type(exception)):
                self.run_scenario(packets_=endless)
        self.assertEqual(len(processes), 2)
        self.assertTrue(all(process.returncode is not None for process in processes))
        self.assertFalse([t for t in threading.enumerate() if t.name == 'ffprobe-stderr-counter' and t.is_alive()])

    def test_consumer_exception_terminates_reaps_and_propagates(self):
        self.assert_cleanup_on(RuntimeError('consumer failed'))

    def test_keyboard_interrupt_terminates_reaps_and_propagates(self):
        self.assert_cleanup_on(KeyboardInterrupt())


# --- Decoded pass (issue #33, PO-2) ------------------------------------------------------------------------------

class DecodedSelectionTests(FakeProviderTestCase):
    """Criterion 4 (selection) and the off part of criterion 12."""

    def test_off_runs_no_decoded_pass(self):
        for decode in (None, DecodeSelection.OFF):
            with self.subTest(decode=decode):
                (self.directory / 'invocations.jsonl').unlink(missing_ok=True)
                o = self.run_scenario(decode=decode).observations
                self.assertEqual([call[0] for call in self.invocations()], ['metadata', 'packets'])
                self.assertEqual((o.decode_selection, o.decoded_execution, o.decoded_coverage),
                                 (DecodeSelection.OFF, None, None))
                self.assertTrue(all(s.decoded_inclusion is DecodedInclusion.NOT_REQUESTED and s.decoded == ()
                                    for s in o.streams))
                self.assertEqual([p.kind for p in o.provenance.passes], [PassKind.METADATA, PassKind.PACKETS])

    def test_audio_only_selects_audio_streams_and_all_selects_none(self):
        self.run_scenario(decode=AUDIO)
        self.run_scenario(decode=ALL)
        calls = self.invocations()
        self.assertEqual([call[0] for call in calls], ['metadata', 'packets', 'frames'] * 2)
        audio_only, all_ = calls[2][1:], calls[5][1:]
        self.assertEqual(audio_only[audio_only.index('-select_streams') + 1], 'a')
        self.assertNotIn('-select_streams', all_)
        self.assertNotIn('-select_streams', calls[1])
        for arguments in (audio_only, all_):
            self.assertIn('frame=stream_index,pts,best_effort_timestamp,duration,nb_samples', arguments)
            self.assertEqual(arguments[arguments.index('-of') + 1], 'default')

    def test_a_decode_selection_is_an_enum_member(self):
        with self.assertRaises(ObservationError):
            media.observe_stream_timing(self.source, decode='all')

    def test_successful_decoded_operation(self):
        o = self.run_scenario(decode=ALL).observations
        self.assertTrue(o.decoded_execution.completed)
        self.assertEqual(o.decoded_coverage.records_attributed, 4)
        self.assertEqual(o.stream(1).get(Q.FIRST_PRESENTED_PTS).value.seconds, Fraction(-21, 1000))
        self.assertEqual([p.stream_specifier for p in o.provenance.passes], [None, None, None])
        off = self.run_scenario().observations
        # Decoding adds to the PO-1 values and changes none (provenance also lists the decoded selection).
        self.assertEqual(po1_content(o.streams), po1_content(off.streams))
        self.assertEqual(o.provenance.passes[:2], off.provenance.passes)


class DecodedProviderFailureTests(FakeProviderTestCase):
    """Criterion 5: provider failures in the decoded pass return a result with intact earlier observations."""

    def assert_po1_intact(self, o):
        self.assertTrue(o.metadata_execution.completed and o.packet_execution.completed)
        self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).value, 2)
        self.assertIsInstance(o.stream(1).get(Q.CODEC_NAME), Reported)

    def test_decoded_pass_that_cannot_start(self):
        real_start = media._start

        def start(selection, path):
            if selection.kind is PassKind.DECODED:
                raise FileNotFoundError(2, 'No such file or directory')
            return real_start(selection, path)
        with mock.patch.object(media, '_start', start):
            result = self.run_scenario(decode=AUDIO)
        self.assertIsInstance(result, ObservationResult)
        o = result.observations
        self.assert_po1_intact(o)
        self.assertEqual((o.decoded_execution.attempted, o.decoded_execution.started), (True, False))
        self.assertEqual(o.provenance.passes[2].stream_specifier, 'a')
        self.assertEqual(o.decoded_coverage.records_encountered, 0)
        self.assertTrue(all(v.reason is UnknownReason.FAILED for v in o.stream(1).decoded))

    def test_exit_nonzero_after_frames(self):
        o = self.run_scenario(frames_={'stdout': GOOD_FRAMES, 'exit': 1}, decode=ALL).observations
        self.assert_po1_intact(o)
        self.assertFalse(o.decoded_execution.completed)
        self.assertEqual(o.stream(1).get(Q.FRAME_COUNT).value, 2)
        self.assertIsInstance(o.stream(1).get(Q.MAX_PRESENTED_END), Inferred)

    def test_malformed_structure_stops_keeps_earlier_frames_and_reaps(self):
        o = self.run_scenario(frames_={'stdout': GOOD_FRAMES + '[SUBTITLE]\n[FRAME]\n', 'repeat': {
            'template': FRAME_TEMPLATE, 'forever': True}}, decode=ALL).observations
        self.assert_po1_intact(o)
        self.assertIs(o.decoded_execution.stopped, StopReason.MALFORMED_STRUCTURE)
        self.assertEqual(o.decoded_coverage.records_attributed, 4)

    def test_over_long_line_stops_the_decoded_pass(self):
        o = self.run_scenario(frames_={'stdout': GOOD_FRAMES + 'x' * 5000 + '\n'}, decode=ALL).observations
        self.assert_po1_intact(o)
        self.assertIs(o.decoded_execution.stopped, StopReason.LINE_TOO_LONG)
        self.assertEqual(o.stream(0).get(Q.FRAME_COUNT).value, 2)

    def test_stderr_is_counted(self):
        o = self.run_scenario(frames_={'stdout': GOOD_FRAMES, 'stderr': 'a\nb'}, decode=ALL).observations
        self.assertTrue(o.decoded_execution.completed)
        self.assertEqual(o.decoded_execution.stderr_line_count, 2)

    def test_no_frames_in_a_failed_pass_are_failed_throughout(self):
        o = self.run_scenario(frames_={'stdout': '', 'exit': 1}, decode=AUDIO).observations
        self.assertTrue(all(v.reason is UnknownReason.FAILED for v in o.stream(1).decoded))
        self.assertIs(o.stream(0).decoded_inclusion, DecodedInclusion.EXCLUDED_BY_SELECTION)


class DecodedAbortTests(FakeProviderTestCase):
    """Criterion 5: aborts during the decoded pass propagate and leave no child process or thread."""

    def assert_cleanup_on(self, exception):
        processes, real_start = [], media._start

        def start(selection, path):
            process = real_start(selection, path)
            processes.append(process)
            return process
        real_feed, calls = ffprobe_timing.FrameReader.feed, []

        def feed(reader, line):
            calls.append(None)
            if len(calls) == 5000:
                raise exception
            return real_feed(reader, line)
        endless = {'repeat': {'template': FRAME_TEMPLATE, 'forever': True, 'stderr_every': 1}}
        with mock.patch.object(media, '_start', start), mock.patch.object(ffprobe_timing.FrameReader, 'feed', feed):
            with self.assertRaises(type(exception)):
                self.run_scenario(frames_=endless, decode=ALL)
        self.assertEqual(len(processes), 3)
        self.assertTrue(all(process.returncode is not None for process in processes))
        self.assertFalse([t for t in threading.enumerate() if t.name == 'ffprobe-stderr-counter' and t.is_alive()])

    def test_consumer_exception_terminates_reaps_and_propagates(self):
        self.assert_cleanup_on(RuntimeError('consumer failed'))

    def test_keyboard_interrupt_terminates_reaps_and_propagates(self):
        self.assert_cleanup_on(KeyboardInterrupt())


class DecodedEvidenceAndPrivacyTests(FakeProviderTestCase):
    """Criteria 6 and 9 for the decoded pass."""

    def test_change_during_the_decoded_pass_is_a_mismatch(self):
        result = self.run_scenario(frames_={'stdout': GOOD_FRAMES, 'append_to_source': True}, decode=AUDIO)
        self.assertIs(result.observations.evidence_outcome, EvidenceOutcome.MISMATCH)
        self.assertIs(result.local.evidence_check.outcome, EvidenceOutcome.MISMATCH)

    def test_identifying_text_from_the_decoded_pass_is_not_shared(self):
        lines = (frame(1, 0, nb_samples=1024, extra=[f'title={SECRET}'],
                       sections=['[SIDE_DATA]', f'side_data_type={SECRET}', '[/SIDE_DATA]'])
                 + subtitle(f'text={SECRET}') + frame(1, SECRET, nb_samples=1024))
        result = self.run_scenario(frames_={'stdout': lines_text(lines), 'stderr': SECRET + ' ' + str(self.source)},
                                   decode=ALL)
        shared = all_text(result.observations)
        for leaked in (SECRET, str(self.source), self.source.name, str(self.directory)):
            self.assertNotIn(leaked, shared)
        self.assertEqual(result.observations.decoded_coverage.ignored_lines, 2)

    def test_identifying_text_does_not_reach_the_cadence_analysis(self):
        """PO-3 criterion 9: video frame lines with side data, unowned keys and a malformed pts."""
        lines = (frame(0, 0, 33, extra=[f'comment={SECRET}'], sections=['[SIDE_DATA]', f'x={SECRET}', '[/SIDE_DATA]'])
                 + frame(0, SECRET, 33) + frame(0, 33, 33, extra=[f'pict_type={SECRET}']) + frame(0, 67, 33))
        result = self.run_scenario(frames_={'stdout': lines_text(lines)}, decode=ALL)
        video = result.observations.stream(0)
        self.assertTrue(video.grid_tests)
        self.assertEqual(dict(video.get(Q.CADENCE_TESTED_STEPS).qualification.skip_reasons).get(
            SkipReason.MALFORMED_PTS), 1)
        shared = all_text(result.observations)
        for leaked in (SECRET, str(self.source), self.source.name):
            self.assertNotIn(leaked, shared)


class DecodedStreamingTests(FakeProviderTestCase):
    """Criterion 10b: the runner's peak traced memory is bounded over 1,000,000 frame records with stderr."""

    def test_peak_memory_is_independent_of_frame_count(self):
        tracemalloc.start()
        try:
            o = self.run_scenario(frames_={'repeat': {'template': FRAME_TEMPLATE, 'count': 1_000_000,
                                                      'stderr_every': 10}}, decode=AUDIO).observations
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(o.decoded_execution.completed)
        self.assertEqual(o.stream(1).get(Q.FRAME_COUNT).value, 1_000_000)
        self.assertEqual(o.decoded_execution.stderr_line_count, 100_000)
        self.assertLess(peak, 512 * 1024)

    def test_peak_memory_with_video_records_and_the_cadence_analysis(self):
        """PO-3 criterion 11b: the same runner test under `all`, with 1,000,000 video records written two per
        repetition (pts '{n}0' then '{n}': 0, 0, 10, 1, 20, 2, ...), giving repeated, backward and forward steps,
        skips, off-point frames and more distinct steps than the step table holds."""
        metadata = metadata_json(stream(0, r_frame_rate='30/1', avg_frame_rate='25/1'),
                                 stream(1, 'audio', 'aac', sample_rate='48000', channels=2)).decode()
        template = ('[FRAME]\nstream_index=0\npts={n}0\nduration=33\n[/FRAME]\n'
                    '[FRAME]\nstream_index=0\npts={n}\nduration=33\n[/FRAME]\n')
        tracemalloc.start()
        try:
            o = self.run_scenario(metadata={'stdout': metadata}, frames_={'repeat': {
                'template': template, 'count': 500_000, 'stderr_every': 5}}, decode=ALL).observations
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        video = o.stream(0)
        self.assertTrue(o.decoded_execution.completed)
        self.assertEqual(video.get(Q.FRAME_COUNT).value, 1_000_000)
        self.assertEqual(video.get(Q.CADENCE_TESTED_STEPS).value, 999_999)
        self.assertEqual(o.decoded_execution.stderr_line_count, 100_000)
        self.assertGreater(video.get(Q.CADENCE_STEPS_OUTSIDE_TABLE).value, 0)
        self.assertEqual(len(video.grid_tests), 2)
        for grid in video.grid_tests:
            self.assertGreater(grid.get(Q.GRID_BACKWARD_STEPS).value, 0)
            self.assertGreater(grid.get(Q.GRID_REPEATED_POINT_STEPS).value, 0)
            self.assertGreater(grid.get(Q.GRID_OFF_POINT_FRAMES).value, 0)
            self.assertGreater(grid.get(Q.GRID_SKIP_STEPS).value, 0)
            # every bounded example collection is full and holds no more than its limit
            self.assertEqual([sum(e.kind is kind for e in grid.examples) for kind in GridExampleKind],
                             [MAX_GRID_EXAMPLES_PER_KIND] * len(GridExampleKind))
        self.assertEqual(len(video.presented_steps), MAX_STEP_TABLE_ENTRIES)
        self.assertLess(peak, 512 * 1024)


def tools_available():
    return shutil.which('ffmpeg') and shutil.which('ffprobe')


@unittest.skipUnless(tools_available(), 'ffmpeg and ffprobe are required for real fixtures')
class RealFixtureTests(unittest.TestCase):
    """Criteria 2, 7 and 8 on S6 fixtures (MEDIA_TIMELINE_EVIDENCE.md Appendix B), generated at test time.
    Each test first checks its fixture's precondition independently of the code under test."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.temp.name)
        video = ['-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=30:duration=2']
        tone = ['-f', 'lavfi', '-i', 'sine=frequency=440:duration=2:sample_rate=48000']
        tone2 = ['-f', 'lavfi', '-i', 'sine=frequency=880:duration=2:sample_rate=48000']
        commands = {
            'F1.mkv': video + tone + ['-map', '0', '-map', '1', '-c:v', 'libx264', '-c:a', 'aac'],
            'F2.mkv': video + tone + ['-map', '0', '-map', '1', '-c:v', 'libx264', '-c:a', 'pcm_s16le'],
            'F3.mkv': video + tone + tone2 + ['-map', '0', '-map', '1', '-map', '2', '-c:v', 'libx264', '-c:a', 'aac',
                                              '-output_ts_offset', '1.5'],
            'F4.mkv': video + ['-itsoffset', '0.25'] + tone + ['-map', '0', '-map', '1', '-c:v', 'libx264',
                                                                '-c:a', 'pcm_s16le'],
            'F5.mkv': video + ['-vf', 'settb=1/1000,setpts=floor(N*100/3+1/2)+if(gte(N\\,30)\\,100\\,0)',
                               '-fps_mode', 'passthrough', '-c:v', 'libx264'],
        }
        # S1 (issue #33): H.264, AAC and SRT subtitles with two events, from a subtitle file written here.
        srt = cls.dir / 'S1.srt'
        srt.write_text('1\n00:00:00,200 --> 00:00:00,800\nalpha\n\n2\n00:00:01,000 --> 00:00:01,500\nbeta\n')
        commands['S1.mkv'] = ['-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=2:duration=2'] + tone + [
            '-i', str(srt), '-map', '0', '-map', '1', '-map', '2', '-c:v', 'libx264', '-c:a', 'aac', '-c:s', 'srt']
        # PO-3 (issue #35): the grid fixtures of MEDIA_TIMELINE_EVIDENCE.md section 12.5, and F6 from F3.
        grid = ['-f', 'lavfi', '-i']
        x264 = ['-c:v', 'libx264', '-preset', 'ultrafast']
        ntsc, at = 'testsrc2=size=160x120:rate=30000/1001', 'testsrc2=size=160x120:rate='
        late = {
            'G1.mkv': grid + [ntsc, '-t', '4'] + x264,
            'G2.mp4': grid + [ntsc, '-t', '4'] + x264,
            'a.ts': grid + [at + '30', '-t', '2'] + x264 + ['-f', 'mpegts'],
            'b.ts': grid + [at + '60', '-t', '2'] + x264 + ['-f', 'mpegts'],
            'G4.mkv': grid + [at + '30', '-t', '4', '-vf', "select='not(between(n,20,24))'", '-fps_mode',
                              'passthrough'] + x264,
            'G6.mkv': grid + [at + '30', '-t', '4', '-c:v', 'libx264', '-preset', 'medium', '-bf', '3'],
            'G8.h264': grid + [at + '30', '-t', '1'] + x264 + ['-bsf:v', 'h264_mp4toannexb'],
        }
        for name, arguments in commands.items():
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', *arguments, str(cls.dir / name)], check=True)
        for name, arguments in late.items():
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', *arguments, str(cls.dir / name)], check=True)
        for name, arguments in {'G3.mkv': ['-i', f"concat:{cls.dir / 'a.ts'}|{cls.dir / 'b.ts'}", '-c', 'copy'],
                                'F6.mp4': ['-i', str(cls.dir / 'F3.mkv'), '-map', '0', '-c', 'copy']}.items():
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', *arguments, str(cls.dir / name)], check=True)
        (cls.dir / 'a.ts').unlink()
        (cls.dir / 'b.ts').unlink()
        srt.unlink()
        encoders = subprocess.run(['ffmpeg', '-v', 'error', '-encoders'], capture_output=True, text=True).stdout
        cls.opus = ' libopus ' in encoders
        if cls.opus:
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', *tone, '-c:a', 'libopus',
                            str(cls.dir / 'O1.ogg')], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def probe(self, name, *arguments):
        return subprocess.run(['ffprobe', '-v', 'error', *arguments, str(self.dir / name)], capture_output=True,
                              text=True, check=True).stdout.split()

    def streams(self, name):
        return self.probe(name, '-show_entries', 'stream=codec_name', '-of', 'csv=p=0')

    def first_decoded_pts(self, name, selector):
        # csv may append side-data fields after a comma (as in S6 Appendix C)
        return self.probe(name, '-select_streams', selector, '-show_entries', 'frame=pts', '-of', 'csv=p=0')[0].split(',')[0]

    def observe(self, name, decode=DecodeSelection.OFF):
        return media.observe_stream_timing(self.dir / name, decode=decode).observations

    def seconds(self, observations, index, quantity=Q.MIN_PTS):
        return observations.stream(index).get(quantity).value.seconds

    def test_f3_video_min_pts_is_three_halves(self):
        self.assertEqual(self.streams('F3.mkv'), ['h264', 'aac', 'aac'])
        self.assertEqual(self.first_decoded_pts('F3.mkv', 'v'), '1500')
        self.assertEqual(self.seconds(self.observe('F3.mkv'), 0), Fraction(3, 2))

    def test_f4_pcm_min_pts_is_a_quarter(self):
        self.assertEqual(self.streams('F4.mkv'), ['h264', 'pcm_s16le'])
        self.assertEqual(self.first_decoded_pts('F4.mkv', 'a'), '250')
        self.assertEqual(self.seconds(self.observe('F4.mkv'), 1), Fraction(1, 4))

    def test_f2_all_minimums_are_zero(self):
        self.assertEqual(self.streams('F2.mkv'), ['h264', 'pcm_s16le'])
        o = self.observe('F2.mkv')
        self.assertEqual([self.seconds(o, s.stream.index) for s in o.streams], [0, 0])

    def test_f5_has_no_audio_stream(self):
        self.assertEqual(self.streams('F5.mkv'), ['h264'])
        o = self.observe('F5.mkv')
        self.assertEqual([s.get(Q.CODEC_TYPE).value for s in o.streams], ['video'])
        self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).value, 60)

    def test_aac_delay_exposure_variant_and_coordinate_only(self):
        self.assertEqual(self.streams('F1.mkv'), ['h264', 'aac'])
        audio = self.observe('F1.mkv').stream(1)
        for quantity in (Q.MIN_PTS, Q.FIRST_ENCOUNTERED_PTS):
            value = audio.get(quantity)
            self.assertIsInstance(value, Measured)
            self.assertEqual((value.coordinate.system.value, value.coordinate.stream), ('demuxed_packet', audio.stream))
        self.assertIsInstance(audio.get(Q.MAX_OBSERVED_PACKET_END), Inferred)

    def test_opus_skip_samples_through_the_real_writer(self):
        if not self.opus:
            self.skipTest('libopus encoder not available')
        audio = self.observe('O1.ogg').stream(0)
        self.assertGreaterEqual(audio.get(Q.SKIP_SAMPLES_PACKETS).value, 1)
        self.assertTrue(audio.skip_samples_examples)

    def test_every_pass_completes_and_accounts_for_every_record(self):
        for name in ('F1.mkv', 'F2.mkv', 'F3.mkv', 'F4.mkv', 'F5.mkv'):
            with self.subTest(name):
                o = self.observe(name)
                self.assertTrue(o.metadata_execution.completed and o.packet_execution.completed)
                c = o.packet_coverage
                self.assertEqual(c.records_encountered, c.records_attributed)
                self.assertEqual(o.packet_execution.stderr_line_count, 0)

    def test_two_operations_give_equal_content_and_unequal_identity(self):
        first, second = self.observe('F3.mkv'), self.observe('F3.mkv')
        self.assertEqual(observation_content(first), observation_content(second))
        self.assertNotEqual(first, second)

    def test_read_only(self):
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in self.dir.iterdir()}
        result = media.observe_stream_timing(self.dir / 'F1.mkv')
        after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in self.dir.iterdir()}
        self.assertEqual(before, after)
        self.assertEqual(result.local.initial_evidence, result.local.final_evidence)
        self.assertIs(result.observations.evidence_outcome, EvidenceOutcome.MATCH)

    # --- Decoded pass (issue #33, PO-2), criterion 2 ---

    def test_f2_pcm_decoded_samples_and_first_presented_pts(self):
        audio = self.observe('F2.mkv', AUDIO).stream(1)
        self.assertEqual(audio.get(Q.DECODED_SAMPLE_COUNT).value, 96000)
        self.assertEqual(audio.get(Q.FIRST_PRESENTED_PTS).value.seconds, 0)

    def test_f4_pcm_first_presented_at_a_quarter(self):
        self.assertEqual(self.first_decoded_pts('F4.mkv', 'a'), '250')
        self.assertEqual(self.observe('F4.mkv', AUDIO).stream(1).get(Q.FIRST_PRESENTED_PTS).value.seconds,
                         Fraction(1, 4))

    def test_f5_frame_records_have_the_specified_pts_sequence(self):
        specified = [n * 100 // 3 + (1 if (n * 100) % 3 * 2 >= 3 else 0) + (100 if n >= 30 else 0)
                     for n in range(60)]  # floor(n*100/3 + 1/2) + (100 if n >= 30), exactly
        self.assertEqual(specified[:4] + specified[29:31], [0, 33, 67, 100, 967, 1100])
        records, real_add = [], ffprobe_timing.DecodedAggregator.add

        def add(aggregator, record):
            records.append(record)
            return real_add(aggregator, record)
        with mock.patch.object(ffprobe_timing.DecodedAggregator, 'add', add):
            video = self.observe('F5.mkv', ALL).stream(0)
        self.assertEqual([record.pts for record in records], specified)
        self.assertEqual([record.ordinal for record in records], list(range(60)))
        self.assertEqual([video.get(q).value.value for q in (Q.FIRST_PRESENTED_PTS, Q.LAST_PRESENTED_PTS,
                                                             Q.MIN_PRESENTED_PTS, Q.MAX_PRESENTED_PTS)],
                         [specified[0], specified[-1], min(specified), max(specified)])
        self.assertEqual(video.get(Q.FRAME_COUNT).value, 60)

    def test_aac_decoded_end_variant_coordinate_and_method_only(self):
        for selection in (AUDIO, ALL):
            audio = self.observe('F1.mkv', selection).stream(1)
            end = audio.get(Q.MAX_PRESENTED_END)
            self.assertIsInstance(end, Inferred)
            self.assertIsInstance(end.value, RationalTicks)
            self.assertIs(end.method, InferenceMethod.MAX_PTS_PLUS_SAMPLES)
            self.assertEqual((end.coordinate.system.value, end.coordinate.stream),
                             ('decoded_presentation', audio.stream))

    def test_s1_under_all(self):
        self.assertEqual(self.streams('S1.mkv'), ['h264', 'aac', 'subrip'])
        o = self.observe('S1.mkv', ALL)
        self.assertTrue(o.decoded_execution.completed)
        self.assertEqual(o.decoded_coverage.subtitle_sections, 2)
        self.assertIs(o.stream(2).decoded_inclusion, DecodedInclusion.NOT_APPLICABLE)
        c = o.decoded_coverage
        self.assertEqual(c.records_encountered, c.records_attributed)
        self.assertEqual(o.stream(0).get(Q.FRAME_COUNT).value, 4)  # 2 s at 2 frames per second
        self.assertGreater(o.stream(1).get(Q.FRAME_COUNT).value, 0)
        self.assertEqual(o.stream(0).get(Q.LAST_PRESENTED_PTS).value.seconds, Fraction(3, 2))

    def test_s1_under_audio_only(self):
        o = self.observe('S1.mkv', AUDIO)
        self.assertTrue(o.decoded_execution.completed)
        self.assertEqual(o.decoded_coverage.subtitle_sections, 0)
        self.assertEqual([s.decoded_inclusion for s in o.streams], [
            DecodedInclusion.EXCLUDED_BY_SELECTION, DecodedInclusion.INCLUDED, DecodedInclusion.EXCLUDED_BY_SELECTION])

    def test_decoded_passes_complete_and_account_for_every_frame(self):
        for name in ('F1.mkv', 'F2.mkv', 'F3.mkv', 'F4.mkv', 'F5.mkv'):
            with self.subTest(name):
                o = self.observe(name, ALL)
                self.assertTrue(o.decoded_execution.completed)
                c = o.decoded_coverage
                self.assertEqual(c.records_encountered, c.records_attributed)
                self.assertFalse(c.incomplete_record_discarded or c.subtitle_sections or c.ignored_lines)

    def test_decoded_content_is_deterministic(self):
        first, second = self.observe('F1.mkv', ALL), self.observe('F1.mkv', ALL)
        self.assertEqual(observation_content(first), observation_content(second))
        self.assertNotEqual(first, second)

    def test_decoded_pass_is_read_only(self):
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in self.dir.iterdir()}
        result = media.observe_stream_timing(self.dir / 'S1.mkv', decode=ALL)
        after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in self.dir.iterdir()}
        self.assertEqual(before, after)
        self.assertIs(result.observations.evidence_outcome, EvidenceOutcome.MATCH)

    def test_decoded_pass_with_the_cadence_analysis_is_read_only(self):
        """PO-3 criterion 10: G4 has a skip, so the analysis records departures and examples."""
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in self.dir.iterdir()}
        result = media.observe_stream_timing(self.dir / 'G4.mkv', decode=ALL)
        after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in self.dir.iterdir()}
        self.assertEqual(before, after)
        self.assertIs(result.observations.evidence_outcome, EvidenceOutcome.MATCH)
        self.assertTrue(result.observations.stream(0).grid_tests[0].examples)

    # --- Presentation cadence and timestamp grids (issue #35, PO-3), criteria 2 and 7 ---

    GRID_FIXTURES = ('F1.mkv', 'F5.mkv', 'F6.mp4', 'S1.mkv', 'G1.mkv', 'G2.mp4', 'G3.mkv', 'G4.mkv', 'G6.mkv')
    RECORDED_BUILDS = ('6.1.1', '7.1.1', '9.1')  # the builds of MEDIA_TIMELINE_EVIDENCE.md section 12.5

    def video_probe(self, name):
        """The first video stream's time base, rates and decoded pts, probed independently of the code under test."""
        fields = json.loads(subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
             'stream=time_base,r_frame_rate,avg_frame_rate', '-of', 'json', str(self.dir / name)],
            capture_output=True, text=True, check=True).stdout)['streams'][0]
        pts = [line.split(',')[0] for line in self.probe(name, '-select_streams', 'v:0', '-show_entries', 'frame=pts',
                                                         '-of', 'csv=p=0')]
        return fields, pts

    @staticmethod
    def reference_grid(pts, time_base, rate):
        """Section 3.7 values recomputed from the TickGrid reference: nearest points of the grid anchored at the
        first pts, frame placement by residual and the advance of each consecutive step."""
        grid, frames, steps, maximum, previous = TickGrid(1 / (rate * time_base)), [0, 0, 0], [0, 0, 0, 0, 0], 0, None
        for value in pts:
            point, residual = grid.locate(value - pts[0])
            frames[0 if residual == 0 else 1 if abs(residual) < 1 else 2] += 1
            maximum = max(maximum, abs(residual))
            if previous is not None:
                advance = point - previous
                if advance == 1:
                    steps[0] += 1
                elif advance > 1:
                    steps[1], steps[2] = steps[1] + 1, steps[2] + advance - 1
                else:
                    steps[3 if advance == 0 else 4] += 1
            previous = point
        return tuple(frames) + (maximum,) + tuple(steps)

    @staticmethod
    def usable_rate(text):
        """A probed rate as a positive Fraction, or None where the build reports none (such as '0/0')."""
        numerator, _, denominator = text.partition('/')
        return Fraction(int(numerator), int(denominator)) if int(numerator) > 0 and int(denominator) > 0 else None

    def grid_values(self, grid_test):
        quantities = (Q.GRID_EXACT_FRAMES, Q.GRID_WITHIN_TICK_FRAMES, Q.GRID_OFF_POINT_FRAMES, Q.GRID_MAX_ABS_RESIDUAL,
                      Q.GRID_REGULAR_STEPS, Q.GRID_SKIP_STEPS, Q.GRID_SKIPPED_POINTS, Q.GRID_REPEATED_POINT_STEPS,
                      Q.GRID_BACKWARD_STEPS)
        values = [grid_test.get(quantity).value for quantity in quantities]
        values[3] = values[3].value
        return tuple(values)

    def test_grid_values_match_the_tick_grid_reference(self):
        """Every build: the grid values equal the reference computed from independently probed pts, the build's
        reported rates and time base; the cadence counts agree with the same pts."""
        for name in self.GRID_FIXTURES:
            with self.subTest(name):
                fields, pts = self.video_probe(name)
                pts = [int(value) for value in pts]
                time_base = Fraction(fields['time_base'])
                o = self.observe(name, ALL)
                video = o.stream(0)
                self.assertEqual(video.get(Q.FRAME_COUNT).value, len(pts))
                self.assertEqual(video.get(Q.CADENCE_TESTED_STEPS).value, len(pts) - 1)
                self.assertEqual(video.get(Q.CADENCE_NON_INCREASING_STEPS).value,
                                 sum(b <= a for a, b in zip(pts, pts[1:])))
                rates = {GridRateSource.R_FRAME_RATE: self.usable_rate(fields['r_frame_rate']),
                         GridRateSource.AVG_FRAME_RATE: self.usable_rate(fields['avg_frame_rate'])}
                shared = None not in rates.values() and len(set(rates.values())) == 1
                expected_sources = [tuple(rates)] if shared else [(source,) for source in rates]
                self.assertEqual([grid.sources for grid in video.grid_tests], expected_sources)
                for grid in video.grid_tests:
                    rate = rates[grid.sources[0]]
                    if rate is None:  # no usable rate: every grid value is unknown for want of that input
                        self.assertEqual({(type(v), v.reason) for v in grid.values},
                                         {(Unknown, UnknownReason.INPUT_UNAVAILABLE)})
                        self.assertIn(EvidenceLimit.MISSING_INPUTS, assess_grid(o, 0, grid).evidence_limits)
                    else:
                        self.assertEqual(self.grid_values(grid), self.reference_grid(pts, time_base, rate))

    def test_values_fixed_by_generation(self):
        """Every build: properties that the generation commands fix, whatever the provider reports."""
        counts = {'F6.mp4': 60, 'G1.mkv': 120, 'G2.mp4': 120, 'G3.mkv': 180, 'G4.mkv': 115, 'G6.mkv': 120,
                  'G8.h264': 30}
        observed = {name: self.observe(name, ALL).stream(0) for name in counts}
        for name, count in counts.items():
            with self.subTest(name):
                self.assertEqual(observed[name].get(Q.FRAME_COUNT).value, count)
        # G4: frames 20-24 of 30 fps content removed, so exactly one step spans six frame periods
        fields, pts = self.video_probe('G4.mkv')
        seconds = [int(value) * Fraction(fields['time_base']) for value in pts]
        gaps = [index for index, (a, b) in enumerate(zip(seconds, seconds[1:]), 1) if b - a > Fraction(1, 15)]
        self.assertEqual(gaps, [20])
        self.assertAlmostEqual(float(seconds[20] - seconds[19]), 0.2, delta=float(Fraction(fields['time_base'])))
        if Fraction(fields['r_frame_rate']) == 30:
            grid = observed['G4.mkv'].grid_tests[0]
            self.assertEqual((grid.get(Q.GRID_SKIP_STEPS).value, grid.get(Q.GRID_SKIPPED_POINTS).value), (1, 5))
            self.assertEqual([(e.kind, e.ordinal, e.skipped_points) for e in grid.examples],
                             [(GridExampleKind.SKIP, 20, 5)])
        # G3: 2 s at 30 fps, then 2 s at 60 fps
        g3 = observed['G3.mkv']
        tick = g3.get(Q.MIN_INCREASING_PRESENTED_STEP).value.time_base.value
        self.assertAlmostEqual(float(g3.get(Q.MIN_INCREASING_PRESENTED_STEP).value.seconds), 1 / 60, delta=float(tick))
        self.assertAlmostEqual(float(g3.get(Q.MAX_INCREASING_PRESENTED_STEP).value.seconds), 1 / 30, delta=float(tick))

    def test_section_12_5_values_on_the_recorded_builds(self):
        """The drafting values of MEDIA_TIMELINE_EVIDENCE.md section 12.5, asserted only on the builds that
        recorded them; provider behavior (G6 output order, G8 missing pts) is a property of those builds."""
        version = self.observe('F1.mkv').provenance.tool_version
        if version not in self.RECORDED_BUILDS:
            self.skipTest(f'section 12.5 values were recorded on {", ".join(self.RECORDED_BUILDS)} only')
        P, D = GridPlacement, GridDeparture
        within, skips = P.WITHIN_ONE_TICK, (D.SKIPPED_POINTS,)
        recorded_inputs = {  # time base, r_frame_rate and avg_frame_rate as recorded in section 12.5
            'F1.mkv': ('1/1000', '30/1', '30/1'), 'F5.mkv': ('1/1000', '30/1', '30/1'),
            'F6.mp4': ('1/16000', '30/1', '30/1'), 'S1.mkv': ('1/1000', '4/1', '2/1'),
            'G1.mkv': ('1/1000', '30000/1001', '30000/1001'), 'G2.mp4': ('1/30000', '30000/1001', '30000/1001'),
            'G3.mkv': ('1/1000', '60/1', '60/1'), 'G4.mkv': ('1/1000', '30/1', '30/1'),
            'G6.mkv': ('1/1000', '30/1', '30/1')}
        expected = {  # fixture: [(placement, sequence, max residual), ...] per grid test, and the common spacing
            'F1.mkv': ([(within, (), Fraction(1, 3))], 1),
            'F5.mkv': ([(within, skips, Fraction(1, 3))], 1),
            'F6.mp4': ([(P.COMPATIBLE_WITH_COMMON_SPACING, (), Fraction(16, 3))], 16),
            'S1.mkv': ([(P.EXACT, skips, 0), (P.EXACT, (), 0)], 500),
            'G1.mkv': ([(within, (), Fraction(1, 2))], 1),
            'G2.mp4': ([(P.EXACT, (), 0)], 1001),
            'G3.mkv': ([(within, skips, Fraction(1, 3))], 1),
            'G4.mkv': ([(within, skips, Fraction(1, 3))], 1),
            'G6.mkv': ([(within, (), Fraction(1, 3))], 1),
        }
        for name, (grids, spacing) in expected.items():
            with self.subTest(name):
                fields = self.video_probe(name)[0]
                inputs = (fields['time_base'], fields['r_frame_rate'], fields['avg_frame_rate'])
                if inputs != recorded_inputs[name]:
                    # the fixture as generated here differs from the drafting fixture (the generating ffmpeg)
                    self.skipTest(f'{name} reports {inputs}, not the recorded {recorded_inputs[name]}')
                o = self.observe(name, ALL)
                video = o.stream(0)
                self.assertEqual(video.get(Q.COMMON_TIMESTAMP_SPACING).value.value, spacing)
                found = []
                for grid in video.grid_tests:
                    assessment = assess_grid(o, 0, grid)
                    found.append((assessment.placement, assessment.sequence,
                                  grid.get(Q.GRID_MAX_ABS_RESIDUAL).value.value))
                self.assertEqual(found, grids)
                if name == 'F6.mp4':
                    self.assertEqual(video.grid_tests[0].get(Q.GRID_OFF_POINT_FRAMES).value, 40)
                if name == 'G3.mkv':
                    g3 = video.grid_tests[0]
                    self.assertEqual((g3.get(Q.GRID_SKIP_STEPS).value, g3.get(Q.GRID_SKIPPED_POINTS).value), (60, 60))
                if name == 'G6.mkv':
                    g6 = video.grid_tests[0]
                    self.assertEqual((g6.get(Q.GRID_REPEATED_POINT_STEPS).value, g6.get(Q.GRID_BACKWARD_STEPS).value),
                                     (0, 0))
        with self.subTest('G8.h264'):
            fields = self.video_probe('G8.h264')[0]
            inputs = (fields['time_base'], fields['r_frame_rate'], fields['avg_frame_rate'])
            if inputs != ('1/1200000', '60/1', '25/1'):
                self.skipTest(f'G8.h264 reports {inputs}, not the recorded inputs')
            o = self.observe('G8.h264', ALL)
            g8 = o.stream(0)
            self.assertEqual(self.video_probe('G8.h264')[1], ['N/A'] * 30)
            self.assertEqual((g8.get(Q.CADENCE_TESTED_STEPS).value, g8.get(Q.CADENCE_UNTESTED_STEPS).value), (0, 29))
            self.assertEqual(g8.presented_steps, ())
            self.assertEqual([grid.sources for grid in g8.grid_tests],
                             [(GridRateSource.R_FRAME_RATE,), (GridRateSource.AVG_FRAME_RATE,)])
            for grid in g8.grid_tests:
                assessment = assess_grid(o, 0, grid)
                self.assertEqual((assessment.placement, assessment.sequence),
                                 (P.INDETERMINATE, IndeterminateSequence.INDETERMINATE))
                self.assertEqual(assessment.evidence_limits, (
                    EvidenceLimit.MISSING_TIMESTAMPS, EvidenceLimit.UNTESTED_STEPS,
                    EvidenceLimit.INSUFFICIENT_PLACEMENT_EVIDENCE, EvidenceLimit.INSUFFICIENT_SEQUENCE_EVIDENCE))

    def test_off_and_audio_only_have_no_presentation_values(self):
        """Criterion 7: the analysis runs only for video streams the decoded pass includes."""
        for name in ('F1.mkv', 'G1.mkv', 'S1.mkv'):
            for selection in (DecodeSelection.OFF, AUDIO):
                with self.subTest(name=name, selection=selection.value):
                    for observed in self.observe(name, selection).streams:
                        self.assertEqual((observed.cadence, observed.presented_steps, observed.grid_tests),
                                         ((), (), ()))



class ReviewDecodedSubtitleTests(FakeProviderTestCase):
    """PO2-I1: unexpected subtitle output under audio_only is a provider failure that returns a result."""

    def test_subtitle_section_under_audio_only_stops_the_pass_and_returns(self):
        # A complete, well-formed subtitle section, so only the selection rule can stop the pass. With finite output
        # the defect was an ObservationError from set construction at the end of the pass; with endless output the
        # reader kept reading and the pass never ended. Both now stop at the section and return a result.
        stdout = lines_text(frame(1, -21, nb_samples=1024) + frame(1, 0, nb_samples=1024)
                            + subtitle('text=1') + frame(1, 21, nb_samples=1024))
        endless = {'template': FRAME_TEMPLATE, 'forever': True, 'stderr_every': 1}
        for name, frames_ in (('finite', {'stdout': stdout}), ('endless', {'stdout': stdout, 'repeat': endless})):
            with self.subTest(output=name):
                processes, real_start = [], media._start

                def start(selection, path):
                    process = real_start(selection, path)
                    processes.append(process)
                    return process
                with mock.patch.object(media, '_start', start):
                    result = self.run_scenario(frames_=frames_, decode=AUDIO)
                self.assertIsInstance(result, ObservationResult)
                o = result.observations
                self.assertIs(o.decoded_execution.stopped, StopReason.MALFORMED_STRUCTURE)
                self.assertFalse(o.decoded_execution.completed)
                self.assertEqual(o.decoded_coverage.subtitle_sections, 0)
                self.assertEqual(o.stream(1).get(Q.FRAME_COUNT).value, 2)
                self.assertEqual(o.stream(1).get(Q.FIRST_PRESENTED_PTS).value.seconds, Fraction(-21, 1000))
                self.assertTrue(o.metadata_execution.completed and o.packet_execution.completed)
                self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).value, 2)
                self.assertEqual(len(processes), 3)
                self.assertTrue(all(process.returncode is not None for process in processes))
                self.assertFalse([t for t in threading.enumerate()
                                  if t.name == 'ffprobe-stderr-counter' and t.is_alive()])


class ReviewDecodedBoundaryErrorTests(FakeProviderTestCase):
    """PO2-I5 (criterion 9): errors raised at the decoded boundary carry no identifying text and no exception of
    their own (PO1-R4)."""

    def assert_clean(self, call):
        with self.assertRaises(ObservationError) as caught:
            call()
        self.assert_clean_failure(caught.exception)  # message, arguments, no cause and no context
        try:
            raise LookupError('the caller\'s own exception')
        except LookupError as active:
            caller = active
            with self.assertRaises(ObservationError) as caught:
                call()
        # Inside the caller's handler only the caller's own active exception is linked.
        self.assertIs(caught.exception.__context__, caller)
        self.assertIsNone(caller.__context__)
        self.assertIsNone(caught.exception.__cause__)

    def test_an_invalid_decode_argument(self):
        with mock.patch.object(media, '_start') as start:
            self.assert_clean(lambda: media.observe_stream_timing(self.source, decode=SECRET))
        start.assert_not_called()  # rejected before any pass

    def test_a_decoded_pass_without_a_decoding_selection(self):
        operation = ObservationOperation.new()
        interpreted = ffprobe_timing.interpret_metadata(VIDEO_AUDIO.encode(), operation)
        self.assert_clean(lambda: ffprobe_timing.DecodedPass(interpreted, SECRET))
        self.assert_clean(lambda: ffprobe_timing.DecodedPass(interpreted, DecodeSelection.OFF))

    def test_feeding_a_finished_reader(self):
        reader = ffprobe_timing.FrameReader(lambda record: None, subtitle_sections_allowed=False)
        reader.end_of_output()
        self.assert_clean(lambda: reader.feed(SECRET.encode()))

    def test_contract_values_built_from_provider_text(self):
        for call in (lambda: RationalTicks(SECRET, None), lambda: ContinuityExample(0, SECRET, SECRET),
                     lambda: PassSelection(PassKind.DECODED, 'default', 'frame=pts', SECRET)):
            self.assert_clean(call)

if __name__ == '__main__':
    unittest.main()
