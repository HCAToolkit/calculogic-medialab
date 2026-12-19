"""FFprobe interpretation (ffprobe_timing.py, issue #29 PO-1) from synthetic output only: no media, no paths.

Covers acceptance criteria 1 (exact values, availability, accounting, grammar, constraints), 3 (metadata
field contracts), 5 (metadata defects), 9 (value-level privacy) and 10a (bounded aggregator state); for the
decoded pass (issue #33, PO-2), its criteria 1 (exact values, adjacency, availability, inputs, grammar), 9 and 10a.
"""
import dataclasses
import gc
import json
import sys
import types
import unittest
from fractions import Fraction
from calculogic_medialab import ffprobe_timing, media
from calculogic_medialab.ffprobe_timing import (
    DecodedPass, FieldDefect, FrameReader, FrameRecord, PacketAggregator, interpret_metadata, probe_value)
from calculogic_medialab.media_observations import (
    JSON_INTEGER, ContributingAudioFrame, ContributingFrame, DecodedInclusion, DecodeSelection, InferenceMethod,
    Inferred, Measured, ObservationError, ObservationOperation, ProviderText, Quantity, RationalTicks, Reported,
    RationalTickLength, SkipReason, StopReason, StreamRef, Ticks, TimeBase, Unknown, UnknownReason)
from observation_support import (
    all_text, frame, metadata_json, observe, observe_decoded, packet, packets, stream, subtitle)

MS = TimeBase(Fraction(1, 1000))
Q = Quantity


def ticks(value, time_base=MS):
    return Ticks(value, time_base)


def values(observed, *quantities):
    return tuple(observed.get(q).value for q in quantities)


class ProbeValueTests(unittest.TestCase):
    def test_media_reexports_the_moved_parser_unchanged(self):
        self.assertIs(media.probe_value, ffprobe_timing.probe_value)
        self.assertEqual(probe_value({'r': '30000/1001'}, 'r'), Fraction(30000, 1001))
        with self.assertRaisesRegex(ValueError, r"Stream 3 has invalid r metadata: 'N/A'"):
            probe_value({'index': 3, 'r': 'N/A'}, 'r')


class FixtureLikeValueTests(unittest.TestCase):
    """Criterion 1: exact results for S6-like timing, from generated lines."""

    def test_f1_like_aac_first_pts_is_negative(self):
        o = observe(metadata_json(stream(0), stream(1, 'audio', 'aac')),
                    packets(packet(1, -21, -21, 21), packet(0, 0, -33, 33), packet(1, 0, 0, 21)))
        audio = o.stream(1)
        self.assertEqual(audio.get(Q.FIRST_ENCOUNTERED_PTS).value, ticks(-21))
        self.assertEqual(audio.get(Q.FIRST_ENCOUNTERED_PTS).value.seconds, Fraction(-21, 1000))
        self.assertEqual(o.stream(0).get(Q.MIN_DTS).value, ticks(-33))

    def test_f3_like_offset_streams(self):
        o = observe(metadata_json(stream(0), stream(1, 'audio', 'aac'), stream(2, 'audio', 'aac')),
                    packets(packet(1, 1479, 1479, 21), packet(2, 1479, 1479, 21), packet(0, 1500, 1467, 33)))
        self.assertEqual(o.stream(0).get(Q.MIN_PTS).value.seconds, Fraction(3, 2))
        self.assertEqual(o.stream(1).get(Q.MIN_PTS).value, ticks(1479))
        self.assertEqual(o.stream(2).get(Q.MIN_PTS).value, ticks(1479))

    def test_f4_like_pcm_first_pts(self):
        o = observe(metadata_json(stream(0), stream(1, 'audio', 'pcm_s16le')),
                    packets(packet(0, 0, 0, 33), packet(1, 250, 250, 1)))
        self.assertEqual(o.stream(1).get(Q.FIRST_ENCOUNTERED_PTS).value.seconds, Fraction(1, 4))

    def test_f6_like_time_base(self):
        o = observe(metadata_json(stream(0, time_base='1/16000')), packets(packet(0, 336, -176, 533)))
        first = o.stream(0).get(Q.FIRST_ENCOUNTERED_PTS).value
        self.assertEqual(first, Ticks(336, TimeBase(Fraction(1, 16000))))
        self.assertEqual(first.seconds, Fraction(21, 1000))

    def test_r1_like_skip_samples_with_unknown_duration(self):
        o = observe(metadata_json(stream(0), stream(1, 'audio', 'aac')),
                    packets(packet(0, 0, 0, 16), packet(1, 0, 0, 'N/A', side=[[('skip_samples', 1024),
                                                                                  ('discard_padding', 0)]]),
                            packet(1, 21, 21, 21)))
        audio = o.stream(1)
        self.assertEqual(audio.get(Q.SKIP_SAMPLES_PACKETS).value, 1)
        self.assertEqual(audio.get(Q.DISCARD_PADDING_PACKETS).value, 1)
        (example,) = audio.skip_samples_examples
        self.assertEqual((example.ordinal, example.pts, example.value), (1, ticks(0), 1024))
        self.assertEqual(audio.discard_padding_examples[0].value, 0)
        end = audio.get(Q.MAX_OBSERVED_PACKET_END)
        self.assertEqual(end.value, ticks(42))
        self.assertEqual(end.qualification.skip_reasons, ((SkipReason.MISSING_DURATION, 1),))


class AggregationTests(unittest.TestCase):
    def test_reordered_sequence_with_a_missing_pts(self):
        o = observe(metadata_json(stream(0)), packets(
            packet(0, 67, 0, 33), packet(0, 0, 33, 33), packet(0, 33, 67, 33), packet(0, 133, 100, 33),
            packet(0, 100, 133, 33), packet(0, 'N/A', 167, 33), packet(0, 200, 200, 33)))
        video = o.stream(0)
        self.assertEqual(values(video, Q.FIRST_ENCOUNTERED_PTS, Q.LAST_ENCOUNTERED_PTS, Q.MIN_PTS, Q.MAX_PTS),
                         (ticks(67), ticks(200), ticks(0), ticks(200)))
        self.assertNotEqual(video.get(Q.FIRST_ENCOUNTERED_PTS).value, video.get(Q.MIN_PTS).value)
        # Usable pts 67, 0, 33, 133, 100, 200 (the N/A is skipped, not a reset): pairs 5, non-increasing 2.
        self.assertEqual(values(video, Q.NON_INCREASING_PTS_COUNT, Q.TESTED_PTS_PAIRS), (2, 5))
        q = video.get(Q.NON_INCREASING_PTS_COUNT).qualification
        self.assertEqual((q.records_considered, q.records_contributing, q.records_skipped), (7, 6, 1))
        self.assertEqual(q.skip_reasons, ((SkipReason.MISSING_PTS, 1),))
        self.assertEqual(values(video, Q.NON_INCREASING_DTS_COUNT, Q.TESTED_DTS_PAIRS), (0, 6))
        self.assertEqual(values(video, Q.FIRST_ENCOUNTERED_DTS, Q.MIN_DTS, Q.MAX_DTS), (ticks(0), ticks(0), ticks(200)))

    def test_first_usable_pts_contributes_without_forming_a_pair(self):
        video = observe(metadata_json(stream(0)), packets(packet(0, 'N/A'), packet(0, 5))).stream(0)
        self.assertEqual(values(video, Q.TESTED_PTS_PAIRS, Q.NON_INCREASING_PTS_COUNT), (0, 0))
        q = video.get(Q.TESTED_PTS_PAIRS).qualification
        self.assertEqual((q.records_considered, q.records_contributing, q.records_skipped), (2, 1, 1))

    def test_max_observed_end_comes_from_one_record(self):
        video = observe(metadata_json(stream(0)), packets(
            packet(0, 100, duration=10), packet(0, 200, duration='N/A'), packet(0, 150, duration=40),
            packet(0, 50, duration=1000), packet(0, 1000, duration=50), packet(0, 'N/A', duration=5000))).stream(0)
        end = video.get(Q.MAX_OBSERVED_PACKET_END)
        self.assertIsInstance(end, Inferred)
        # Largest pts (1000) + its own duration (50) ties with 50 + 1000: the first encountered (ordinal 3) wins.
        # Never 200 + another record's duration, never 'N/A' + 5000.
        self.assertEqual(end.value, ticks(1050))
        (record,) = end.inputs
        self.assertEqual((record.ordinal, record.pts, record.duration), (3, ticks(50), ticks(1000)))
        q = end.qualification
        self.assertEqual((q.records_considered, q.records_contributing, q.records_skipped), (6, 4, 2))
        self.assertEqual(q.skip_reasons, ((SkipReason.MISSING_PTS, 1), (SkipReason.MISSING_DURATION, 1)))

    def test_overlapping_skip_reasons_are_not_summed(self):
        video = observe(metadata_json(stream(0)), packets(
            packet(0, 'N/A', duration='N/A'), packet(0, '1.0', duration=-1), packet(0, 3, duration=1))).stream(0)
        q = video.get(Q.MAX_OBSERVED_PACKET_END).qualification
        self.assertEqual((q.records_considered, q.records_contributing, q.records_skipped), (3, 1, 2))
        self.assertEqual(q.skip_reasons, ((SkipReason.MISSING_PTS, 1), (SkipReason.MALFORMED_PTS, 1),
                                          (SkipReason.MISSING_DURATION, 1), (SkipReason.MALFORMED_DURATION, 1)))

    def test_field_constraints(self):
        video = observe(metadata_json(stream(0)), packets(
            packet(0, -5, -7, 0), packet(0, 0, 0, '1.0'), packet(0, '1/1', '+3', '-2'))).stream(0)
        self.assertEqual(video.get(Q.MIN_PTS).value, ticks(-5))  # negative pts is valid
        self.assertEqual(video.get(Q.MAX_DTS).value, ticks(3))  # an explicit sign is integer syntax
        q = video.get(Q.MIN_PTS).qualification
        self.assertEqual(q.skip_reasons, ((SkipReason.MALFORMED_PTS, 1),))  # '1/1' in an integer field
        end_q = video.get(Q.MAX_OBSERVED_PACKET_END).qualification
        self.assertEqual(end_q.skip_reasons, ((SkipReason.MALFORMED_PTS, 1), (SkipReason.MALFORMED_DURATION, 2)))
        self.assertEqual(video.get(Q.MAX_OBSERVED_PACKET_END).value, ticks(-5))  # zero duration is valid

    def test_unusable_time_base_keeps_ticks(self):
        video = observe(metadata_json(stream(0, time_base='1/0')), packets(packet(0, 336, 336, 10))).stream(0)
        self.assertEqual(video.get(Q.TIME_BASE), Unknown(Q.TIME_BASE, UnknownReason.MALFORMED,
                                                         pass_ref=video.get(Q.TIME_BASE).pass_ref))
        first = video.get(Q.FIRST_ENCOUNTERED_PTS).value
        self.assertEqual(first.value, 336)
        self.assertFalse(first.usable)
        with self.assertRaises(ObservationError):
            first.seconds
        self.assertEqual(video.get(Q.MAX_OBSERVED_PACKET_END).value.value, 346)


class AvailabilityRuleTests(unittest.TestCase):
    """Every row of the availability rule (specification 3.5)."""

    def video(self, lines, **kwargs):
        return observe(metadata_json(stream(0), stream(1, 'audio', 'aac')), lines, **kwargs)

    def assert_counts(self, s, expected):
        for q in (Q.PACKET_COUNT, Q.NON_INCREASING_PTS_COUNT, Q.TESTED_PTS_PAIRS, Q.SKIP_SAMPLES_PACKETS,
                  Q.SIDE_DATA_CONFLICTS):
            value = s.get(q)
            if expected == 'failed':
                self.assertEqual((type(value), value.reason), (Unknown, UnknownReason.FAILED), q)
            else:
                self.assertIsInstance(value, Measured, q)

    def assert_positions(self, s, reason):
        for q in (Q.FIRST_ENCOUNTERED_PTS, Q.MIN_PTS, Q.MAX_DTS, Q.MAX_OBSERVED_PACKET_END):
            value = s.get(q)
            if reason is None:
                self.assertIsInstance(value, (Measured, Inferred), q)
            else:
                self.assertEqual((type(value), value.reason), (Unknown, reason), q)
                self.assertEqual(value.coordinate.stream, s.stream)

    def test_completed_pass_without_records(self):
        o = self.video([])
        self.assertTrue(o.packet_execution.completed)
        self.assertEqual(o.stream(0).get(Q.PACKET_COUNT).value, 0)
        self.assert_counts(o.stream(0), 'measured')
        self.assert_positions(o.stream(0), UnknownReason.INSUFFICIENT_RECORDS)

    def test_completed_pass_with_records_none_usable(self):
        s = self.video(packets(packet(0))).stream(0)
        self.assert_counts(s, 'measured')
        self.assert_positions(s, UnknownReason.INSUFFICIENT_RECORDS)

    def test_completed_pass_with_usable_records(self):
        s = self.video(packets(packet(0, 1, 1, 1))).stream(0)
        self.assert_counts(s, 'measured')
        self.assert_positions(s, None)

    def test_exit_status_1_after_closing_output_without_records(self):
        o = self.video([], exit_status=1)
        self.assertTrue(o.packet_execution.structurally_complete_end)
        self.assertFalse(o.packet_execution.completed)
        self.assert_counts(o.stream(0), 'failed')
        self.assert_positions(o.stream(0), UnknownReason.FAILED)

    def test_pass_that_did_not_start(self):
        o = self.video([], packet_started=False)
        self.assertFalse(o.packet_execution.started)
        self.assert_counts(o.stream(0), 'failed')
        self.assert_positions(o.stream(0), UnknownReason.FAILED)
        self.assertEqual(o.packet_coverage.records_encountered, 0)

    def test_incomplete_pass_with_records_none_usable(self):
        o = self.video(packets(packet(0)), exit_status=2)
        s = o.stream(0)
        count = s.get(Q.PACKET_COUNT)
        self.assertEqual(count.value, 1)
        self.assertEqual(count.pass_ref, o.packet_execution.pass_ref)
        self.assert_positions(s, UnknownReason.FAILED)
        # The other stream had no records in a pass that did not complete (checkpoint 2: coverage still holds).
        self.assert_counts(o.stream(1), 'failed')
        self.assertEqual(o.packet_coverage.records_attributed, 1)

    def test_incomplete_pass_with_usable_records(self):
        o = self.video(packets(packet(0, 1, 1, 1)), exit_status=2)
        self.assert_counts(o.stream(0), 'measured')
        self.assert_positions(o.stream(0), None)
        self.assertFalse(o.packet_execution.completed)


class SideDataTests(unittest.TestCase):
    """Checkpoint 3: valid, malformed, absent, equal and conflicting values across sections, per key."""

    def audio(self, *records):
        return observe(metadata_json(stream(0, 'audio', 'opus')), packets(*records)).stream(0)

    def test_example_kept_from_a_packet_without_pts_and_zero_is_a_value(self):
        s = self.audio(packet(0, 'N/A', side=[[('skip_samples', 0)]]), packet(0, 5))
        self.assertEqual(s.get(Q.SKIP_SAMPLES_PACKETS).value, 1)
        (example,) = s.skip_samples_examples
        self.assertEqual(example.value, 0)
        self.assertEqual(example.pts, Unknown(Q.PACKET_PTS, UnknownReason.NOT_REPORTED))
        self.assertEqual(s.get(Q.DISCARD_PADDING_PACKETS).value, 0)
        self.assertEqual(s.discard_padding_examples, ())

    def test_sections_merge_per_key(self):
        s = self.audio(
            packet(0, 1, side=[[('skip_samples', 7)], [('skip_samples', 7), ('discard_padding', 3)]]),  # equal
            packet(0, 2, side=[[('skip_samples', 1)], [('skip_samples', 2), ('discard_padding', 4)]]),  # conflict
            packet(0, 3, side=[[('skip_samples', -1)], [('skip_samples', 5), ('discard_padding', 'N/A')]]),
            packet(0, 4, side=[[('skip_samples', 'x')], [('discard_padding', 6)]]),  # malformed and valid keys
            packet(0, 5, side=[[('skip_samples', 'N/A')]]))  # absent
        self.assertEqual(values(s, Q.SKIP_SAMPLES_PACKETS, Q.DISCARD_PADDING_PACKETS, Q.SIDE_DATA_CONFLICTS,
                                Q.SIDE_DATA_MALFORMED), (1, 3, 1, 2))
        self.assertEqual([(e.ordinal, e.value) for e in s.skip_samples_examples], [(0, 7)])
        self.assertEqual([(e.ordinal, e.value) for e in s.discard_padding_examples], [(0, 3), (1, 4), (3, 6)])
        # Side-data defects never discard the packet's other evidence.
        self.assertEqual(values(s, Q.PACKET_COUNT, Q.MAX_PTS), (5, ticks(5)))

    def test_examples_stop_at_three_while_counting_continues(self):
        s = self.audio(*(packet(0, n, side=[[('skip_samples', n)]]) for n in range(5)))
        self.assertEqual(s.get(Q.SKIP_SAMPLES_PACKETS).value, 5)
        self.assertEqual([e.value for e in s.skip_samples_examples], [0, 1, 2])


class ReviewInterpretationTests(unittest.TestCase):
    """PO1-R1 (bounded side-data state within one packet) and PO1-R3 (conversion failures stay per field)."""

    def test_many_distinct_values_in_one_packet_keep_constant_state(self):
        aggregator = PacketAggregator((0,))
        for line in (b'[PACKET]', b'stream_index=0', b'pts=1'):
            aggregator.feed(line)

        def sections(start, count):
            for n in range(start, start + count):
                for line in (b'[SIDE_DATA]', b'skip_samples=%d' % n, b'discard_padding=%d' % (n % 2),
                             b'[/SIDE_DATA]'):
                    aggregator.feed(line)
        sections(0, 10)
        baseline = BoundedStateTests.retained_size(aggregator)
        sections(10, 100_000)  # 100,000 distinct skip_samples values in the same open packet
        self.assertLessEqual(BoundedStateTests.retained_size(aggregator), baseline + 64)
        aggregator.feed(b'[/PACKET]')
        aggregator.end_of_output()
        packets_, skip_examples, _ = aggregator.stream_packets(StreamRef(ObservationOperation.new(), 0), MS, True)
        counts = {v.quantity: v.value for v in packets_ if isinstance(v, Measured)}
        self.assertEqual((counts[Q.SIDE_DATA_CONFLICTS], counts[Q.SKIP_SAMPLES_PACKETS],
                          counts[Q.DISCARD_PADDING_PACKETS]), (1, 0, 0))
        self.assertEqual(skip_examples, ())

    def test_malformed_takes_precedence_over_conflict_per_key(self):
        s = observe(metadata_json(stream(0, 'audio', 'opus')), packets(
            packet(0, 1, side=[[('skip_samples', 1)], [('skip_samples', 2)], [('skip_samples', 'x')],
                               [('discard_padding', 4)], [('discard_padding', 4)]]))).stream(0)
        self.assertEqual(values(s, Q.SIDE_DATA_MALFORMED, Q.SIDE_DATA_CONFLICTS, Q.SKIP_SAMPLES_PACKETS,
                                Q.DISCARD_PADDING_PACKETS), (1, 0, 0, 1))

    def test_unconvertible_numeric_text_is_malformed_for_that_field_only(self):
        huge = '1' * 5000  # beyond Python's default integer string conversion limit
        observed = dict((v.quantity, v) for v in interpret_metadata(metadata_json(stream(
            0, start_time=huge, duration='0.' + huge, nb_frames=huge, sample_rate=huge, r_frame_rate=huge + '/1',
            time_base='1/1000')), ObservationOperation.new()).streams[0][1])
        for quantity in (Q.START_TIME, Q.DURATION, Q.NB_FRAMES, Q.SAMPLE_RATE, Q.R_FRAME_RATE):
            self.assertEqual(observed[quantity].reason, UnknownReason.MALFORMED, quantity)
        self.assertIsInstance(observed[Q.TIME_BASE], Reported)
        text = metadata_json(stream(0)).decode().replace('"index": 0', '"index": 0, "start_pts": ' + huge)
        start_pts = dict((v.quantity, v) for v in interpret_metadata(
            text.encode(), ObservationOperation.new()).streams[0][1])[Q.START_PTS]
        self.assertEqual(start_pts.reason, UnknownReason.MALFORMED)
        with self.assertRaisesRegex(ObservationError, 'no valid index'):
            interpret_metadata(text.replace('"index": 0', '"index": ' + huge).encode(), ObservationOperation.new())
        # Packet values cannot reach the conversion limit: the 4096 line cap bounds them below it.
        largest = huge[:4000]
        video = observe(metadata_json(stream(0)), packets(packet(0, largest, 1, 1), packet(0, 2, 2, 1))).stream(0)
        self.assertEqual(video.get(Q.MAX_PTS).value, ticks(int(largest)))

    def test_probe_value_behavior_is_unchanged_for_unconvertible_text(self):
        with self.assertRaises(ValueError) as caught:
            probe_value({'v': '1' * 5000}, 'v')
        self.assertNotIsInstance(caught.exception, ObservationError)


class GrammarTests(unittest.TestCase):
    def aggregate(self, lines, declared=(0,)):
        aggregator = PacketAggregator(declared)
        for line in lines:
            if not aggregator.feed(line):
                break
        else:
            aggregator.end_of_output()
        return aggregator

    def test_record_level_malformation_consumes_ordinals(self):
        o = observe(metadata_json(stream(0), stream(1)), packets(
            packet(0, 1, extra=[b'pts=2']),                                   # 0 repeated packet key
            packet(0, 1, side=[[('pts', 2)]]),                                # 1 packet key in side data
            packet(0, 1, extra=[b'skip_samples=3']),                          # 2 side-data key in packet
            packet(0, 1, side=[[('skip_samples', 1), ('skip_samples', 1)]]),  # 3 repeated in one section
            packet(None, 4),                                                  # 4 without stream index
            packet('N/A', 4),                                                 # 5 N/A stream index
            packet('-1', 4), packet('x', 4),                                  # 6, 7 malformed stream index
            packet(9, 4),                                                     # 8 undeclared stream
            packet(1, 10, side=[[('skip_samples', 1)]]),                      # 9 attributed
            packet(0, 11, extra=[b'side_data_type=Skip Samples', b'flags=K__'])))  # 10 attributed; ignored keys
        c = o.packet_coverage
        self.assertEqual((c.records_encountered, c.records_malformed, c.records_without_stream_index,
                          c.records_malformed_stream_index, c.records_unassigned, c.records_attributed),
                         (11, 4, 2, 2, 1, 2))
        self.assertFalse(c.incomplete_record_discarded)
        self.assertEqual(o.stream(1).skip_samples_examples[0].ordinal, 9)
        self.assertEqual(o.stream(0).get(Q.MIN_PTS).value, ticks(11))

    def test_incomplete_final_record_is_discarded(self):
        lines = packets(packet(0, 1), packet(0, 2))[:-1]
        o = observe(metadata_json(stream(0)), lines)
        self.assertTrue(o.packet_coverage.incomplete_record_discarded)
        self.assertEqual(o.packet_coverage.records_encountered, 1)
        self.assertFalse(o.packet_execution.structurally_complete_end)
        self.assertEqual(o.packet_execution.stopped, StopReason.NO)
        self.assertFalse(o.packet_execution.completed)
        self.assertEqual(o.stream(0).get(Q.MAX_PTS).value, ticks(1))

    def test_malformed_structure_stops_and_keeps_earlier_records(self):
        cases = {
            'stray line': [b'garbage'], 'blank line': [b''], 'nested packet': [b'[PACKET]', b'[PACKET]'],
            'close outside': [b'[/PACKET]'], 'side data outside': [b'[SIDE_DATA]'],
            'nested side data': [b'[PACKET]', b'[SIDE_DATA]', b'[SIDE_DATA]'],
            'unclosed side data': [b'[PACKET]', b'[SIDE_DATA]', b'[/PACKET]'],
            'key outside': [b'pts=1'], 'bad key': [b'[PACKET]', b'p ts=1'],
            'multi-line value': [b'[PACKET]', b'00000000:            0       65536           0'],
        }
        for name, tail in cases.items():
            with self.subTest(name):
                aggregator = self.aggregate(packets(packet(0, 1)) + tail + packets(packet(0, 2)))
                self.assertIs(aggregator.stopped, StopReason.MALFORMED_STRUCTURE)
                self.assertFalse(aggregator.structurally_complete_end)
                self.assertEqual((aggregator.encountered, aggregator.attributed), (1, 1))

    def test_values_split_at_first_equals_and_unknown_values_are_not_decoded(self):
        aggregator = self.aggregate(packets(packet(0, 1, extra=[b'data=a=b\xff\xfe'])))
        self.assertTrue(aggregator.structurally_complete_end)
        self.assertEqual(aggregator.attributed, 1)


class MetadataContractTests(unittest.TestCase):
    """Criterion 3 (metadata table, specification 3.8) and criterion 5 (metadata failures)."""

    def one(self, field_value=None, omit=(), **fields):
        data = stream(0, **fields)
        for key in omit:
            data.pop(key, None)
        return interpret_metadata(metadata_json(data), ObservationOperation.new()).streams[0][1]

    def get(self, field, raw, quantity):
        observed = dict((v.quantity, v) for v in self.one(**{field: raw}))
        return observed[quantity]

    def assert_reported(self, field, raw, quantity, expected, raw_form):
        value = self.get(field, raw, quantity)
        self.assertIsInstance(value, Reported, (field, raw))
        self.assertEqual((value.value, value.raw), (expected, raw_form))

    def assert_unknown(self, field, raw, quantity, reason):
        value = self.get(field, raw, quantity)
        self.assertEqual((type(value), value.reason), (Unknown, reason), (field, raw))

    def test_field_rows(self):
        P, J = ProviderText, JSON_INTEGER
        self.assert_reported('time_base', '1/90000', Q.TIME_BASE, TimeBase(Fraction(1, 90000)), P('1/90000'))
        self.assert_reported('start_pts', -21, Q.START_PTS, ticks(-21), J)
        self.assert_reported('start_time', '-0.021000', Q.START_TIME, Fraction(-21, 1000), P('-0.021000'))
        self.assert_reported('duration_ts', 2000, Q.DURATION_TS, ticks(2000), J)
        self.assert_reported('duration', '2.000000', Q.DURATION, Fraction(2), P('2.000000'))
        self.assert_reported('nb_frames', '60', Q.NB_FRAMES, 60, P('60'))
        self.assert_reported('r_frame_rate', '30000/1001', Q.R_FRAME_RATE, Fraction(30000, 1001), P('30000/1001'))
        self.assert_reported('avg_frame_rate', '30/1', Q.AVG_FRAME_RATE, Fraction(30), P('30/1'))
        self.assert_reported('sample_rate', '48000', Q.SAMPLE_RATE, Fraction(48000), P('48000'))
        self.assert_reported('channels', 2, Q.CHANNELS, 2, J)
        self.assert_reported('initial_padding', 0, Q.INITIAL_PADDING, 0, J)
        self.assert_reported('codec_name', 'pcm_s16le', Q.CODEC_NAME, 'pcm_s16le', P('pcm_s16le'))
        self.assert_reported('tags', {'DURATION': '00:00:02.000000000'}, Q.DURATION_TAG, '00:00:02.000000000',
                             P('00:00:02.000000000'))
        tag = self.get('tags', {'DURATION': '00:00:02.000000000'}, Q.DURATION_TAG)
        self.assertEqual((tag.quantity.kind.value, tag.field), ('text', 'tags.DURATION'))

    def test_rejections_by_type_and_domain(self):
        M, N = UnknownReason.MALFORMED, UnknownReason.NOT_REPORTED
        rows = [
            ('time_base', '0/1', Q.TIME_BASE, M), ('time_base', '1/0', Q.TIME_BASE, M),
            ('time_base', '-1/1000', Q.TIME_BASE, M), ('time_base', 0.001, Q.TIME_BASE, M),
            ('start_pts', '0', Q.START_PTS, M), ('start_pts', 1.0, Q.START_PTS, M), ('start_pts', True, Q.START_PTS, M),
            ('start_time', 0, Q.START_TIME, M), ('start_time', '1/2', Q.START_TIME, M),
            ('start_time', 'N/A', Q.START_TIME, M), ('duration_ts', -1, Q.DURATION_TS, M),
            ('duration', '-1.0', Q.DURATION, M), ('nb_frames', 60, Q.NB_FRAMES, M), ('nb_frames', '1.0', Q.NB_FRAMES, M),
            ('nb_frames', '-1', Q.NB_FRAMES, M), ('r_frame_rate', '0/0', Q.R_FRAME_RATE, N),
            ('avg_frame_rate', '0/0', Q.AVG_FRAME_RATE, N), ('r_frame_rate', '0/1', Q.R_FRAME_RATE, M),
            ('r_frame_rate', '30/0', Q.R_FRAME_RATE, M), ('r_frame_rate', '-30/1', Q.R_FRAME_RATE, M),
            ('sample_rate', 48000, Q.SAMPLE_RATE, M), ('sample_rate', '0', Q.SAMPLE_RATE, M),
            ('channels', 0, Q.CHANNELS, M), ('channels', '2', Q.CHANNELS, M),
            ('initial_padding', -1, Q.INITIAL_PADDING, M), ('codec_type', 'Video', Q.CODEC_TYPE, M),
            ('codec_name', 'H264', Q.CODEC_NAME, M), ('codec_name', 'a' * 33, Q.CODEC_NAME, M),
            ('tags', ['x'], Q.DURATION_TAG, M), ('tags', {}, Q.DURATION_TAG, N),
            ('tags', {'DURATION': '2.0'}, Q.DURATION_TAG, M), ('tags', {'DURATION': 2}, Q.DURATION_TAG, M),
        ]
        for field, raw, quantity, reason in rows:
            with self.subTest(field=field, raw=raw):
                self.assert_unknown(field, raw, quantity, reason)

    def test_absent_fields_are_not_reported_and_none_is_unsupported(self):
        observed = self.one(codec_type=None, codec_name=None, time_base=None)
        self.assertTrue(all(isinstance(v, Unknown) and v.reason is UnknownReason.NOT_REPORTED for v in observed))
        self.assertEqual(len(observed), 14)

    def test_format_object(self):
        op = ObservationOperation.new()
        fmt = interpret_metadata(metadata_json(stream(0), fmt={
            'start_time': '-0.021000', 'duration': '2.021000', 'format_name': 'mov,mp4,m4a,3gp,3g2,mj2',
            'nb_streams': 1}), op).format
        self.assertEqual((fmt.get(Q.START_TIME).value, fmt.get(Q.NB_STREAMS).raw), (Fraction(-21, 1000), JSON_INTEGER))
        self.assertEqual(fmt.get(Q.FORMAT_NAME).field, 'format.format_name')
        missing = interpret_metadata(metadata_json(stream(0), omit_format=True), op).format
        self.assertTrue(all(v.reason is UnknownReason.NOT_REPORTED for v in missing.values))
        too_many = interpret_metadata(metadata_json(stream(0), fmt={'format_name': ','.join(['a'] * 9)}), op).format
        self.assertEqual(too_many.get(Q.FORMAT_NAME).reason, UnknownReason.MALFORMED)

    def test_tool_version_is_reduced_to_digits_and_dots(self):
        op = ObservationOperation.new()
        self.assertEqual(interpret_metadata(metadata_json(version='6.1.1-3ubuntu5'), op).tool_version, '6.1.1')
        self.assertEqual(interpret_metadata(metadata_json(version='9.1-full_build-www'), op).tool_version, '9.1')
        for version, reason in (('N-118000-gabc', UnknownReason.MALFORMED), (None, UnknownReason.NOT_REPORTED)):
            self.assertEqual(interpret_metadata(metadata_json(version=version), op).tool_version,
                             Unknown(Q.TOOL_VERSION, reason))

    def test_structural_failures_fail_the_operation_without_context(self):
        op = ObservationOperation.new()
        cases = [b'', b'not json /home/jdoe/secret.mkv', b'[]', b'{"format": {}}', b'{"streams": {}}',
                 b'{"streams": [1]}', b'{"streams": [], "format": []}', b'{"streams": [{}]}',
                 b'{"streams": [{"index": -1}]}', b'{"streams": [{"index": "0"}]}', b'{"streams": [{"index": true}]}',
                 b'{"streams": [{"index": 0}, {"index": 0}]}', b'\xff\xfe', b'[' * 100000]
        for output in cases:
            with self.subTest(output=output[:40]):
                with self.assertRaises(ObservationError) as caught:
                    interpret_metadata(output, op)
                error = caught.exception
                self.assertIsNone(error.__cause__)
                self.assertIsNone(error.__context__)
                self.assertNotIn('jdoe', str(error))
                self.assertEqual(len(error.args), 1)


class ValuePrivacyTests(unittest.TestCase):
    """Criterion 9, value level: rejected and non-allowlisted text is kept in no form."""

    SECRET = '/home/jdoe/Private Recordings/jdoe-diary.mkv'

    def test_identifying_strings_never_reach_the_observations(self):
        secret = self.SECRET
        document = json.loads(metadata_json(
            stream(0, start_time=secret, codec_name=secret, tags={'DURATION': secret, 'title': secret},
                   nb_frames=secret),
            stream(1, 'audio', secret), version=secret,
            fmt={'format_name': secret, 'filename': secret, 'tags': {'title': secret}}))
        document['streams'][0]['handler_name'] = secret
        lines = packets(packet(0, 1, extra=['side_data_type=' + secret, 'title=' + secret]),
                        packet(0, secret.replace('=', '')))
        o = observe(json.dumps(document).encode(), lines)
        text = all_text(o)
        self.assertNotIn('jdoe', text)
        self.assertNotIn('Private', text)
        unknowns = [v for s in o.streams for v in s.metadata if isinstance(v, Unknown)]
        self.assertTrue(unknowns)
        self.assertTrue(all('jdoe' not in repr(v) for v in unknowns))

    def test_stated_limit_values_matching_their_pattern_are_retained(self):
        o = observe(metadata_json(stream(0, codec_name='jdoe_home')), [])
        self.assertEqual(o.stream(0).get(Q.CODEC_NAME).value, 'jdoe_home')
        self.assertIn('jdoe_home', all_text(o))


class BoundedStateTests(unittest.TestCase):
    """Criterion 10a: the aggregator's retained state is constant over 1,000,000 packets.

    Retained state is measured directly: the total size of every object reachable from the aggregator
    (tracemalloc over a million packets is reserved for the streaming-path test, criterion 10b)."""

    @staticmethod
    def retained_size(root):
        seen, stack, total = set(), [root], 0
        while stack:
            item = stack.pop()
            if id(item) in seen or isinstance(item, (type, types.ModuleType, types.FunctionType)):
                continue
            seen.add(id(item))
            total += sys.getsizeof(item)
            stack.extend(gc.get_referents(item))
        return total

    def test_retained_state_does_not_grow_with_packets(self):
        aggregator = PacketAggregator((0, 1))
        cycle = []
        for n in range(1000):  # distinct, increasing values within a cycle; extremes keep moving
            cycle += [b'[PACKET]', b'stream_index=%d' % (n % 2), b'pts=%d' % n, b'dts=N/A', b'duration=%d' % (n % 3),
                      b'[SIDE_DATA]', b'skip_samples=%d' % n, b'discard_padding=0', b'[/SIDE_DATA]', b'[/PACKET]']
        feed = aggregator.feed
        for line in cycle * 10:
            feed(line)
        baseline = self.retained_size(aggregator)
        for _ in range(990):
            for line in cycle:
                feed(line)
        aggregator.end_of_output()
        self.assertEqual(aggregator.attributed, 1_000_000)
        self.assertLessEqual(self.retained_size(aggregator), baseline + 256)  # int widths may differ slightly
        stream_values = aggregator.stream_packets(StreamRef(ObservationOperation.new(), 0), MS, True)[0]
        self.assertEqual((stream_values[0].value, stream_values[7].value), (ticks(0), 500_000))


# --- Decoded pass (issue #33, PO-2) ------------------------------------------------------------------------------

AUDIO, ALL = DecodeSelection.AUDIO_ONLY, DecodeSelection.ALL
S48K = TimeBase(Fraction(1, 48000))


def aac(time_base='1/1000', sample_rate='48000', index=0):
    return stream(index, 'audio', 'aac', time_base=time_base, sample_rate=sample_rate, channels=2)


def frames(*records):
    return [line for record in records for line in record]


def audio_frames(pts_values, samples=1024, index=0):
    return frames(*(frame(index, pts, nb_samples=samples) for pts in pts_values))


def decoded(metadata, lines, selection=AUDIO, **options):
    return observe_decoded(metadata_json(*metadata), lines, selection, **options)[0]


def counts(observed, *quantities):
    return tuple(observed.get(q).value for q in quantities)


def skips(value):
    return dict(value.qualification.skip_reasons)


def read_records(lines, subtitle_sections_allowed=True):
    records = []
    reader = FrameReader(records.append, subtitle_sections_allowed=subtitle_sections_allowed)
    for line in lines:
        if not reader.feed(line):
            break
    else:
        reader.end_of_output()
    return reader, records


class DecodedValueTests(unittest.TestCase):
    """Criterion 1: exact values from synthetic frame records."""

    def test_f1_like_aac_with_the_priming_frame(self):
        pts = [round(k * 1024 / 48) - 21 for k in range(95)]
        s = decoded([aac()], audio_frames(pts)).stream(0)
        self.assertIs(s.decoded_inclusion, DecodedInclusion.INCLUDED)
        self.assertEqual(counts(s, Q.FIRST_PRESENTED_PTS, Q.FRAME_COUNT, Q.DECODED_SAMPLE_COUNT),
                         (ticks(-21), 95, 97280))
        end = s.get(Q.MAX_PRESENTED_END)
        self.assertIsInstance(end, Inferred)
        self.assertIs(end.method, InferenceMethod.MAX_PTS_PLUS_SAMPLES)
        self.assertEqual(end.value, RationalTicks(Fraction(6016, 3), MS))
        self.assertEqual(end.value.seconds, Fraction(6016, 3000))
        evidence, sample_rate = end.inputs
        self.assertEqual((type(evidence), evidence.ordinal, evidence.pts, evidence.nb_samples),
                         (ContributingAudioFrame, 94, ticks(1984), 1024))
        self.assertIs(sample_rate, s.get(Q.SAMPLE_RATE))
        self.assertEqual(counts(s, Q.CONTINUITY_TESTED_BOUNDARIES, Q.CONTINUITY_BREAKS), (94, 0))

    def test_f1_like_aac_without_the_priming_frame(self):
        s = decoded([aac()], audio_frames([round(k * 1024 / 48) for k in range(94)])).stream(0)
        self.assertEqual(counts(s, Q.FIRST_PRESENTED_PTS, Q.FRAME_COUNT, Q.DECODED_SAMPLE_COUNT),
                         (ticks(0), 94, 96256))

    def test_an_end_on_the_tick_lattice_is_still_rational_ticks(self):
        end = decoded([aac('1/48000')], audio_frames([0, 1024])).stream(0).get(Q.MAX_PRESENTED_END)
        self.assertIsInstance(end.value, RationalTicks)
        self.assertIs(type(end.value.value), Fraction)
        self.assertEqual(end.value.value, 2048)

    def test_f6_like_negative_gap_is_a_break_with_its_example(self):
        s = decoded([aac('1/48000')], audio_frames([0, 1024, 2048, 3064, 4088])).stream(0)
        self.assertEqual(counts(s, Q.CONTINUITY_TESTED_BOUNDARIES, Q.CONTINUITY_BREAKS), (4, 1))
        (example,) = s.continuity_examples
        self.assertEqual((example.ordinal, example.pts, example.gap), (3, Ticks(3064, S48K), Fraction(-8)))

    def test_more_than_three_breaks_keep_the_first_three(self):
        pts = [0, 1000, 2000, 3000, 4000, 5000]  # every boundary is 24 ticks short
        s = decoded([aac('1/48000')], audio_frames(pts)).stream(0)
        self.assertEqual(s.get(Q.CONTINUITY_BREAKS).value, 5)
        self.assertEqual([e.ordinal for e in s.continuity_examples], [1, 2, 3])
        self.assertTrue(all(e.gap == -24 for e in s.continuity_examples))

    def test_alternation_within_one_tick_is_not_a_break(self):
        s = decoded([aac()], audio_frames([round(k * 1024 / 48) for k in range(20)])).stream(0)
        self.assertEqual(counts(s, Q.CONTINUITY_TESTED_BOUNDARIES, Q.CONTINUITY_BREAKS), (19, 0))
        self.assertEqual(s.continuity_examples, ())

    def test_video_end_by_duration_comes_from_the_frame_that_ends_last(self):
        lines = frames(frame(0, 0, 100), frame(0, 50, 10))
        end = decoded([stream(0)], lines, ALL).stream(0).get(Q.MAX_PRESENTED_END)
        self.assertIs(end.method, InferenceMethod.MAX_PTS_PLUS_DURATION)
        self.assertEqual(end.value, ticks(100))
        self.assertEqual(end.inputs, (ContributingFrame(end.inputs[0].stream, 0, ticks(0), ticks(100)),))

    def test_video_end_with_an_unknown_time_base_has_no_seconds(self):
        s = decoded([stream(0, time_base=None)], frames(frame(0, 0, 10)), ALL).stream(0)
        end = s.get(Q.MAX_PRESENTED_END)
        self.assertIsInstance(end, Inferred)
        self.assertEqual(end.value.value, 10)
        with self.assertRaises(ObservationError):
            end.value.seconds

    def test_best_effort_differences_and_skips(self):
        lines = frames(frame(0, 0, 1), frame(0, 10, 1, best_effort=12), frame(0, 'N/A', 1, best_effort=20),
                       frame(0, 'N/A', 1), frame(0, 30, 1, best_effort='N/A'))
        value = decoded([stream(0)], lines, ALL).stream(0).get(Q.BEST_EFFORT_DIFFERS_COUNT)
        self.assertEqual(value.value, 3)
        q = value.qualification
        self.assertEqual((q.records_considered, q.records_contributing, q.records_skipped), (5, 4, 1))
        self.assertEqual(skips(value), {SkipReason.MISSING_PTS: 1, SkipReason.MISSING_BEST_EFFORT: 1})

    def test_no_usable_sample_count_is_a_measured_zero_with_no_contributing_frame(self):
        lines = frames(frame(0, 0), frame(0, 21, nb_samples=0))
        value = decoded([aac()], lines).stream(0).get(Q.DECODED_SAMPLE_COUNT)
        self.assertEqual((value.value, value.qualification.records_contributing), (0, 0))
        self.assertEqual(skips(value), {SkipReason.MISSING_SAMPLES: 1, SkipReason.MALFORMED_SAMPLES: 1})


class ContinuityAdjacencyTests(unittest.TestCase):
    """Criterion 1: the boundary rule, with exact tested and untested counts."""

    def boundaries(self, lines, metadata=None):
        s = decoded(metadata or [aac('1/48000')], lines).stream(0)
        tested, untested = counts(s, Q.CONTINUITY_TESTED_BOUNDARIES, Q.CONTINUITY_UNTESTED_BOUNDARIES)
        frame_count = s.get(Q.FRAME_COUNT).value
        self.assertEqual(tested + untested, max(frame_count - 1, 0))
        breaks = s.get(Q.CONTINUITY_BREAKS)
        if isinstance(breaks, Measured):
            self.assertEqual(breaks.qualification.records_contributing, tested)
        return s, tested, untested, skips(s.get(Q.CONTINUITY_TESTED_BOUNDARIES))

    def test_a_b_c_with_b_lacking_samples(self):
        lines = frames(frame(0, 0, nb_samples=1024), frame(0, 1024), frame(0, 2048, nb_samples=1024))
        _, tested, untested, reasons = self.boundaries(lines)
        self.assertEqual((tested, untested), (1, 1))
        self.assertEqual(reasons, {SkipReason.FIRST_FRAME: 1, SkipReason.BOUNDARY_PREVIOUS_SAMPLES_UNUSABLE: 1})

    def test_a_frame_without_pts_leaves_both_its_boundaries_untested(self):
        _, tested, untested, reasons = self.boundaries(audio_frames([0, 'N/A', 2048]))
        self.assertEqual((tested, untested), (0, 2))
        self.assertEqual(reasons, {SkipReason.FIRST_FRAME: 1, SkipReason.MISSING_PTS: 1,
                                   SkipReason.BOUNDARY_PREVIOUS_PTS_UNUSABLE: 1})

    def test_an_attributable_rejected_record_breaks_adjacency(self):
        rejected = frame(0, 1024, nb_samples=1024, extra=['pts=1024'])
        lines = frames(frame(0, 0, nb_samples=1024), rejected, frame(0, 2048, nb_samples=1024))
        s, tested, untested, reasons = self.boundaries(lines)
        self.assertEqual((tested, untested, s.get(Q.FRAME_COUNT).value), (0, 1, 2))
        self.assertEqual(reasons, {SkipReason.FIRST_FRAME: 1, SkipReason.BOUNDARY_AFTER_REJECTED_RECORD: 1})

    def test_an_unattributable_rejected_record_is_only_a_coverage_count(self):
        rejected = frame(0, 1024, nb_samples=1024, extra=['stream_index=0'])
        lines = frames(frame(0, 0, nb_samples=1024), rejected, frame(0, 1024, nb_samples=1024))
        o = decoded([aac('1/48000')], lines)
        _, tested, untested, _ = self.boundaries(lines)
        self.assertEqual((tested, untested), (1, 0))
        self.assertEqual((o.decoded_coverage.records_malformed, o.decoded_coverage.records_attributed), (1, 2))

    def test_an_eligible_boundary_with_an_unknown_input_is_input_unavailable(self):
        s, tested, untested, reasons = self.boundaries(audio_frames([0, 1024]), [aac('1/48000', None)])
        self.assertEqual((tested, untested), (0, 1))
        self.assertEqual(reasons[SkipReason.BOUNDARY_INPUTS_UNAVAILABLE], 1)
        breaks = s.get(Q.CONTINUITY_BREAKS)
        self.assertIs(breaks.reason, UnknownReason.INPUT_UNAVAILABLE)
        self.assertEqual(breaks.missing_inputs, ((s.stream, Q.SAMPLE_RATE),))
        self.assertIs(s.get(Q.MAX_PRESENTED_END).reason, UnknownReason.INPUT_UNAVAILABLE)

    def test_no_eligible_boundary_with_an_unknown_input_is_a_measured_zero(self):
        s, tested, untested, _ = self.boundaries(frames(frame(0, 0), frame(0, 1024)), [aac('1/48000', None)])
        self.assertEqual((tested, untested), (0, 1))
        self.assertEqual(s.get(Q.CONTINUITY_BREAKS), Measured(
            Q.CONTINUITY_BREAKS, 0, s.get(Q.CONTINUITY_BREAKS).pass_ref, s.get(Q.CONTINUITY_BREAKS).qualification))
        self.assertIs(s.get(Q.MAX_PRESENTED_END).reason, UnknownReason.INSUFFICIENT_RECORDS)

    def test_pts_and_samples_from_different_frames_supply_no_end(self):
        lines = frames(frame(0, 'N/A', nb_samples=1024), frame(0, 1024))
        s = decoded([aac('1/48000', None)], lines).stream(0)
        self.assertIs(s.get(Q.MAX_PRESENTED_END).reason, UnknownReason.INSUFFICIENT_RECORDS)
        self.assertIsInstance(s.get(Q.CONTINUITY_BREAKS), Measured)


class DecodedAvailabilityTests(unittest.TestCase):
    """Criterion 1: every row of the 3.7 availability table, and the input_unavailable references."""
    DIRECT = (Q.FRAME_COUNT, Q.DECODED_SAMPLE_COUNT, Q.NON_INCREASING_PRESENTED_PTS_COUNT,
              Q.TESTED_PRESENTED_PTS_PAIRS, Q.BEST_EFFORT_DIFFERS_COUNT, Q.CONTINUITY_TESTED_BOUNDARIES,
              Q.CONTINUITY_UNTESTED_BOUNDARIES)
    POSITIONS = (Q.FIRST_PRESENTED_PTS, Q.LAST_PRESENTED_PTS, Q.MIN_PRESENTED_PTS, Q.MAX_PRESENTED_PTS)

    def test_no_frames_completed(self):
        s = decoded([aac()], []).stream(0)
        for quantity in self.DIRECT + (Q.CONTINUITY_BREAKS,):
            self.assertEqual(s.get(quantity).value, 0, quantity)
        for quantity in self.POSITIONS + (Q.MAX_PRESENTED_END,):
            self.assertIs(s.get(quantity).reason, UnknownReason.INSUFFICIENT_RECORDS, quantity)

    def test_no_frames_not_completed(self):
        o = decoded([aac()], [], exit_status=1)
        self.assertFalse(o.decoded_execution.completed)
        for value in o.stream(0).decoded:
            self.assertIs(value.reason, UnknownReason.FAILED, value.quantity)

    def test_no_frames_pass_not_started(self):
        o = decoded([aac()], [], started=False)
        self.assertFalse(o.decoded_execution.started)
        self.assertTrue(all(v.reason is UnknownReason.FAILED for v in o.stream(0).decoded))

    def test_frames_in_an_incomplete_pass_are_qualified_observations(self):
        o = decoded([aac()], audio_frames([0, 21]) + [b'[FRAME]', b'pts=43'], end=True, exit_status=1)
        self.assertTrue(o.decoded_coverage.incomplete_record_discarded)
        s = o.stream(0)
        self.assertEqual(counts(s, Q.FRAME_COUNT, Q.LAST_PRESENTED_PTS), (2, ticks(21)))
        self.assertIsInstance(s.get(Q.MAX_PRESENTED_END), Inferred)

    def test_frames_without_usable_pts(self):
        for exit_status, reason in ((0, UnknownReason.INSUFFICIENT_RECORDS), (1, UnknownReason.FAILED)):
            s = decoded([aac()], audio_frames(['N/A', 'x']), exit_status=exit_status).stream(0)
            self.assertEqual(s.get(Q.FRAME_COUNT).value, 2)
            for quantity in self.POSITIONS + (Q.MAX_PRESENTED_END,):
                self.assertIs(s.get(quantity).reason, reason, quantity)
            self.assertEqual(skips(s.get(Q.TESTED_PRESENTED_PTS_PAIRS)),
                             {SkipReason.MISSING_PTS: 1, SkipReason.MALFORMED_PTS: 1})

    def assert_input_unavailable(self, time_base, sample_rate, expected):
        s = decoded([aac(time_base, sample_rate)], audio_frames([0, 21])).stream(0)
        for quantity in (Q.CONTINUITY_BREAKS, Q.MAX_PRESENTED_END):
            value = s.get(quantity)
            self.assertIs(value.reason, UnknownReason.INPUT_UNAVAILABLE)
            self.assertEqual(value.missing_inputs, tuple((s.stream, q) for q, _ in expected))
        for quantity, reason in expected:
            self.assertIs(s.get(quantity).reason, reason)  # resolved, never copied
        for quantity in self.DIRECT:
            self.assertIsInstance(s.get(quantity), Measured)
        self.assertEqual(s.continuity_examples, ())

    def test_sample_rate_not_reported(self):
        self.assert_input_unavailable('1/1000', None, [(Q.SAMPLE_RATE, UnknownReason.NOT_REPORTED)])

    def test_time_base_malformed(self):
        self.assert_input_unavailable('1/0', '48000', [(Q.TIME_BASE, UnknownReason.MALFORMED)])

    def test_both_inputs_unknown_in_declared_order(self):
        self.assert_input_unavailable('1/0', None, [(Q.SAMPLE_RATE, UnknownReason.NOT_REPORTED),
                                                    (Q.TIME_BASE, UnknownReason.MALFORMED)])


class DecodedInclusionCoverageTests(unittest.TestCase):
    """Criterion 4 (provider part): inclusion per stream, unassigned and not-included frames."""

    def test_inclusion_and_frame_accounting(self):
        metadata = [stream(0), aac(index=1), stream(2, 'subtitle', 'subrip'), stream(3, codec_type=None)]
        lines = frames(frame(0, 0, 33), frame(1, 0, nb_samples=1024), frame(3, 0), frame(7, 0), frame(None, 0),
                       frame('x', 0))
        o = decoded(metadata, lines, ALL)
        self.assertEqual([s.decoded_inclusion for s in o.streams], [
            DecodedInclusion.INCLUDED, DecodedInclusion.INCLUDED, DecodedInclusion.NOT_APPLICABLE,
            DecodedInclusion.UNDETERMINED])
        c = o.decoded_coverage
        self.assertEqual((c.records_encountered, c.records_attributed, c.records_not_included, c.records_unassigned,
                          c.records_without_stream_index, c.records_malformed_stream_index), (6, 2, 1, 1, 1, 1))
        o = decoded(metadata, lines, AUDIO)
        self.assertEqual([s.decoded_inclusion for s in o.streams][:3], [
            DecodedInclusion.EXCLUDED_BY_SELECTION, DecodedInclusion.INCLUDED,
            DecodedInclusion.EXCLUDED_BY_SELECTION])
        self.assertEqual(o.stream(0).decoded, ())
        self.assertEqual(o.decoded_coverage.records_not_included, 2)

    def test_an_included_stream_without_frames_stays_included(self):
        o = decoded([stream(0), aac(index=1)], audio_frames([0], index=1), ALL)
        self.assertIs(o.stream(0).decoded_inclusion, DecodedInclusion.INCLUDED)
        self.assertEqual(o.stream(0).get(Q.FRAME_COUNT).value, 0)

    def test_audio_quantities_exist_only_on_audio_streams(self):
        o = decoded([stream(0), aac(index=1)], [], ALL)
        self.assertEqual(len(o.stream(0).decoded), 9)
        self.assertEqual(len(o.stream(1).decoded), 15)  # PO-2 thirteen plus the slice C drift extrema

    def test_a_decoded_pass_needs_a_decoding_selection(self):
        interpreted = interpret_metadata(metadata_json(aac()), ObservationOperation.new())
        with self.assertRaises(ObservationError):
            DecodedPass(interpreted, DecodeSelection.OFF)


class FrameGrammarTests(unittest.TestCase):
    """Criterion 1: the 3.6 frame grammar through FrameReader and FrameRecord."""

    def test_every_allowed_section_in_its_allowed_parent(self):
        nested = ['[SIDE_DATA]', 'side_data_type=x', '[TIMECODE]', 'value=1', '[/TIMECODE]', '[COMPONENT]',
                  '[PIECE]', 'a=1', '[/PIECE]', '[/COMPONENT]', '[/SIDE_DATA]']
        reader, records = read_records(frame(0, 5, 1, sections=nested) + subtitle('x=1'))
        self.assertTrue(reader.structurally_complete_end)
        self.assertEqual((reader.ignored_lines, reader.subtitle_sections), (4, 1))
        self.assertEqual(records, [FrameRecord(0, 0, False, 5, 5, 1, FieldDefect.MISSING)])

    def test_subtitle_sections_get_no_ordinal_and_later_frames_are_observed(self):
        lines = frame(0, 0, 1) + subtitle() + subtitle() + frame(0, 1, 1)
        reader, records = read_records(lines)
        self.assertEqual([r.ordinal for r in records], [0, 1])
        o = decoded([stream(0)], lines, ALL)
        self.assertEqual((o.decoded_coverage.subtitle_sections, o.stream(0).get(Q.FRAME_COUNT).value), (2, 2))

    def test_owned_key_names_in_nested_sections_are_not_read(self):
        lines = frame(0, 5, 1, sections=['[SIDE_DATA]', 'pts=999999', 'stream_index=3', '[/SIDE_DATA]'])
        reader, records = read_records(lines + subtitle('pts=888888'))
        self.assertEqual((records[0].pts, records[0].stream_index, records[0].rejected), (5, 0, False))
        self.assertEqual(reader.ignored_lines, 3)
        o = decoded([stream(0)], lines, ALL)
        self.assertNotIn('999999', all_text(o))

    def test_unowned_frame_keys_are_ignored(self):
        reader, records = read_records(frame(0, 5, 1, extra=['key_frame=1', 'pkt_dts=4']))
        self.assertEqual((records[0].pts, reader.ignored_lines), (5, 0))

    def test_a_repeated_owned_key_rejects_the_record_and_consumes_its_ordinal(self):
        lines = frame(0, 1, 1, extra=['duration=2']) + frame(0, 2, 1, extra=['stream_index=0']) + frame(0, 3, 1)
        _, records = read_records(lines)
        self.assertEqual([(r.ordinal, r.rejected) for r in records], [(0, True), (1, True), (2, False)])
        self.assertEqual(records[0].duration, FieldDefect.MALFORMED)
        self.assertEqual((records[0].attributable_index, records[1].attributable_index), (0, None))
        self.assertIsNone(records[2].attributable_index)  # a record that was not rejected
        _, (bad_index,) = read_records(frame(-1, 1, 1, extra=['pts=1']))
        self.assertIsNone(bad_index.attributable_index)

    def test_field_constraints(self):
        _, (record,) = read_records(frame(-1, '1.5', -1, nb_samples=0, best_effort='x'))
        self.assertEqual(record, FrameRecord(0, FieldDefect.MALFORMED, False, FieldDefect.MALFORMED,
                                             FieldDefect.MALFORMED, FieldDefect.MALFORMED, FieldDefect.MALFORMED))
        _, (record,) = read_records(frame(0, -7, 0, nb_samples=1))
        self.assertEqual((record.pts, record.duration, record.nb_samples), (-7, 0, 1))

    def test_structural_failures_stop_and_keep_earlier_records(self):
        bad = (['[FOO]'], ['[PIECE]'], ['[FRAME]', '[PIECE]'], ['[FRAME]', '[/SIDE_DATA]'], ['[/FRAME]'],
               ['[SUBTITLE]', '[FRAME]'], ['[SUBTITLE]', '[SIDE_DATA]'], ['[FRAME]', '[FRAME]'],
               ['[FRAME]', 'no separator'], ['stray=1'], ['[FRAME]', 'bad key=1'], ['[frame]'])
        for tail in bad:
            with self.subTest(tail=tail):
                reader, records = read_records(frame(0, 1, 1) + [line.encode() for line in tail] + frame(0, 2, 1))
                self.assertIs(reader.stopped, StopReason.MALFORMED_STRUCTURE)
                self.assertFalse(reader.structurally_complete_end)
                self.assertEqual([r.pts for r in records], [1])
                self.assertEqual(reader.incomplete_record_discarded, tail[0] == '[FRAME]')  # a frame was open

    def test_feeding_after_the_end_is_an_error(self):
        reader, _ = read_records(frame(0, 1, 1))
        with self.assertRaises(ObservationError):
            reader.feed(b'[FRAME]')

    def test_end_of_output_inside_a_subtitle_section(self):
        lines = frame(0, 1, 1) + subtitle() + [b'[SUBTITLE]', b'text=1']
        reader, records = read_records(lines)
        self.assertFalse(reader.structurally_complete_end)
        self.assertIs(reader.stopped, StopReason.NO)
        self.assertEqual((len(records), reader.subtitle_sections, reader.incomplete_record_discarded), (1, 1, False))
        o = decoded([stream(0)], lines, ALL)
        self.assertFalse(o.decoded_execution.completed)
        self.assertEqual(o.stream(0).get(Q.FRAME_COUNT).value, 1)

    def test_end_of_output_inside_a_section_nested_in_a_frame_discards_it(self):
        reader, records = read_records(frame(0, 1, 1) + [b'[FRAME]', b'pts=2', b'[SIDE_DATA]'])
        self.assertEqual((len(records), reader.incomplete_record_discarded), (1, True))

    def test_an_over_long_line_stops_the_pass(self):
        reader = FrameReader(lambda record: None, subtitle_sections_allowed=True)
        reader.feed(b'[FRAME]')
        reader.line_too_long()
        self.assertEqual((reader.stopped, reader.incomplete_record_discarded), (StopReason.LINE_TOO_LONG, True))

    def test_nested_and_subtitle_sections_leave_retained_state_unchanged(self):
        reader = FrameReader(lambda record: None, subtitle_sections_allowed=True)
        for line in (b'[FRAME]', b'stream_index=0', b'pts=1'):
            reader.feed(line)

        def nested(count):
            for n in range(count):
                for line in (b'[SIDE_DATA]', b'[COMPONENT]', b'[PIECE]', b'v=%d' % n, b'[/PIECE]', b'[/COMPONENT]',
                             b'[/SIDE_DATA]'):
                    reader.feed(line)
        nested(10)
        baseline = BoundedStateTests.retained_size(reader)
        nested(100_000)
        self.assertLessEqual(BoundedStateTests.retained_size(reader), baseline + 64)
        reader.feed(b'[/FRAME]')

        def subtitles(count):
            for n in range(count):
                for line in (b'[SUBTITLE]', b't=%d' % n, b'[/SUBTITLE]'):
                    reader.feed(line)
        subtitles(10)
        baseline = BoundedStateTests.retained_size(reader)
        subtitles(100_000)
        self.assertLessEqual(BoundedStateTests.retained_size(reader), baseline + 64)
        self.assertEqual(reader.subtitle_sections, 100_010)


class DecodedPrivacyTests(unittest.TestCase):
    """Criterion 9 (value level): identifying text in any frame-pass line is never retained."""

    def test_identifying_text_is_absent_from_the_shareable_object(self):
        secret = 'jdoe-private-diary'
        lines = (frame(0, 0, nb_samples=1024, extra=[f'title={secret}'],
                       sections=['[SIDE_DATA]', f'side_data_type={secret}', '[/SIDE_DATA]'])
                 + subtitle(f'text={secret}') + frame(0, secret, nb_samples=secret)
                 + frame(0, 21, nb_samples=1024, extra=[f'pts={secret}']))
        o = decoded([aac()], lines, ALL)
        self.assertEqual(o.decoded_coverage.subtitle_sections, 1)
        self.assertNotIn('jdoe', all_text(o))


class DecodedBoundedStateTests(unittest.TestCase):
    """Criterion 10a: the decoded aggregator's retained state is constant over 1,000,000 frames, with breaks,
    untested boundaries and rejected records."""

    def test_retained_state_does_not_grow_with_frames(self):
        interpreted = interpret_metadata(metadata_json(stream(0), aac('1/48000', index=1)),
                                         ObservationOperation.new())
        decoded_pass = DecodedPass(interpreted, ALL)
        cycle = []
        for n in range(1000):
            if n % 2:
                pts = n * 1024 + (n % 7)  # breaks of up to 6 ticks
                cycle += frame(1, pts if n % 5 else 'N/A', nb_samples=1024)  # untested boundaries
            else:
                cycle += frame(0, n, n % 3, best_effort=n + 1)
            if n % 100 == 0:
                cycle += frame(1, n, extra=['pts=1'])  # an attributable rejected record
        feed = decoded_pass.reader.feed
        for line in cycle * 10:
            feed(line)
        baseline = BoundedStateTests.retained_size(decoded_pass)
        for _ in range(990):
            for line in cycle:
                feed(line)
        decoded_pass.reader.end_of_output()
        aggregator = decoded_pass.aggregator
        self.assertEqual((aggregator.attributed, aggregator.malformed), (1_000_000, 10_000))
        self.assertLessEqual(BoundedStateTests.retained_size(decoded_pass), baseline + 512)
        s = decoded_pass.aggregator._streams[1]
        self.assertEqual(len(s.examples), 3)
        self.assertGreater(s.breaks, 3)



class ReviewSubtitleSelectionTests(unittest.TestCase):
    """PO2-I1: under audio_only a [SUBTITLE] section is malformed structure, stopped by the reader."""

    def test_the_reader_stops_on_a_subtitle_section_it_does_not_allow(self):
        reader, records = read_records(frame(0, 1, 1) + subtitle() + frame(0, 2, 1), subtitle_sections_allowed=False)
        self.assertIs(reader.stopped, StopReason.MALFORMED_STRUCTURE)
        self.assertEqual(([r.pts for r in records], reader.subtitle_sections), ([1], 0))
        self.assertFalse(reader.incomplete_record_discarded)

    def test_the_decoded_pass_allows_subtitle_sections_only_under_all(self):
        lines = audio_frames([0, 21]) + subtitle() + audio_frames([43])
        o = decoded([aac()], lines, AUDIO)  # returns: no construction error
        self.assertIs(o.decoded_execution.stopped, StopReason.MALFORMED_STRUCTURE)
        self.assertFalse(o.decoded_execution.completed)
        self.assertEqual((o.decoded_coverage.subtitle_sections, o.stream(0).get(Q.FRAME_COUNT).value), (0, 2))
        o = decoded([aac()], lines, ALL)
        self.assertTrue(o.decoded_execution.completed)
        self.assertEqual((o.decoded_coverage.subtitle_sections, o.stream(0).get(Q.FRAME_COUNT).value), (1, 3))


class CadenceWiringTests(unittest.TestCase):
    """Issue #35 (PO-3): the decoded aggregator forwards attributed video records and attributable rejected
    records to one cadence accumulator per included video stream, and nothing else."""

    def video(self, index=0):
        return stream(index, r_frame_rate='30/1', avg_frame_rate='30/1')

    def test_one_accumulator_per_included_video_stream(self):
        interpreted = interpret_metadata(metadata_json(self.video(), aac(index=1), self.video(2)),
                                         ObservationOperation.new())
        streams = DecodedPass(interpreted, ALL).aggregator._streams
        self.assertEqual([index for index, s in sorted(streams.items()) if s.cadence is not None], [0, 2])
        audio_only = DecodedPass(interpreted, AUDIO).aggregator._streams
        self.assertTrue(all(s.cadence is None for s in audio_only.values()))

    def test_attributed_pts_and_skip_reasons_are_forwarded(self):
        lines = frames(frame(0, 0, 33), frame(0, 'N/A', 33), frame(0, 'x', 33), frame(0, 100, 33),
                       frame(1, 0, nb_samples=1024))
        o = decoded([self.video(), aac(index=1)], lines, ALL)
        video = o.stream(0)
        reasons = dict(video.get(Q.CADENCE_TESTED_STEPS).qualification.skip_reasons)
        self.assertEqual((reasons[SkipReason.MISSING_PTS], reasons[SkipReason.MALFORMED_PTS]), (1, 1))
        self.assertEqual(video.get(Q.COMMON_SPACING_OFFSETS).value, 1)
        self.assertEqual(o.stream(1).grid_tests, ())

    def test_only_attributable_rejected_records_break_adjacency(self):
        cases = [(['pts=50'], 1, 1), (['stream_index=0'], 0, 1)]  # attributable to 0, then unattributable
        for extra, untested, malformed in cases:
            with self.subTest(extra=extra):
                lines = frames(frame(0, 0, 33), frame(0, 33, 33), frame(0, 50, 33, extra=extra), frame(0, 67, 33))
                o = decoded([self.video()], lines, ALL)
                self.assertEqual(o.stream(0).get(Q.CADENCE_UNTESTED_STEPS).value, untested)
                self.assertEqual(o.decoded_coverage.records_malformed, malformed)
        lines = frames(frame(0, 0, 33), frame(1, 5, 33, extra=['pts=5']), frame(0, 33, 33))
        o = decoded([self.video(), self.video(1)], lines, ALL)  # a rejected record of another stream
        self.assertEqual(o.stream(0).get(Q.CADENCE_UNTESTED_STEPS).value, 0)

    def test_records_of_unincluded_streams_never_reach_the_accumulator(self):
        lines = frames(frame(0, 0, 33), frame(7, 10, 33), frame(1, 0, nb_samples=1024), frame(0, 33, 33))
        o = decoded([self.video(), aac(index=1)], lines, ALL)
        self.assertEqual(o.stream(0).get(Q.CADENCE_TESTED_STEPS).value, 1)
        self.assertEqual(o.decoded_coverage.records_unassigned, 1)


if __name__ == '__main__':
    unittest.main()


class DriftExtremaTests(unittest.TestCase):
    """Slice C (issue #44, C-D6a and C-C2): the cumulative continuity drift extrema and their availability."""
    EARLY, LATE = Q.CONTINUITY_MAX_EARLY_DRIFT, Q.CONTINUITY_MAX_LATE_DRIFT

    def extrema(self, pts_values, time_base='1/1000', samples=1024, **options):
        s = decoded([aac(time_base)], audio_frames(pts_values, samples), **options).stream(0)
        return s, s.get(self.EARLY), s.get(self.LATE)

    def assert_measured(self, pts_values, early, late, time_base='1/1000'):
        s, e, l = self.extrema(pts_values, time_base)
        for value, expected in ((e, early), (l, late)):
            self.assertIsInstance(value, Measured)
            self.assertEqual(value.value.value, Fraction(expected))
            self.assertEqual(value.value.time_base, s.time_base)
            self.assertEqual(value.qualification.records_contributing, len(pts_values))
            self.assertEqual(value.qualification.records_skipped, 0)
        return s

    def assert_unknown(self, value_pair, reason):
        for value in value_pair:
            self.assertIsInstance(value, Unknown)
            self.assertIs(value.reason, reason)

    def test_a_single_frame_is_the_zero_baseline(self):
        self.assert_measured([21], 0, 0)

    def test_gapless_on_the_sample_lattice(self):
        self.assert_measured([0, 1024, 2048, 3072], 0, 0, '1/48000')

    def test_millisecond_rounding_stays_within_one_tick(self):
        # 1024 samples at 48 kHz is 64/3 ms; rounded pts 21, 43, 64, 85 drift by 2/3, 1/3, 0.
        self.assert_measured([21, 43, 64, 85], 0, Fraction(2, 3))

    def test_sub_tick_gaps_accumulate_without_breaks(self):
        # The reviewer's stream: 22 ms steps, 2/3 ms gap per boundary, no break, 6 ms late after nine boundaries.
        s = self.assert_measured([22 * k for k in range(10)], 0, 6)
        self.assertEqual(s.get(Q.CONTINUITY_BREAKS).value, 0)

    def test_drift_that_cancels_keeps_its_extreme(self):
        # Six 22 ms steps (+4 ms) then twelve 21 ms steps (-4 ms): zero net drift, 4 ms late at its extreme.
        pts = [22 * k for k in range(7)]
        pts += [pts[-1] + 21 * k for k in range(1, 13)]
        s = self.assert_measured(pts, 0, 4)
        self.assertEqual(s.get(Q.CONTINUITY_BREAKS).value, 0)

    def test_early_drift(self):
        self.assert_measured([21 * k for k in range(7)], 2, 0)  # each 21 ms step is 1/3 ms early

    def test_incomplete_pass_is_failed(self):
        _, e, l = self.extrema([0, 21, 43], exit_status=1)
        self.assert_unknown((e, l), UnknownReason.FAILED)

    def test_no_frames_is_insufficient_records(self):
        _, e, l = self.extrema([])
        self.assert_unknown((e, l), UnknownReason.INSUFFICIENT_RECORDS)

    def test_untested_boundary_is_insufficient_records(self):
        _, e, l = self.extrema([0, 'N/A', 43])
        self.assert_unknown((e, l), UnknownReason.INSUFFICIENT_RECORDS)

    def test_final_frame_without_samples_is_insufficient_records(self):
        lines = frames(frame(0, 0, nb_samples=1024), frame(0, 21, nb_samples=1024), frame(0, 43))
        s = decoded([aac()], lines).stream(0)
        self.assert_unknown((s.get(self.EARLY), s.get(self.LATE)), UnknownReason.INSUFFICIENT_RECORDS)

    def test_missing_inputs_are_input_unavailable_with_references(self):
        s = decoded([aac('1/1000', None)], audio_frames([0, 21])).stream(0)
        for quantity in (self.EARLY, self.LATE):
            value = s.get(quantity)
            self.assertIs(value.reason, UnknownReason.INPUT_UNAVAILABLE)
            self.assertEqual(value.missing_inputs, ((s.stream, Q.SAMPLE_RATE),))

    def test_video_streams_have_no_drift(self):
        o = decoded([stream(0), aac(index=1)], [], ALL)
        quantities = {value.quantity for value in o.stream(0).decoded}
        self.assertFalse(quantities & {self.EARLY, self.LATE})

    def replace_decoded(self, stream_observation, quantity, value):
        decoded_values = tuple(value if v.quantity is quantity else v for v in stream_observation.decoded)
        return dataclasses.replace(stream_observation, decoded=decoded_values)

    def test_construction_rejects_inconsistent_extrema(self):
        s, e, l = self.extrema([0, 21, 43])
        failed = Unknown(self.LATE, UnknownReason.INSUFFICIENT_RECORDS, pass_ref=l.pass_ref)
        with self.assertRaises(ObservationError):  # one measured, one unknown
            self.replace_decoded(s, self.LATE, failed)
        untested, _, _ = self.extrema([0, 'N/A', 43])
        measured = dataclasses.replace(e, qualification=dataclasses.replace(e.qualification))
        with self.assertRaises(ObservationError):  # measured although a boundary is untested
            self.replace_decoded(self.replace_decoded(untested, self.EARLY, measured), self.LATE, measured)
        with self.assertRaises(ObservationError):  # a negative drift is not a length
            RationalTickLength(Fraction(-1, 3), MS)

    def replace_drift(self, stream_observation, early, late):
        """Both extrema replaced in one construction, so only the pair as a whole is checked."""
        pair = {self.EARLY: early, self.LATE: late}
        decoded_values = tuple(pair.get(v.quantity, v) for v in stream_observation.decoded)
        return dataclasses.replace(stream_observation, decoded=decoded_values)

    def own_measured(self, stream_observation, value):
        """Measured extrema of `value` ticks, on the stream's own pass, qualification and time base."""
        basis = stream_observation.get(Q.DECODED_SAMPLE_COUNT)
        return tuple(Measured(q, RationalTickLength(Fraction(value), stream_observation.time_base), basis.pass_ref,
                              basis.qualification) for q in (self.EARLY, self.LATE))

    def test_construction_rejects_measured_drift_of_an_incomplete_pass(self):
        # PR #45 review C-I3 (1): the set, which holds the decoded pass execution, requires failed first.
        o = decoded([aac()], audio_frames([0, 21, 43]), exit_status=1)
        measured = self.replace_drift(o.stream(0), *self.own_measured(o.stream(0), 0))  # the stream accepts it
        with self.assertRaisesRegex(ObservationError, 'failed when the decoded pass did not complete'):
            dataclasses.replace(o, streams=(measured,))

    def test_construction_rejects_unknown_drift_with_complete_evidence(self):
        # PR #45 review C-I3 (2): every input known, every boundary tested, every frame usable: measured only.
        # (input_unavailable cannot be built here: it must name the stream's unknown inputs, and there are none.)
        o = decoded([aac()], audio_frames([0, 21, 43]))
        pass_ref = o.stream(0).get(self.EARLY).pass_ref
        insufficient = (Unknown(q, UnknownReason.INSUFFICIENT_RECORDS, pass_ref=pass_ref) for q in (self.EARLY, self.LATE))
        with self.assertRaisesRegex(ObservationError, 'measured with every input known'):
            self.replace_drift(o.stream(0), *insufficient)
        failed = self.replace_drift(o.stream(0), *(Unknown(q, UnknownReason.FAILED, pass_ref=pass_ref)
                                                   for q in (self.EARLY, self.LATE)))  # the stream defers to the set
        with self.assertRaisesRegex(ObservationError, 'failed although the decoded pass completed'):
            dataclasses.replace(o, streams=(failed,))

    def test_construction_rejects_nonzero_drift_of_a_single_frame(self):
        # PR #45 review C-I3 (3): one frame has no boundary, so both extrema are the zero baseline D_0.
        single, _, _ = self.extrema([21])
        with self.assertRaisesRegex(ObservationError, 'single frame are zero'):
            self.replace_drift(single, *self.own_measured(single, Fraction(1, 3)))
        self.replace_drift(single, *self.own_measured(single, 0))  # the zero baseline itself constructs
