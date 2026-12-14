"""FFprobe interpretation (ffprobe_timing.py, issue #29 PO-1) from synthetic output only: no media, no paths.

Covers acceptance criteria 1 (exact values, availability, accounting, grammar, constraints), 3 (metadata
field contracts), 5 (metadata defects), 9 (value-level privacy) and 10a (bounded aggregator state).
"""
import gc
import json
import sys
import types
import unittest
from fractions import Fraction
from calculogic_medialab import ffprobe_timing, media
from calculogic_medialab.ffprobe_timing import PacketAggregator, interpret_metadata, probe_value
from calculogic_medialab.media_observations import (
    JSON_INTEGER, Inferred, Measured, ObservationError, ObservationOperation, ProviderText, Quantity, Reported,
    SkipReason, StopReason, StreamRef, Ticks, TimeBase, Unknown, UnknownReason)
from observation_support import all_text, metadata_json, observe, packet, packets, stream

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


if __name__ == '__main__':
    unittest.main()
