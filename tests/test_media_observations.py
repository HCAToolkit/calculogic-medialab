"""Provider-neutral observation contracts (media_observations.py, issue #29 PO-1).

Covers acceptance criteria 3 (variants, kinds, invalid constructions, consistency invariants), 4 (supported
comparisons), 6 (result and local-context agreement) and the identity part of 7.
"""
import dataclasses
import unittest
from fractions import Fraction
from calculogic_medialab.identity import EvidenceOutcome, FileLocator, SizeMtimeEvidence, check_evidence
from calculogic_medialab.media_observations import (
    JSON_INTEGER, ContributingRecord, CoordinateRef, CoordinateSystem, InferenceMethod, Inferred,
    LocalObservationContext, Measured, ObservationError, ObservationOperation, ObservationResult,
    PacketPassCoverage, PassExecution, PassKind, PassRef, ProviderText, Qualification, Quantity, QuantityKind,
    Reported, SideDataExample, SkipReason, StopReason, StreamRef, Ticks, TimeBase, Unknown, UnknownReason,
    compare_positions, position_difference, positions_equal)
from observation_support import metadata_json, observe, observation_content, packet, packets, stream


def two_stream_observations(operation=None):
    return observe(
        metadata_json(stream(0), stream(1, 'audio', 'aac', sample_rate='48000', channels=2)),
        packets(packet(0, 0, 0, 33), packet(1, -21, -21, 21), packet(0, 33, 33, 33), packet(1, 0, 0, 21)),
        operation=operation)


class VocabularyTests(unittest.TestCase):
    def test_every_quantity_declares_one_of_the_six_kinds(self):
        self.assertEqual({q.kind for q in Quantity}, set(QuantityKind))
        self.assertEqual(len({q.label for q in Quantity}), len(Quantity))

    def test_deferred_coordinate_systems_are_vocabulary_only(self):
        observations = two_stream_observations()
        systems = set()
        for s in observations.streams:
            for value in s.metadata + s.packets:
                if getattr(value, 'coordinate', None) is not None:
                    systems.add(value.coordinate.system)
        self.assertEqual(systems, {CoordinateSystem.DEMUXED_PACKET})


class ValueTests(unittest.TestCase):
    def test_time_base_is_strictly_positive_and_exact(self):
        self.assertEqual(TimeBase(Fraction(1, 1000)).value, Fraction(1, 1000))
        for bad in (0, -1, Fraction(-1, 2), 0.001, True, '1/1000', None):
            with self.assertRaises(ObservationError, msg=repr(bad)):
                TimeBase(bad)

    def test_ticks_keep_raw_value_and_seconds_raise_without_time_base(self):
        tb = TimeBase(Fraction(1, 1000))
        self.assertEqual(Ticks(-21, tb).seconds, Fraction(-21, 1000))
        unknown = Ticks(336, Unknown(Quantity.TIME_BASE, UnknownReason.MALFORMED))
        self.assertEqual(unknown.value, 336)
        with self.assertRaises(ObservationError):
            unknown.seconds
        for bad in (True, 1.0, Fraction(1, 2), '1'):
            with self.assertRaises(ObservationError, msg=repr(bad)):
                Ticks(bad, tb)
        with self.assertRaises(ObservationError):
            Ticks(1, Fraction(1, 1000))
        with self.assertRaises(ObservationError):  # an Unknown of another quantity is not a time base
            Ticks(1, Unknown(Quantity.START_PTS, UnknownReason.MALFORMED))

    def test_kind_rules_for_values_and_coordinates(self):
        op = ObservationOperation.new()
        ref = PassRef(op, PassKind.METADATA)
        packets_ref = PassRef(op, PassKind.PACKETS)
        q = Qualification(packets_ref, 1, 1, 0)
        coordinate = CoordinateRef(op, CoordinateSystem.DEMUXED_PACKET, StreamRef(op, 0))
        tb = TimeBase(Fraction(1, 1000))
        # Reported: no coordinate exists; raw is ProviderText or JSON_INTEGER.
        Reported(Quantity.START_PTS, Ticks(-21, tb), JSON_INTEGER, 'start_pts', ref)
        Reported(Quantity.START_TIME, Fraction(-21, 1000), ProviderText('-0.021000'), 'start_time', ref)
        with self.assertRaises(ObservationError):
            Reported(Quantity.START_PTS, Ticks(1, tb), '1', 'start_pts', ref)
        bad_values = [
            (Quantity.PACKET_COUNT, -1), (Quantity.PACKET_COUNT, True), (Quantity.PACKET_COUNT, 1.0),
            (Quantity.R_FRAME_RATE, 30.0), (Quantity.R_FRAME_RATE, Fraction(0)), (Quantity.DURATION, Fraction(-1)),
            (Quantity.DURATION_TS, Ticks(-1, tb)), (Quantity.TIME_BASE, Fraction(1, 1000)), (Quantity.CODEC_NAME, ''),
            (Quantity.START_TIME, 0.0), (Quantity.START_PTS, None)]
        for quantity, value in bad_values:
            with self.assertRaises(ObservationError, msg=f'{quantity} {value!r}'):
                Reported(quantity, value, JSON_INTEGER, quantity.label, ref)
        # Measured and inferred positions need a coordinate; nothing else may have one.
        Measured(Quantity.MIN_PTS, Ticks(0, tb), packets_ref, q, coordinate)
        with self.assertRaises(ObservationError):
            Measured(Quantity.MIN_PTS, Ticks(0, tb), packets_ref, q)
        with self.assertRaises(ObservationError):
            Measured(Quantity.PACKET_COUNT, 1, packets_ref, q, coordinate)
        with self.assertRaises(ObservationError):
            Unknown(Quantity.PACKET_COUNT, UnknownReason.FAILED, coordinate)
        with self.assertRaises(ObservationError):  # measured positions are ticks, not provider seconds
            Measured(Quantity.MIN_PTS, Fraction(0), packets_ref, q, coordinate)
        with self.assertRaises(ObservationError):
            Measured(Quantity.MIN_PTS, Ticks(0, tb), packets_ref, Qualification(ref, 1, 1, 0), coordinate)

    def test_enums_reject_plain_strings_and_containers_reject_lists(self):
        op = ObservationOperation.new()
        ref = PassRef(op, PassKind.PACKETS)
        with self.assertRaises(ObservationError):
            Unknown(Quantity.MIN_PTS, 'failed')
        with self.assertRaises(ObservationError):
            Unknown('min_pts', UnknownReason.FAILED)
        with self.assertRaises(ObservationError):
            PassRef(op, 'packets')
        with self.assertRaises(ObservationError):
            Qualification(ref, 2, 1, 1, [(SkipReason.MISSING_PTS, 1)])
        tb = TimeBase(Fraction(1, 1000))
        stream_ref = StreamRef(op, 0)
        record = ContributingRecord(stream_ref, 0, Ticks(0, tb), Ticks(10, tb))
        coordinate = CoordinateRef(op, CoordinateSystem.DEMUXED_PACKET, stream_ref)
        q = Qualification(ref, 1, 1, 0)
        Inferred(Quantity.MAX_OBSERVED_PACKET_END, Ticks(10, tb), InferenceMethod.MAX_PTS_PLUS_DURATION,
                 (record,), q, coordinate)
        with self.assertRaises(ObservationError):
            Inferred(Quantity.MAX_OBSERVED_PACKET_END, Ticks(10, tb), 'max_pts_plus_duration', (record,), q,
                     coordinate)
        with self.assertRaises(ObservationError):
            Inferred(Quantity.MAX_OBSERVED_PACKET_END, Ticks(10, tb), InferenceMethod.MAX_PTS_PLUS_DURATION,
                     [record], q, coordinate)
        with self.assertRaises(ObservationError):  # the value must be that record's pts + duration
            Inferred(Quantity.MAX_OBSERVED_PACKET_END, Ticks(11, tb), InferenceMethod.MAX_PTS_PLUS_DURATION,
                     (record,), q, coordinate)

    def test_qualification_accounting(self):
        ref = PassRef(ObservationOperation.new(), PassKind.PACKETS)
        Qualification(ref, 3, 1, 2, ((SkipReason.MISSING_PTS, 2), (SkipReason.MISSING_DURATION, 1)))
        with self.assertRaises(ObservationError):  # considered != contributing + skipped
            Qualification(ref, 3, 1, 1, ((SkipReason.MISSING_PTS, 1),))
        with self.assertRaises(ObservationError):  # a skipped record without a reason
            Qualification(ref, 3, 1, 2, ((SkipReason.MISSING_PTS, 1),))
        with self.assertRaises(ObservationError):  # a reason counting more than were skipped
            Qualification(ref, 3, 2, 1, ((SkipReason.MISSING_PTS, 2),))
        with self.assertRaises(ObservationError):  # reasons out of order or repeated
            Qualification(ref, 3, 1, 2, ((SkipReason.MISSING_DURATION, 1), (SkipReason.MISSING_PTS, 1)))

    def test_pass_execution_and_coverage_invariants(self):
        op = ObservationOperation.new()
        ref = PassRef(op, PassKind.PACKETS)
        self.assertTrue(PassExecution(ref, True, True, 0, 3, StopReason.NO, True).completed)
        self.assertFalse(PassExecution(ref, True, True, 1, 0, StopReason.NO, True).completed)
        self.assertFalse(PassExecution(ref, True, True, 0, 0, StopReason.LINE_TOO_LONG, False).completed)
        self.assertFalse(PassExecution(ref, True, False, None, 0, StopReason.NO, False).completed)
        for bad in ((True, False, 0, 0, StopReason.NO, False), (True, True, None, 0, StopReason.NO, True),
                    (True, True, 0, 0, StopReason.MALFORMED_STRUCTURE, True), (True, True, True, 0, StopReason.NO, True)):
            with self.assertRaises(ObservationError, msg=repr(bad)):
                PassExecution(ref, *bad)
        PacketPassCoverage(ref, 5, 1, 1, 1, 1, 1, False)
        with self.assertRaises(ObservationError):
            PacketPassCoverage(ref, 5, 1, 1, 1, 1, 0, False)
        with self.assertRaises(ObservationError):
            PacketPassCoverage(PassRef(op, PassKind.METADATA), 0, 0, 0, 0, 0, 0, False)


class ConsistencyInvariantTests(unittest.TestCase):
    """Section 3.2: ownership and the relationships each container checks at construction."""

    def setUp(self):
        self.observations = two_stream_observations()
        self.video = self.observations.streams[0]

    def replace_packet(self, quantity, value):
        packets_ = tuple(value if v.quantity is quantity else v for v in self.video.packets)
        return dataclasses.replace(self.video, packets=packets_)

    def test_coordinate_for_another_stream_is_rejected(self):
        min_pts = self.video.get(Quantity.MIN_PTS)
        other = CoordinateRef(self.video.stream.operation, CoordinateSystem.DEMUXED_PACKET,
                              StreamRef(self.video.stream.operation, 1))
        with self.assertRaisesRegex(ObservationError, 'another stream'):
            self.replace_packet(Quantity.MIN_PTS, dataclasses.replace(min_pts, coordinate=other))

    def test_reference_from_another_operation_is_rejected(self):
        min_pts = self.video.get(Quantity.MIN_PTS)
        foreign = ObservationOperation.new()
        coordinate = CoordinateRef(foreign, CoordinateSystem.DEMUXED_PACKET, StreamRef(foreign, 0))
        # Rejected by the value itself (its coordinate and pass disagree), before any container sees it.
        with self.assertRaisesRegex(ObservationError, 'different operations'):
            dataclasses.replace(min_pts, coordinate=coordinate)
        with self.assertRaises(ObservationError):  # a coordinate's stream must share its operation
            CoordinateRef(self.video.stream.operation, CoordinateSystem.DEMUXED_PACKET, StreamRef(foreign, 0))
        foreign_stream = observe(metadata_json(stream(0)), packets(packet(0, 0, 0, 1))).streams[0]
        with self.assertRaisesRegex(ObservationError, 'another operation'):
            dataclasses.replace(self.observations, streams=(foreign_stream, self.observations.streams[1]))

    def test_pass_kind_mismatch_is_rejected(self):
        count = self.video.get(Quantity.PACKET_COUNT)
        metadata_ref = PassRef(self.video.stream.operation, PassKind.METADATA)
        moved = Measured(Quantity.PACKET_COUNT, count.value, metadata_ref,
                         dataclasses.replace(count.qualification, pass_ref=metadata_ref))
        with self.assertRaisesRegex(ObservationError, 'pass'):
            self.replace_packet(Quantity.PACKET_COUNT, moved)

    def test_contributing_record_from_another_stream_is_rejected(self):
        end = self.video.get(Quantity.MAX_OBSERVED_PACKET_END)
        record = end.inputs[0]
        moved = dataclasses.replace(record, stream=StreamRef(record.stream.operation, 1))
        with self.assertRaisesRegex(ObservationError, 'stream other than its coordinate'):
            dataclasses.replace(end, inputs=(moved,))
        # Moving the coordinate along with the record leaves the value consistent, so the stream rejects it.
        other = dataclasses.replace(end.coordinate, stream=moved.stream)
        with self.assertRaisesRegex(ObservationError, 'another stream'):
            self.replace_packet(Quantity.MAX_OBSERVED_PACKET_END,
                                dataclasses.replace(end, inputs=(moved,), coordinate=other))

    def test_ticks_in_another_time_base_are_rejected(self):
        min_pts = self.video.get(Quantity.MIN_PTS)
        other = dataclasses.replace(min_pts, value=Ticks(0, TimeBase(Fraction(1, 90000))))
        with self.assertRaisesRegex(ObservationError, 'time base'):
            self.replace_packet(Quantity.MIN_PTS, other)

    def test_groups_must_be_complete_ordered_tuples(self):
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.video, packets=self.video.packets[:-1])
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.video, packets=list(self.video.packets))
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.video, packets=tuple(reversed(self.video.packets)))

    def test_side_data_examples_match_their_count(self):
        example = SideDataExample(0, Ticks(0, self.video.time_base), 5)
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.video, skip_samples_examples=(example,))
        with self.assertRaises(ObservationError):  # an unknown example pts must be a packet_pts
            SideDataExample(0, Unknown(Quantity.MIN_PTS, UnknownReason.NOT_REPORTED), 5)

    def test_attributed_records_equal_the_streams_packet_counts(self):
        coverage = self.observations.packet_coverage
        with self.assertRaisesRegex(ObservationError, 'packet counts'):
            dataclasses.replace(self.observations, packet_coverage=dataclasses.replace(
                coverage, records_attributed=coverage.records_attributed - 1,
                records_unassigned=coverage.records_unassigned + 1))


class ReviewReferenceTests(unittest.TestCase):
    """PO1-R2: each owner with enough context rejects contradictory references and variants."""

    def setUp(self):
        self.observations = two_stream_observations()
        self.video = self.observations.streams[0]
        self.op = self.observations.operation
        self.foreign = ObservationOperation.new()

    def replace_values(self, group, quantity, value):
        values = tuple(value if v.quantity is quantity else v for v in getattr(self.video, group))
        return dataclasses.replace(self.video, **{group: values})

    def test_standalone_measured_position_needs_one_operation(self):
        min_pts = self.video.get(Quantity.MIN_PTS)
        foreign_coordinate = CoordinateRef(self.foreign, CoordinateSystem.DEMUXED_PACKET, StreamRef(self.foreign, 0))
        with self.assertRaisesRegex(ObservationError, 'different operations'):
            Measured(Quantity.MIN_PTS, min_pts.value, min_pts.pass_ref, min_pts.qualification, foreign_coordinate)
        # So a contradictory standalone position can never reach the comparison functions.
        foreign_ref = PassRef(self.foreign, PassKind.PACKETS)
        with self.assertRaisesRegex(ObservationError, 'different operations'):
            Measured(Quantity.MIN_PTS, min_pts.value, foreign_ref, dataclasses.replace(
                min_pts.qualification, pass_ref=foreign_ref), min_pts.coordinate)

    def test_standalone_inferred_position_needs_one_operation_and_stream(self):
        end = self.video.get(Quantity.MAX_OBSERVED_PACKET_END)
        foreign_ref = PassRef(self.foreign, PassKind.PACKETS)
        with self.assertRaisesRegex(ObservationError, 'different operations'):
            dataclasses.replace(end, qualification=dataclasses.replace(end.qualification, pass_ref=foreign_ref))
        record = end.inputs[0]
        with self.assertRaisesRegex(ObservationError, 'another operation'):
            dataclasses.replace(end, inputs=(dataclasses.replace(record, stream=StreamRef(self.foreign, 0)),))
        foreign_input = Unknown(Quantity.MIN_PTS, UnknownReason.FAILED, pass_ref=foreign_ref)
        with self.assertRaisesRegex(ObservationError, 'another operation'):
            Inferred(Quantity.MAX_OBSERVED_PACKET_END, end.value, InferenceMethod.MAX_PTS_PLUS_DURATION,
                     (record, foreign_input), end.qualification, end.coordinate)

    def test_unknown_with_coordinate_and_pass_of_different_operations(self):
        coordinate = CoordinateRef(self.op, CoordinateSystem.DEMUXED_PACKET, StreamRef(self.op, 0))
        with self.assertRaisesRegex(ObservationError, 'different operations'):
            Unknown(Quantity.MIN_PTS, UnknownReason.FAILED, coordinate, PassRef(self.foreign, PassKind.PACKETS))

    def test_side_data_example_unknown_pts_carries_no_references(self):
        for unknown in (Unknown(Quantity.PACKET_PTS, UnknownReason.NOT_REPORTED,
                                pass_ref=PassRef(self.foreign, PassKind.PACKETS)),
                        Unknown(Quantity.PACKET_PTS, UnknownReason.NOT_REPORTED, CoordinateRef(
                            self.foreign, CoordinateSystem.DEMUXED_PACKET))):
            with self.assertRaisesRegex(ObservationError, 'no references'):
                SideDataExample(0, unknown, 1)

    def test_format_values_have_no_coordinate(self):
        fmt = self.observations.format
        start = Unknown(Quantity.START_TIME, UnknownReason.NOT_REPORTED,
                        CoordinateRef(self.foreign, CoordinateSystem.DEMUXED_PACKET))
        values = tuple(start if v.quantity is Quantity.START_TIME else v for v in fmt.values)
        with self.assertRaisesRegex(ObservationError, 'no coordinate'):
            dataclasses.replace(fmt, values=values)
        failed = tuple(Unknown(Quantity.NB_STREAMS, UnknownReason.FAILED) if v.quantity is Quantity.NB_STREAMS
                       else v for v in fmt.values)
        with self.assertRaisesRegex(ObservationError, 'cannot be unknown as failed'):
            dataclasses.replace(fmt, values=failed)

    def test_provenance_unknown_tool_version_carries_no_references(self):
        provenance = self.observations.provenance
        for version in (Unknown(Quantity.TOOL_VERSION, UnknownReason.MALFORMED,
                                pass_ref=PassRef(self.foreign, PassKind.METADATA)),
                        Unknown(Quantity.CODEC_NAME, UnknownReason.MALFORMED), ''):
            with self.assertRaises(ObservationError, msg=repr(version)):
                dataclasses.replace(provenance, tool_version=version)
        dataclasses.replace(provenance, tool_version=Unknown(Quantity.TOOL_VERSION, UnknownReason.MALFORMED))

    def test_groups_hold_only_their_variants_and_reasons(self):
        metadata_ref = PassRef(self.op, PassKind.METADATA)
        packets_ref = PassRef(self.op, PassKind.PACKETS)
        count = self.video.get(Quantity.PACKET_COUNT)
        min_pts = self.video.get(Quantity.MIN_PTS)
        rejected = [
            ('metadata', Quantity.CHANNELS, Measured(Quantity.CHANNELS, 2, metadata_ref,
                                                     Qualification(metadata_ref, 0, 0, 0))),
            ('metadata', Quantity.CHANNELS, Unknown(Quantity.CHANNELS, UnknownReason.FAILED, pass_ref=metadata_ref)),
            ('packets', Quantity.PACKET_COUNT, Reported(Quantity.PACKET_COUNT, 2, JSON_INTEGER, 'x', packets_ref)),
            ('packets', Quantity.MIN_PTS, Unknown(Quantity.MIN_PTS, UnknownReason.NOT_REPORTED,
                                                  min_pts.coordinate, packets_ref)),
            ('packets', Quantity.MIN_PTS, Unknown(Quantity.MIN_PTS, UnknownReason.INSUFFICIENT_RECORDS,
                                                  pass_ref=packets_ref)),
            ('packets', Quantity.MIN_PTS, dataclasses.replace(min_pts, coordinate=dataclasses.replace(
                min_pts.coordinate, system=CoordinateSystem.CONTAINER_NATIVE))),
            ('packets', Quantity.PACKET_COUNT, Unknown(Quantity.PACKET_COUNT, UnknownReason.FAILED,
                                                       pass_ref=packets_ref)),  # alone, with measured siblings
            ('packets', Quantity.PACKET_COUNT, dataclasses.replace(count, value=count.value + 1)),
        ]
        for group, quantity, value in rejected:
            with self.subTest(group=group, value=value):
                with self.assertRaises(ObservationError):
                    self.replace_values(group, quantity, value)
        with self.assertRaises(ObservationError):  # a packet position that is not the inferred end
            Inferred(Quantity.MIN_PTS, min_pts.value, InferenceMethod.MAX_PTS_PLUS_DURATION,
                     self.video.get(Quantity.MAX_OBSERVED_PACKET_END).inputs, min_pts.qualification,
                     min_pts.coordinate)

    def test_set_level_availability_follows_the_packet_pass(self):
        o = self.observations
        packets_ref = PassRef(o.operation, PassKind.PACKETS)
        failed = Unknown(Quantity.MIN_PTS, UnknownReason.FAILED, self.video.get(Quantity.MIN_PTS).coordinate,
                         packets_ref)
        with self.assertRaisesRegex(ObservationError, 'failed although the packet pass completed'):
            dataclasses.replace(o, streams=(self.replace_values('packets', Quantity.MIN_PTS, failed),) + o.streams[1:])
        empty = observe(metadata_json(stream(0)), [])  # completed and empty: positions insufficient_records
        with self.assertRaisesRegex(ObservationError, 'insufficient_records although'):
            dataclasses.replace(empty, packet_execution=dataclasses.replace(empty.packet_execution, exit_status=2))
        with self.assertRaisesRegex(ObservationError, 'metadata pass'):
            dataclasses.replace(o, metadata_execution=dataclasses.replace(o.metadata_execution, exit_status=1))
        with self.assertRaisesRegex(ObservationError, 'incomplete record'):
            dataclasses.replace(o, packet_coverage=dataclasses.replace(o.packet_coverage,
                                                                       incomplete_record_discarded=True))


class ZeroCountAvailabilityTests(unittest.TestCase):
    """Issue #31: zero counts need a completed packet pass, enforced at construction of the observation set."""

    def two_streams(self, *records, exit_status=0):
        return observe(metadata_json(stream(0), stream(1, 'audio', 'aac', sample_rate='48000', channels=2)),
                       packets(*records), exit_status=exit_status)

    def test_measured_zero_count_with_an_incomplete_packet_pass_is_rejected(self):
        # Built consistently around the wrong assumption: the empty stream's positions are failed (allowed in
        # an incomplete pass), its counts Measured(0) with matching qualifications, and coverage balanced.
        completed = self.two_streams(packet(0, 0, 0, 33))
        audio = completed.streams[1]
        self.assertEqual(Measured, type(audio.get(Quantity.PACKET_COUNT)))
        self.assertEqual(0, audio.get(Quantity.PACKET_COUNT).value)
        failed = tuple(dataclasses.replace(v, reason=UnknownReason.FAILED)
                       if isinstance(v, Unknown) else v for v in audio.packets)
        audio = dataclasses.replace(audio, packets=failed)
        incomplete = dataclasses.replace(completed.packet_execution, exit_status=2)
        self.assertFalse(incomplete.completed)
        with self.assertRaisesRegex(ObservationError, r'packet_count of 0 needs a completed packet pass'):
            dataclasses.replace(completed, streams=(completed.streams[0], audio), packet_execution=incomplete)

    def test_positive_measured_count_with_an_incomplete_packet_pass_is_accepted(self):
        o = self.two_streams(packet(0, 0, 0, 33), packet(1, -21, -21, 21), exit_status=2)
        self.assertFalse(o.packet_execution.completed)
        for s in o.streams:
            self.assertEqual(Measured, type(s.get(Quantity.PACKET_COUNT)))
            self.assertEqual(1, s.get(Quantity.PACKET_COUNT).value)

    def test_measured_zero_count_with_a_completed_packet_pass_is_accepted(self):
        o = self.two_streams(packet(0, 0, 0, 33))
        self.assertTrue(o.packet_execution.completed)
        count = o.streams[1].get(Quantity.PACKET_COUNT)
        self.assertEqual((Measured, 0), (type(count), count.value))
        self.assertEqual(UnknownReason.INSUFFICIENT_RECORDS, o.streams[1].get(Quantity.MIN_PTS).reason)

    def test_empty_stream_of_an_incomplete_packet_pass_is_failed_throughout(self):
        o = self.two_streams(packet(0, 0, 0, 33), exit_status=2)
        self.assertFalse(o.packet_execution.completed)
        self.assertEqual(Measured, type(o.streams[0].get(Quantity.PACKET_COUNT)))
        for value in o.streams[1].packets:
            self.assertEqual((Unknown, UnknownReason.FAILED), (type(value), value.reason))


class ComparisonTests(unittest.TestCase):
    """Criterion 4: comparisons are defined for measured and inferred positions only."""

    def test_positions_of_different_streams_in_one_operation_compare(self):
        o = two_stream_observations()
        video_min = o.stream(0).get(Quantity.MIN_PTS)
        audio_min = o.stream(1).get(Quantity.MIN_PTS)
        self.assertEqual(position_difference(audio_min, video_min), Fraction(-21, 1000))
        self.assertEqual(compare_positions(audio_min, video_min), -1)
        self.assertFalse(positions_equal(audio_min, video_min))
        end = o.stream(0).get(Quantity.MAX_OBSERVED_PACKET_END)
        self.assertEqual(position_difference(end, video_min), Fraction(66, 1000))

    def test_equal_ticks_of_two_operations_on_the_same_records_do_not_compare(self):
        first, second = two_stream_observations(), two_stream_observations()
        a, b = first.stream(0).get(Quantity.MIN_PTS), second.stream(0).get(Quantity.MIN_PTS)
        self.assertEqual(a.value, b.value)
        with self.assertRaisesRegex(ObservationError, 'different operations'):
            position_difference(a, b)

    def test_other_systems_kinds_tiers_and_unusable_time_bases_raise(self):
        o = two_stream_observations()
        video = o.stream(0)
        min_pts = video.get(Quantity.MIN_PTS)
        decoded = dataclasses.replace(min_pts, coordinate=dataclasses.replace(
            min_pts.coordinate, system=CoordinateSystem.DECODED_PRESENTATION))
        with self.assertRaisesRegex(ObservationError, 'coordinate systems'):
            compare_positions(min_pts, decoded)
        for other in (video.get(Quantity.PACKET_COUNT), video.get(Quantity.TIME_BASE), video.get(Quantity.R_FRAME_RATE),
                      video.get(Quantity.START_PTS), Unknown(Quantity.MIN_PTS, UnknownReason.FAILED)):
            with self.assertRaises(ObservationError, msg=repr(other)):
                position_difference(min_pts, other)
        # A reported position has a usable exact value but no coordinate (checkpoint 5).
        reported = o.stream(1).get(Quantity.START_PTS)
        self.assertIsInstance(reported, Unknown)  # not reported in this synthetic stream
        reported = Reported(Quantity.START_PTS, Ticks(0, video.time_base), JSON_INTEGER, 'start_pts',
                            PassRef(o.operation, PassKind.METADATA))
        self.assertEqual(reported.value.seconds, 0)
        with self.assertRaises(ObservationError):
            positions_equal(reported, min_pts)
        unusable = observe(metadata_json(stream(0, time_base='0/1')), packets(packet(0, 5, 5, 1))).stream(0)
        with self.assertRaisesRegex(ObservationError, 'usable time base'):
            positions_equal(unusable.get(Quantity.MIN_PTS), unusable.get(Quantity.MAX_PTS))


class IdentityTests(unittest.TestCase):
    """Criterion 7, identity part: content is deterministic; ordinary equality stays operation-scoped."""

    def test_equal_content_but_unequal_identity(self):
        first, second = two_stream_observations(), two_stream_observations()
        self.assertEqual(observation_content(first), observation_content(second))
        self.assertNotEqual(first.operation, second.operation)
        self.assertNotEqual(first.streams[0].stream, second.streams[0].stream)
        self.assertNotEqual(first.streams[0].get(Quantity.MIN_PTS), second.streams[0].get(Quantity.MIN_PTS))
        self.assertNotEqual(first, second)
        self.assertEqual(first, first)

    def test_content_helper_is_not_a_public_api(self):
        import calculogic_medialab.media_observations as module
        self.assertFalse([name for name in dir(module) if 'content' in name.lower()])


class ResultTests(unittest.TestCase):
    """Criterion 6 (contract part): the pair constructor and the local context agree with their evidence."""

    def setUp(self):
        self.initial = SizeMtimeEvidence(10, 1)
        self.locator = FileLocator('/fake/source.mkv')

    def local(self, operation, final):
        return LocalObservationContext(operation, self.locator, self.initial, final, check_evidence(self.initial, final))

    def test_result_requires_one_operation_and_one_outcome(self):
        op = ObservationOperation.new()
        shared = observe(metadata_json(stream(0)), [], operation=op, outcome=EvidenceOutcome.MATCH)
        ObservationResult(shared, self.local(op, self.initial))
        with self.assertRaisesRegex(ObservationError, 'different operations'):
            ObservationResult(shared, self.local(ObservationOperation.new(), self.initial))
        with self.assertRaisesRegex(ObservationError, 'evidence outcome'):
            ObservationResult(shared, self.local(op, SizeMtimeEvidence(11, 1)))
        with self.assertRaisesRegex(ObservationError, 'evidence outcome'):
            ObservationResult(shared, self.local(op, None))

    def test_local_context_rejects_a_contradicting_check(self):
        op = ObservationOperation.new()
        with self.assertRaisesRegex(ObservationError, 'contradicts'):
            LocalObservationContext(op, self.locator, self.initial, None, check_evidence(self.initial, self.initial))
        with self.assertRaises(ObservationError):
            LocalObservationContext(op, '/fake/source.mkv', self.initial, None, check_evidence(self.initial, None))


if __name__ == '__main__':
    unittest.main()
