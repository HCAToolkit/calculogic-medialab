"""Provider-neutral observation contracts (media_observations.py, issue #29 PO-1).

Covers acceptance criteria 3 (variants, kinds, invalid constructions, consistency invariants), 4 (supported
comparisons), 6 (result and local-context agreement) and the identity part of 7; for the decoded pass (issue #33,
PO-2), its criteria 3 (contracts), 4 (the inclusion table) and the content part of 7; for presentation cadence
and timestamp grids (issue #35, PO-3), its criteria 3 (contracts at their owners) and 5 (assess_grid).
"""
import dataclasses
import unittest
from fractions import Fraction
from calculogic_medialab.identity import EvidenceOutcome, FileLocator, SizeMtimeEvidence, check_evidence
from calculogic_medialab.media_observations import (
    JSON_INTEGER, MAX_STEP_TABLE_ENTRIES, STEP_POPULATION, ContinuityExample, ContributingAudioFrame, ContributingFrame, ContributingRecord, CoordinateRef,
    CoordinateSystem, DecodedInclusion, DecodeSelection, GridAnchor, GridExample, GridExampleKind,
    GridRateSource, GridTest, InferenceMethod, Inferred, PresentedStepCount, RationalTickLength,
    LocalObservationContext, Measured, ObservationError, ObservationOperation, ObservationResult,
    PacketPassCoverage, PassExecution, PassKind, PassRef, ProviderText, Qualification, Quantity,
    QuantityKind, RationalTicks, Reported, SideDataExample, SkipReason, StopReason, StreamRef, Ticks, TimeBase,
    Unknown, UnknownReason, compare_positions, decoded_inclusion, position_difference, positions_equal)
from calculogic_medialab.presentation_cadence import (
    EvidenceLimit, GridAssessment, GridDeparture, GridPlacement, IndeterminateSequence, assess_grid)
from observation_support import (
    PO3_FIELDS, frame, metadata_json, observe, observe_decoded, observation_content, packet, packets, po2_content,
    stream)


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
            ('packets', Quantity.PACKET_COUNT, Unknown(Quantity.PACKET_COUNT, UnknownReason.FAILED,
                                                       pass_ref=packets_ref)),  # alone, with measured siblings
            ('packets', Quantity.PACKET_COUNT, dataclasses.replace(count, value=count.value + 1)),
        ]
        for group, quantity, value in rejected:
            with self.subTest(group=group, value=value):
                with self.assertRaises(ObservationError):
                    self.replace_values(group, quantity, value)
        with self.assertRaises(ObservationError):  # a packet position relabeled native: rejected at construction
            dataclasses.replace(min_pts, coordinate=dataclasses.replace(
                min_pts.coordinate, system=CoordinateSystem.CONTAINER_NATIVE))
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
        with self.assertRaises(ObservationError):  # a packet position cannot be relabeled decoded (PO2-I2)
            dataclasses.replace(min_pts, coordinate=dataclasses.replace(
                min_pts.coordinate, system=CoordinateSystem.DECODED_PRESENTATION))
        decoded = decoded_observations(operation=o.operation).stream(0).get(Quantity.MIN_PRESENTED_PTS)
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


# --- Decoded pass contracts (issue #33, PO-2) --------------------------------------------------------------------

Q = Quantity
MS = TimeBase(Fraction(1, 1000))


def decoded_observations(selection=DecodeSelection.ALL, audio_pts=(-21, 0, 21, 43, 64), audio_tb='1/1000',
                         sample_rate='48000', extra_streams=(), **options):
    metadata = metadata_json(stream(0), stream(1, 'audio', 'aac', time_base=audio_tb, sample_rate=sample_rate,
                                               channels=2), *extra_streams)
    lines = [line for pts in (0, 33, 67) for line in frame(0, pts, 33)]
    lines += [line for pts in audio_pts for line in frame(1, pts, nb_samples=1024)]
    packet_lines = packets(packet(0, 0, 0, 33), packet(1, -21, -21, 21))
    return observe_decoded(metadata, lines, selection, packet_lines=packet_lines, **options)[0]


def replace_values(observed, *values):
    """The stream with the decoded values of the same quantities replaced."""
    by_quantity = {value.quantity: value for value in values}
    return tuple(by_quantity.get(v.quantity, v) for v in observed.decoded)


def with_stream(o, index, **changes):
    """Rebuild the set with one stream changed; stream construction errors surface here."""
    streams = tuple(dataclasses.replace(s, **changes) if s.stream.index == index else s for s in o.streams)
    return dataclasses.replace(o, streams=streams)


class RationalTicksTests(unittest.TestCase):
    """Criterion 3 (C1): RationalTicks holds an exact Fraction and appears only inside Inferred."""

    def test_integral_and_non_integral_fractions_are_accepted(self):
        self.assertEqual(RationalTicks(Fraction(2048), MS).seconds, Fraction(2048, 1000))
        self.assertEqual(RationalTicks(Fraction(6016, 3), MS).value, Fraction(6016, 3))
        unknown = RationalTicks(Fraction(1, 3), Unknown(Q.TIME_BASE, UnknownReason.MALFORMED))
        self.assertFalse(unknown.usable)
        with self.assertRaises(ObservationError):
            unknown.seconds

    def test_floats_ints_and_bools_are_rejected(self):
        for bad in (2048, 1.5, True, '2048', None):
            with self.assertRaises(ObservationError, msg=repr(bad)):
                RationalTicks(bad, MS)

    def test_rational_ticks_are_rejected_outside_inferred(self):
        o = decoded_observations()
        value = o.stream(1).get(Q.MAX_PRESENTED_PTS)
        with self.assertRaises(ObservationError):
            dataclasses.replace(value, value=RationalTicks(Fraction(64), MS))

    def test_an_audio_end_given_as_ticks_is_rejected(self):
        end = decoded_observations().stream(1).get(Q.MAX_PRESENTED_END)
        self.assertEqual(end.value, RationalTicks(Fraction(256, 3), MS))
        with self.assertRaises(ObservationError):
            dataclasses.replace(end, value=Ticks(85, MS))


class DecodedInferenceTableTests(unittest.TestCase):
    """Criterion 3: the 3.4a table rejects every other combination, and wrong arithmetic for both methods."""

    def setUp(self):
        o = decoded_observations()
        self.packet_end = o.stream(0).get(Q.MAX_OBSERVED_PACKET_END)
        self.video_end = o.stream(0).get(Q.MAX_PRESENTED_END)
        self.audio_end = o.stream(1).get(Q.MAX_PRESENTED_END)
        self.frame, = self.video_end.inputs
        self.audio_frame, self.sample_rate = self.audio_end.inputs

    def rejects(self, target, **changes):
        with self.assertRaises(ObservationError, msg=repr(changes)):
            dataclasses.replace(target, **changes)

    def test_the_rows_as_produced(self):
        self.assertEqual((self.video_end.method, self.video_end.value), (InferenceMethod.MAX_PTS_PLUS_DURATION,
                                                                          Ticks(100, MS)))
        self.assertIsInstance(self.frame, ContributingFrame)
        self.assertIsInstance(self.audio_frame, ContributingAudioFrame)
        self.assertIsInstance(self.sample_rate, Reported)

    def test_evidence_of_the_wrong_kind(self):
        record, = self.packet_end.inputs
        self.rejects(self.video_end, inputs=(record,))
        self.rejects(self.packet_end, inputs=(self.frame,))
        self.rejects(self.video_end, inputs=(self.audio_frame,))
        self.rejects(self.audio_end, inputs=(self.frame, self.sample_rate))
        self.rejects(self.audio_end, inputs=(self.audio_frame,))
        self.rejects(self.audio_end, inputs=(self.sample_rate, self.audio_frame))

    def test_methods_quantities_and_passes(self):
        self.rejects(self.video_end, method=InferenceMethod.MAX_PTS_PLUS_SAMPLES)
        self.rejects(self.audio_end, method=InferenceMethod.MAX_PTS_PLUS_DURATION)
        self.rejects(self.packet_end, method=InferenceMethod.MAX_PTS_PLUS_SAMPLES)
        self.rejects(self.video_end, quantity=Q.MAX_PRESENTED_PTS)
        self.rejects(self.video_end, quantity=Q.MAX_OBSERVED_PACKET_END)
        self.rejects(self.packet_end, quantity=Q.MAX_PRESENTED_END)
        packets_pass = self.packet_end.qualification
        self.rejects(self.video_end, qualification=dataclasses.replace(
            self.video_end.qualification, pass_ref=packets_pass.pass_ref))

    def test_wrong_arithmetic_for_both_methods(self):
        self.rejects(self.video_end, value=Ticks(101, MS))
        self.rejects(self.audio_end, value=RationalTicks(Fraction(256, 3) + 1, MS))
        self.rejects(self.audio_end, inputs=(dataclasses.replace(self.audio_frame, nb_samples=1023),
                                             self.sample_rate))

    def test_audio_end_needs_a_usable_time_base(self):
        unknown = Unknown(Q.TIME_BASE, UnknownReason.MALFORMED)
        frame_ = dataclasses.replace(self.audio_frame, pts=Ticks(64, unknown))
        self.rejects(self.audio_end, value=RationalTicks(Fraction(256, 3), unknown), inputs=(frame_, self.sample_rate))

    def test_evidence_types_check_their_fields(self):
        for changes in ({'ordinal': -1}, {'ordinal': True}, {'pts': 0}, {'duration': Ticks(-1, MS)}):
            with self.assertRaises(ObservationError, msg=repr(changes)):
                dataclasses.replace(self.frame, **changes)
        for changes in ({'nb_samples': 0}, {'nb_samples': True}, {'pts': 64}):
            with self.assertRaises(ObservationError, msg=repr(changes)):
                dataclasses.replace(self.audio_frame, **changes)


class DecodedInclusionTableTests(unittest.TestCase):
    """Criterion 4 (contract part): every row of the 3.1 table, first matching row first."""

    def test_every_row(self):
        operation = ObservationOperation.new()
        ref = PassRef(operation, PassKind.METADATA)

        def codec(text):
            return Reported(Q.CODEC_TYPE, text, ProviderText(text), 'codec_type', ref)
        unknown = Unknown(Q.CODEC_TYPE, UnknownReason.NOT_REPORTED, pass_ref=ref)
        rows = [
            (DecodeSelection.OFF, unknown, DecodedInclusion.NOT_REQUESTED),
            (DecodeSelection.OFF, codec('audio'), DecodedInclusion.NOT_REQUESTED),
            (DecodeSelection.ALL, unknown, DecodedInclusion.UNDETERMINED),
            (DecodeSelection.AUDIO_ONLY, unknown, DecodedInclusion.UNDETERMINED),
            (DecodeSelection.AUDIO_ONLY, codec('video'), DecodedInclusion.EXCLUDED_BY_SELECTION),
            (DecodeSelection.AUDIO_ONLY, codec('subtitle'), DecodedInclusion.EXCLUDED_BY_SELECTION),
            (DecodeSelection.ALL, codec('subtitle'), DecodedInclusion.NOT_APPLICABLE),
            (DecodeSelection.ALL, codec('data'), DecodedInclusion.NOT_APPLICABLE),
            (DecodeSelection.ALL, codec('attachment'), DecodedInclusion.NOT_APPLICABLE),
            (DecodeSelection.ALL, codec('video'), DecodedInclusion.INCLUDED),
            (DecodeSelection.ALL, codec('audio'), DecodedInclusion.INCLUDED),
            (DecodeSelection.AUDIO_ONLY, codec('audio'), DecodedInclusion.INCLUDED),
        ]
        for selection, codec_type, expected in rows:
            self.assertIs(decoded_inclusion(selection, codec_type), expected, (selection, codec_type))
        with self.assertRaises(ObservationError):
            decoded_inclusion('all', codec('audio'))

    def test_an_inclusion_contradicting_the_table_is_rejected(self):
        o = decoded_observations(DecodeSelection.AUDIO_ONLY)
        with self.assertRaisesRegex(ObservationError, 'inclusion contradicts'):
            with_stream(o, 0, decoded_inclusion=DecodedInclusion.NOT_APPLICABLE)
        with self.assertRaisesRegex(ObservationError, 'inclusion contradicts'):
            dataclasses.replace(o, decode_selection=DecodeSelection.ALL)


class DecodedStreamInvariantTests(unittest.TestCase):
    """Criterion 3: each 3.9 stream invariant rejects its violation."""

    def setUp(self):
        self.o = decoded_observations()
        self.video, self.audio = self.o.stream(0), self.o.stream(1)

    def rejects(self, stream_, pattern=None, **changes):
        with self.assertRaisesRegex(ObservationError, pattern or ''):
            dataclasses.replace(stream_, **changes)

    def test_values_of_a_stream_that_is_not_included(self):
        self.rejects(self.audio, 'not included', decoded_inclusion=DecodedInclusion.EXCLUDED_BY_SELECTION)
        with self.assertRaisesRegex(ObservationError, 'inclusion contradicts'):
            with_stream(self.o, 1, decoded=(), continuity_examples=(), decoded_inclusion=DecodedInclusion.NOT_REQUESTED)

    def test_exactly_the_quantities_of_the_codec_type(self):
        self.rejects(self.audio, decoded=self.audio.decoded[:9], continuity_examples=())
        self.rejects(self.video, decoded=self.video.decoded + self.audio.decoded[9:])
        self.rejects(self.video, decoded=self.video.decoded[1:] + self.video.decoded[:1])

    def test_variants_and_reasons(self):
        count = self.audio.get(Q.FRAME_COUNT)
        position = self.audio.get(Q.MIN_PRESENTED_PTS)
        end = self.audio.get(Q.MAX_PRESENTED_END)
        self.rejects(self.audio, 'inferred or unknown', decoded=replace_values(self.audio, Measured(
            Q.MAX_PRESENTED_END, position.value, position.pass_ref, end.qualification, end.coordinate)))
        with self.assertRaises(ObservationError):  # only max_presented_end has an inference row
            Inferred(Q.MIN_PRESENTED_PTS, end.value, end.method, end.inputs, end.qualification, end.coordinate)
        video_position = self.video.get(Q.MIN_PRESENTED_PTS)
        self.rejects(self.video, 'cannot be unknown as not_reported', decoded=replace_values(
            self.video, Unknown(Q.MIN_PRESENTED_PTS, UnknownReason.NOT_REPORTED, video_position.coordinate,
                                video_position.pass_ref)))
        self.rejects(self.video, 'no declared inputs', decoded=replace_values(self.video, Unknown(
            Q.MAX_PRESENTED_END, UnknownReason.INPUT_UNAVAILABLE, self.video.get(Q.MAX_PRESENTED_END).coordinate,
            count.pass_ref, ((self.video.stream, Q.SAMPLE_RATE),))))

    def test_positions_are_on_the_streams_decoded_coordinate(self):
        position = self.audio.get(Q.MIN_PRESENTED_PTS)
        packet = self.audio.get(Q.MIN_PTS)  # a packets-pass value on its own timeline, under a decoded quantity
        relabeled = Measured(Q.MIN_PRESENTED_PTS, packet.value, packet.pass_ref, packet.qualification,
                             packet.coordinate)
        # The value-level pass check (PO2-I2) and the stream's timeline check both reject it; whichever runs first.
        self.rejects(self.audio, None, decoded=replace_values(self.audio, relabeled))
        self.rejects(self.video, 'another stream', decoded=replace_values(
            self.video, dataclasses.replace(self.video.get(Q.MIN_PRESENTED_PTS), coordinate=position.coordinate)))

    def test_qualifications_consider_the_frame_count(self):
        count = self.video.get(Q.TESTED_PRESENTED_PTS_PAIRS)
        q = count.qualification
        self.rejects(self.video, 'other than the frame count', decoded=replace_values(self.video, dataclasses.replace(
            count, qualification=dataclasses.replace(q, records_considered=4, records_skipped=1,
                                                     skip_reasons=((SkipReason.MISSING_PTS, 1),)))))

    def test_direct_counts_are_unknown_only_together_as_failed(self):
        count = self.video.get(Q.FRAME_COUNT)
        failed = Unknown(Q.FRAME_COUNT, UnknownReason.FAILED, pass_ref=count.pass_ref)
        self.rejects(self.video, 'only together', decoded=replace_values(self.video, failed))

    def test_boundary_accounting(self):
        untested = self.audio.get(Q.CONTINUITY_UNTESTED_BOUNDARIES)
        self.rejects(self.audio, 'every boundary', decoded=replace_values(
            self.audio, dataclasses.replace(untested, value=1)))
        breaks = self.audio.get(Q.CONTINUITY_BREAKS)
        q = breaks.qualification
        self.rejects(self.audio, 'contributing frames', decoded=replace_values(self.audio, dataclasses.replace(
            breaks, qualification=dataclasses.replace(q, records_contributing=3, records_skipped=2,
                                                      skip_reasons=((SkipReason.FIRST_FRAME, 2),)))))
        self.rejects(self.audio, 'exceeds', decoded=replace_values(self.audio, dataclasses.replace(breaks, value=5)))
        self.rejects(self.audio, 'measured or input_unavailable', decoded=replace_values(self.audio, Unknown(
            Q.CONTINUITY_BREAKS, UnknownReason.INSUFFICIENT_RECORDS, pass_ref=breaks.pass_ref)))

    def test_the_audio_end_rests_on_the_streams_own_sample_rate(self):
        end = self.audio.get(Q.MAX_PRESENTED_END)
        frame_, rate = end.inputs
        other = dataclasses.replace(rate, value=rate.value * 2)
        value = RationalTicks(Fraction(64) + Fraction(1024 * 1000, 96000), MS)
        self.rejects(self.audio, 'other than its stream', decoded=replace_values(
            self.audio, dataclasses.replace(end, value=value, inputs=(frame_, other))))

    def test_method_follows_the_codec_type(self):
        video_end = self.video.get(Q.MAX_PRESENTED_END)
        audio_end = self.audio.get(Q.MAX_PRESENTED_END)
        audio_frame = audio_end.inputs[0]
        frame_ = ContributingFrame(self.audio.stream, audio_frame.ordinal, audio_frame.pts, Ticks(21, MS))
        self.rejects(self.audio, 'max_pts_plus_samples', decoded=replace_values(self.audio, dataclasses.replace(
            video_end, value=Ticks(85, MS), inputs=(frame_,), coordinate=audio_end.coordinate,
            qualification=audio_end.qualification)))


class DecodedMissingInputTests(unittest.TestCase):
    """Criterion 3: the 3.7 missing_inputs references."""

    def setUp(self):
        self.audio = decoded_observations(sample_rate=None).stream(1)
        self.breaks = self.audio.get(Q.CONTINUITY_BREAKS)
        self.ref = self.audio.stream

    def test_as_produced(self):
        self.assertEqual(self.breaks.missing_inputs, ((self.ref, Q.SAMPLE_RATE),))
        self.assertEqual(self.audio.get(Q.CONTINUITY_TESTED_BOUNDARIES).value, 0)

    def test_value_level_checks(self):
        cases = [
            dict(missing_inputs=()),
            dict(missing_inputs=((self.ref, Q.SAMPLE_RATE), (self.ref, Q.SAMPLE_RATE))),
            dict(missing_inputs=((self.ref, Q.TIME_BASE), (self.ref, Q.SAMPLE_RATE))),
            dict(missing_inputs=((self.ref, Q.CODEC_TYPE),)),
            dict(missing_inputs=[(self.ref, Q.SAMPLE_RATE)]),
            dict(missing_inputs=((StreamRef(ObservationOperation.new(), 1), Q.SAMPLE_RATE),)),
            dict(reason=UnknownReason.FAILED),
            dict(quantity=Q.FRAME_COUNT),
        ]
        for changes in cases:
            with self.assertRaises(ObservationError, msg=repr(changes)):
                dataclasses.replace(self.breaks, **changes)
        with self.assertRaises(ObservationError):
            Unknown(Q.MIN_PRESENTED_PTS, UnknownReason.FAILED, missing_inputs=((self.ref, Q.SAMPLE_RATE),))

    def test_exactly_the_unknown_inputs_of_the_stream(self):
        both = dataclasses.replace(self.breaks, missing_inputs=((self.ref, Q.SAMPLE_RATE), (self.ref, Q.TIME_BASE)))
        other = dataclasses.replace(self.breaks, missing_inputs=((StreamRef(self.ref.operation, 0), Q.SAMPLE_RATE),))
        for value in (both, other):
            with self.assertRaisesRegex(ObservationError, 'exactly the unknown declared inputs'):
                dataclasses.replace(self.audio, decoded=replace_values(self.audio, value))

    def test_no_tested_boundary_without_usable_inputs(self):
        tested = self.audio.get(Q.CONTINUITY_TESTED_BOUNDARIES)
        untested = self.audio.get(Q.CONTINUITY_UNTESTED_BOUNDARIES)
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.audio, decoded=replace_values(
                self.audio, dataclasses.replace(tested, value=1), dataclasses.replace(untested, value=3)))


class EmptyStreamRowTests(unittest.TestCase):
    """Criterion 3 (C5): the whole no-frame availability row holds for an empty included stream."""

    def setUp(self):
        self.audio = decoded_observations(audio_pts=()).stream(1)

    def test_as_produced(self):
        for value in self.audio.decoded:
            if value.quantity.kind is QuantityKind.COUNT:
                self.assertEqual((type(value), value.value), (Measured, 0))
            else:
                self.assertIs(value.reason, UnknownReason.INSUFFICIENT_RECORDS)

    def test_every_no_frame_value_is_enforced(self):
        for value in self.audio.decoded:
            if value.quantity.kind is QuantityKind.COUNT:
                if value.quantity is Q.FRAME_COUNT:
                    continue
                wrong = (Unknown(value.quantity, UnknownReason.INPUT_UNAVAILABLE, pass_ref=value.pass_ref,
                                 missing_inputs=((self.audio.stream, Q.SAMPLE_RATE),))
                         if value.quantity is Q.CONTINUITY_BREAKS else dataclasses.replace(value, value=1))
            else:
                wrong = dataclasses.replace(value, reason=UnknownReason.FAILED)
            with self.assertRaises(ObservationError, msg=value.quantity.label):
                dataclasses.replace(self.audio, decoded=replace_values(self.audio, wrong))

    def test_input_unavailable_never_occurs_on_an_empty_stream(self):
        audio = decoded_observations(audio_pts=(), sample_rate=None).stream(1)
        self.assertEqual(audio.get(Q.CONTINUITY_BREAKS).value, 0)
        self.assertIs(audio.get(Q.MAX_PRESENTED_END).reason, UnknownReason.INSUFFICIENT_RECORDS)


class ContinuityExampleTests(unittest.TestCase):
    """Criterion 3 (C2): each continuity_examples check rejects its violation."""

    def setUp(self):
        self.o = decoded_observations(audio_pts=(0, 1000, 2000, 3000, 4000, 5000), audio_tb='1/48000')
        self.audio = self.o.stream(1)
        self.examples = self.audio.continuity_examples

    def test_as_produced(self):
        self.assertEqual(self.audio.get(Q.CONTINUITY_BREAKS).value, 5)
        # Ordinals count every frame of the pass: the three video frames come first.
        self.assertEqual([(e.ordinal, e.gap) for e in self.examples], [(4, -24), (5, -24), (6, -24)])

    def test_example_fields(self):
        example = self.examples[0]
        for changes in ({'ordinal': -1}, {'ordinal': True}, {'pts': 1000}, {'gap': -24.0}, {'gap': -24},
                        {'gap': Fraction(1, 2)}, {'gap': Fraction(-99, 100)}):
            with self.assertRaises(ObservationError, msg=repr(changes)):
                dataclasses.replace(example, **changes)
        self.assertEqual(dataclasses.replace(example, gap=Fraction(-1)).gap, -1)

    def test_stream_level_checks(self):
        first, second, third = self.examples
        bad = [
            (first, second),                               # fewer than min(3, breaks)
            (first, second, third, third),                 # more than three
            (second, first, third),                        # not in increasing frame order
            (first, first, third),
            (first, second, dataclasses.replace(third, pts=Ticks(3000, MS))),  # another time base
        ]
        for examples in bad:
            with self.assertRaises(ObservationError, msg=repr(examples)):
                dataclasses.replace(self.audio, continuity_examples=examples)
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.o.stream(0), continuity_examples=(first,))
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.audio, continuity_examples=[first, second, third])

    def test_no_examples_when_breaks_are_unknown(self):
        audio = decoded_observations(audio_pts=(0, 1000, 2000), audio_tb='1/48000', sample_rate=None).stream(1)
        self.assertIsInstance(audio.get(Q.CONTINUITY_BREAKS), Unknown)
        example = ContinuityExample(1, Ticks(1000, TimeBase(Fraction(1, 48000))), Fraction(-24))
        with self.assertRaises(ObservationError):
            dataclasses.replace(audio, continuity_examples=(example,))


class DecodedSetInvariantTests(unittest.TestCase):
    """Criterion 3: the 3.9 set invariants, coverage and selection."""

    def setUp(self):
        self.o = decoded_observations()

    def rejects(self, pattern=None, observations=None, **changes):
        with self.assertRaisesRegex(ObservationError, pattern or ''):
            dataclasses.replace(observations or self.o, **changes)

    def test_decoded_records_are_present_exactly_when_decoding(self):
        off = two_stream_observations()
        self.assertEqual((off.decode_selection, off.decoded_execution, off.decoded_coverage),
                         (DecodeSelection.OFF, None, None))
        self.rejects('Without decoding', observations=off, decoded_execution=self.o.decoded_execution)
        self.rejects(None, decoded_execution=None)
        self.rejects(None, decoded_coverage=None)
        self.rejects(None, decoded_execution=self.o.packet_execution)

    def test_provenance_lists_the_decoded_selection_with_its_specifier(self):
        passes = self.o.provenance.passes
        self.assertEqual([p.stream_specifier for p in passes], [None, None, None])
        self.rejects('once', provenance=dataclasses.replace(self.o.provenance, passes=passes[:2]))
        self.rejects('once', provenance=dataclasses.replace(self.o.provenance, passes=passes + passes[2:]))
        self.rejects('stream specifier', provenance=dataclasses.replace(self.o.provenance, passes=passes[:2] + (
            dataclasses.replace(passes[2], stream_specifier='a'),)))
        audio_only = decoded_observations(DecodeSelection.AUDIO_ONLY)
        self.assertEqual(audio_only.provenance.passes[2].stream_specifier, 'a')
        for bad in (1, b'a', ''):
            with self.assertRaises(ObservationError, msg=repr(bad)):
                dataclasses.replace(passes[2], stream_specifier=bad)

    def test_attributed_frames_equal_the_sum_of_frame_counts(self):
        coverage = self.o.decoded_coverage
        self.rejects('sum', decoded_coverage=dataclasses.replace(
            coverage, records_attributed=coverage.records_attributed - 1,
            records_unassigned=coverage.records_unassigned + 1))

    def test_coverage_accounting_and_pass(self):
        coverage = self.o.decoded_coverage
        for changes in ({'records_attributed': 9}, {'subtitle_sections': -1}, {'ignored_lines': True},
                        {'incomplete_record_discarded': 1},
                        {'pass_ref': PassRef(self.o.operation, PassKind.PACKETS)}):
            with self.assertRaises(ObservationError, msg=repr(changes)):
                dataclasses.replace(coverage, **changes)

    def test_a_pass_that_did_not_start_encountered_nothing(self):
        not_started = decoded_observations(audio_pts=(), started=False)
        self.assertFalse(not_started.decoded_execution.started)
        self.rejects('did not start', observations=not_started, decoded_coverage=dataclasses.replace(
            not_started.decoded_coverage, subtitle_sections=1))

    def test_a_complete_end_discards_no_record(self):
        self.rejects('incomplete record', decoded_coverage=dataclasses.replace(
            self.o.decoded_coverage, incomplete_record_discarded=True))

    def test_no_subtitle_sections_under_audio_only(self):
        audio_only = decoded_observations(DecodeSelection.AUDIO_ONLY)
        self.rejects('subtitle', observations=audio_only, decoded_coverage=dataclasses.replace(
            audio_only.decoded_coverage, subtitle_sections=1))

    def test_availability_reasons_match_the_decoded_pass(self):
        o = decoded_observations(audio_pts=('N/A', 'N/A'))  # completed: audio positions insufficient_records
        self.assertIs(o.stream(1).get(Q.MIN_PRESENTED_PTS).reason, UnknownReason.INSUFFICIENT_RECORDS)
        self.rejects('although the decoded pass did not complete', observations=o,
                     decoded_execution=dataclasses.replace(o.decoded_execution, exit_status=1))
        failed = decoded_observations(audio_pts=('N/A', 'N/A'), exit_status=1)
        self.rejects('although the decoded pass completed', observations=failed,
                     decoded_execution=dataclasses.replace(failed.decoded_execution, exit_status=0))

    def test_measured_zero_frame_count_needs_a_completed_pass(self):
        o = decoded_observations(audio_pts=(), exit_status=1)  # the empty audio stream is failed throughout
        self.assertTrue(all(v.reason is UnknownReason.FAILED for v in o.stream(1).decoded))
        complete = decoded_observations(audio_pts=())  # the empty stream's no-frame row of a completed pass
        with self.assertRaisesRegex(ObservationError, 'frame_count of 0 needs a completed decoded pass'):
            dataclasses.replace(complete, decoded_execution=dataclasses.replace(
                complete.decoded_execution, exit_status=1))


class DecodedComparisonTests(unittest.TestCase):
    """Criterion 3 (3.2): decoded positions compare within their system only."""

    def test_decoded_positions_compare_across_streams(self):
        o = decoded_observations()
        video_min, audio_min = o.stream(0).get(Q.MIN_PRESENTED_PTS), o.stream(1).get(Q.MIN_PRESENTED_PTS)
        self.assertEqual(position_difference(audio_min, video_min), Fraction(-21, 1000))

    def test_ticks_and_rational_ticks_compare_within_one_system(self):
        o = decoded_observations()
        audio_end, video_end = o.stream(1).get(Q.MAX_PRESENTED_END), o.stream(0).get(Q.MAX_PRESENTED_END)
        self.assertEqual(position_difference(audio_end, video_end), Fraction(256, 3000) - Fraction(1, 10))
        self.assertEqual(compare_positions(audio_end, video_end), -1)

    def test_a_decoded_position_never_compares_with_a_packet_position(self):
        o = decoded_observations()
        video = o.stream(0)
        decoded_min, packet_min = video.get(Q.MIN_PRESENTED_PTS), video.get(Q.MIN_PTS)
        self.assertEqual(decoded_min.value, packet_min.value)
        with self.assertRaisesRegex(ObservationError, 'coordinate systems'):
            positions_equal(decoded_min, packet_min)


class DecodedContentTests(unittest.TestCase):
    """Criterion 7 (content part): the content helper covers the new schema; identity stays per operation."""

    def test_equal_content_but_unequal_identity(self):
        first, second = decoded_observations(), decoded_observations()
        self.assertNotEqual(first, second)
        self.assertEqual(observation_content(first), observation_content(second))



class ReviewCoordinateConsistencyTests(unittest.TestCase):
    """PO2-I2: a position's coordinate system is its supplying pass's, checked on the value itself, so relabeling
    cannot reach a comparison without any stream observation."""

    def setUp(self):
        self.o = decoded_observations()
        video = self.o.stream(0)
        self.packet_min, self.packet_end = video.get(Q.MIN_PTS), video.get(Q.MAX_OBSERVED_PACKET_END)
        self.decoded_min, self.decoded_end = video.get(Q.MIN_PRESENTED_PTS), video.get(Q.MAX_PRESENTED_END)

    def relabel(self, value, system):
        return dataclasses.replace(value, coordinate=dataclasses.replace(value.coordinate, system=system))

    def test_relabeling_in_either_direction_or_to_native_is_rejected(self):
        cases = [(value, system) for value in (self.packet_min, self.packet_end)
                 for system in (CoordinateSystem.DECODED_PRESENTATION, CoordinateSystem.CONTAINER_NATIVE)]
        cases += [(value, system) for value in (self.decoded_min, self.decoded_end)
                  for system in (CoordinateSystem.DEMUXED_PACKET, CoordinateSystem.CONTAINER_NATIVE)]
        for value, system in cases:
            with self.subTest(quantity=value.quantity.label, system=system.value):
                with self.assertRaisesRegex(ObservationError, 'cannot be on the'):
                    self.relabel(value, system)

    def test_the_reviews_example_cannot_reach_a_comparison(self):
        with self.assertRaises(ObservationError):
            dataclasses.replace(self.decoded_end, coordinate=self.packet_min.coordinate)

    def test_unknown_positions_keep_their_pass_and_system_together(self):
        with self.assertRaises(ObservationError):
            Unknown(Q.MIN_PTS, UnknownReason.FAILED, self.decoded_min.coordinate, self.packet_min.pass_ref)
        with self.assertRaises(ObservationError):  # the metadata pass populates no coordinate system
            Unknown(Q.MIN_PTS, UnknownReason.FAILED, self.packet_min.coordinate,
                    PassRef(self.o.operation, PassKind.METADATA))
        Unknown(Q.MIN_PTS, UnknownReason.FAILED, self.packet_min.coordinate, self.packet_min.pass_ref)

    def test_valid_comparisons_are_unchanged(self):
        self.assertEqual(position_difference(self.packet_end, self.packet_min), Fraction(33, 1000))
        self.assertEqual(position_difference(self.decoded_end, self.decoded_min), Fraction(1, 10))
        with self.assertRaisesRegex(ObservationError, 'coordinate systems'):
            positions_equal(self.packet_min, self.decoded_min)


class ReviewConstructionInvariantTests(unittest.TestCase):
    """PO2-I3: continuity availability against the retained qualification, and bounded stream specifiers."""

    def breaks_like(self, audio, value):
        tested = audio.get(Q.CONTINUITY_TESTED_BOUNDARIES)
        return Measured(Q.CONTINUITY_BREAKS, value, tested.pass_ref, tested.qualification)

    def test_measured_breaks_contradicting_boundary_inputs_unavailable(self):
        audio = decoded_observations(sample_rate=None).stream(1)
        tested = audio.get(Q.CONTINUITY_TESTED_BOUNDARIES)
        self.assertIn((SkipReason.BOUNDARY_INPUTS_UNAVAILABLE, 4), tested.qualification.skip_reasons)
        with self.assertRaisesRegex(ObservationError, 'eligible boundary was left untested'):
            dataclasses.replace(audio, decoded=replace_values(audio, self.breaks_like(audio, 0)))

    def test_input_unavailable_breaks_need_an_eligible_untested_boundary(self):
        o = decoded_observations(sample_rate=None)
        lines_without_samples = observe_decoded(
            metadata_json(stream(0), stream(1, 'audio', 'aac', sample_rate=None, channels=2)),
            [line for pts in (0, 21) for line in frame(1, pts)], DecodeSelection.ALL)[0]
        audio = lines_without_samples.stream(1)
        self.assertEqual(audio.get(Q.CONTINUITY_BREAKS).value, 0)
        unavailable = o.stream(1).get(Q.CONTINUITY_BREAKS)
        with self.assertRaisesRegex(ObservationError, 'only when an eligible boundary'):
            dataclasses.replace(audio, decoded=replace_values(audio, dataclasses.replace(
                unavailable, pass_ref=audio.get(Q.CONTINUITY_BREAKS).pass_ref,
                missing_inputs=((audio.stream, Q.SAMPLE_RATE),))))

    def test_boundary_inputs_unavailable_needs_an_unknown_input(self):
        audio = decoded_observations().stream(1)
        tested = audio.get(Q.CONTINUITY_TESTED_BOUNDARIES)
        q = tested.qualification
        claimed = dataclasses.replace(q, skip_reasons=q.skip_reasons + ((SkipReason.BOUNDARY_INPUTS_UNAVAILABLE, 1),))
        with self.assertRaisesRegex(ObservationError, 'needs an unknown'):
            dataclasses.replace(audio, decoded=replace_values(audio, dataclasses.replace(
                tested, qualification=claimed)))

    def test_stream_specifiers_are_bounded_per_pass(self):
        metadata, packets_, decoded_ = decoded_observations(DecodeSelection.AUDIO_ONLY).provenance.passes
        self.assertEqual([p.stream_specifier for p in (metadata, packets_, decoded_)], [None, None, 'a'])
        for selection, specifier in ((metadata, 'a'), (packets_, 'a'), (decoded_, 'v'), (decoded_, 'a:0')):
            with self.subTest(kind=selection.kind.value, specifier=specifier):
                with self.assertRaises(ObservationError):
                    dataclasses.replace(selection, stream_specifier=specifier)
        self.assertIsNone(dataclasses.replace(decoded_, stream_specifier=None).stream_specifier)


class ReviewProjectionTests(unittest.TestCase):
    """PO2-I4: po1_content accepts only the PO-1 contract classes with their PO-1 and named PO-2 fields."""

    def test_unknown_dataclasses_and_fields_cannot_enter_the_projection(self):
        from observation_support import po1_content
        o = two_stream_observations()
        po1_content(o)
        foreign = dataclasses.make_dataclass('Ticks', [('value', int), ('time_base', object)])
        with self.assertRaisesRegex(TypeError, 'Unexpected dataclass'):
            po1_content((foreign(1, None),))
        widened = dataclasses.make_dataclass('Ticks', [('value', int), ('time_base', object), ('extra', int)])
        widened.__module__ = 'calculogic_medialab.media_observations'
        with self.assertRaisesRegex(TypeError, 'Unexpected fields on Ticks'):
            po1_content((widened(1, None, 2),))
        end = decoded_observations().stream(1).get(Q.MAX_PRESENTED_END)
        with self.assertRaisesRegex(TypeError, 'Unexpected dataclass'):  # a PO-2 class is not PO-1 content
            po1_content((end.value,))
        with self.assertRaisesRegex(TypeError, 'Unexpected dataclass'):
            po1_content(end.inputs)


# --- Presentation cadence and timestamp grids (issue #35, PO-3) ------------------------------------------------

BASE_PTS = (0, 33, 67, 100, 200, 205, 233)  # points 0, 1, 2, 3, 6, 6, 7 at 30 fps: a skip, an off-point, a repeat


def cadence_observations(pts=BASE_PTS, r='30/1', avg='30/1', tb='1/1000', streams=1, **options):
    metadata = metadata_json(*(stream(i, time_base=tb, r_frame_rate=r, avg_frame_rate=avg) for i in range(streams)))
    lines = [line for i in range(streams) for p in pts for line in frame(i, p, 33)]
    return observe_decoded(metadata, lines, DecodeSelection.ALL, **options)[0]


def replace_in(values, *replacements):
    by_quantity = {value.quantity: value for value in replacements}
    return tuple(by_quantity.get(v.quantity, v) for v in values)


def with_grid(s, index=0, **changes):
    grids = list(s.grid_tests)
    grids[index] = dataclasses.replace(grids[index], **changes)
    return dataclasses.replace(s, grid_tests=tuple(grids))


def set_value(group, quantity, new):
    """The group with one measured value's value changed (its own construction checks run)."""
    return replace_in(group, dataclasses.replace(next(v for v in group if v.quantity is quantity), value=new))


class PresentationValueTypeTests(unittest.TestCase):
    """Criterion 3: the new value types reject floats, bool, wrong types and out-of-range values."""

    def test_rational_tick_length(self):
        length = RationalTickLength(Fraction(1, 3), MS)
        self.assertEqual(length.seconds, Fraction(1, 3000))
        for bad in (1, 0.5, True, Fraction(-1, 3), '1/3'):
            with self.assertRaises(ObservationError, msg=repr(bad)):
                RationalTickLength(bad, MS)
        for bad in (None, Unknown(Q.TIME_BASE, UnknownReason.MALFORMED), Fraction(1, 1000)):
            with self.assertRaises(ObservationError):
                RationalTickLength(Fraction(1, 3), bad)

    def test_only_the_maximum_residual_is_a_rational_tick_length(self):
        q = Qualification(PassRef(ObservationOperation.new(), PassKind.DECODED), 1, 1, 0)
        Measured(Q.GRID_MAX_ABS_RESIDUAL, RationalTickLength(Fraction(0), MS), q.pass_ref, q)
        for quantity, bad in ((Q.GRID_MAX_ABS_RESIDUAL, Ticks(1, MS)), (Q.GRID_MAX_ABS_RESIDUAL, Fraction(1)),
                              (Q.COMMON_TIMESTAMP_SPACING, RationalTickLength(Fraction(1), MS)),
                              (Q.MAX_DTS, RationalTickLength(Fraction(1), MS))):
            with self.assertRaises(ObservationError, msg=quantity.label):
                Measured(quantity, bad, q.pass_ref, q)

    def test_presented_step_count(self):
        self.assertEqual(PresentedStepCount(-5, 1).step, -5)
        for step, steps in ((True, 1), (1.0, 1), (1, 0), (1, True), (1, 1.0), ('1', 1)):
            with self.assertRaises(ObservationError, msg=repr((step, steps))):
                PresentedStepCount(step, steps)

    def test_grid_example(self):
        good = dict(kind=GridExampleKind.SKIP, ordinal=3, pts=Ticks(100, MS), point=3, residual=Fraction(0),
                    skipped_points=2)
        GridExample(**good)
        for change in (dict(kind='skip'), dict(ordinal=-1), dict(ordinal=True), dict(pts=100), dict(point=1.0),
                       dict(point=True), dict(residual=0), dict(residual=0.5), dict(skipped_points=0),
                       dict(kind=GridExampleKind.BACKWARD), dict(kind=GridExampleKind.OFF_POINT, skipped_points=0)):
            with self.assertRaises(ObservationError, msg=repr(change)):
                GridExample(**{**good, **change})
        GridExample(**{**good, 'kind': GridExampleKind.OFF_POINT, 'skipped_points': 0, 'residual': Fraction(-1)})


class GridTestLocalTests(unittest.TestCase):
    """Criterion 3: GridTest is constructible alone with its local checks."""

    def setUp(self):
        self.s = cadence_observations().stream(0)
        self.g = self.s.grid_tests[0]

    def rejects(self, pattern=None, **changes):
        with self.assertRaisesRegex(ObservationError, pattern or ''):
            dataclasses.replace(self.g, **changes)

    def test_as_produced_and_alone(self):
        self.assertEqual(self.g.sources, (GridRateSource.R_FRAME_RATE, GridRateSource.AVG_FRAME_RATE))
        self.assertIs(self.g.anchor, GridAnchor.FIRST_PRESENTED_PTS)
        self.assertEqual([e.kind for e in self.g.examples], [GridExampleKind.SKIP, GridExampleKind.OFF_POINT,
                                                             GridExampleKind.REPEATED_POINT])
        self.assertEqual(GridTest(self.g.sources, self.g.anchor, self.g.values, self.g.examples), self.g)

    def test_sources_and_anchor(self):
        r, avg = GridRateSource
        for sources in ((), (avg, r), (r, r), [r], ('r_frame_rate',)):
            self.rejects(None, sources=sources)
        self.rejects('anchor', anchor='first_presented_pts')

    def test_group_variants_and_inputs(self):
        self.rejects('canonical order', values=self.g.values[1:] + self.g.values[:1])
        exact = self.g.get(Q.GRID_EXACT_FRAMES)
        self.rejects('cannot be unknown as not_reported', values=replace_in(self.g.values, Unknown(
            Q.GRID_EXACT_FRAMES, UnknownReason.NOT_REPORTED, pass_ref=exact.pass_ref)))
        with self.assertRaises(ObservationError):  # a grid quantity does not declare sample_rate
            Unknown(Q.GRID_EXACT_FRAMES, UnknownReason.INPUT_UNAVAILABLE, pass_ref=exact.pass_ref,
                    missing_inputs=((self.s.stream, Q.SAMPLE_RATE),))
        r_only = dataclasses.replace(self.g, sources=(GridRateSource.R_FRAME_RATE,))
        with self.assertRaisesRegex(ObservationError, 'not one of its sources'):
            dataclasses.replace(r_only, values=replace_in(r_only.values, Unknown(
                Q.GRID_EXACT_FRAMES, UnknownReason.INPUT_UNAVAILABLE, pass_ref=exact.pass_ref,
                missing_inputs=((self.s.stream, Q.AVG_FRAME_RATE),))))

    def test_count_relations(self):
        self.rejects('Skipped grid points', values=set_value(self.g.values, Q.GRID_SKIPPED_POINTS, 0))
        self.rejects('maximum residual', values=set_value(self.g.values, Q.GRID_MAX_ABS_RESIDUAL,
                                                          RationalTickLength(Fraction(0), MS)))
        self.rejects('below one tick', values=set_value(self.g.values, Q.GRID_MAX_ABS_RESIDUAL,
                                                        RationalTickLength(Fraction(1, 2), MS)))

    def test_examples(self):
        skip, off, repeated = self.g.examples
        self.rejects('ordered', examples=(off, skip, repeated))
        self.rejects('ordered', examples=(skip, skip, off, repeated))
        self.rejects('first 1 skip', examples=(off, repeated))
        self.rejects('GridExample', examples=(skip, off, repeated, 'x'))
        big = dataclasses.replace(off, residual=Fraction(-6))
        self.rejects('exceeds the maximum', examples=(skip, big, repeated))
        failed = tuple(Unknown(v.quantity, UnknownReason.FAILED, pass_ref=v.pass_ref) for v in self.g.values)
        self.rejects(None, values=failed)


class CadenceStreamInvariantTests(unittest.TestCase):
    """Criterion 3: each 3.11 stream invariant rejects its violation, and a valid GridTest that disagrees with the
    stream's rates, anchor, time base, cadence or qualifications is rejected."""

    def setUp(self):
        self.o = cadence_observations()
        self.s = self.o.stream(0)
        self.g = self.s.grid_tests[0]

    def rejects(self, pattern=None, stream_=None, **changes):
        with self.assertRaisesRegex(ObservationError, pattern or ''):
            dataclasses.replace(stream_ or self.s, **changes)

    def test_shape(self):
        mixed = decoded_observations()  # video 0 and audio 1 of one operation
        self.rejects('Only an included video', stream_=mixed.stream(1), cadence=mixed.stream(0).cadence)
        self.rejects('canonical order', cadence=self.s.cadence[:-1])
        self.rejects('one or two grid tests', grid_tests=())
        self.rejects('one or two grid tests', grid_tests=(self.g,) * 3)
        self.rejects('PresentedStepCount', presented_steps=((33, 1),))
        off = decoded_observations(DecodeSelection.AUDIO_ONLY).stream(0)
        self.assertEqual((off.cadence, off.presented_steps, off.grid_tests), ((), (), ()))
        self.rejects('Only an included video', stream_=mixed.stream(1), grid_tests=mixed.stream(0).grid_tests)

    def test_source_partition_and_sharing(self):
        r, avg = GridRateSource
        split = (dataclasses.replace(self.g, sources=(r,)), dataclasses.replace(self.g, sources=(avg,)))
        self.rejects('exactly when both are reported and equal', grid_tests=split)
        self.rejects('partition', grid_tests=(split[0],))
        self.rejects('partition', grid_tests=(split[1], split[0]))
        different = cadence_observations(r='60/1').stream(0)
        merged = dataclasses.replace(different.grid_tests[1], sources=(r, avg))
        with self.assertRaises(ObservationError):
            dataclasses.replace(different, grid_tests=(merged,))

    def test_cadence_identities(self):
        c = self.s.cadence
        self.rejects('every step between', cadence=set_value(c, Q.CADENCE_UNTESTED_STEPS, 1))
        self.rejects('exceed the tested', cadence=set_value(c, Q.CADENCE_NON_INCREASING_STEPS, 7))
        self.rejects('account for every tested step', cadence=set_value(c, Q.CADENCE_STEPS_OUTSIDE_TABLE, 1))
        table = self.s.presented_steps
        self.rejects('increasing step order', presented_steps=table[::-1])
        self.rejects('account for every tested step', presented_steps=table[1:])
        self.rejects('exceeds the largest', cadence=set_value(c, Q.MIN_INCREASING_PRESENTED_STEP, Ticks(101, MS)))
        self.rejects('outside the increasing', cadence=set_value(c, Q.MAX_INCREASING_PRESENTED_STEP, Ticks(99, MS)))
        self.rejects('positive number of Ticks', cadence=set_value(c, Q.COMMON_TIMESTAMP_SPACING, Ticks(0, MS)))
        self.rejects('not a multiple', cadence=set_value(c, Q.COMMON_TIMESTAMP_SPACING, Ticks(5, MS)))
        self.rejects('exceed the usable', cadence=set_value(c, Q.COMMON_SPACING_OFFSETS, 7))
        self.rejects('Distinct spacing', cadence=set_value(c, Q.COMMON_SPACING_DISTINCT_OFFSETS, 0))
        self.rejects('Distinct spacing', cadence=set_value(c, Q.COMMON_SPACING_DISTINCT_OFFSETS, 3))

    def test_availability(self):
        c = self.s.cadence
        spacing = self.s.get(Q.COMMON_TIMESTAMP_SPACING)
        self.rejects('measured', cadence=replace_in(c, Unknown(
            Q.CADENCE_TESTED_STEPS, UnknownReason.INSUFFICIENT_RECORDS, pass_ref=spacing.pass_ref)))
        self.rejects('measured exactly when', cadence=replace_in(c, Unknown(
            Q.COMMON_TIMESTAMP_SPACING, UnknownReason.INSUFFICIENT_RECORDS, pass_ref=spacing.pass_ref)))
        with self.assertRaisesRegex(ObservationError, 'no declared inputs'):  # cadence declares no inputs
            Unknown(Q.MIN_INCREASING_PRESENTED_STEP, UnknownReason.INPUT_UNAVAILABLE, pass_ref=spacing.pass_ref,
                    missing_inputs=((self.s.stream, Q.TIME_BASE),))
        plain = cadence_observations((0, 33, 67)).stream(0)  # no examples, so the grid test is locally valid
        g = plain.grid_tests[0]
        residual = g.get(Q.GRID_MAX_ABS_RESIDUAL)
        for reason, missing in ((UnknownReason.INSUFFICIENT_RECORDS, ()),
                                (UnknownReason.INPUT_UNAVAILABLE, ((plain.stream, Q.TIME_BASE),))):
            unknown = Unknown(Q.GRID_MAX_ABS_RESIDUAL, reason, pass_ref=residual.pass_ref, missing_inputs=missing)
            with self.assertRaises(ObservationError):
                with_grid(plain, 0, values=replace_in(g.values, unknown))

    def test_missing_inputs_are_exact(self):
        s = cadence_observations(r=None).stream(0)
        g = s.grid_tests[0]
        exact = g.get(Q.GRID_EXACT_FRAMES)
        self.assertEqual(exact.missing_inputs, ((s.stream, Q.R_FRAME_RATE),))
        wrong = dataclasses.replace(exact, missing_inputs=((s.stream, Q.TIME_BASE),))
        with self.assertRaisesRegex(ObservationError, 'exactly the unknown inputs'):
            with_grid(s, 0, values=replace_in(g.values, wrong))

    def test_grid_identities(self):
        values = self.g.values
        for quantity, new, pattern in (
                (Q.GRID_EXACT_FRAMES, 4, 'usable pts'),
                (Q.GRID_REGULAR_STEPS, 5, 'every tested step')):
            with self.subTest(quantity=quantity.label):
                with self.assertRaisesRegex(ObservationError, pattern):
                    with_grid(self.s, 0, values=set_value(values, quantity, new))
        backward = cadence_observations((0, 33, 0, 33)).stream(0)
        g = backward.grid_tests[0]
        self.assertEqual(g.get(Q.GRID_BACKWARD_STEPS).value, 1)
        with self.assertRaisesRegex(ObservationError, 'non-increasing'):
            dataclasses.replace(backward, cadence=set_value(backward.cadence, Q.CADENCE_NON_INCREASING_STEPS, 0),
                                presented_steps=tuple(PresentedStepCount(e.step, e.steps) for e in
                                                      backward.presented_steps))

    def test_residual_bound_and_time_base(self):
        s = cadence_observations((0, 16, 32), tb='1/1000', r='100/1', avg='100/1').stream(0)  # period 10
        g = s.grid_tests[0]
        self.assertEqual(g.get(Q.GRID_MAX_ABS_RESIDUAL).value.value, 4)
        too_far = set_value(g.values, Q.GRID_MAX_ABS_RESIDUAL, RationalTickLength(Fraction(6), MS))
        with self.assertRaisesRegex(ObservationError, 'half a grid period'):
            with_grid(s, 0, values=too_far)
        other = set_value(self.g.values, Q.GRID_MAX_ABS_RESIDUAL, RationalTickLength(Fraction(5), TimeBase(
            Fraction(1, 90000))))
        with self.assertRaisesRegex(ObservationError, 'time base'):
            with_grid(self.s, 0, values=other)

    def test_example_arithmetic(self):
        skip, off, repeated = self.g.examples
        moved = dataclasses.replace(skip, point=7)
        with self.assertRaisesRegex(ObservationError, 'does not follow'):
            with_grid(self.s, 0, examples=(moved, off, repeated))
        foreign = dataclasses.replace(off, pts=Ticks(205, TimeBase(Fraction(1, 90000))))
        with self.assertRaisesRegex(ObservationError, 'time base'):
            with_grid(self.s, 0, examples=(skip, foreign, repeated))
        rate_changed = cadence_observations(r='60/1', avg='60/1').stream(0)  # same pts, another period
        with self.assertRaises(ObservationError):
            dataclasses.replace(rate_changed, grid_tests=self.s.grid_tests)

    def test_one_qualification_per_population(self):
        count = self.g.get(Q.GRID_EXACT_FRAMES)
        q = count.qualification
        skewed = dataclasses.replace(q, records_contributing=q.records_contributing - 1,
                                     records_skipped=q.records_skipped + 1, skip_reasons=((SkipReason.MISSING_PTS, 1),))
        with self.assertRaisesRegex(ObservationError, 'usable pts'):
            with_grid(self.s, 0, values=replace_in(self.g.values, dataclasses.replace(count, qualification=skewed)))
        steps = self.g.get(Q.GRID_REGULAR_STEPS)
        sq = steps.qualification
        other = dataclasses.replace(sq, skip_reasons=((SkipReason.MISSING_PTS, 1),))
        with self.assertRaisesRegex(ObservationError, 'step qualification'):
            with_grid(self.s, 0, values=replace_in(self.g.values, dataclasses.replace(steps, qualification=other)))

    def test_frame_population_reads_po2_in_its_three_available_cases(self):
        cases = [cadence_observations().stream(0), cadence_observations(('N/A', 'N/A')).stream(0),
                 cadence_observations(()).stream(0)]
        for s in cases:
            reference = s.get(Q.TESTED_PRESENTED_PTS_PAIRS).qualification
            for v in s.cadence + s.grid_tests[0].values:
                if isinstance(v, Measured) and v.quantity in (Q.COMMON_SPACING_OFFSETS, Q.GRID_EXACT_FRAMES):
                    self.assertEqual(v.qualification, reference)
        failed = cadence_observations((), exit_status=1).stream(0)
        self.assertTrue(all(isinstance(v, Unknown) for v in failed.cadence))
        self.assertIsInstance(failed.get(Q.TESTED_PRESENTED_PTS_PAIRS), Unknown)

    def test_set_level_availability(self):
        o = cadence_observations((0,), exit_status=1)
        s = o.stream(0)
        failed = s.get(Q.MIN_INCREASING_PRESENTED_STEP)
        self.assertIs(failed.reason, UnknownReason.FAILED)
        insufficient = dataclasses.replace(failed, reason=UnknownReason.INSUFFICIENT_RECORDS)
        with self.assertRaisesRegex(ObservationError, 'insufficient_records although the decoded pass did not'):
            with_stream(o, 0, cadence=replace_in(s.cadence, insufficient))


class AssessGridTests(unittest.TestCase):
    """Criterion 5: placement rows, sequence, evidence limits, membership and the absence of a verdict."""

    def assess(self, o, index=0, grid=0):
        return assess_grid(o, index, o.stream(index).grid_tests[grid])

    def test_placement_rows(self):
        cases = [
            (dict(pts=(0, 33, 67)), GridPlacement.WITHIN_ONE_TICK),
            (dict(pts=(0, 50, 100), r='20/1', avg='20/1'), GridPlacement.EXACT),
            (dict(pts=(0, 50, 104), r='20/1', avg='20/1'), GridPlacement.OUTSIDE_TOLERANCE),
            (dict(pts=(0, 512, 1088, 1600), tb='1/16000'), GridPlacement.COMPATIBLE_WITH_COMMON_SPACING),
            (dict(pts=(0, 1, 2), tb='1/40', r='60/1', avg='60/1'), GridPlacement.INDETERMINATE),
            (dict(pts=(0,)), GridPlacement.INDETERMINATE),
            (dict(pts=(0, 33), tb=None), GridPlacement.INDETERMINATE),
        ]
        for options, placement in cases:
            with self.subTest(**{k: str(v) for k, v in options.items()}):
                self.assertEqual(self.assess(cadence_observations(**options)).placement, placement)

    def test_good_placement_disrupted_sequence_and_limits_at_once(self):
        lines = [line for p in (0, 33, 67) for line in frame(0, p, 33)] + frame(0, 90, 33, extra=['pts=90']) \
            + [line for p in (100, 133, 233, 'N/A', 300) for line in frame(0, p, 33)]
        o = observe_decoded(metadata_json(stream(0, r_frame_rate='30/1', avg_frame_rate='30/1')), lines,
                            DecodeSelection.ALL, exit_status=1)[0]
        a = self.assess(o)
        self.assertEqual(a.placement, GridPlacement.WITHIN_ONE_TICK)
        self.assertEqual(a.sequence, (GridDeparture.SKIPPED_POINTS,))
        self.assertEqual(a.evidence_limits, (EvidenceLimit.INCOMPLETE_PASS, EvidenceLimit.MISSING_TIMESTAMPS,
                                             EvidenceLimit.UNTESTED_STEPS, EvidenceLimit.UNATTRIBUTED_RECORDS))

    def test_each_departure_and_unit_advances(self):
        a = self.assess(cadence_observations())
        self.assertEqual(a.sequence, (GridDeparture.SKIPPED_POINTS, GridDeparture.REPEATED_POINTS))
        self.assertEqual(self.assess(cadence_observations((0, 33, 0))).sequence, (GridDeparture.BACKWARD_STEPS,))
        self.assertEqual(self.assess(cadence_observations((0, 33, 67))).sequence, ())
        unknown = self.assess(cadence_observations((0, 33), r=None))
        self.assertIs(unknown.sequence, IndeterminateSequence.INDETERMINATE)
        self.assertIn(EvidenceLimit.MISSING_INPUTS, unknown.evidence_limits)

    def test_anchor_only_and_empty_streams_always_have_limits(self):
        for pts in ((), (0,), ('N/A',)):
            a = self.assess(cadence_observations(pts))
            self.assertEqual((a.placement, a.sequence),
                             (GridPlacement.INDETERMINATE, IndeterminateSequence.INDETERMINATE))
            self.assertTrue(a.evidence_limits)
            self.assertIn(EvidenceLimit.INSUFFICIENT_PLACEMENT_EVIDENCE, a.evidence_limits)

    def test_a_failed_empty_stream_reads_no_count_or_qualification(self):
        o = cadence_observations((), r=None, tb='1/40', exit_status=1)
        self.assertIsInstance(o.stream(0).get(Q.TESTED_PRESENTED_PTS_PAIRS), Unknown)
        a = self.assess(o)
        self.assertEqual((a.placement, a.sequence), (GridPlacement.INDETERMINATE, IndeterminateSequence.INDETERMINATE))
        self.assertEqual(a.evidence_limits, (EvidenceLimit.INCOMPLETE_PASS, EvidenceLimit.MISSING_INPUTS,
                                             EvidenceLimit.INSUFFICIENT_PLACEMENT_EVIDENCE,
                                             EvidenceLimit.INSUFFICIENT_SEQUENCE_EVIDENCE))
        coarse = self.assess(cadence_observations((), tb='1/40', r='60/1', avg='60/1', exit_status=1))
        self.assertIn(EvidenceLimit.COARSE_TIME_BASE, coarse.evidence_limits)

    def test_membership_is_identity(self):
        o = cadence_observations((0, 33, 67), streams=2)  # no examples: ordinals differ between streams
        first, second = o.stream(0).grid_tests[0], o.stream(1).grid_tests[0]
        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        assess_grid(o, 0, first)
        with self.assertRaisesRegex(ObservationError, 'not a member'):
            assess_grid(o, 0, second)
        with self.assertRaisesRegex(ObservationError, 'not in the observation set'):
            assess_grid(o, 5, first)
        with self.assertRaisesRegex(ObservationError, 'not a member'):
            assess_grid(o, 0, dataclasses.replace(first))

    def test_no_verdict_fields(self):
        self.assertEqual([f.name for f in dataclasses.fields(GridAssessment)],
                         ['placement', 'sequence', 'evidence_limits'])


class PresentationProjectionTests(unittest.TestCase):
    """Criteria 6 and 7 at the helper level: both projections drop exactly the PO-3 fields by name."""

    def test_po2_projection(self):
        o = cadence_observations()
        projected = po2_content(o)
        self.assertNotIn('grid_tests', repr(projected))
        self.assertIn('decoded_inclusion', repr(projected))
        self.assertEqual(PO3_FIELDS, {'StreamObservation': ('cadence', 'presented_steps', 'grid_tests')})
        with self.assertRaisesRegex(TypeError, 'Unexpected dataclass'):
            po2_content(o.stream(0).grid_tests)



# --- PO-3 review corrections (PR #36: PO3-I1 to PO3-I3) ---------------------------------------------------------

SECRET = 'jdoe-private-diary'


def step_values_rebound(source, target):
    """`source`'s step-population values, rebound to `target`'s decoded pass (for cross-stream constructions)."""
    ref = target.get(Q.FRAME_COUNT).pass_ref

    def rebind(value):
        return dataclasses.replace(value, pass_ref=ref, qualification=dataclasses.replace(value.qualification,
                                                                                        pass_ref=ref))
    return lambda a, b: tuple(rebind(x) if x.quantity in STEP_POPULATION else y for x, y in zip(a, b))


def requalify_steps(s, **changes):
    """The stream with the qualification of every step-population value changed alike."""
    def change(values):
        return tuple(dataclasses.replace(v, qualification=dataclasses.replace(v.qualification, **changes))
                     if isinstance(v, Measured) and v.quantity in STEP_POPULATION else v for v in values)
    return dataclasses.replace(s, cadence=change(s.cadence), grid_tests=tuple(
        dataclasses.replace(g, values=change(g.values)) for g in s.grid_tests))


class ReviewCadenceShapeTests(unittest.TestCase):
    """PO3-I1: the new fields' containers and element types are checked before any of their contents is read, so
    malformed arguments give a fixed-text ObservationError, never an incidental Python exception."""

    def test_malformed_containers_and_elements_are_rejected_with_fixed_text(self):
        s = cadence_observations().stream(0)
        audio = decoded_observations().stream(1)
        cases = {
            'cadence list': dict(cadence=list(s.cadence)),
            'cadence element': dict(cadence=s.cadence[:-1] + (SECRET,)),
            'cadence extra element': dict(cadence=s.cadence + (SECRET,)),
            'presented steps list': dict(presented_steps=list(s.presented_steps)),
            'presented steps element': dict(presented_steps=(SECRET,)),
            'grid tests list': dict(grid_tests=list(s.grid_tests)),
            'grid tests element': dict(grid_tests=(SECRET,)),
            'grid tests mixed': dict(grid_tests=(s.grid_tests[0], SECRET)),
        }
        for name, changes in cases.items():
            for target in (s, audio):
                with self.subTest(name, stream=target.stream.index):
                    with self.assertRaises(ObservationError) as caught:
                        dataclasses.replace(target, **changes)
                    error = caught.exception
                    self.assertNotIn(SECRET, str(error))
                    self.assertNotIn(SECRET, repr(error))
                    self.assertEqual(len(error.args), 1)
                    self.assertIsNone(error.__cause__)
                    self.assertTrue(error.__suppress_context__ or error.__context__ is None)


class ReviewCadencePassTests(unittest.TestCase):
    """PO3-I2: the measured grid residual is the only home of RationalTickLength, and every stored cadence and grid
    value names the stream's decoded pass, Unknown values included."""

    def test_rational_tick_length_only_as_the_measured_residual(self):
        s = cadence_observations().stream(0)
        measured = s.grid_tests[0].get(Q.GRID_MAX_ABS_RESIDUAL)
        metadata_ref = s.get(Q.TIME_BASE).pass_ref
        with self.assertRaisesRegex(ObservationError, 'kind of grid_max_abs_residual'):
            Reported(Q.GRID_MAX_ABS_RESIDUAL, measured.value, JSON_INTEGER, 'grid_max_abs_residual', metadata_ref)
        for quantity in (Q.MIN_INCREASING_PRESENTED_STEP, Q.COMMON_TIMESTAMP_SPACING):
            with self.assertRaises(ObservationError):
                dataclasses.replace(s.get(quantity), value=measured.value)

    def test_cadence_and_grid_values_name_the_decoded_pass(self):
        o = cadence_observations(pts=('N/A', 'N/A'))  # every step untested: unknown step lengths and residual
        s = o.stream(0)
        packets_ref = s.get(Q.PACKET_COUNT).pass_ref
        other_ref = cadence_observations().stream(0).get(Q.FRAME_COUNT).pass_ref
        unknown_spacing = s.get(Q.COMMON_TIMESTAMP_SPACING)
        self.assertIsInstance(unknown_spacing, Unknown)
        self.assertEqual(unknown_spacing.pass_ref, s.get(Q.FRAME_COUNT).pass_ref)
        for name, ref, pattern in (('no pass', None, 'names no pass'), ('packets', packets_ref, 'packets pass'),
                                   ('another operation', other_ref, 'another operation')):
            with self.subTest(name):
                bad = dataclasses.replace(unknown_spacing, pass_ref=ref)
                with self.assertRaisesRegex(ObservationError, pattern):
                    dataclasses.replace(s, cadence=replace_in(s.cadence, bad))
                residual = s.grid_tests[0].get(Q.GRID_MAX_ABS_RESIDUAL)
                with self.assertRaisesRegex(ObservationError, pattern):
                    with_grid(s, values=replace_in(s.grid_tests[0].values, dataclasses.replace(residual,
                                                                                           pass_ref=ref)))


class ReviewCadencePopulationTests(unittest.TestCase):
    """PO3-I3: identities between the tested steps, the usable timestamps, the first-frame skip and the step table
    that follow from values already retained."""

    def test_tested_steps_need_usable_timestamps(self):
        dense = cadence_observations(pts=(0, 100, 200, 300, 400)).stream(0)
        sparse = cadence_observations(pts=(0, 'N/A', 'N/A', 'N/A', 100)).stream(0)
        self.assertEqual(sparse.get(Q.TESTED_PRESENTED_PTS_PAIRS).qualification.records_contributing, 2)
        pick = step_values_rebound(dense, sparse)
        grids = tuple(dataclasses.replace(gs, values=pick(gd.values, gs.values), examples=gd.examples)
                      for gd, gs in zip(dense.grid_tests, sparse.grid_tests))
        with self.assertRaisesRegex(ObservationError, 'usable timestamps'):
            dataclasses.replace(sparse, cadence=pick(dense.cadence, sparse.cadence),
                                presented_steps=dense.presented_steps, grid_tests=grids)

    def test_exactly_one_first_frame_skip(self):
        s = cadence_observations().stream(0)
        q = s.get(Q.CADENCE_TESTED_STEPS).qualification
        self.assertEqual(q.skip_reasons, ((SkipReason.FIRST_FRAME, 1),))
        with self.assertRaisesRegex(ObservationError, 'first_frame'):
            requalify_steps(s, skip_reasons=((SkipReason.MISSING_PTS, 1),))
        gaps = cadence_observations(pts=(0, 'N/A', 67, 100, 133)).stream(0)
        q = gaps.get(Q.CADENCE_TESTED_STEPS).qualification
        reasons = dict(q.skip_reasons)
        self.assertEqual(reasons[SkipReason.FIRST_FRAME], 1)
        doubled = tuple((reason, 2 if reason is SkipReason.FIRST_FRAME else count) for reason, count in q.skip_reasons)
        with self.assertRaisesRegex(ObservationError, 'first_frame'):
            requalify_steps(gaps, skip_reasons=doubled)
        empty = cadence_observations(pts=()).stream(0)
        self.assertEqual(empty.get(Q.CADENCE_TESTED_STEPS).qualification.skip_reasons, ())

    def test_steps_outside_the_table_need_a_full_table(self):
        s = cadence_observations().stream(0)
        table = s.presented_steps
        self.assertLess(len(table), MAX_STEP_TABLE_ENTRIES)
        moved = next(entry for entry in table if entry.step > 0)
        with self.assertRaisesRegex(ObservationError, 'all 8 table entries'):
            dataclasses.replace(s, presented_steps=tuple(e for e in table if e is not moved),
                                cadence=set_value(s.cadence, Q.CADENCE_STEPS_OUTSIDE_TABLE, moved.steps))

    def test_non_increasing_steps_lie_within_the_table_bounds(self):
        # 33 -> 40 stays on point 1 at 30 fps: a repeated point with an increasing step, so the grid relation
        # backward <= non_increasing <= repeated + backward admits a non-increasing count the table cannot hold
        s = cadence_observations(pts=(0, 33, 40, 67)).stream(0)
        self.assertEqual(s.grid_tests[0].get(Q.GRID_REPEATED_POINT_STEPS).value, 1)
        self.assertEqual(s.get(Q.CADENCE_NON_INCREASING_STEPS).value, 0)
        with self.assertRaisesRegex(ObservationError, 'non-increasing steps'):
            dataclasses.replace(s, cadence=set_value(s.cadence, Q.CADENCE_NON_INCREASING_STEPS, 1))


class ReviewDecodedShapeOrderTests(unittest.TestCase):
    """PO3-I1 re-review: the early cadence shape check reads codec_type and the rates from the validated metadata
    group only, so malformed decoded or continuity containers still reach their own fixed-text ObservationError."""

    def test_malformed_decoded_containers_are_rejected_with_fixed_text(self):
        video = cadence_observations().stream(0)
        audio = decoded_observations().stream(1)
        for target in (video, audio):
            for name, changes in (('decoded list', dict(decoded=list(target.decoded))),
                                  ('decoded element', dict(decoded=target.decoded[:-1] + (SECRET,))),
                                  ('continuity examples list', dict(continuity_examples=[SECRET]))):
                with self.subTest(name, stream=target.stream.index):
                    with self.assertRaises(ObservationError) as caught:
                        dataclasses.replace(target, **changes)
                    error = caught.exception
                    self.assertNotIn(SECRET, str(error))
                    self.assertNotIn(SECRET, repr(error))
                    self.assertEqual(len(error.args), 1)
                    self.assertIsNone(error.__cause__)
                    self.assertTrue(error.__suppress_context__ or error.__context__ is None)


if __name__ == '__main__':
    unittest.main()
