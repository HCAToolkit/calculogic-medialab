"""Source time origin, offsets and extents (issue #42, slice B2; TEMPORAL_AND_MEDIA_IDENTITY.md 3.3.1, 3.3.2).

Synthetic observation sets come from `observation_support`; per-version values reproduce the decoded first
presentations and terminal positions recorded in MEDIA_TIMELINE_EVIDENCE.md (5.4, 12.4, 13.3), numbers only.
"""
import ast
import dataclasses
import unittest
from fractions import Fraction
from pathlib import Path

from calculogic_medialab import source_time
from calculogic_medialab.identity import EvidenceOutcome
from calculogic_medialab.media_observations import (
    DecodeSelection, DecodedInclusion, Inferred, Measured, ObservationOperation, Quantity, RationalTicks, Reported,
    StreamRef, Ticks, Unknown, position_difference)
from calculogic_medialab.source_time import (
    AnchorSelection, Indeterminate, MissingEnds, OriginIndeterminate, SourcePosition, SourceTimeDerivation,
    SourceTimeOutcome as O, StreamSourceTime, Tier, derive_source_time)
from calculogic_medialab.temporal import DomainKey, DomainKind, MediaTime, OperationScope
from observation_support import frame, metadata_json, observe, observe_decoded, stream
import test_stream_timing_observation as real

ALL = DecodeSelection.ALL
V61, V91 = '6.1.1', '9.1'  # as Provenance records them


def audio(index=1, time_base='1/1000', **fields):
    return stream(index, 'audio', 'aac', time_base=time_base, sample_rate='48000', channels=2, **fields)


def derive(streams, frames, selection=ALL, anchor=None, **options):
    observations, _ = observe_decoded(metadata_json(*streams, version=options.pop('version', V61)), frames,
                                      selection, **options)
    return observations, derive_source_time(observations, anchor)


def av(video_first, audio_first, *, version=V61, video_tb='1/1000', audio_tb='1/1000', video_end=None,
       audio_last=None, samples=1024):
    """One video and one AAC stream: video frames at its first pts (and an end, if given), audio frames from its first
    pts to `audio_last`."""
    frames = frame(0, video_first, 33 if video_end is None else video_end - video_first)
    frames += frame(1, audio_first, nb_samples=samples)
    if audio_last is not None:
        frames += frame(1, audio_last, nb_samples=samples)
    return derive([stream(0, time_base=video_tb), audio(time_base=audio_tb)], frames, version=version)


def seconds(position):
    return position.time.seconds


class OriginOutcomeTests(unittest.TestCase):
    """Every origin outcome of 3.3.1, with its cause; an indeterminate origin maps nothing (B2-R3)."""

    def outcome(self, result, expected):
        self.assertIsInstance(result, OriginIndeterminate)
        self.assertIs(result.outcome.outcome, expected)
        self.assertFalse(hasattr(result, 'origin'))
        return result.outcome

    def test_no_candidate_anchor_for_audio_only(self):
        _, result = derive([audio(0)], frame(0, 0, nb_samples=1024))
        cause = self.outcome(result, O.NO_CANDIDATE_ANCHOR)
        self.assertIsNone(cause.stream)
        self.assertEqual([value.value for value in cause.causes], ['audio'])

    def test_ambiguous_anchor_names_the_candidates(self):
        observations, result = derive([stream(0), stream(1)], frame(0, 0, 33) + frame(1, 5, 33))
        cause = self.outcome(result, O.AMBIGUOUS_ANCHOR)
        self.assertEqual(cause.causes, tuple(item.stream for item in observations.streams))

    def test_invalid_selection_from_another_operation_or_not_video(self):
        observations, _ = derive([stream(0), audio()], frame(0, 0, 33) + frame(1, 0, nb_samples=1024))
        foreign = StreamRef(ObservationOperation.new(), 0)
        self.assertEqual(self.outcome(derive_source_time(observations, foreign),
                                      O.INVALID_ANCHOR_SELECTION).stream, foreign)
        missing = StreamRef(observations.operation, 7)
        self.outcome(derive_source_time(observations, missing), O.INVALID_ANCHOR_SELECTION)
        cause = self.outcome(derive_source_time(observations, observations.streams[1].stream),
                             O.INVALID_ANCHOR_SELECTION)
        self.assertEqual(cause.causes[0].value, 'audio')
        with self.assertRaises(TypeError):
            derive_source_time(observations, 0)

    def test_anchor_excluded_when_decoding_is_off_or_audio_only(self):
        result = derive_source_time(observe(metadata_json(stream(0)), []))
        self.assertIn(DecodeSelection.OFF, self.outcome(result, O.ANCHOR_EXCLUDED).causes)
        _, result = derive([stream(0), audio()], frame(1, 0, nb_samples=1024), DecodeSelection.AUDIO_ONLY)
        self.assertIn(DecodedInclusion.EXCLUDED_BY_SELECTION, self.outcome(result, O.ANCHOR_EXCLUDED).causes)

    def test_anchor_pass_incomplete(self):
        cases = {'stopped': {'end': False}, 'exit status': {'exit_status': 1}}
        for name, options in cases.items():
            with self.subTest(name):
                observations, result = derive([stream(0)], frame(0, 0, 33), **options)
                self.assertIn(observations.decoded_execution, self.outcome(result, O.ANCHOR_PASS_INCOMPLETE).causes)
        observations, result = derive([stream(0)], frame(0, 0, 33) + frame(5, 0, 33))
        self.assertEqual(observations.decoded_coverage.records_unassigned, 1)
        self.assertIn(observations.decoded_coverage, self.outcome(result, O.ANCHOR_PASS_INCOMPLETE).causes)

    def test_anchor_empty_time_base_and_pts(self):
        self.outcome(derive([stream(0)], [])[1], O.ANCHOR_EMPTY)
        cause = self.outcome(derive([stream(0, time_base=None)], frame(0, 0, 33))[1], O.TIME_BASE_UNUSABLE)
        self.assertIs(cause.causes[0].quantity, Quantity.TIME_BASE)
        cause = self.outcome(derive([stream(0)], frame(0) + frame(0))[1], O.ANCHOR_PTS_UNAVAILABLE)  # G8-shaped
        self.assertIsInstance(cause.causes[0], Unknown)

    def test_context_carries_unknown_tool_version_and_evidence_outcome(self):
        observations, _ = observe_decoded(metadata_json(stream(0), version=None), frame(0, 0, 33), ALL,
                                          outcome=EvidenceOutcome.UNAVAILABLE)
        result = derive_source_time(observations)
        self.assertIsInstance(result.context.tool_version, Unknown)
        self.assertIs(result.context.evidence_outcome, EvidenceOutcome.UNAVAILABLE)


class AnchorAndDomainTests(unittest.TestCase):
    """B2-D2, B2-R1 and B2-C4: a fresh source domain per derivation."""

    def setUp(self):
        self.observations, _ = derive([stream(0), stream(1), audio(2)],
                                      frame(0, 0, 33) + frame(1, 40, 33) + frame(2, 10, nb_samples=1024))
        self.refs = [item.stream for item in self.observations.streams]

    def test_explicit_selection_among_several_video_streams(self):
        result = derive_source_time(self.observations, self.refs[1])
        self.assertIsInstance(result, SourceTimeDerivation)
        self.assertIs(result.origin.selection, AnchorSelection.EXPLICIT)
        self.assertEqual(result.origin.anchor, self.refs[1])
        self.assertEqual([item.offset for item in result.streams], [Fraction(-40, 1000), 0, Fraction(-30, 1000)])

    def test_different_anchors_give_different_domains(self):
        first = derive_source_time(self.observations, self.refs[0])
        second = derive_source_time(self.observations, self.refs[1])
        self.assertNotEqual(first.origin.domain, second.origin.domain)
        self.assertEqual(first.get(self.refs[2]).offset, Fraction(10, 1000))
        self.assertEqual(second.get(self.refs[2]).offset, Fraction(-30, 1000))
        self.assertNotEqual(first.get(self.refs[2]).first.time, second.get(self.refs[2]).first.time)

    def test_repeated_derivations_with_the_same_anchor_get_separate_domains(self):
        first = derive_source_time(self.observations, self.refs[0])
        again = derive_source_time(self.observations, self.refs[0])
        self.assertNotEqual(first.origin.domain, again.origin.domain)
        self.assertEqual(first.get(self.refs[2]).offset, again.get(self.refs[2]).offset)
        self.assertIsNot(first.origin.domain.scope, self.observations.operation.scope)
        self.assertIs(first.origin.domain.kind, DomainKind.SOURCE)
        self.assertIs(first.origin.operation, self.observations.operation)

    def test_single_candidate_is_structural(self):
        _, result = derive([stream(0), audio()], frame(0, 0, 33) + frame(1, 0, nb_samples=1024))
        self.assertIs(result.origin.selection, AnchorSelection.SINGLE_CANDIDATE)


class MappingTests(unittest.TestCase):
    """The mapping t_source = p_s * b_s - p_a * b_a, exact, with observation wrappers kept (B-C2, B2-R2)."""

    def test_mixed_time_bases_and_nonzero_anchor(self):
        observations, result = derive([stream(0, time_base='1/90000'), audio(time_base='1/48000')],
                                      frame(0, 9000, 3000) + frame(1, 0, nb_samples=1024))
        video, sound = result.streams
        self.assertEqual(result.origin.zero_seconds, Fraction(1, 10))
        self.assertEqual(seconds(video.first), 0)
        self.assertEqual(video.offset, 0)
        self.assertEqual(sound.offset, Fraction(-1, 10))
        self.assertEqual(seconds(sound.terminal), Fraction(1024, 48000) - Fraction(1, 10))
        self.assertIsInstance(sound.first.observation.value, Ticks)
        self.assertIs(sound.first.observation, observations.streams[1].get(Quantity.FIRST_PRESENTED_PTS))

    def test_r1_shaped_fractional_terminal_maps_without_rounding(self):
        # Evidence 13.3: video first 0, audio first 21 ms, audio terminal 47296/3 ticks at 1/1000.
        _, result = av(0, 21, version=V91, audio_last=15744)
        sound = result.streams[1]
        self.assertEqual(sound.offset, Fraction(21, 1000))
        self.assertIsInstance(sound.terminal.observation.value, RationalTicks)
        self.assertEqual(sound.terminal.observation.value.value, Fraction(47296, 3))
        self.assertEqual(seconds(sound.terminal), Fraction(47296, 3000))
        self.assertIsInstance(seconds(sound.terminal), Fraction)

    def test_tiers_are_carried_never_upgraded(self):
        _, result = av(0, 0)
        sound = result.streams[1]
        self.assertIs(sound.first.tier, Tier.MEASURED)
        self.assertIsInstance(sound.first.observation, Measured)
        self.assertIs(sound.terminal.tier, Tier.INFERRED)
        self.assertIsInstance(sound.terminal.observation, Inferred)

    def test_first_presentation_differs_from_minimum(self):
        _, result = derive([stream(0)], frame(0, 33, 33) + frame(0, 0, 33) + frame(0, 66, 33))
        video = result.streams[0]
        self.assertEqual(seconds(video.first), 0)
        self.assertEqual(seconds(video.minimum), Fraction(-33, 1000))
        self.assertEqual(seconds(video.terminal), Fraction(66, 1000))

    def test_evidence_outcome_carried_unchanged(self):
        for outcome in EvidenceOutcome:
            with self.subTest(outcome.value):
                _, result = derive([stream(0)], frame(0, 0, 33), outcome=outcome)
                self.assertIs(result.context.evidence_outcome, outcome)

    def test_per_version_offsets_and_terminals(self):
        """Synthetic reproductions of the recorded per-version values; equality across versions is not assumed."""
        cases = [  # name, version, video first, audio first, expected offset (s)
            ('F1', V61, 0, -21, Fraction(-21, 1000)), ('F1', V91, 0, 0, 0),
            ('F3', V61, 1500, 1479, Fraction(-21, 1000)), ('F3', V91, 1500, 1500, 0),
            ('F4', V61, 0, 250, Fraction(1, 4)), ('F4', V91, 0, 250, Fraction(1, 4)),
        ]
        for name, version, video_first, audio_first, offset in cases:
            with self.subTest(name=name, version=version):
                _, result = av(video_first, audio_first, version=version)
                self.assertEqual(result.streams[1].offset, offset)
                self.assertEqual(result.context.tool_version, version)
        for version, video_end, audio_end in ((V61, 32341, 97272), (V91, 32336, 97256)):  # F6 (12.4)
            with self.subTest(name='F6', version=version):
                _, result = av(336, 0, version=version, video_tb='1/16000', audio_tb='1/48000', video_end=video_end,
                               audio_last=audio_end - 1024)
                video, sound = result.streams
                self.assertEqual(sound.offset, Fraction(-21, 1000))
                self.assertEqual(seconds(video.terminal), Fraction(video_end - 336, 16000))
                self.assertEqual(sound.terminal.observation.value.value, audio_end)
                self.assertEqual(seconds(sound.terminal), Fraction(audio_end, 48000) - Fraction(21, 1000))


class StreamAvailabilityTests(unittest.TestCase):
    """Per-stream outcomes with a determinate origin (B-C1, B2-R3, B2-C2)."""

    def test_excluded_stream_is_unavailable_without_decoded_reads(self):
        _, result = derive([stream(0), stream(1, 'subtitle', 'subrip')], frame(0, 0, 33))
        subtitle = result.streams[1]
        for position in (subtitle.first, subtitle.minimum, subtitle.terminal):
            self.assertIs(position.outcome, O.STREAM_UNAVAILABLE)
            self.assertEqual(position.causes, (DecodedInclusion.NOT_APPLICABLE,))
        self.assertEqual(subtitle.span, MissingEnds((subtitle.first, subtitle.terminal)))
        self.assertIs(subtitle.offset, subtitle.first)

    def test_empty_included_stream_reads_its_frame_count(self):
        _, result = derive([stream(0), audio()], frame(0, 0, 33))
        sound = result.streams[1]
        self.assertIs(sound.first.outcome, O.STREAM_UNAVAILABLE)
        self.assertIs(sound.first.causes[0].quantity, Quantity.FRAME_COUNT)

    def test_stream_time_base_unusable(self):
        _, result = derive([stream(0), audio(time_base=None)], frame(0, 0, 33) + frame(1, 0, nb_samples=1024))
        self.assertIs(result.streams[1].terminal.outcome, O.TIME_BASE_UNUSABLE)

    def test_known_first_with_unavailable_terminal(self):
        _, result = derive([stream(0)], frame(0, 0) + frame(0, 33))
        video = result.streams[0]
        self.assertEqual(video.offset, 0)
        self.assertIs(video.terminal.outcome, O.TERMINAL_UNAVAILABLE)
        self.assertEqual(video.span, MissingEnds((video.terminal,)))
        self.assertEqual(video.observed_difference, video.span)

    def test_both_ends_unavailable_keep_both_reasons(self):
        _, result = derive([stream(0), audio()], frame(0, 0, 33) + frame(1) + frame(1))
        sound = result.streams[1]
        self.assertIs(sound.first.outcome, O.FIRST_UNAVAILABLE)
        self.assertEqual(sound.span.ends, (sound.first, sound.terminal))
        self.assertIs(sound.offset, sound.first)  # B2-C2
        self.assertIsInstance(sound.minimum, Unknown)

    def test_unavailable_first_does_not_suppress_known_terminal(self):
        _, result = derive([stream(0)], frame(0, 0, 33))
        video = result.streams[0]
        unknown_first = Indeterminate(O.FIRST_UNAVAILABLE, video.stream)
        rebuilt = StreamSourceTime(video.origin, video.stream, unknown_first, video.minimum, video.terminal,
                                   MissingEnds((unknown_first,)), MissingEnds((unknown_first,)),
                                   video.reported_duration, video.duration_comparison)
        self.assertIsInstance(rebuilt.terminal, SourcePosition)
        self.assertIs(rebuilt.offset, unknown_first)

    def test_negative_observed_difference(self):
        _, result = derive([stream(0, duration='0.050000')], frame(0, 100) + frame(0, 0, 1))
        video = result.streams[0]
        self.assertEqual(video.observed_difference, Fraction(-99, 1000))
        self.assertIs(video.span.outcome, O.NEGATIVE_OBSERVED_DIFFERENCE)
        self.assertIs(video.duration_comparison, video.span)  # no valid span to compare with


class DurationComparisonTests(unittest.TestCase):
    """B2-D6 and B2-C3."""

    def test_reported_duration_minus_span_is_signed(self):
        for reported, expected in (('0.066000', 0), ('0.050000', Fraction(-16, 1000)), ('0.100000', Fraction(34, 1000))):
            with self.subTest(reported):
                _, result = derive([stream(0, duration=reported)], frame(0, 0, 33) + frame(0, 33, 33))
                video = result.streams[0]
                self.assertEqual(video.span, Fraction(66, 1000))
                self.assertEqual(video.duration_comparison, expected)
                self.assertIsInstance(video.reported_duration, Reported)

    def test_no_reported_duration_gives_no_comparison(self):
        _, result = derive([stream(0)], frame(0, 0, 33))
        self.assertIsInstance(result.streams[0].reported_duration, Unknown)
        self.assertIsNone(result.streams[0].duration_comparison)

    def test_reported_duration_without_span_states_why(self):
        _, result = derive([stream(0, duration='1.000000')], frame(0, 0) + frame(0, 33))
        video = result.streams[0]
        self.assertEqual(video.duration_comparison, video.span)
        self.assertIsInstance(video.duration_comparison, MissingEnds)


class ConstructionTests(unittest.TestCase):
    """Invalid construction is rejected (B2-D3 checks, B2-C1 substitution)."""

    def setUp(self):
        _, self.result = derive([stream(0), audio()], frame(0, 0, 33) + frame(1, 10, nb_samples=1024))
        self.video, self.sound = self.result.streams

    def test_position_from_another_stream_quantity_or_origin_is_rejected(self):
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, first=self.video.first)
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound.first, stream=self.video.stream)
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound.first, quantity=Quantity.MIN_PRESENTED_PTS)
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, minimum=self.sound.first)
        other = derive_source_time(self._observations())
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, first=other.streams[1].first)

    def _observations(self):
        observations, _ = derive([stream(0), audio()], frame(0, 0, 33) + frame(1, 10, nb_samples=1024))
        return observations

    def test_position_arithmetic_and_domain(self):
        first = self.sound.first
        with self.assertRaises(ValueError):
            dataclasses.replace(first, time=MediaTime(first.time.domain, first.time.seconds + 1))
        with self.assertRaises(ValueError):
            dataclasses.replace(first, time=MediaTime(DomainKey(DomainKind.SOURCE, OperationScope('x')),
                                                      first.time.seconds))

    def test_origin_scope_and_anchor_zero(self):
        origin = self.result.origin
        with self.assertRaises(ValueError):
            dataclasses.replace(origin, domain=DomainKey(DomainKind.SOURCE, origin.operation.scope))
        with self.assertRaises(ValueError):
            dataclasses.replace(origin, anchor_first=self.sound.first.observation)
        with self.assertRaises(ValueError):
            SourceTimeDerivation(self.result.context, origin, (self.sound,))

    def test_difference_span_and_comparison_consistency(self):
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, observed_difference=self.sound.observed_difference + 1)
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, span=Fraction(0))
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, duration_comparison=Fraction(0))
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, first=Indeterminate(O.TERMINAL_UNAVAILABLE, self.sound.stream))

    def test_stream_level_outcome_applies_to_every_position(self):
        whole = Indeterminate(O.STREAM_UNAVAILABLE, self.sound.stream)
        with self.assertRaises(ValueError):
            dataclasses.replace(self.sound, first=whole, observed_difference=MissingEnds((whole,)),
                                span=MissingEnds((whole,)))

    def test_streams_ordered_and_of_this_origin(self):
        with self.assertRaises(ValueError):
            SourceTimeDerivation(self.result.context, self.result.origin, (self.sound, self.video))
        with self.assertRaises(ValueError):
            OriginIndeterminate(self.result.context, Indeterminate(O.FIRST_UNAVAILABLE, self.sound.stream))
        with self.assertRaises(ValueError):
            Indeterminate(O.ANCHOR_EMPTY)


class BoundaryTests(unittest.TestCase):
    def test_source_time_imports_only_its_owners(self):
        tree = ast.parse(Path(source_time.__file__).read_text())
        local = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 1}
        self.assertEqual(local, {'identity', 'media_observations', 'temporal'})
        absolute = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        absolute |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 0}
        self.assertEqual(absolute, {'dataclasses', 'enum', 'fractions'})


@unittest.skipUnless(real.tools_available(), 'ffmpeg and ffprobe are required for real fixtures')
class RealFixtureSourceTimeTests(unittest.TestCase):
    """Generated fixtures (the existing generator), checked against the same observation set: the fixtures generated
    here differ from the drafting fixtures, so no real-fixture offset is hard-coded."""

    @classmethod
    def setUpClass(cls):
        real.RealFixtureTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        real.RealFixtureTests.tearDownClass.__func__(cls)

    def observe(self, name):
        return real.media.observe_stream_timing(self.dir / name, decode=ALL).observations

    def test_offsets_match_the_observed_first_presentations(self):
        for name in ('F1.mkv', 'F2.mkv', 'F3.mkv', 'F4.mkv', 'F6.mp4'):
            with self.subTest(name):
                observations = self.observe(name)
                result = derive_source_time(observations)
                self.assertIsInstance(result, SourceTimeDerivation)
                anchor = observations.streams[0].get(Quantity.FIRST_PRESENTED_PTS)
                for item, observed in zip(result.streams, observations.streams):
                    first = observed.get(Quantity.FIRST_PRESENTED_PTS)
                    self.assertEqual(item.offset, position_difference(first, anchor))

    def test_audio_only_has_no_candidate_anchor(self):
        if not self.opus:
            self.skipTest('libopus is not available')
        result = derive_source_time(self.observe('O1.ogg'))
        self.assertIs(result.outcome.outcome, O.NO_CANDIDATE_ANCHOR)

    def test_g8_follows_the_observed_provider_behavior(self):
        observations = self.observe('G8.h264')
        result = derive_source_time(observations)
        first = observations.streams[0].get(Quantity.FIRST_PRESENTED_PTS)
        if isinstance(first, Unknown):
            self.assertIs(result.outcome.outcome, O.ANCHOR_PTS_UNAVAILABLE)
        else:
            self.assertEqual(result.streams[0].offset, 0)


if __name__ == '__main__':
    unittest.main()
