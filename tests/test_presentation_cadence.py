"""Presentation cadence accumulation and assembly (presentation_cadence.py, issue #35 PO-3).

Covers acceptance criterion 1 (synthetic records, exact values and examples) through the decoded pass's synthetic
frame lines, so every result is also checked by the contracts, and criterion 11a (the accumulator's retained size)
directly on the accumulator.
"""
import sys
import unittest
from fractions import Fraction as F
from calculogic_medialab import media_observations as contracts
from calculogic_medialab.media_observations import (
    DecodeSelection, GridExampleKind as K, GridRateSource, ObservationError, PassKind, PassRef,
    Quantity as Q, Reported, SkipReason as S, TimeBase, Unknown, UnknownReason as U, JSON_INTEGER, ObservationOperation)
from calculogic_medialab.presentation_cadence import (
    CadenceAccumulator, EvidenceLimit as L, GridDeparture as D, GridPlacement as P, IndeterminateSequence,
    assess_grid, grid_source_groups)
from observation_support import frame, metadata_json, observe_decoded, stream

INDETERMINATE = IndeterminateSequence.INDETERMINATE


def video_lines(pts_values, index=0):
    return [line for pts in pts_values for line in frame(index, pts, 33)]


def observe_video(pts_values=(), tb='1/1000', r='30/1', avg='30/1', *, lines=None, **options):
    metadata = metadata_json(stream(0, time_base=tb, r_frame_rate=r, avg_frame_rate=avg))
    o = observe_decoded(metadata, video_lines(pts_values) if lines is None else lines, DecodeSelection.ALL,
                        **options)[0]
    return o, o.stream(0)


def value(observed):
    """A measured value as a plain number (ticks and lengths unwrapped), or the unknown reason."""
    if isinstance(observed, Unknown):
        return observed.reason
    inner = observed.value
    return getattr(inner, 'value', inner)


def cadence(s):
    return {v.quantity: value(v) for v in s.cadence}


def grid(g):
    return {v.quantity: value(v) for v in g.values}


def examples(g):
    return [(e.kind, e.ordinal, e.pts.value, e.point, e.residual, e.skipped_points) for e in g.examples]


def rounded(numerator, denominator):
    """Round-half-up integer of an exact ratio, as millisecond timestamp writers produce."""
    return (F(numerator, denominator) + F(1, 2)).__floor__()


F1 = [rounded(100 * n, 3) for n in range(60)]                            # 30 fps at 1/1000 (33/34 alternation)
F5 = [rounded(100 * (n if n < 30 else n + 3), 3) for n in range(60)]     # one 100 ms gap at ordinal 30
F6 = [336 + 16 * pts for pts in F1]                                      # F1 carried into 1/16000


class PlacementTests(unittest.TestCase):
    def test_millisecond_30_fps_is_within_one_tick(self):
        o, s = observe_video(F1)
        c, g = cadence(s), grid(s.grid_tests[0])
        self.assertEqual([(e.step, e.steps) for e in s.presented_steps], [(33, 39), (34, 20)])
        self.assertEqual((c[Q.CADENCE_TESTED_STEPS], c[Q.CADENCE_UNTESTED_STEPS], c[Q.COMMON_TIMESTAMP_SPACING]),
                         (59, 0, 1))
        self.assertEqual((g[Q.GRID_EXACT_FRAMES], g[Q.GRID_WITHIN_TICK_FRAMES], g[Q.GRID_OFF_POINT_FRAMES]),
                         (20, 40, 0))
        self.assertEqual((g[Q.GRID_MAX_ABS_RESIDUAL], g[Q.GRID_REGULAR_STEPS]), (F(1, 3), 59))
        self.assertEqual(s.grid_tests[0].sources, tuple(GridRateSource))
        a = assess_grid(o, 0, s.grid_tests[0])
        self.assertEqual((a.placement, a.sequence, a.evidence_limits), (P.WITHIN_ONE_TICK, (), ()))

    def test_ntsc_at_one_millisecond_reaches_exactly_half_a_tick(self):
        o, s = observe_video([rounded(1001 * n, 30) for n in range(120)], r='30000/1001', avg='30000/1001')
        self.assertEqual(grid(s.grid_tests[0])[Q.GRID_MAX_ABS_RESIDUAL], F(1, 2))
        self.assertEqual(assess_grid(o, 0, s.grid_tests[0]).placement, P.WITHIN_ONE_TICK)

    def test_ntsc_at_1_90000_is_exact_with_its_spacing(self):
        o, s = observe_video([3003 * n for n in range(120)], tb='1/90000', r='30000/1001', avg='30000/1001')
        self.assertEqual(cadence(s)[Q.COMMON_TIMESTAMP_SPACING], 3003)
        self.assertEqual(grid(s.grid_tests[0])[Q.GRID_EXACT_FRAMES], 120)
        self.assertEqual(assess_grid(o, 0, s.grid_tests[0]).placement, P.EXACT)

    def test_halfway_ties_and_negative_points(self):
        # Period 10 ticks (rate 100, time base 1/1000), anchor 100: offsets 5 and -5 tie to the later point.
        o, s = observe_video([100, 105, 95, 89, 94], r='100/1', avg='100/1')
        g = s.grid_tests[0]
        self.assertEqual(examples(g), [
            (K.OFF_POINT, 1, 105, 1, F(-5), 0), (K.OFF_POINT, 2, 95, 0, F(-5), 0),
            (K.OFF_POINT, 3, 89, -1, F(-1), 0),
            (K.REPEATED_POINT, 4, 94, -1, F(4), 0),
            (K.BACKWARD, 2, 95, 0, F(-5), 0), (K.BACKWARD, 3, 89, -1, F(-1), 0)])
        values = grid(g)
        self.assertEqual((values[Q.GRID_REGULAR_STEPS], values[Q.GRID_SKIP_STEPS],
                          values[Q.GRID_REPEATED_POINT_STEPS], values[Q.GRID_BACKWARD_STEPS]), (1, 0, 1, 2))
        self.assertEqual((values[Q.GRID_OFF_POINT_FRAMES], values[Q.GRID_MAX_ABS_RESIDUAL]), (4, F(5)))
        self.assertEqual(cadence(s)[Q.CADENCE_NON_INCREASING_STEPS], 2)


class SequenceTests(unittest.TestCase):
    def test_f5_is_one_skip_of_three_points(self):
        o, s = observe_video(F5)
        g = s.grid_tests[0]
        self.assertEqual([(e.step, e.steps) for e in s.presented_steps], [(33, 38), (34, 20), (133, 1)])
        self.assertEqual((grid(g)[Q.GRID_SKIP_STEPS], grid(g)[Q.GRID_SKIPPED_POINTS]), (1, 3))
        self.assertEqual(examples(g), [(K.SKIP, 30, 1100, 33, F(0), 3)])
        self.assertEqual(grid(g)[Q.GRID_OFF_POINT_FRAMES], 0)
        a = assess_grid(o, 0, g)
        self.assertEqual((a.placement, a.sequence), (P.WITHIN_ONE_TICK, (D.SKIPPED_POINTS,)))

    def test_a_five_frame_drop_is_one_skip_of_five(self):
        kept = [n for n in range(120) if not 20 <= n <= 24]
        o, s = observe_video([rounded(100 * n, 3) for n in kept])
        g = s.grid_tests[0]
        self.assertEqual((grid(g)[Q.GRID_SKIP_STEPS], grid(g)[Q.GRID_SKIPPED_POINTS]), (1, 5))
        self.assertEqual(examples(g), [(K.SKIP, 20, 833, 25, F(-1, 3), 5)])

    def test_30_then_60_fps_on_the_60_grid(self):
        pts = [rounded(100 * n, 3) for n in range(60)] + [2000 + rounded(50 * n, 3) for n in range(120)]
        o, s = observe_video(pts, r='60/1', avg='60/1')
        g = s.grid_tests[0]
        self.assertEqual((grid(g)[Q.GRID_SKIP_STEPS], grid(g)[Q.GRID_SKIPPED_POINTS]), (60, 60))
        self.assertEqual([e.ordinal for e in g.examples], [1, 2, 3])
        self.assertEqual(grid(g)[Q.GRID_MAX_ABS_RESIDUAL], F(1, 3))

    def test_repeated_backward_and_jitter(self):
        # Period 100/3: 0, 33, 33 (repeated, step 0), 40 (jitter: point 1 again, step 7), 0 (backward), -40.
        o, s = observe_video([0, 33, 33, 40, 0, -40])
        g = grid(s.grid_tests[0])
        self.assertEqual((g[Q.GRID_REGULAR_STEPS], g[Q.GRID_REPEATED_POINT_STEPS], g[Q.GRID_BACKWARD_STEPS]),
                         (1, 2, 2))
        c = cadence(s)
        self.assertEqual((c[Q.CADENCE_TESTED_STEPS], c[Q.CADENCE_NON_INCREASING_STEPS]), (5, 3))
        self.assertEqual((c[Q.MIN_INCREASING_PRESENTED_STEP], c[Q.MAX_INCREASING_PRESENTED_STEP]), (7, 33))
        backward = [e for e in s.grid_tests[0].examples if e.kind is K.BACKWARD]
        self.assertEqual([(e.ordinal, e.point) for e in backward], [(4, 0), (5, -1)])
        a = assess_grid(o, 0, s.grid_tests[0])
        self.assertEqual(a.sequence, (D.REPEATED_POINTS, D.BACKWARD_STEPS))


class CommonSpacingTests(unittest.TestCase):
    def test_f6_is_compatible_with_its_common_spacing(self):
        o, s = observe_video(F6, tb='1/16000')
        c, g = cadence(s), grid(s.grid_tests[0])
        self.assertEqual((c[Q.COMMON_TIMESTAMP_SPACING], c[Q.COMMON_SPACING_OFFSETS],
                          c[Q.COMMON_SPACING_DISTINCT_OFFSETS]), (16, 59, 2))
        self.assertEqual((g[Q.GRID_MAX_ABS_RESIDUAL], g[Q.GRID_OFF_POINT_FRAMES]), (F(16, 3), 40))
        self.assertEqual([(e.ordinal, e.pts.value) for e in s.grid_tests[0].examples],
                         [(1, 864), (2, 1408), (4, 2464)])  # video-only ordinals
        a = assess_grid(o, 0, s.grid_tests[0])
        self.assertEqual((a.placement, a.sequence), (P.COMPATIBLE_WITH_COMMON_SPACING, ()))

    def test_one_distinct_offset_supports_no_spacing(self):
        o, s = observe_video([0, 16, 16], tb='1/16000')
        c = cadence(s)
        self.assertEqual((c[Q.COMMON_SPACING_OFFSETS], c[Q.COMMON_SPACING_DISTINCT_OFFSETS]), (2, 1))
        self.assertEqual(assess_grid(o, 0, s.grid_tests[0]).placement, P.OUTSIDE_TOLERANCE)

    def test_the_row_needs_twice_the_spacing_below_the_period(self):
        o, s = observe_video([0, 20, 40])  # g = 20, period 100/3, max residual 40/3 < g, but 2g >= period
        self.assertEqual(cadence(s)[Q.COMMON_TIMESTAMP_SPACING], 20)
        self.assertEqual(assess_grid(o, 0, s.grid_tests[0]).placement, P.OUTSIDE_TOLERANCE)

    def test_an_uneven_sequence_can_be_compatible_too(self):
        o, s = observe_video([0, 512, 1088, 1600], tb='1/16000')
        self.assertEqual(cadence(s)[Q.COMMON_TIMESTAMP_SPACING], 64)
        self.assertEqual(grid(s.grid_tests[0])[Q.GRID_MAX_ABS_RESIDUAL], F(64, 3))
        self.assertEqual(assess_grid(o, 0, s.grid_tests[0]).placement, P.COMPATIBLE_WITH_COMMON_SPACING)


class MissingEvidenceTests(unittest.TestCase):
    def test_a_frame_without_pts_makes_both_of_its_steps_untested(self):
        o, s = observe_video([0, 'N/A', 67, 100])
        c = cadence(s)
        self.assertEqual((c[Q.CADENCE_TESTED_STEPS], c[Q.CADENCE_UNTESTED_STEPS]), (1, 2))
        q = s.get(Q.CADENCE_TESTED_STEPS).qualification
        self.assertEqual(q.skip_reasons, ((S.MISSING_PTS, 1), (S.FIRST_FRAME, 1),
                                          (S.BOUNDARY_PREVIOUS_PTS_UNUSABLE, 1)))
        self.assertEqual(s.get(Q.COMMON_TIMESTAMP_SPACING).qualification,
                         s.get(Q.TESTED_PRESENTED_PTS_PAIRS).qualification)
        self.assertEqual(grid(s.grid_tests[0])[Q.GRID_SKIP_STEPS], 0)  # missing evidence is not a skip
        a = assess_grid(o, 0, s.grid_tests[0])
        self.assertEqual(a.evidence_limits, (L.MISSING_TIMESTAMPS, L.UNTESTED_STEPS))

    def test_an_attributable_rejected_record_breaks_adjacency(self):
        lines = video_lines([0, 33]) + frame(0, 50, 33, extra=['pts=50']) + video_lines([67, 100])
        o, s = observe_video(lines=lines)
        c = cadence(s)
        self.assertEqual((c[Q.CADENCE_TESTED_STEPS], c[Q.CADENCE_UNTESTED_STEPS]), (2, 1))
        self.assertIn((S.BOUNDARY_AFTER_REJECTED_RECORD, 1), s.get(Q.CADENCE_TESTED_STEPS).qualification.skip_reasons)
        self.assertIn(L.UNATTRIBUTED_RECORDS, assess_grid(o, 0, s.grid_tests[0]).evidence_limits)

    def test_an_unattributable_rejected_record_does_not(self):
        lines = video_lines([0, 33]) + frame(0, 50, 33, extra=['stream_index=0']) + video_lines([67, 100])
        o, s = observe_video(lines=lines)
        self.assertEqual(cadence(s)[Q.CADENCE_UNTESTED_STEPS], 0)
        self.assertEqual(assess_grid(o, 0, s.grid_tests[0]).evidence_limits, (L.UNATTRIBUTED_RECORDS,))

    def test_every_pts_missing(self):
        o, s = observe_video(['N/A'] * 30, tb='1/1200000', r='60/1', avg='25/1')
        c = cadence(s)
        self.assertEqual((c[Q.CADENCE_TESTED_STEPS], c[Q.CADENCE_UNTESTED_STEPS], c[Q.COMMON_SPACING_OFFSETS],
                          c[Q.COMMON_SPACING_DISTINCT_OFFSETS]), (0, 29, 0, 0))
        self.assertEqual(s.get(Q.CADENCE_TESTED_STEPS).qualification.skip_reasons,
                         ((S.MISSING_PTS, 29), (S.FIRST_FRAME, 1), (S.BOUNDARY_PREVIOUS_PTS_UNUSABLE, 29)))
        for q in (Q.MIN_INCREASING_PRESENTED_STEP, Q.MAX_INCREASING_PRESENTED_STEP, Q.COMMON_TIMESTAMP_SPACING):
            self.assertIs(c[q], U.INSUFFICIENT_RECORDS)
        self.assertEqual(len(s.grid_tests), 2)
        self.assertEqual(s.presented_steps, ())
        for g in s.grid_tests:
            values = grid(g)
            self.assertIs(values.pop(Q.GRID_MAX_ABS_RESIDUAL), U.INSUFFICIENT_RECORDS)
            self.assertEqual(set(values.values()), {0})
            a = assess_grid(o, 0, g)
            self.assertEqual((a.placement, a.sequence), (P.INDETERMINATE, INDETERMINATE))
            self.assertEqual(a.evidence_limits, (L.MISSING_TIMESTAMPS, L.UNTESTED_STEPS,
                                                 L.INSUFFICIENT_PLACEMENT_EVIDENCE, L.INSUFFICIENT_SEQUENCE_EVIDENCE))

    def test_zero_frames_one_frame_and_an_unknown_rate(self):
        for pts, r in (((), '30/1'), ((0,), '30/1'), ((0,), None)):
            with self.subTest(pts=pts, r=r):
                o, s = observe_video(pts, r=r)
                self.assertEqual(len(s.cadence), 9)
                self.assertEqual(s.presented_steps, ())
                self.assertEqual(len(s.grid_tests), 1 if r else 2)
                for g in s.grid_tests:
                    a = assess_grid(o, 0, g)
                    self.assertIn(L.INSUFFICIENT_PLACEMENT_EVIDENCE, a.evidence_limits)
                    self.assertIn(L.INSUFFICIENT_SEQUENCE_EVIDENCE, a.evidence_limits)
                    self.assertEqual((a.placement, a.sequence), (P.INDETERMINATE, INDETERMINATE))
        o, s = observe_video((0,), r=None)
        r_grid, avg_grid = s.grid_tests
        values = {v.quantity: v for v in r_grid.values}
        for q in (Q.GRID_EXACT_FRAMES, Q.GRID_MAX_ABS_RESIDUAL):
            self.assertIs(values[q].reason, U.INPUT_UNAVAILABLE)
            self.assertEqual(values[q].missing_inputs, ((s.stream, Q.R_FRAME_RATE),))
        self.assertEqual(value(values[Q.GRID_SKIP_STEPS]), 0)  # no step was tested
        self.assertIs(cadence(s)[Q.COMMON_TIMESTAMP_SPACING], U.INSUFFICIENT_RECORDS)
        self.assertEqual(grid(avg_grid)[Q.GRID_EXACT_FRAMES], 1)


class CoarseTimeBaseTests(unittest.TestCase):
    def test_a_one_tick_period_is_exact(self):
        o, s = observe_video([0, 1, 2, 3], tb='1/60', r='60/1', avg='60/1')
        a = assess_grid(o, 0, s.grid_tests[0])
        self.assertEqual((a.placement, a.sequence, a.evidence_limits), (P.EXACT, (), (L.COARSE_TIME_BASE,)))

    def test_below_one_tick_per_period_placement_is_indeterminate_and_sequence_assessed(self):
        o, s = observe_video([0, 1, 2, 3], tb='1/40', r='60/1', avg='60/1')
        g = s.grid_tests[0]
        self.assertEqual((grid(g)[Q.GRID_SKIP_STEPS], grid(g)[Q.GRID_SKIPPED_POINTS]), (2, 2))
        a = assess_grid(o, 0, g)
        self.assertEqual((a.placement, a.sequence, a.evidence_limits),
                         (P.INDETERMINATE, (D.SKIPPED_POINTS,), (L.COARSE_TIME_BASE,)))

    def test_a_two_tick_period_with_a_halfway_offset(self):
        o, s = observe_video([0, 1], tb='1/30', r='15/1', avg='15/1')
        g = s.grid_tests[0]
        self.assertEqual(examples(g), [(K.OFF_POINT, 1, 1, 1, F(-1), 0)])
        self.assertEqual(assess_grid(o, 0, g).placement, P.INDETERMINATE)


class InputTests(unittest.TestCase):
    def missing(self, s, g):
        return {v.missing_inputs for v in g.values if isinstance(v, Unknown)
                and v.reason is U.INPUT_UNAVAILABLE}

    def test_each_unknown_input(self):
        cases = [  # (tb, r, avg, grid sources, missing per grid)
            (None, '30/1', '30/1', [(Q.TIME_BASE,)]),
            ('1/1000', None, '30/1', [(Q.R_FRAME_RATE,), ()]),
            (None, None, '30/1', [(Q.R_FRAME_RATE, Q.TIME_BASE), (Q.TIME_BASE,)]),
            ('1/1000', 'abc', '0/0', [(Q.R_FRAME_RATE,), (Q.AVG_FRAME_RATE,)]),
        ]
        for tb, r, avg, expected in cases:
            with self.subTest(tb=tb, r=r, avg=avg):
                o, s = observe_video([0, 33, 67], tb=tb, r=r, avg=avg)
                self.assertEqual(len(s.grid_tests), len(expected))
                for g, quantities in zip(s.grid_tests, expected):
                    want = {tuple((s.stream, q) for q in quantities)} if quantities else set()
                    self.assertEqual(self.missing(s, g), want)
                    if quantities:
                        self.assertIn(L.MISSING_INPUTS, assess_grid(o, 0, g).evidence_limits)
                        self.assertEqual(g.examples, ())

    def test_grid_source_groups(self):
        op = PassRef(ObservationOperation.new(), PassKind.METADATA)
        rate = lambda q, v: Reported(q, F(v), JSON_INTEGER, q.label, op)
        unknown = Unknown(Q.AVG_FRAME_RATE, U.NOT_REPORTED)
        r, avg = GridRateSource.R_FRAME_RATE, GridRateSource.AVG_FRAME_RATE
        self.assertEqual(grid_source_groups({r: rate(Q.R_FRAME_RATE, 30), avg: rate(Q.AVG_FRAME_RATE, 30)}),
                         ((r, avg),))
        self.assertEqual(grid_source_groups({r: rate(Q.R_FRAME_RATE, 4), avg: rate(Q.AVG_FRAME_RATE, 2)}),
                         ((r,), (avg,)))
        self.assertEqual(grid_source_groups({r: rate(Q.R_FRAME_RATE, 30), avg: unknown}), ((r,), (avg,)))


class StepTableTests(unittest.TestCase):
    def test_first_eight_distinct_steps_sorted_and_the_rest_outside(self):
        steps = [90, 10, 80, 20, 70, 30, 60, 40, 50, 10, 55, 90, 5]
        pts = [0]
        for step in steps:
            pts.append(pts[-1] + step)
        o, s = observe_video(pts)
        self.assertEqual([(e.step, e.steps) for e in s.presented_steps],
                         [(10, 2), (20, 1), (30, 1), (40, 1), (60, 1), (70, 1), (80, 1), (90, 2)])
        self.assertEqual(cadence(s)[Q.CADENCE_STEPS_OUTSIDE_TABLE], 3)
        self.assertEqual(sum(e.steps for e in s.presented_steps) + 3, len(steps))


class AvailabilityTests(unittest.TestCase):
    def test_an_incomplete_pass_with_frames_keeps_qualified_values(self):
        o, s = observe_video(F1[:10], exit_status=1)
        self.assertFalse(o.decoded_execution.completed)
        self.assertEqual(cadence(s)[Q.CADENCE_TESTED_STEPS], 9)
        self.assertIn(L.INCOMPLETE_PASS, assess_grid(o, 0, s.grid_tests[0]).evidence_limits)

    def test_an_incomplete_pass_without_frames_fails_every_value(self):
        o, s = observe_video((), exit_status=1)
        for v in s.cadence + s.grid_tests[0].values:
            self.assertIs(v.reason, U.FAILED)
        a = assess_grid(o, 0, s.grid_tests[0])
        self.assertEqual((a.placement, a.sequence), (P.INDETERMINATE, INDETERMINATE))
        self.assertEqual(a.evidence_limits, (L.INCOMPLETE_PASS, L.INSUFFICIENT_PLACEMENT_EVIDENCE,
                                             L.INSUFFICIENT_SEQUENCE_EVIDENCE))

    def test_a_completed_pass_without_frames(self):
        o, s = observe_video(())
        c = cadence(s)
        for q in (Q.CADENCE_TESTED_STEPS, Q.CADENCE_UNTESTED_STEPS, Q.COMMON_SPACING_OFFSETS):
            self.assertEqual(c[q], 0)
        self.assertIs(c[Q.MIN_INCREASING_PRESENTED_STEP], U.INSUFFICIENT_RECORDS)
        self.assertEqual(s.get(Q.CADENCE_TESTED_STEPS).qualification.records_considered, 0)

    def test_only_audio_and_off_streams_have_no_cadence(self):
        metadata = metadata_json(stream(0, r_frame_rate='30/1', avg_frame_rate='30/1'),
                                 stream(1, 'audio', 'aac', sample_rate='48000', channels=2))
        lines = video_lines([0, 33]) + [line for p in (0, 21) for line in frame(1, p, nb_samples=1024)]
        for selection in (DecodeSelection.AUDIO_ONLY, DecodeSelection.ALL):
            o = observe_decoded(metadata, lines, selection)[0]
            audio = o.stream(1)
            self.assertEqual((audio.cadence, audio.presented_steps, audio.grid_tests), ((), (), ()))
            self.assertEqual(bool(o.stream(0).grid_tests), selection is DecodeSelection.ALL)


class AccumulatorTests(unittest.TestCase):
    def accumulator(self):
        op = PassRef(ObservationOperation.new(), PassKind.METADATA)
        rates = {source: Reported(source.quantity, F(rate), JSON_INTEGER, source.value, op)
                 for source, rate in zip(GridRateSource, (60, 30))}
        return CadenceAccumulator(TimeBase(F(1, 1000)), rates)

    def test_rejects_anything_but_an_int_or_a_pts_skip_reason(self):
        acc = self.accumulator()
        for bad in (1.0, '3', None, S.FIRST_FRAME, F(1, 2)):
            with self.assertRaises(ObservationError):
                acc.add(0, bad)

    def test_retained_size_is_unchanged_after_a_million_frames(self):
        """Criterion 11a: skips, off-point frames, repeated points, backward steps, breaks and more than eight
        distinct steps; the retained collections stop growing once full."""
        acc = self.accumulator()
        pattern = [17, 16, 17, 50, 0, -5, 3, 1, 2, 4, 6, 33, 16, 17]

        def run(start, count):
            pts = start
            for ordinal in range(start, start + count):
                step = pattern[ordinal % len(pattern)]
                pts += step
                if ordinal % 97 == 0:
                    acc.break_adjacency()
                acc.add(ordinal, S.MISSING_PTS if ordinal % 101 == 0 else pts)
            return pts

        def size():
            grids = sum(sys.getsizeof(g.examples) + sum(sys.getsizeof(v) for v in g.examples.values())
                        for g in acc.grids)
            return (sys.getsizeof(acc.table), len(acc.table), grids,
                    sum(len(v) for g in acc.grids for v in g.examples.values()),
                    len(acc.step_skips.counts), len(acc.pts_skips.counts))

        run(0, 10_000)
        before = size()
        run(10_000, 1_000_000)
        self.assertEqual(size(), before)
        self.assertEqual(acc.count, 1_010_000)
        self.assertEqual(len(acc.table), 8)
        self.assertGreater(acc.outside, 0)
        for g in acc.grids:
            self.assertTrue(all(len(v) == 3 for v in g.examples.values()))


if __name__ == '__main__':
    unittest.main()


class BoundaryErrorPrivacyTests(unittest.TestCase):
    """Criterion 9: errors at the new boundaries are ObservationError with fixed text, never the rejected value,
    a cause or a context (PO1-R4, as PO2-I5)."""

    def test_rejected_values_are_not_quoted(self):
        secret = 'jdoe-private-diary'
        tb = TimeBase(F(1, 1000))
        accumulator = AccumulatorTests().accumulator()
        observations = observe_video([0, 33, 67])[0]
        cases = {
            'RationalTickLength': lambda: contracts.RationalTickLength(secret, tb),
            'PresentedStepCount': lambda: contracts.PresentedStepCount(secret, 1),
            'GridExample': lambda: contracts.GridExample(secret, 1, contracts.Ticks(1, tb), 1, F(0), 0),
            'GridTest': lambda: contracts.GridTest(secret, contracts.GridAnchor.FIRST_PRESENTED_PTS, ()),
            'add': lambda: accumulator.add(0, secret),
            'assess_grid observations': lambda: assess_grid(secret, 0, None),
            'assess_grid stream': lambda: assess_grid(observations, secret, None),
            'assess_grid grid test': lambda: assess_grid(observations, 0, secret),
        }
        for name, call in cases.items():
            with self.subTest(name):
                with self.assertRaises(ObservationError) as caught:
                    call()
                self.assertNotIn(secret, str(caught.exception))
                self.assertNotIn(secret, repr(caught.exception))
                self.assertEqual(len(caught.exception.args), 1)
                self.assertIsNone(caught.exception.__cause__)
                self.assertTrue(caught.exception.__suppress_context__ or caught.exception.__context__ is None)
