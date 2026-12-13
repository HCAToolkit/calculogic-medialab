"""Exact temporal values (issue #16, S5a): docs/ARCHITECTURE.md (temporal.py) and
docs/TEMPORAL_AND_MEDIA_IDENTITY.md sections 3.4-3.6 and worked examples 4.1-4.2."""
import dataclasses
import unittest
from decimal import Decimal
from fractions import Fraction as F
from calculogic_medialab.temporal import (CellConversion, ConversionOutcome as O, ConversionPolicy as P, FrameGrid,
                                          FrameRate, SourceRange, exact_seconds, ms_to_seconds, seconds_to_ms)

NTSC = F(30000, 1001)


def grid(rate=30, origin=0, cell_count=None):
    return FrameGrid(origin, FrameRate(rate), cell_count)


class ExactValueTests(unittest.TestCase):
    def test_exact_seconds_accepts_only_int_and_fraction(self):
        self.assertEqual(exact_seconds(2), 2)
        self.assertIsInstance(exact_seconds(2), F)
        self.assertEqual(exact_seconds(F(1, 30)), F(1, 30))
        for bad in (0.5, float('nan'), True, False, '1', '1/30', Decimal('0.1'), None, [1]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                exact_seconds(bad)

    def test_milliseconds_convert_exactly_or_fail(self):
        self.assertEqual(ms_to_seconds(33), F(33, 1000))
        self.assertEqual(seconds_to_ms(F(1001, 1000)), 1001)
        self.assertEqual(seconds_to_ms(F(-21, 1000)), -21)
        with self.assertRaisesRegex(ValueError, 'not a whole number of milliseconds'):
            seconds_to_ms(F(1, 30))  # 33.333... ms
        for bad in (True, 33.0, '33', F(33, 1)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ms_to_seconds(bad)

    def test_frame_rate_is_a_positive_exact_rational(self):
        self.assertEqual(FrameRate(30).value, 30)
        self.assertEqual(FrameRate(NTSC).value, NTSC)
        self.assertNotEqual(FrameRate(F(2997, 100)), FrameRate(NTSC))  # "29.97" is not 30000/1001
        self.assertEqual(F(2997, 100) - NTSC, F(-3, 100100))
        for bad in (0, -30, F(-1, 2), 29.97, True, '30/1', None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                FrameRate(bad)

    def test_values_are_immutable(self):
        g = grid()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            g.origin = F(1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            FrameRate(30).value = 25
        with self.assertRaises(dataclasses.FrozenInstanceError):
            g.cells_for(0, 1).cells = (0, 1)


class FrameGridTests(unittest.TestCase):
    def test_grid_construction_is_validated(self):
        for kwargs in ({'origin': 0.0, 'rate': FrameRate(30)}, {'origin': 0, 'rate': 30},
                       {'origin': 0, 'rate': FrameRate(30), 'cell_count': -1},
                       {'origin': 0, 'rate': FrameRate(30), 'cell_count': True},
                       {'origin': 0, 'rate': FrameRate(30), 'cell_count': 90.0}):
            with self.assertRaises(ValueError, msg=repr(kwargs)):
                FrameGrid(**kwargs)

    def test_time_of_index_is_exact_and_bounded(self):
        self.assertEqual(grid().time_of(1), F(1, 30))
        self.assertEqual(grid(NTSC).time_of(1), F(1001, 30000))
        self.assertEqual(grid(origin=F(1, 2)).time_of(15), 1)
        bounded = grid(cell_count=90)
        self.assertEqual(bounded.time_of(90), 3)  # the end boundary of the last cell
        for bad in (-1, 91, True, 1.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                bounded.time_of(bad)

    def test_malformed_requests_raise_instead_of_returning_an_outcome(self):
        g = grid()
        for start, end in ((1, 1), (2, 1), (0.0, 1), (0, '1')):
            with self.assertRaises(ValueError, msg=repr((start, end))):
                g.cells_for(start, end)
        with self.assertRaises(ValueError):
            g.cells_for(0, 1, 'inward')  # policies are named values, not strings


class ConversionOutcomeTests(unittest.TestCase):
    def test_example_4_1_one_boundary_at_30_fps(self):
        g = grid()
        start, end = ms_to_seconds(33), ms_to_seconds(67)
        self.assertEqual(g.time_of(1), F(100, 3) / 1000)
        exact = g.cells_for(start, end)
        self.assertEqual((exact.outcome, exact.cells, exact.policy), (O.NOT_ON_GRID, None, P.EXACT))
        self.assertEqual((exact.requested_start, exact.requested_end), (start, end))
        inward = g.cells_for(start, end, P.INWARD)
        self.assertEqual((inward.outcome, inward.cells), (O.QUANTIZED, (1, 2)))
        self.assertEqual((inward.start_residual, inward.end_residual), (F(1, 3000), F(-1, 3000)))
        outward = g.cells_for(start, end, P.OUTWARD)
        self.assertEqual((outward.outcome, outward.cells), (O.QUANTIZED, (0, 3)))
        self.assertEqual((outward.start_residual, outward.end_residual), (F(-33, 1000), F(33, 1000)))
        none = g.cells_for(ms_to_seconds(10), ms_to_seconds(20), P.INWARD)
        self.assertEqual((none.outcome, none.cells, none.start_residual), (O.NO_ELIGIBLE_FRAMES, None, None))

    def test_example_4_2_fractional_rate(self):
        g = grid(NTSC)
        self.assertEqual(g.cells_for(1, 2).outcome, O.NOT_ON_GRID)
        inward = g.cells_for(1, 2, P.INWARD)
        self.assertEqual((inward.outcome, inward.cells), (O.QUANTIZED, (30, 59)))
        self.assertEqual(g.time_of(59) - g.time_of(30), F(29029, 30000))
        outward = g.cells_for(1, 2, P.OUTWARD)
        self.assertEqual((outward.outcome, outward.cells), (O.QUANTIZED, (29, 60)))
        self.assertEqual(g.time_of(60) - g.time_of(29), F(31031, 30000))
        self.assertEqual((inward.start_residual, inward.end_residual), (F(1, 1000), F(-941, 30000)))
        self.assertEqual((outward.start_residual, outward.end_residual), (F(-971, 30000), F(1, 500)))
        # Integer milliseconds meet this grid only every 30 frames (1001 ms).
        self.assertEqual(seconds_to_ms(g.time_of(30)), 1001)
        with self.assertRaises(ValueError):
            seconds_to_ms(g.time_of(29))

    def test_exact_ranges_carry_zero_residuals(self):
        result = grid().cells_for(0, 1)
        self.assertEqual((result.outcome, result.cells, result.start_residual, result.end_residual),
                         (O.EXACT, (0, 30), 0, 0))
        for policy in (P.INWARD, P.OUTWARD):  # already on the grid: every policy agrees
            self.assertEqual(grid().cells_for(0, 1, policy).outcome, O.EXACT)

    def test_origin_shifts_the_grid(self):
        g = grid(origin=F(1, 2))
        self.assertEqual(g.cells_for(F(1, 2), 1).cells, (0, 15))
        self.assertEqual(g.cells_for(0, 1).outcome, O.OUT_OF_BOUNDS)  # starts before the origin

    def test_bounds_are_checked_on_the_requested_range_first(self):
        g = grid(cell_count=90)  # 3 s
        self.assertEqual(g.cells_for(0, 3).cells, (0, 90))
        for start, end in ((2, 4), (F(-1, 10), 1), (F(29, 10), F(31, 10))):
            for policy in P:
                result = g.cells_for(start, end, policy)
                self.assertEqual((result.outcome, result.cells), (O.OUT_OF_BOUNDS, None), (start, end, policy))
        self.assertEqual(grid().cells_for(F(-1, 10), 1).outcome, O.OUT_OF_BOUNDS)  # unbounded grids still start at the origin

    def test_v1_frame_bounds_agree_with_the_exact_policy(self):
        g = grid()
        for start in range(0, 2001):
            end = start + 100
            result = g.cells_for(ms_to_seconds(start), ms_to_seconds(end))
            try:
                expected = SourceRange(start, end).frame_bounds_30()
            except ValueError:
                self.assertEqual(result.outcome, O.NOT_ON_GRID, start)
            else:
                self.assertEqual((result.outcome, result.cells), (O.EXACT, expected), start)

    def test_exact_policy_rejects_either_endpoint_off_the_grid(self):
        for start, end in ((0, F(1, 60)), (F(1, 60), F(1, 30))):
            self.assertEqual(grid().cells_for(start, end).outcome, O.NOT_ON_GRID, (start, end))

    def test_inward_inside_one_cell_has_no_eligible_frames(self):
        g = grid()
        self.assertEqual(g.cells_for(F(1, 90), F(2, 90), P.INWARD).outcome, O.NO_ELIGIBLE_FRAMES)
        outward = g.cells_for(F(1, 90), F(2, 90), P.OUTWARD)
        self.assertEqual((outward.outcome, outward.cells), (O.QUANTIZED, (0, 1)))

    def test_zero_cell_grid_has_only_its_origin_boundary(self):
        g = grid(origin=F(1, 2), cell_count=0)
        self.assertEqual(g.time_of(0), F(1, 2))
        with self.assertRaises(ValueError):
            g.time_of(1)
        for policy in P:
            self.assertEqual(g.cells_for(F(1, 2), 1, policy).outcome, O.OUT_OF_BOUNDS)

    def test_negative_origin(self):
        g = grid(origin=F(-2, 3), cell_count=40)
        self.assertEqual(g.time_of(20), 0)
        result = g.cells_for(F(-2, 3), 0)
        self.assertEqual((result.outcome, result.cells), (O.EXACT, (0, 20)))
        self.assertEqual(g.cells_for(-1, 0).outcome, O.OUT_OF_BOUNDS)


class ConversionResultInvariantTests(unittest.TestCase):
    """A result built directly cannot hold a state cells_for would never return (PR #17 review, P1)."""

    def build(self, **changes):
        fields = dict(requested_start=F(1, 3000), requested_end=F(1, 15), policy=P.OUTWARD, outcome=O.QUANTIZED,
                      cells=(0, 2), start_residual=F(-1, 3000), end_residual=F(0))
        fields.update(changes)
        return CellConversion(**fields)

    def test_valid_results_construct_and_normalize_to_fractions(self):
        result = self.build(requested_start=0, requested_end=1, policy=P.EXACT, outcome=O.EXACT, cells=(0, 30),
                            start_residual=0, end_residual=0)
        self.assertIsInstance(result.requested_start, F)
        self.assertIsInstance(result.start_residual, F)
        self.assertEqual(self.build(), grid().cells_for(F(1, 3000), F(1, 15), P.OUTWARD))
        for outcome, policy in ((O.NOT_ON_GRID, P.EXACT), (O.NO_ELIGIBLE_FRAMES, P.INWARD), (O.OUT_OF_BOUNDS, P.OUTWARD)):
            self.build(outcome=outcome, policy=policy, cells=None, start_residual=None, end_residual=None)

    def test_reviewer_reproduction_is_rejected(self):
        with self.assertRaises(ValueError):
            CellConversion(0.5, 0, P.EXACT, O.EXACT)

    def test_cells_must_be_an_immutable_ordered_pair(self):
        for cells in ([0, 2], (0,), (0, 1, 2), (2, 0), (1, 1), (-1, 2), (True, 2), (0.0, 2), None):
            with self.assertRaises(ValueError, msg=cells):
                self.build(cells=cells)

    def test_requested_range_policy_and_outcome_are_validated(self):
        for changes in (dict(requested_start=0.0), dict(requested_end='1/15'), dict(requested_end=F(1, 3000)),
                        dict(requested_end=0), dict(policy='outward'), dict(outcome='quantized')):
            with self.assertRaises(ValueError, msg=changes):
                self.build(**changes)

    def test_residuals_match_the_outcome_and_policy(self):
        for changes in (dict(start_residual=None), dict(end_residual=0.0),
                        dict(start_residual=F(0)),                        # quantized needs a non-zero residual
                        dict(start_residual=F(1, 3000)),                  # outward cannot start late
                        dict(end_residual=F(-1, 100)),                    # outward cannot end early
                        dict(policy=P.INWARD),                            # inward cannot start early
                        dict(policy=P.EXACT),                             # exact never quantizes
                        dict(outcome=O.EXACT)):                           # exact needs zero residuals
            with self.assertRaises(ValueError, msg=changes):
                self.build(**changes)

    def test_realized_interval_is_nonempty_and_residuals_are_under_one_cell(self):
        cases = (
            dict(requested_start=0, requested_end=1, policy=P.INWARD, cells=(1, 2),          # reversed: [3/4, 1/4)
                 start_residual=F(3, 4), end_residual=F(-3, 4)),
            dict(requested_start=0, requested_end=1, policy=P.INWARD, cells=(1, 2),          # empty: [1/2, 1/2)
                 start_residual=F(1, 2), end_residual=F(-1, 2)),
            dict(requested_start=0, requested_end=3, policy=P.INWARD, cells=(1, 3),          # implied width 1
                 start_residual=F(1), end_residual=F(0)),
            dict(requested_start=1, requested_end=2, policy=P.OUTWARD, cells=(0, 2),         # implied width 1
                 start_residual=F(-1), end_residual=F(0)),
        )
        for changes in cases:
            with self.assertRaises(ValueError, msg=changes):
                self.build(**changes)
        # Just under one cell is the largest residual a policy can produce.
        self.build(requested_start=F(1, 1000), requested_end=1, policy=P.INWARD, outcome=O.QUANTIZED,
                   cells=(1, 30), start_residual=F(1, 30) - F(1, 1000), end_residual=F(0))

    def test_failed_outcomes_carry_no_payload_and_match_their_policy(self):
        failed = dict(cells=None, start_residual=None, end_residual=None)
        for outcome, policy in ((O.NOT_ON_GRID, P.INWARD), (O.NOT_ON_GRID, P.OUTWARD),
                                (O.NO_ELIGIBLE_FRAMES, P.EXACT), (O.NO_ELIGIBLE_FRAMES, P.OUTWARD)):
            with self.assertRaises(ValueError, msg=(outcome, policy)):
                self.build(outcome=outcome, policy=policy, **failed)
        for payload in (dict(cells=(0, 2)), dict(start_residual=F(0)), dict(end_residual=F(0))):
            with self.assertRaises(ValueError, msg=payload):
                self.build(outcome=O.OUT_OF_BOUNDS, **{**failed, **payload})


if __name__ == '__main__':
    unittest.main()
