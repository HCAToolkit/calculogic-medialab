"""Exact temporal values (issue #16, S5a): docs/ARCHITECTURE.md (temporal.py) and
docs/TEMPORAL_AND_MEDIA_IDENTITY.md sections 3.4-3.6 and worked examples 4.1-4.2."""
import dataclasses
import unittest
from decimal import Decimal
from fractions import Fraction as F
from calculogic_medialab.temporal import (ConversionOutcome as O, ConversionPolicy as P, FrameGrid, FrameRate,
                                          SourceRange, exact_seconds, ms_to_seconds, seconds_to_ms)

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


if __name__ == '__main__':
    unittest.main()
