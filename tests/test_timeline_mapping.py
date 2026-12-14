"""Time domains and translation mappings (issue #24, S5d).

Contract: docs/ARCHITECTURE.md (temporal.py, mapping.py) and docs/TEMPORAL_AND_MEDIA_IDENTITY.md
sections 3.1, 3.2, 3.7, 4.4 and 4.7. Synthetic values only.
"""
import unittest
from fractions import Fraction
from calculogic_medialab.temporal import DomainKey, DomainKind, MediaTime, OperationScope, TimeRange
from calculogic_medialab.mapping import (MappingSegment, PointLookup, PointMapping, RangeFragment,
                                         RangeProjection, TranslationMapping)

SCOPE = OperationScope('synthetic test')
SRC = DomainKey(DomainKind.SOURCE, SCOPE)
EDT = DomainKey(DomainKind.EDITED, SCOPE)


def seg(occurrence, start, end, to_start, a=SRC, b=EDT):
    return MappingSegment(occurrence, TimeRange(a, start, end), TimeRange(b, to_start, to_start + (end - start)))


def readme_mapping():
    """Section 4.4: README keep ranges [30, 46), [50, 52), [56, 90) s laid end to end."""
    return TranslationMapping(SRC, EDT, (seg('k1', 30, 46, 0), seg('k2', 50, 52, 16), seg('k3', 56, 90, 18)))


def at(domain, seconds):
    return MediaTime(domain, seconds)


class DomainValueTests(unittest.TestCase):
    def test_scope_equality_is_identity(self):
        other = OperationScope('synthetic test')
        self.assertEqual(SCOPE, SCOPE)
        self.assertNotEqual(SCOPE, other)
        self.assertNotEqual(DomainKey(DomainKind.SOURCE, SCOPE), DomainKey(DomainKind.SOURCE, other))
        self.assertEqual(DomainKey(DomainKind.SOURCE, SCOPE), SRC)
        self.assertNotEqual(SRC, EDT)

    def test_domain_kinds_are_the_six_of_section_3_2(self):
        self.assertEqual([k.value for k in DomainKind], ['sample', 'source', 'session', 'edited', 'output', 'published'])

    def test_invalid_domain_values_rejected(self):
        for build in (lambda: OperationScope(''), lambda: OperationScope(1),
                      lambda: DomainKey('source', SCOPE), lambda: DomainKey(DomainKind.SOURCE, 'scope'),
                      lambda: DomainKey(DomainKind.SOURCE, None)):
            with self.subTest(build=build), self.assertRaises(ValueError):
                build()

    def test_exact_values_only(self):
        for bad in (1.5, True, '1', None, float('nan')):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    MediaTime(SRC, bad)
                with self.assertRaises(ValueError):
                    TimeRange(SRC, 0, bad)
        self.assertEqual(MediaTime(SRC, 3).seconds, Fraction(3))
        self.assertIs(type(TimeRange(SRC, 0, 1).end), Fraction)
        with self.assertRaises(ValueError):
            MediaTime('source', 1)

    def test_time_range_is_nonempty_and_half_open(self):
        for start, end in ((1, 1), (2, 1)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                TimeRange(SRC, start, end)
        self.assertEqual(TimeRange(SRC, Fraction(1, 3), 1).duration, Fraction(2, 3))


class SegmentAndMappingInvariantTests(unittest.TestCase):
    def test_segment_invariants(self):
        good = TimeRange(SRC, 0, 2)
        cases = {
            'empty occurrence': lambda: MappingSegment('', good, TimeRange(EDT, 0, 2)),
            'non-string occurrence': lambda: MappingSegment(1, good, TimeRange(EDT, 0, 2)),
            'duration changes': lambda: MappingSegment('k', good, TimeRange(EDT, 0, 3)),
            'same domain': lambda: MappingSegment('k', good, TimeRange(SRC, 5, 7)),
            'not a range': lambda: MappingSegment('k', (0, 2), TimeRange(EDT, 0, 2)),
        }
        for name, build in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                build()
        self.assertEqual(seg('k', 50, 52, 16).offset, -34)

    def test_mapping_invariants(self):
        other = DomainKey(DomainKind.SOURCE, OperationScope('other'))
        cases = {
            'same domains': lambda: TranslationMapping(SRC, SRC, ()),
            'segment in another domain': lambda: TranslationMapping(other, EDT, (seg('k1', 0, 1, 0),)),
            'duplicate occurrence': lambda: TranslationMapping(SRC, EDT, (seg('k1', 0, 1, 0), seg('k1', 2, 3, 1))),
            'segments not a tuple': lambda: TranslationMapping(SRC, EDT, [seg('k1', 0, 1, 0)]),
            'not a segment': lambda: TranslationMapping(SRC, EDT, (('k1', 0, 1),)),
            'domain not a key': lambda: TranslationMapping('source', EDT, ()),
        }
        for name, build in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                build()

    def test_empty_mapping_is_a_known_relation_with_nothing_mapped(self):
        mapping = TranslationMapping(SRC, EDT, ())
        self.assertEqual(mapping.forward(at(SRC, 1)).results, ())
        projection = mapping.project(TimeRange(SRC, 0, 1))
        self.assertEqual((projection.fragments, projection.unmapped), ((), (TimeRange(SRC, 0, 1),)))


class PointLookupTests(unittest.TestCase):
    def test_forward_maps_retained_source_points(self):
        mapping = readme_mapping()
        for source, occurrence, edited in ((30, 'k1', 0), (31, 'k1', 1), (45, 'k1', 15),
                                           (50, 'k2', 16), (51, 'k2', 17), (56, 'k3', 18), (63, 'k3', 25)):
            with self.subTest(source=source):
                lookup = mapping.forward(at(SRC, source))
                self.assertEqual(lookup.results, (PointMapping(occurrence, at(EDT, edited)),))
                self.assertTrue(lookup.mapped)
                self.assertEqual(lookup.query, at(SRC, source))

    def test_removed_source_points_are_unmapped(self):
        mapping = readme_mapping()
        for source in (0, 29, 46, 47, 49, 52, 55, Fraction(9201, 200)):
            with self.subTest(source=source):
                lookup = mapping.forward(at(SRC, source))
                self.assertEqual(lookup.results, ())
                self.assertFalse(lookup.mapped)

    def test_reverse_at_edited_cut_boundaries_belongs_to_starting_segment(self):
        mapping = readme_mapping()
        for edited, occurrence, source in ((0, 'k1', 30), (16, 'k2', 50), (18, 'k3', 56),
                                           (Fraction(31, 2), 'k1', Fraction(91, 2))):
            with self.subTest(edited=edited):
                self.assertEqual(mapping.reverse(at(EDT, edited)).results, (PointMapping(occurrence, at(SRC, source)),))

    def test_exclusive_terminal_boundaries(self):
        mapping = readme_mapping()
        self.assertEqual(mapping.forward(at(SRC, 90)).results, ())
        self.assertEqual(mapping.reverse(at(EDT, 52)).results, ())
        just_before = Fraction(52) - Fraction(1, 10**12)
        self.assertEqual(mapping.reverse(at(EDT, just_before)).results, (PointMapping('k3', at(SRC, 90 - Fraction(1, 10**12))),))
        self.assertEqual(mapping.reverse(at(EDT, -1)).results, ())

    def test_many_valued_forward_results_follow_segment_order(self):
        # Section 4.4 reuse example: not producible from edit plan v1, but the mapping must represent it.
        reuse = TranslationMapping(SRC, EDT, (seg('r1', 10, 15, 0), seg('r2', 10, 15, 8)))
        self.assertEqual(reuse.forward(at(SRC, 12)).results,
                         (PointMapping('r1', at(EDT, 2)), PointMapping('r2', at(EDT, 10))))
        self.assertEqual(reuse.reverse(at(EDT, 10)).results, (PointMapping('r2', at(SRC, 12)),))
        swapped = TranslationMapping(SRC, EDT, (seg('r2', 10, 15, 8), seg('r1', 10, 15, 0)))
        self.assertEqual([r.occurrence for r in swapped.forward(at(SRC, 12)).results], ['r2', 'r1'])

    def test_domain_mismatch_is_rejected_not_unmapped(self):
        mapping = readme_mapping()
        foreign = DomainKey(DomainKind.SOURCE, OperationScope('synthetic test'))
        for call in (lambda: mapping.forward(at(EDT, 1)), lambda: mapping.reverse(at(SRC, 31)),
                     lambda: mapping.forward(at(foreign, 31)), lambda: mapping.project(TimeRange(EDT, 0, 1)),
                     lambda: mapping.project(TimeRange(foreign, 30, 31)), lambda: mapping.forward(31)):
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()

    def test_exact_arithmetic_without_rounding(self):
        third = Fraction(1, 3)
        mapping = TranslationMapping(SRC, EDT, (seg('t1', third, 1 + third, Fraction(1, 7)),))
        result = mapping.forward(at(SRC, Fraction(1, 2))).results[0].time.seconds
        self.assertEqual(result, Fraction(1, 2) - third + Fraction(1, 7))
        self.assertIs(type(result), Fraction)
        self.assertEqual(mapping.forward(at(SRC, third)).results[0].time.seconds, Fraction(1, 7))
        self.assertEqual(mapping.forward(at(SRC, 1 + third)).results, ())


class RangeProjectionTests(unittest.TestCase):
    def test_segment_crossing_removed_material(self):
        # Section 4.4: source [44, 51) -> edited [14, 16) (k1) and [16, 17) (k2); [46, 50) unmapped.
        projection = readme_mapping().project(TimeRange(SRC, 44, 51))
        self.assertEqual(projection.fragments, (
            RangeFragment('k1', TimeRange(SRC, 44, 46), TimeRange(EDT, 14, 16)),
            RangeFragment('k2', TimeRange(SRC, 50, 51), TimeRange(EDT, 16, 17))))
        self.assertEqual(projection.unmapped, (TimeRange(SRC, 46, 50),))

    def test_fully_removed_and_fully_retained_ranges(self):
        mapping = readme_mapping()
        removed = mapping.project(TimeRange(SRC, 46, 50))
        self.assertEqual((removed.fragments, removed.unmapped), ((), (TimeRange(SRC, 46, 50),)))
        retained = mapping.project(TimeRange(SRC, 60, 70))
        self.assertEqual(retained.fragments, (RangeFragment('k3', TimeRange(SRC, 60, 70), TimeRange(EDT, 22, 32)),))
        self.assertEqual(retained.unmapped, ())

    def test_range_spanning_everything_reports_every_gap_in_order(self):
        projection = readme_mapping().project(TimeRange(SRC, 0, 100))
        self.assertEqual([f.occurrence for f in projection.fragments], ['k1', 'k2', 'k3'])
        self.assertEqual(projection.unmapped, (TimeRange(SRC, 0, 30), TimeRange(SRC, 46, 50),
                                               TimeRange(SRC, 52, 56), TimeRange(SRC, 90, 100)))

    def test_adjacent_segments_keep_separate_provenance(self):
        mapping = TranslationMapping(SRC, EDT, (seg('k1', 0, 2, 0), seg('k2', 2, 4, 2)))
        projection = mapping.project(TimeRange(SRC, 1, 3))
        self.assertEqual(projection.fragments, (
            RangeFragment('k1', TimeRange(SRC, 1, 2), TimeRange(EDT, 1, 2)),
            RangeFragment('k2', TimeRange(SRC, 2, 3), TimeRange(EDT, 2, 3))))
        self.assertEqual(projection.unmapped, ())
        self.assertEqual(mapping.forward(at(SRC, 2)).results, (PointMapping('k2', at(EDT, 2)),))

    def test_overlapping_segments_give_one_fragment_each(self):
        mapping = TranslationMapping(SRC, EDT, (seg('r1', 10, 15, 0), seg('r2', 10, 15, 8)))
        projection = mapping.project(TimeRange(SRC, 9, 11))
        self.assertEqual(projection.fragments, (
            RangeFragment('r1', TimeRange(SRC, 10, 11), TimeRange(EDT, 0, 1)),
            RangeFragment('r2', TimeRange(SRC, 10, 11), TimeRange(EDT, 8, 9))))
        self.assertEqual(projection.unmapped, (TimeRange(SRC, 9, 10),))

    def test_inverse_swaps_domains_and_keeps_order(self):
        inverse = readme_mapping().inverse()
        self.assertEqual((inverse.from_domain, inverse.to_domain), (EDT, SRC))
        self.assertEqual([s.occurrence for s in inverse.segments], ['k1', 'k2', 'k3'])
        projection = inverse.project(TimeRange(EDT, 15, 17))
        self.assertEqual(projection.fragments, (
            RangeFragment('k1', TimeRange(EDT, 15, 16), TimeRange(SRC, 45, 46)),
            RangeFragment('k2', TimeRange(EDT, 16, 17), TimeRange(SRC, 50, 51))))
        self.assertEqual(inverse.inverse(), readme_mapping())

    def test_results_are_deterministic(self):
        first = readme_mapping().project(TimeRange(SRC, 0, 100))
        second = readme_mapping().project(TimeRange(SRC, 0, 100))
        self.assertEqual(first, second)
        self.assertEqual(readme_mapping().forward(at(SRC, 51)), readme_mapping().forward(at(SRC, 51)))


class ResultInvariantTests(unittest.TestCase):
    def test_empty_results_keep_their_destination_domain(self):
        mapping = readme_mapping()
        self.assertEqual(mapping.forward(at(SRC, 47)).to_domain, EDT)
        self.assertEqual(mapping.reverse(at(EDT, 52)).to_domain, SRC)
        removed = mapping.project(TimeRange(SRC, 46, 50))
        self.assertEqual((removed.fragments, removed.to_domain), ((), EDT))
        self.assertEqual(TranslationMapping(SRC, EDT, ()).project(TimeRange(SRC, 0, 1)).to_domain, EDT)

    def test_point_lookup_invariants(self):
        query = at(SRC, 1)
        out = DomainKey(DomainKind.OUTPUT, SCOPE)
        self.assertEqual(PointLookup(query, EDT, ()).results, ())
        cases = {
            'results not a tuple': lambda: PointLookup(query, EDT, [PointMapping('k1', at(EDT, 1))]),
            'duplicate occurrence': lambda: PointLookup(query, EDT, (PointMapping('k1', at(EDT, 1)), PointMapping('k1', at(EDT, 2)))),
            'to_domain is query domain': lambda: PointLookup(query, SRC, ()),
            'result outside to_domain': lambda: PointLookup(query, EDT, (PointMapping('k1', at(out, 1)),)),
            'mixed result domains': lambda: PointLookup(query, EDT, (PointMapping('k1', at(EDT, 1)), PointMapping('k2', at(out, 1)))),
            'to_domain not a key': lambda: PointLookup(query, 'edited', ()),
            'empty occurrence': lambda: PointMapping('', at(EDT, 1)),
            'query not a time': lambda: PointLookup(1, EDT, ()),
        }
        for name, build in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                build()

    def test_range_fragment_invariants(self):
        with self.assertRaises(ValueError):
            RangeFragment('k1', TimeRange(SRC, 0, 1), TimeRange(EDT, 0, 2))

    def test_range_projection_must_cover_the_query_exactly(self):
        query = TimeRange(SRC, 0, 4)
        frag = RangeFragment('k1', TimeRange(SRC, 1, 2), TimeRange(EDT, 0, 1))
        out = DomainKey(DomainKind.OUTPUT, SCOPE)
        valid = RangeProjection(query, EDT, (frag,), (TimeRange(SRC, 0, 1), TimeRange(SRC, 2, 4)))
        self.assertEqual(valid.unmapped[1], TimeRange(SRC, 2, 4))
        overlapping = RangeProjection(TimeRange(SRC, 1, 2), EDT, (frag, RangeFragment('k2', TimeRange(SRC, 1, 2), TimeRange(EDT, 5, 6))), ())
        self.assertEqual(len(overlapping.fragments), 2)
        cases = {
            'gap left uncovered': (query, EDT, (frag,), (TimeRange(SRC, 0, 1),)),
            'unmapped overlaps fragment': (query, EDT, (frag,), (TimeRange(SRC, 0, 2), TimeRange(SRC, 2, 4))),
            'unmapped not maximal': (query, EDT, (frag,), (TimeRange(SRC, 0, 1), TimeRange(SRC, 2, 3), TimeRange(SRC, 3, 4))),
            'unmapped out of order': (query, EDT, (frag,), (TimeRange(SRC, 2, 4), TimeRange(SRC, 0, 1))),
            'fragment outside query': (TimeRange(SRC, 1, 2), EDT, (RangeFragment('k1', TimeRange(SRC, 1, 3), TimeRange(EDT, 0, 2)),), ()),
            'fragment in another domain': (query, SRC, (RangeFragment('k1', TimeRange(EDT, 1, 2), TimeRange(SRC, 0, 1)),),
                                           (TimeRange(SRC, 0, 4),)),
            'fragment outside to_domain': (query, out, (frag,), (TimeRange(SRC, 0, 1), TimeRange(SRC, 2, 4))),
            'to_domain is query domain': (TimeRange(SRC, 0, 1), SRC, (), (TimeRange(SRC, 0, 1),)),
            'duplicate occurrence': (query, EDT, (frag, RangeFragment('k1', TimeRange(SRC, 1, 2), TimeRange(EDT, 5, 6))),
                                     (TimeRange(SRC, 0, 1), TimeRange(SRC, 2, 4))),
            'covers beyond query': (TimeRange(SRC, 1, 2), EDT, (frag,), (TimeRange(SRC, 2, 3),)),
            'lists not tuples': (query, EDT, [frag], [TimeRange(SRC, 0, 1), TimeRange(SRC, 2, 4)]),
        }
        for name, args in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                RangeProjection(*args)


if __name__ == '__main__':
    unittest.main()
