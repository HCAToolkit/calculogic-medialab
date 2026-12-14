"""Translation mappings between two time domains; see docs/ARCHITECTURE.md (mapping.py) and
docs/TEMPORAL_AND_MEDIA_IDENTITY.md sections 3.7, 4.4 and 4.7.

Pure values with no I/O, depending only on temporal values. A mapping is exact arithmetic, not evidence.
Not implemented here: composition, rate scaling (U9), sessions and serialization (U1).
"""
from dataclasses import dataclass
from .temporal import DomainKey, MediaTime, TimeRange


def _occurrence(value):
    if type(value) is not str or not value:
        raise ValueError(f'Expected a nonempty occurrence identifier, not {value!r}')
    return value


def _tuple_of(value, kind, what):
    if type(value) is not tuple or not all(isinstance(item, kind) for item in value):
        raise ValueError(f'Expected {what} as a tuple of {kind.__name__}, not {value!r}')
    return value


def _domain(value, what):
    if not isinstance(value, DomainKey):
        raise ValueError(f'Expected {what} as a DomainKey, not {value!r}')
    return value


def _unique_occurrences(items):
    occurrences = [item.occurrence for item in items]
    if len(set(occurrences)) != len(occurrences):
        raise ValueError(f'Occurrence identifiers must be unique: {occurrences}')


def _merged(ranges):
    """Sorted, maximal (start, end) pairs covering the given ranges of one domain."""
    merged = []
    for start, end in sorted((r.start, r.end) for r in ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(pair) for pair in merged]


@dataclass(frozen=True)
class _Translation:
    """A constant-offset, duration-preserving translation between ranges in two different domains."""
    occurrence: str
    from_range: TimeRange
    to_range: TimeRange

    def __post_init__(self):
        _occurrence(self.occurrence)
        if not isinstance(self.from_range, TimeRange) or not isinstance(self.to_range, TimeRange):
            raise ValueError('Expected from_range and to_range as TimeRange values')
        if self.from_range.domain == self.to_range.domain:
            raise ValueError('A translation relates two different domains')
        if self.from_range.duration != self.to_range.duration:
            raise ValueError('A translation preserves duration: both ranges must be equally long')

    @property
    def offset(self):
        return self.to_range.start - self.from_range.start


class MappingSegment(_Translation):
    """One occurrence of a translation in a mapping."""


class RangeFragment(_Translation):
    """The part of one segment occurrence that a projected range covers."""


@dataclass(frozen=True)
class PointMapping:
    occurrence: str
    time: MediaTime

    def __post_init__(self):
        _occurrence(self.occurrence)
        if not isinstance(self.time, MediaTime):
            raise ValueError(f'Expected a MediaTime, not {self.time!r}')


@dataclass(frozen=True)
class PointLookup:
    """Zero or more results in to_domain, in segment order. Zero means unmapped: never snapped to a nearby
    point. The query domain and to_domain name the relation even when there are no results."""
    query: MediaTime
    to_domain: DomainKey
    results: tuple

    def __post_init__(self):
        if not isinstance(self.query, MediaTime):
            raise ValueError(f'Expected a MediaTime query, not {self.query!r}')
        if _domain(self.to_domain, 'to_domain') == self.query.domain:
            raise ValueError('to_domain must differ from the query domain')
        _tuple_of(self.results, PointMapping, 'results')
        _unique_occurrences(self.results)
        if any(result.time.domain != self.to_domain for result in self.results):
            raise ValueError('Every result must be in to_domain')

    @property
    def mapped(self):
        return bool(self.results)


@dataclass(frozen=True)
class RangeProjection:
    """Fragments (at most one per segment, in segment order) and unmapped parts (maximal, in position
    order) that together cover the query exactly. Fragments are never merged or stretched over a gap; they may
    overlap one another in a many-valued relation, but never an unmapped part."""
    query: TimeRange
    to_domain: DomainKey
    fragments: tuple
    unmapped: tuple

    def __post_init__(self):
        if not isinstance(self.query, TimeRange):
            raise ValueError(f'Expected a TimeRange query, not {self.query!r}')
        if _domain(self.to_domain, 'to_domain') == self.query.domain:
            raise ValueError('to_domain must differ from the query domain')
        _tuple_of(self.fragments, RangeFragment, 'fragments')
        _tuple_of(self.unmapped, TimeRange, 'unmapped parts')
        _unique_occurrences(self.fragments)
        covered = [f.from_range for f in self.fragments]
        if any(f.to_range.domain != self.to_domain for f in self.fragments):
            raise ValueError('Every fragment must map into to_domain')
        if any(r.domain != self.query.domain for r in (*covered, *self.unmapped)):
            raise ValueError('Fragments and unmapped parts must be in the query domain')
        if [(r.start, r.end) for r in self.unmapped] != _merged(self.unmapped):
            raise ValueError('Unmapped parts must be sorted, disjoint and maximal')
        if any(u.start < c.end and c.start < u.end for u in self.unmapped for c in covered):
            raise ValueError('An unmapped part cannot overlap a fragment')
        if _merged((*covered, *self.unmapped)) != [(self.query.start, self.query.end)]:
            raise ValueError('Fragments and unmapped parts must cover the query exactly')


@dataclass(frozen=True)
class TranslationMapping:
    """An ordered tuple of segments from one domain to another. Segment order is the declared order and every
    result follows it. Overlap is allowed on either side, so partial and many-valued relations fit."""
    from_domain: DomainKey
    to_domain: DomainKey
    segments: tuple

    def __post_init__(self):
        _domain(self.from_domain, 'from_domain')
        _domain(self.to_domain, 'to_domain')
        if self.from_domain == self.to_domain:
            raise ValueError('A mapping relates two different domains')
        _tuple_of(self.segments, MappingSegment, 'segments')
        if any(s.from_range.domain != self.from_domain or s.to_range.domain != self.to_domain for s in self.segments):
            raise ValueError('Every segment must map from_domain to to_domain')
        _unique_occurrences(self.segments)

    def _check(self, value, kind, domain):
        if not isinstance(value, kind):
            raise ValueError(f'Expected a {kind.__name__}, not {value!r}')
        if value.domain != domain:
            raise ValueError(f'Domain mismatch: the query is not in this mapping\'s {domain.kind.value} domain')
        return value

    def forward(self, time):
        """Every image of a from-domain time, in segment order."""
        self._check(time, MediaTime, self.from_domain)
        t = time.seconds
        return PointLookup(time, self.to_domain, tuple(PointMapping(s.occurrence, MediaTime(self.to_domain, t + s.offset))
                                       for s in self.segments if s.from_range.start <= t < s.from_range.end))

    def reverse(self, time):
        """Every preimage of a to-domain time, in segment order."""
        self._check(time, MediaTime, self.to_domain)
        return self.inverse().forward(time)

    def project(self, time_range):
        """The fragments of a from-domain range, in segment order, and its unmapped parts, in position order."""
        query = self._check(time_range, TimeRange, self.from_domain)
        fragments = []
        for s in self.segments:
            start, end = max(query.start, s.from_range.start), min(query.end, s.from_range.end)
            if start < end:
                fragments.append(RangeFragment(s.occurrence, TimeRange(self.from_domain, start, end),
                                               TimeRange(self.to_domain, start + s.offset, end + s.offset)))
        unmapped, cursor = [], query.start
        for start, end in _merged(f.from_range for f in fragments):
            if cursor < start:
                unmapped.append(TimeRange(self.from_domain, cursor, start))
            cursor = end
        if cursor < query.end:
            unmapped.append(TimeRange(self.from_domain, cursor, query.end))
        return RangeProjection(query, self.to_domain, tuple(fragments), tuple(unmapped))

    def inverse(self):
        """The same segments from to_domain back to from_domain, with occurrences and order kept."""
        return TranslationMapping(self.to_domain, self.from_domain, tuple(
            MappingSegment(s.occurrence, s.to_range, s.from_range) for s in self.segments))
