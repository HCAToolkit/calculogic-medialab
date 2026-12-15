"""Presentation cadence and timestamp-grid analysis; see docs/ARCHITECTURE.md (presentation_cadence.py).

Issue #35 (PO-3). Provider-neutral and without I/O: bounded accumulation of one included video stream's presented
timestamp sequence, assembly of its contract values (media_observations.py), and the pure evidence assessment
`assess_grid`. Inputs are normalized values only (a traversal ordinal, an int pts or a PO-2 skip reason, and
adjacency breaks), so any reader that attributes decoded frames can feed the accumulator. It imports neither a
provider module nor a provider record type.

Nothing here decides a frame rate, an origin, a repair or eligibility. A skipped grid point is not a dropped frame,
a repeated point is not duplicate content, an outside-tolerance residual is not a timing error, and missing
evidence is never converted into a departure.
"""
import math
from dataclasses import dataclass
from enum import Enum
from .media_observations import (
    CADENCE_QUANTITIES, GRID_INPUTS, GRID_QUANTITIES, MAX_GRID_EXAMPLES_PER_KIND, MAX_STEP_TABLE_ENTRIES, GridAnchor, GridExample,
    GridExampleKind, GridRateSource, GridTest, Measured, ObservationError, PassKind, PassRef, PresentedStepCount,
    Qualification, Quantity, RationalTickLength, Reported, SkipReason, StreamTimingObservations, Ticks, TimeBase,
    Unknown, UnknownReason)
from .temporal import TickGrid


def _fail(message):
    """Raise ObservationError outside any handler, so it has no cause and no context."""
    raise ObservationError(message)


# --- Rate sources --------------------------------------------------------------------------------------------

def grid_source_groups(rates):
    """The rate sources of each grid test, in order: one group naming both sources when both rates are reported and
    equal, otherwise one group per source (an unknown rate included). `rates` maps each GridRateSource to the
    stream's observed rate (Reported or Unknown)."""
    r_rate, avg_rate = (rates[source] for source in GridRateSource)
    if isinstance(r_rate, Reported) and isinstance(avg_rate, Reported) and r_rate.value == avg_rate.value:
        return (tuple(GridRateSource),)
    return tuple((source,) for source in GridRateSource)


# --- Accumulation --------------------------------------------------------------------------------------------

class _Skips:
    """Per-reason skip counts, reported in SkipReason declaration order."""
    __slots__ = ('counts',)

    def __init__(self):
        self.counts = {}

    def add(self, reason, count=1):
        self.counts[reason] = self.counts.get(reason, 0) + count

    def pairs(self):
        return tuple((reason, self.counts[reason]) for reason in SkipReason if reason in self.counts)


class _GridState:
    """One candidate grid: its sources, its TickGrid (None when an input is unknown: frames are then counted for
    availability only, with no residual), the previous usable frame's point, counters, the largest absolute
    residual (scaled by the TickGrid) and the first examples of each kind."""
    __slots__ = ('sources', 'missing', 'grid', 'previous_point', 'exact', 'within', 'off_point', 'max_scaled',
                 'regular', 'skip', 'skipped_points', 'repeated', 'backward', 'examples')

    def __init__(self, sources, missing, period):
        self.sources = sources
        self.missing = missing  # the unknown declared inputs, as quantities in GRID_INPUTS order
        self.grid = None if period is None else TickGrid(period)
        self.previous_point = None
        self.exact = self.within = self.off_point = self.max_scaled = 0
        self.regular = self.skip = self.skipped_points = self.repeated = self.backward = 0
        self.examples = {kind: [] for kind in GridExampleKind}  # (ordinal, pts, point, scaled residual, skipped)

    def _example(self, kind, ordinal, pts, point, scaled, skipped=0):
        found = self.examples[kind]
        if len(found) < MAX_GRID_EXAMPLES_PER_KIND:
            found.append((ordinal, pts, point, scaled, skipped))

    def add(self, ordinal, pts, offset, step_tested):
        """Place one frame with a usable pts; classify its incoming step when that step was tested."""
        if self.grid is None:
            return
        point, scaled = self.grid.locate_scaled(offset)
        magnitude = abs(scaled)
        if magnitude == 0:
            self.exact += 1
        elif magnitude < self.grid.scale:  # below one tick
            self.within += 1
        else:
            self.off_point += 1
            self._example(GridExampleKind.OFF_POINT, ordinal, pts, point, scaled)
        self.max_scaled = max(self.max_scaled, magnitude)
        if step_tested:
            advance = point - self.previous_point
            if advance == 1:
                self.regular += 1
            elif advance > 1:
                self.skip += 1
                self.skipped_points += advance - 1
                self._example(GridExampleKind.SKIP, ordinal, pts, point, scaled, advance - 1)
            elif advance == 0:
                self.repeated += 1
                self._example(GridExampleKind.REPEATED_POINT, ordinal, pts, point, scaled)
            else:
                self.backward += 1
                self._example(GridExampleKind.BACKWARD, ordinal, pts, point, scaled)
        self.previous_point = point


class CadenceAccumulator:
    """Bounded accumulation of one included video stream's presented timestamps, in decoder output order.

    `time_base` is the stream's reported TimeBase or the Unknown that stands for it; `rates` maps each GridRateSource
    to the stream's observed rate (Reported or Unknown). Retained state does not grow with the number of frames:
    the anchor, the previous frame, counters, the common spacing with its first nonzero offset and whether another
    one occurred, the step extremes, at most MAX_STEP_TABLE_ENTRIES table entries and, per grid (at most two), a
    TickGrid, counters, the largest residual and at most MAX_GRID_EXAMPLES_PER_KIND examples per kind. Counts grow
    as ordinary integers."""
    __slots__ = ('count', 'usable', 'pts_skips', 'anchor', 'has_previous', 'previous_pts', 'pending_break',
                 'tested', 'untested', 'non_increasing', 'step_skips', 'min_step', 'max_step', 'spacing', 'offsets',
                 'first_offset', 'other_offset', 'table', 'outside', 'grids')

    def __init__(self, time_base, rates):
        tb_usable = isinstance(time_base, TimeBase)
        self.grids = []
        for sources in grid_source_groups(rates):
            own = {source.quantity for source in sources} | {Quantity.TIME_BASE}
            known = {Quantity.TIME_BASE: tb_usable,
                     **{source.quantity: isinstance(rates[source], Reported) for source in GridRateSource}}
            missing = tuple(quantity for quantity in GRID_INPUTS if quantity in own and not known[quantity])
            period = None if missing else 1 / (rates[sources[0]].value * time_base.value)
            self.grids.append(_GridState(sources, missing, period))
        self.count = self.usable = 0
        self.pts_skips = _Skips()
        self.anchor = None
        self.has_previous = False
        self.previous_pts = None
        self.pending_break = False
        self.tested = self.untested = self.non_increasing = 0
        self.step_skips = _Skips()
        self.min_step = self.max_step = None
        self.spacing = self.offsets = 0
        self.first_offset = None
        self.other_offset = False
        self.table = {}
        self.outside = 0

    def break_adjacency(self):
        """An attributable rejected record of this stream: the next step is untested."""
        self.pending_break = True

    def add(self, ordinal, pts):
        """One attributed frame: `pts` is an int, or SkipReason.MISSING_PTS or MALFORMED_PTS."""
        pts_ok = type(pts) is int
        if not pts_ok and pts not in (SkipReason.MISSING_PTS, SkipReason.MALFORMED_PTS):
            _fail('Expected an integer pts or a pts skip reason')
        self.count += 1
        step_tested = self._add_step(pts, pts_ok)
        if pts_ok:
            self.usable += 1
            if self.anchor is None:
                self.anchor = pts  # the first usable pts fixes every grid's anchor
            offset = pts - self.anchor
            if offset:
                self._add_offset(offset)
            for grid in self.grids:
                grid.add(ordinal, pts, offset, step_tested)
        else:
            self.pts_skips.add(pts)
        self.has_previous = True
        self.previous_pts = pts if pts_ok else None
        self.pending_break = False

    def _add_step(self, pts, pts_ok):
        """The step into this frame from the previous attributed frame (PO-2's adjacency rule, without skipping
        frames that lack a pts). Returns whether it was tested."""
        if not self.has_previous:
            self.step_skips.add(SkipReason.FIRST_FRAME)
            return False
        reasons = []
        if not pts_ok:
            reasons.append(pts)
        if self.previous_pts is None:
            reasons.append(SkipReason.BOUNDARY_PREVIOUS_PTS_UNUSABLE)
        if self.pending_break:
            reasons.append(SkipReason.BOUNDARY_AFTER_REJECTED_RECORD)
        if reasons:
            self.untested += 1
            for reason in reasons:
                self.step_skips.add(reason)
            return False
        self.tested += 1
        step = pts - self.previous_pts
        if step <= 0:
            self.non_increasing += 1
        else:
            self.min_step = step if self.min_step is None else min(self.min_step, step)
            self.max_step = step if self.max_step is None else max(self.max_step, step)
        if step in self.table:
            self.table[step] += 1
        elif len(self.table) < MAX_STEP_TABLE_ENTRIES:
            self.table[step] = 1
        else:
            self.outside += 1
        return True

    def _add_offset(self, offset):
        self.offsets += 1
        self.spacing = math.gcd(self.spacing, offset)
        if self.first_offset is None:
            self.first_offset = offset
        elif offset != self.first_offset:
            self.other_offset = True


# --- Assembly ------------------------------------------------------------------------------------------------

def cadence_observations(acc, stream_ref, time_base, completed):
    """The cadence group, the step table and the grid tests of one included video stream, by the availability
    rule (specification section 3.9). `completed`: whether the decoded pass completed."""
    pass_ref = PassRef(stream_ref.operation, PassKind.DECODED)
    count = acc.count
    if count == 0 and not completed:
        failed = lambda quantity: Unknown(quantity, UnknownReason.FAILED, pass_ref=pass_ref)
        cadence = tuple(failed(quantity) for quantity in CADENCE_QUANTITIES)
        grids = tuple(GridTest(state.sources, GridAnchor.FIRST_PRESENTED_PTS,
                               tuple(failed(quantity) for quantity in GRID_QUANTITIES)) for state in acc.grids)
        return cadence, (), grids
    absent = UnknownReason.INSUFFICIENT_RECORDS if completed else UnknownReason.FAILED
    step_q = Qualification(pass_ref, count, acc.tested, count - acc.tested, acc.step_skips.pairs())
    frame_q = Qualification(pass_ref, count, acc.usable, count - acc.usable, acc.pts_skips.pairs())

    def measured(quantity, value, qualification):
        return Measured(quantity, value, pass_ref, qualification)

    def length(quantity, value, qualification):
        if value is None:
            return Unknown(quantity, absent, pass_ref=pass_ref)
        return measured(quantity, Ticks(value, time_base), qualification)

    distinct = 0 if acc.offsets == 0 else (2 if acc.other_offset else 1)
    cadence = (
        measured(Quantity.CADENCE_TESTED_STEPS, acc.tested, step_q),
        measured(Quantity.CADENCE_UNTESTED_STEPS, acc.untested, step_q),
        measured(Quantity.CADENCE_NON_INCREASING_STEPS, acc.non_increasing, step_q),
        length(Quantity.MIN_INCREASING_PRESENTED_STEP, acc.min_step, step_q),
        length(Quantity.MAX_INCREASING_PRESENTED_STEP, acc.max_step, step_q),
        length(Quantity.COMMON_TIMESTAMP_SPACING, acc.spacing or None, frame_q),
        measured(Quantity.COMMON_SPACING_OFFSETS, acc.offsets, frame_q),
        measured(Quantity.COMMON_SPACING_DISTINCT_OFFSETS, distinct, frame_q),
        measured(Quantity.CADENCE_STEPS_OUTSIDE_TABLE, acc.outside, step_q),
    )
    table = tuple(PresentedStepCount(step, acc.table[step]) for step in sorted(acc.table))
    grids = []
    for state in acc.grids:
        values = _grid_values(state, acc, absent, step_q, frame_q, pass_ref, stream_ref, time_base)
        examples = () if state.grid is None else tuple(
            GridExample(kind, ordinal, Ticks(pts, time_base), point, state.grid.residual_of(scaled), skipped)
            for kind in GridExampleKind for ordinal, pts, point, scaled, skipped in state.examples[kind])
        grids.append(GridTest(state.sources, GridAnchor.FIRST_PRESENTED_PTS, values, examples))
    return cadence, table, tuple(grids)


def _grid_values(state, acc, absent, step_q, frame_q, pass_ref, stream_ref, time_base):
    """One grid group under its three availability classes: frame counts, the residual and step counts."""
    missing = tuple((stream_ref, quantity) for quantity in state.missing)

    def unavailable(quantity):
        return Unknown(quantity, UnknownReason.INPUT_UNAVAILABLE, pass_ref=pass_ref, missing_inputs=missing)

    def counts(quantities, values, evidence, qualification):
        if missing and evidence:
            return tuple(unavailable(quantity) for quantity in quantities)
        return tuple(Measured(quantity, value, pass_ref, qualification) for quantity, value in zip(quantities, values))

    frames = counts((Quantity.GRID_EXACT_FRAMES, Quantity.GRID_WITHIN_TICK_FRAMES, Quantity.GRID_OFF_POINT_FRAMES),
                    (state.exact, state.within, state.off_point), acc.usable > 0, frame_q)
    if acc.usable == 0:
        residual = Unknown(Quantity.GRID_MAX_ABS_RESIDUAL, absent, pass_ref=pass_ref)
    elif missing:
        residual = unavailable(Quantity.GRID_MAX_ABS_RESIDUAL)
    else:
        residual = Measured(Quantity.GRID_MAX_ABS_RESIDUAL,
                            RationalTickLength(state.grid.residual_of(state.max_scaled), time_base), pass_ref, frame_q)
    steps = counts((Quantity.GRID_REGULAR_STEPS, Quantity.GRID_SKIP_STEPS, Quantity.GRID_SKIPPED_POINTS,
                    Quantity.GRID_REPEATED_POINT_STEPS, Quantity.GRID_BACKWARD_STEPS),
                   (state.regular, state.skip, state.skipped_points, state.repeated, state.backward),
                   acc.tested > 0, step_q)
    return frames + (residual,) + steps


# --- Assessment ----------------------------------------------------------------------------------------------

class GridPlacement(Enum):
    """How the presented timestamps sit against a candidate grid, by the first matching row of section 3.10."""
    INDETERMINATE = 'indeterminate'
    EXACT = 'exact'
    WITHIN_ONE_TICK = 'within_one_tick'
    COMPATIBLE_WITH_COMMON_SPACING = 'compatible_with_common_spacing'  # a defined bound, not a rounding model
    OUTSIDE_TOLERANCE = 'outside_tolerance'


class GridDeparture(Enum):
    """A kind of tested step that did not advance by exactly one grid point. No cause is assigned."""
    SKIPPED_POINTS = 'skipped_points'
    REPEATED_POINTS = 'repeated_points'
    BACKWARD_STEPS = 'backward_steps'


class IndeterminateSequence(Enum):
    """The sequence value when no step could be assessed; otherwise the sequence is a tuple of GridDeparture."""
    INDETERMINATE = 'indeterminate'


class EvidenceLimit(Enum):
    """A limit on the evidence behind an assessment. An empty tuple of limits certifies nothing."""
    INCOMPLETE_PASS = 'incomplete_pass'
    MISSING_TIMESTAMPS = 'missing_timestamps'
    UNTESTED_STEPS = 'untested_steps'
    UNATTRIBUTED_RECORDS = 'unattributed_records'  # conservative: such records could have belonged to the stream
    MISSING_INPUTS = 'missing_inputs'
    COARSE_TIME_BASE = 'coarse_time_base'
    INSUFFICIENT_PLACEMENT_EVIDENCE = 'insufficient_placement_evidence'
    INSUFFICIENT_SEQUENCE_EVIDENCE = 'insufficient_sequence_evidence'


@dataclass(frozen=True)
class GridAssessment:
    """Three independent dimensions; deliberately no single verdict (no CFR, validity, repair or eligibility)."""
    placement: GridPlacement
    sequence: object  # IndeterminateSequence.INDETERMINATE, or a tuple of GridDeparture in declaration order
    evidence_limits: tuple


_DEPARTURE_COUNTS = ((GridDeparture.SKIPPED_POINTS, Quantity.GRID_SKIP_STEPS),
                     (GridDeparture.REPEATED_POINTS, Quantity.GRID_REPEATED_POINT_STEPS),
                     (GridDeparture.BACKWARD_STEPS, Quantity.GRID_BACKWARD_STEPS))


def assess_grid(observations, stream_index, grid_test):
    """Assess one grid test of one stream from stored values only. `grid_test` must be the very object held in that
    stream's grid_tests: structurally equal grid tests of other streams are not members."""
    if not isinstance(observations, StreamTimingObservations):
        _fail('Expected a StreamTimingObservations set')
    stream = next((s for s in observations.streams if s.stream.index == stream_index), None)
    if stream is None:
        _fail('The stream is not in the observation set')
    if not any(member is grid_test for member in stream.grid_tests):
        _fail('The grid test is not a member of the stream\'s grid tests')
    coverage = observations.decoded_coverage
    period = stream.grid_period(grid_test)
    limits = set()
    if not observations.decoded_execution.completed:
        limits.add(EvidenceLimit.INCOMPLETE_PASS)
    if coverage.records_malformed or coverage.records_without_stream_index or coverage.records_malformed_stream_index:
        limits.add(EvidenceLimit.UNATTRIBUTED_RECORDS)
    if period is None:
        limits.add(EvidenceLimit.MISSING_INPUTS)
    elif period <= 2:
        limits.add(EvidenceLimit.COARSE_TIME_BASE)
    if isinstance(stream.get(Quantity.FRAME_COUNT), Unknown):
        # A failed stream: no count and no qualification exists, so none is read.
        limits.update((EvidenceLimit.INSUFFICIENT_PLACEMENT_EVIDENCE, EvidenceLimit.INSUFFICIENT_SEQUENCE_EVIDENCE))
        return GridAssessment(GridPlacement.INDETERMINATE, IndeterminateSequence.INDETERMINATE, _ordered(limits))
    frame_count = stream.get(Quantity.FRAME_COUNT).value
    usable = stream.get(Quantity.TESTED_PRESENTED_PTS_PAIRS).qualification.records_contributing
    tested = stream.get(Quantity.CADENCE_TESTED_STEPS).value
    if usable < frame_count:
        limits.add(EvidenceLimit.MISSING_TIMESTAMPS)
    if stream.get(Quantity.CADENCE_UNTESTED_STEPS).value:
        limits.add(EvidenceLimit.UNTESTED_STEPS)
    if usable <= 1:
        limits.add(EvidenceLimit.INSUFFICIENT_PLACEMENT_EVIDENCE)
    if tested == 0:
        limits.add(EvidenceLimit.INSUFFICIENT_SEQUENCE_EVIDENCE)
    return GridAssessment(_placement(stream, grid_test, period, usable), _sequence(grid_test, tested),
                          _ordered(limits))


def _placement(stream, grid_test, period, usable):
    residual = grid_test.get(Quantity.GRID_MAX_ABS_RESIDUAL)
    if not isinstance(residual, Measured) or usable == 1:
        return GridPlacement.INDETERMINATE
    maximum = residual.value.value
    if maximum == 0:
        return GridPlacement.EXACT
    if period <= 2:
        return GridPlacement.INDETERMINATE
    if maximum < 1:
        return GridPlacement.WITHIN_ONE_TICK
    spacing = stream.get(Quantity.COMMON_TIMESTAMP_SPACING)
    if isinstance(spacing, Measured):
        g = spacing.value.value
        if g > 1 and stream.get(Quantity.COMMON_SPACING_DISTINCT_OFFSETS).value == 2 and 2 * g < period \
                and maximum < g:
            return GridPlacement.COMPATIBLE_WITH_COMMON_SPACING
    return GridPlacement.OUTSIDE_TOLERANCE


def _sequence(grid_test, tested):
    counts = [grid_test.get(quantity) for _, quantity in _DEPARTURE_COUNTS]
    if tested == 0 or any(not isinstance(count, Measured) for count in counts):
        return IndeterminateSequence.INDETERMINATE
    return tuple(departure for (departure, _), count in zip(_DEPARTURE_COUNTS, counts) if count.value)


def _ordered(limits):
    return tuple(limit for limit in EvidenceLimit if limit in limits)
