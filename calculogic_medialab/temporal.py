"""Source-relative range contracts and exact temporal values; see docs/ARCHITECTURE.md."""
import math
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

@dataclass(frozen=True)
class SourceRange:
    start_ms: int
    end_ms: int

    def __post_init__(self):
        if type(self.start_ms) is not int or type(self.end_ms) is not int:
            raise ValueError('Range endpoints must be integer milliseconds')
        if not 0 <= self.start_ms < self.end_ms:
            raise ValueError('Expected a nonnegative, nonempty half-open range')

    @property
    def duration_ms(self):
        return self.end_ms - self.start_ms

    def frame_bounds_30(self):
        if any(t * 30 % 1000 for t in (self.start_ms, self.end_ms)):
            raise ValueError('Range must align to 30 fps frame grid (100 ms increments)')
        return self.start_ms * 30 // 1000, self.end_ms * 30 // 1000


# Exact temporal values (issue #16, S5a). Contract: docs/ARCHITECTURE.md (temporal.py) and
# docs/TEMPORAL_AND_MEDIA_IDENTITY.md sections 3.4-3.6. Pure values with no I/O; SourceRange above
# and the v1 plan keep their own millisecond contract. Domain values follow at the end of this module (S5d).

def _exact_rational(value, what):
    """Unit-neutral exact number: int (not bool) or Fraction, as a Fraction."""
    if isinstance(value, Fraction) or type(value) is int:
        return Fraction(value)
    raise ValueError(f'Expected {what} (int or Fraction), not {type(value).__name__}: {value!r}')


def exact_seconds(value):
    """Return value as an exact Fraction of seconds. Only int (not bool) and Fraction are accepted."""
    return _exact_rational(value, 'exact seconds')


def ms_to_seconds(ms):
    if type(ms) is not int:
        raise ValueError(f'Expected integer milliseconds, not {type(ms).__name__}: {ms!r}')
    return Fraction(ms, 1000)


def seconds_to_ms(seconds):
    """Exact or fail: no millisecond rounding policy exists until a consumer needs one."""
    ms = exact_seconds(seconds) * 1000
    if ms.denominator != 1:
        raise ValueError(f'{seconds} s is not a whole number of milliseconds')
    return ms.numerator


@dataclass(frozen=True)
class FrameRate:
    """A positive exact rate in cells per second. Nominal metadata is evidence, not proof of CFR."""
    value: Fraction

    def __post_init__(self):
        value = _exact_rational(self.value, 'an exact frame rate')
        if value <= 0:
            raise ValueError(f'Expected a positive exact frame rate, not {self.value!r}')
        object.__setattr__(self, 'value', value)


class ConversionPolicy(Enum):
    EXACT = 'exact'      # reject unless both ends are cell boundaries (the default)
    INWARD = 'inward'    # whole cells inside the range only: ceil start, floor end
    OUTWARD = 'outward'  # every cell the range touches: floor start, ceil end


class ConversionOutcome(Enum):
    EXACT = 'exact'
    QUANTIZED = 'quantized'
    NOT_ON_GRID = 'not_on_grid'
    NO_ELIGIBLE_FRAMES = 'no_eligible_frames'
    OUT_OF_BOUNDS = 'out_of_bounds'


@dataclass(frozen=True)
class CellConversion:
    """Result of converting a time range to cells. `cells` and residuals are set only for
    EXACT and QUANTIZED; a residual is the cell boundary time minus the requested time."""
    requested_start: Fraction
    requested_end: Fraction
    policy: ConversionPolicy
    outcome: ConversionOutcome
    cells: tuple = None
    start_residual: Fraction = None
    end_residual: Fraction = None

    # Outcomes that report a failure, and the only policies that can produce each one.
    _FAILURE_POLICIES = {
        ConversionOutcome.NOT_ON_GRID: {ConversionPolicy.EXACT},
        ConversionOutcome.NO_ELIGIBLE_FRAMES: {ConversionPolicy.INWARD},
        ConversionOutcome.OUT_OF_BOUNDS: set(ConversionPolicy),
    }

    def __post_init__(self):
        """Reject any state cells_for could not return. Checks use only the result's own fields."""
        start, end = exact_seconds(self.requested_start), exact_seconds(self.requested_end)
        if not start < end:
            raise ValueError('Requested range must be nonempty')
        if not isinstance(self.policy, ConversionPolicy) or not isinstance(self.outcome, ConversionOutcome):
            raise ValueError('Expected ConversionPolicy and ConversionOutcome members')
        object.__setattr__(self, 'requested_start', start)
        object.__setattr__(self, 'requested_end', end)
        payload = (self.cells, self.start_residual, self.end_residual)
        if self.outcome in self._FAILURE_POLICIES:
            if payload != (None, None, None):
                raise ValueError(f'{self.outcome.value} carries no cells or residuals')
            if self.policy not in self._FAILURE_POLICIES[self.outcome]:
                raise ValueError(f'{self.outcome.value} cannot come from the {self.policy.value} policy')
            return
        cells = self.cells
        if (type(cells) is not tuple or len(cells) != 2 or any(type(c) is not int for c in cells)
                or not 0 <= cells[0] < cells[1]):
            raise ValueError(f'Expected cells as a tuple (first, last) of integers, 0 <= first < last: {cells!r}')
        start_residual, end_residual = (_exact_rational(r, 'an exact residual') for r in payload[1:])
        object.__setattr__(self, 'start_residual', start_residual)
        object.__setattr__(self, 'end_residual', end_residual)
        if self.outcome is ConversionOutcome.EXACT:
            if start_residual or end_residual:
                raise ValueError('exact outcome needs zero residuals')
            return
        signs = {ConversionPolicy.INWARD: (1, -1), ConversionPolicy.OUTWARD: (-1, 1)}.get(self.policy)
        if signs is None:
            raise ValueError('quantized outcome needs the inward or outward policy')
        if not (start_residual or end_residual):
            raise ValueError('quantized outcome needs a non-zero residual')
        if start_residual * signs[0] < 0 or end_residual * signs[1] < 0:
            raise ValueError(f'Residual signs do not match the {self.policy.value} policy')
        # The realized interval and the uniform cell width it implies come from the result alone.
        realized = (end + end_residual) - (start + start_residual)
        if realized <= 0:
            raise ValueError('Realized interval must be nonempty')
        cell_width = realized / (cells[1] - cells[0])
        if abs(start_residual) >= cell_width or abs(end_residual) >= cell_width:
            raise ValueError('A residual must be smaller than one cell: the policy picks the nearest boundary')


@dataclass(frozen=True)
class FrameGrid:
    """Uniform cells [origin + n/rate, origin + (n+1)/rate). A cell is mathematical: where a frame
    would be on an ideal constant-rate stream, not evidence that a frame exists."""
    origin: Fraction
    rate: FrameRate
    cell_count: int = None

    def __post_init__(self):
        object.__setattr__(self, 'origin', exact_seconds(self.origin))
        if not isinstance(self.rate, FrameRate):
            raise ValueError(f'Expected a FrameRate, not {type(self.rate).__name__}')
        if self.cell_count is not None and (type(self.cell_count) is not int or self.cell_count < 0):
            raise ValueError(f'Expected a non-negative integer cell count, not {self.cell_count!r}')

    def _boundary(self, index):
        return self.origin + index / self.rate.value

    def time_of(self, index):
        """Time of boundary `index`, from 0 to cell_count (the end of the last cell, or the origin of a
        zero-cell grid). A boundary is mathematical; it does not assert that a frame is present."""
        if type(index) is not int or index < 0 or (self.cell_count is not None and index > self.cell_count):
            raise ValueError(f'Cell index out of bounds: {index!r}')
        return self._boundary(index)

    def cells_for(self, start, end, policy=ConversionPolicy.EXACT):
        start, end = exact_seconds(start), exact_seconds(end)
        if not start < end:
            raise ValueError('Expected a nonempty half-open range')
        if not isinstance(policy, ConversionPolicy):
            raise ValueError(f'Expected a ConversionPolicy, not {policy!r}')
        result = lambda outcome, **found: CellConversion(start, end, policy, outcome, **found)
        if start < self.origin or (self.cell_count is not None and end > self._boundary(self.cell_count)):
            return result(ConversionOutcome.OUT_OF_BOUNDS)
        first, last = ((start - self.origin) * self.rate.value, (end - self.origin) * self.rate.value)
        if policy is ConversionPolicy.EXACT:
            if first.denominator != 1 or last.denominator != 1:
                return result(ConversionOutcome.NOT_ON_GRID)
            first, last = first.numerator, last.numerator
        elif policy is ConversionPolicy.INWARD:
            first, last = math.ceil(first), math.floor(last)
        else:
            first, last = math.floor(first), math.ceil(last)
        if first >= last:
            return result(ConversionOutcome.NO_ELIGIBLE_FRAMES)
        residuals = (self._boundary(first) - start, self._boundary(last) - end)
        outcome = ConversionOutcome.EXACT if residuals == (0, 0) else ConversionOutcome.QUANTIZED
        return result(outcome, cells=(first, last), start_residual=residuals[0], end_residual=residuals[1])


# Tick grids (issue #35, PO-3). Contract: docs/ARCHITECTURE.md (temporal.py) and the issue's revision 4
# specification, section 3.3. Provider ticks have no source domain (U2), so this is not a FrameGrid
# operation: it locates an integer tick offset relative to its nearest grid point, not a cell.

@dataclass(frozen=True)
class TickGrid:
    """Grid points every `period` ticks from offset 0, with signed, unclamped point indices.

    Residuals are kept as integers scaled by `scale` (the period's denominator), so a caller can compare
    and accumulate them exactly without building a Fraction per frame; `residual_of` gives the Fraction."""
    period: Fraction

    def __post_init__(self):
        # Messages quote no value (PO1-R4), unlike the older temporal values above.
        if not (isinstance(self.period, Fraction) or type(self.period) is int):
            raise ValueError('Expected an exact tick period (int or Fraction)')
        period = Fraction(self.period)
        if period <= 0:
            raise ValueError('Expected a strictly positive exact tick period')
        object.__setattr__(self, 'period', period)

    @property
    def scale(self):
        """Scaled residuals are residual ticks times this; one tick is `scale` scaled units."""
        return self.period.denominator

    def locate_scaled(self, offset):
        """(point, scaled residual) for an integer tick offset. point = floor(offset / period + 1/2), so an
        exact halfway tie goes to the later point; residual = offset - point * period, in [-period/2,
        period/2), returned times `scale`."""
        if type(offset) is not int:
            raise ValueError('Expected an integer tick offset')
        num, den = self.period.numerator, self.period.denominator
        point = (2 * offset * den + num) // (2 * num)
        return point, offset * den - point * num

    def residual_of(self, scaled):
        """The exact residual in ticks of an integer scaled residual (as `locate_scaled` returns it)."""
        if type(scaled) is not int:
            raise ValueError('Expected an integer scaled residual')
        return Fraction(scaled, self.period.denominator)

    def locate(self, offset):
        """(point, residual) with the residual as an exact Fraction of ticks."""
        point, scaled = self.locate_scaled(offset)
        return point, self.residual_of(scaled)


# Time domains (issue #24, S5d). Contract: docs/ARCHITECTURE.md (temporal.py) and
# docs/TEMPORAL_AND_MEDIA_IDENTITY.md sections 3.1, 3.2 and 3.7. Temporal values treat a domain key as an
# opaque comparable value and do not depend on identity or provider modules.

class DomainKind(Enum):
    """The kinds of time domain in section 3.2. A kind names a domain's role; it carries no behavior."""
    SAMPLE = 'sample'
    SOURCE = 'source'
    SESSION = 'session'
    EDITED = 'edited'
    OUTPUT = 'output'
    PUBLISHED = 'published'


@dataclass(frozen=True, eq=False)
class OperationScope:
    """An operation-local scope: equal only to itself, so equal labels never make scopes equal.
    It lives as long as one operation's objects and is never serialized, never a path or stat tuple and
    never an asset or revision identity; it stands in while revision identity (U4) is undecided."""
    label: str

    def __post_init__(self):
        if type(self.label) is not str or not self.label:
            raise ValueError(f'Expected a nonempty display label for an operation scope, not {self.label!r}')


@dataclass(frozen=True)
class DomainKey:
    """One time domain: equal only for the same kind and the same scope object."""
    kind: DomainKind
    scope: OperationScope

    def __post_init__(self):
        if not isinstance(self.kind, DomainKind):
            raise ValueError(f'Expected a DomainKind, not {self.kind!r}')
        if not isinstance(self.scope, OperationScope):
            raise ValueError(f'Expected an OperationScope, not {self.scope!r}')


def _domain_key(domain):
    if not isinstance(domain, DomainKey):
        raise ValueError(f'Expected a DomainKey, not {domain!r}')
    return domain


@dataclass(frozen=True)
class MediaTime:
    """An exact time in one domain. Bounds (for example non-negative) belong to each domain's producer."""
    domain: DomainKey
    seconds: Fraction

    def __post_init__(self):
        _domain_key(self.domain)
        object.__setattr__(self, 'seconds', exact_seconds(self.seconds))


@dataclass(frozen=True)
class TimeRange:
    """A half-open, nonempty, exact range [start, end) in one domain. Removed material is never an empty range."""
    domain: DomainKey
    start: Fraction
    end: Fraction

    def __post_init__(self):
        _domain_key(self.domain)
        start, end = exact_seconds(self.start), exact_seconds(self.end)
        if not start < end:
            raise ValueError(f'Expected a nonempty half-open range, not [{start}, {end})')
        object.__setattr__(self, 'start', start)
        object.__setattr__(self, 'end', end)

    @property
    def duration(self):
        return self.end - self.start
