"""Source-relative range contracts; see docs/ARCHITECTURE.md."""
from dataclasses import dataclass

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
