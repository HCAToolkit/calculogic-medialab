"""Render eligibility for edit plan v1 over decoded observations (slice C, issue #44).

docs/ARCHITECTURE.md (render_eligibility.py) and TEMPORAL_AND_MEDIA_IDENTITY.md 3.3.1, 3.3.2 and 3.5 state the
contract. `eligible_render` is the one decision: it takes a plan, the probe metadata and one observation result,
and returns one `EligibilityResult` or raises a `RenderRejection` with fixed text. The result pairs the path-free
realization record (`EligibleRender`) with the machine-local source binding, as `ObservationResult` pairs its
observations with its local context. Command construction, output expectations and the realization record all
read that one result; none of them decides again.

The decision is pure. It runs no provider, renders nothing and reads no file: the observation result already
carries the source locator and evidence it compares with the plan. It imports only observation contracts and
derivations (`media_observations`, `source_time`, `presentation_cadence`), the source binding values (`identity`)
and exact time values (`temporal`).

Everything here is intent and conversion: exact positions, frame ranges and sample counts the renderer is to
realize. Nothing here is a measurement of rendered output, and no condition here is a coverage claim.
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .identity import FileLocator, SizeMtimeEvidence, SourceBinding
from .media_observations import (
    DecodedInclusion, EvidenceOutcome, GridAnchor, GridExampleKind, GridRateSource, GridTest, Inferred, Measured,
    ObservationResult, Quantity, Reported)
from .presentation_cadence import GridAssessment, GridPlacement, IndeterminateSequence, assess_grid
from .source_time import SourcePosition, SourceTimeDerivation, derive_source_time
from .temporal import ms_to_seconds


class RejectionStep(Enum):
    """The rejection order of issue #44: the first failing step is the one reported."""
    SIGNATURE = 1  # the source binding: the plan's locator and size/mtime signature
    EVIDENCE = 2
    METADATA = 3
    STREAMS = 4
    ORIGIN = 5
    ANCHOR_START = 6
    GRID = 7
    PREFIX = 8
    AUDIO = 9
    KEEP_RANGES = 10


class RenderRejection(ValueError):
    """A plan the renderer will not realize, with the step that rejected it. The message is fixed text: it names a
    rule and, where one applies, a stream index or a keep range's plan position, never an observed value or a path."""

    def __init__(self, step, message):
        self.step = step
        super().__init__(message)


def _reject(step, message):
    raise RenderRejection(step, message)


class KeepBinding(Enum):
    """How a v1 keep range binds to the source coordinate (C-D2): `source_ms/1000` is used as the source coordinate
    because the anchor's first decoded presentation is 0. A render-time check, not a mapping between domains."""
    SOURCE_MS_AT_ANCHOR_ZERO = 'source_ms_at_anchor_zero'


class PrefixCase(Enum):
    """The two supported shapes of the anchor's uninterrupted prefix (C-D5)."""
    NO_DEPARTURES = 'no_departures'        # P is the frame count
    FINAL_FRAME_SKIP = 'final_frame_skip'  # one skip at the last frame; P is the frame count minus one


# The drift admission cap in seconds (C-D6a): with one tick, the bound is min(1 tick, 1 ms).
DRIFT_CAP_SECONDS = Fraction(1, 1000)


@dataclass(frozen=True)
class VideoRealization:
    """The anchor video stream's selection: the grid it was assessed against, the uninterrupted prefix, and each
    keep's half-open frame range [a, b) by decoded frame index, a ≥ 0 and b ≤ prefix_frames. Output frame i is
    realized at exactly i / rate seconds."""
    stream_index: int
    rate: Fraction
    grid_test: GridTest
    assessment: GridAssessment
    prefix_case: PrefixCase
    prefix_frames: int
    frame_ranges: tuple

    @property
    def frame_count(self):
        return sum(end - start for start, end in self.frame_ranges)


@dataclass(frozen=True)
class AudioSegment:
    """One keep of one audio stream on the stream's sample clock, exact and intended (C-D7, C-C4).
    - `leading_gap` is g = max(0, min(e, first) − s) in seconds, and `leading_samples` is g·R.
    - `source_samples` is the half-open decoded sample range (n0, n1), or None when the keep lies wholly before
      the stream's first presentation and the whole segment is generated silence.
    The segment is exactly `sample_count` = (e − s)·R samples by construction."""
    leading_gap: Fraction
    leading_samples: int
    source_samples: tuple
    sample_count: int

    @property
    def generated(self):
        """True when the whole segment is generated silence (no source sample range)."""
        return self.source_samples is None


@dataclass(frozen=True)
class AudioRealization:
    """One audio stream's admission evidence and its segments, one per keep, in plan order. `first` is the
    stream's first decoded presentation in the source coordinate (exact seconds)."""
    stream_index: int
    sample_rate: int
    first: Fraction
    decoded_sample_count: Measured
    early_drift: Measured
    late_drift: Measured
    segments: tuple


@dataclass(frozen=True)
class EligibleRender:
    """Everything render eligibility established for one plan and one observation result, and the in-memory
    realization record (C-D8). It holds exact intended values only and never describes measured output. It is
    path-free (PR #45 review C-I5): no locator, file name or source signature; those are machine-local and stay in
    `EligibilityResult.source`."""
    keep: tuple                       # the plan's SourceRange values, in plan order
    derivation: SourceTimeDerivation  # the origin (anchor and its domain) and each stream's source positions
    binding: KeepBinding
    video: VideoRealization
    audio: tuple                      # AudioRealization, in source order

    @property
    def tool_version(self):
        return self.derivation.context.tool_version

    @property
    def evidence_outcome(self):
        return self.derivation.context.evidence_outcome

    @property
    def anchor(self):
        return self.derivation.origin.anchor

    @property
    def duration(self):
        """The plan's total duration in exact seconds."""
        return sum((ms_to_seconds(r.end_ms) - ms_to_seconds(r.start_ms) for r in self.keep), Fraction(0))


@dataclass(frozen=True)
class EligibilityResult:
    """The pair the decision returns. `realization` is the path-free realization record; `source` is the
    machine-local binding the observation was checked against (the plan's locator and size/mtime evidence,
    PR #45 review C-I4), which only command construction and the final source check read. This result as a whole
    is machine-local; only `realization` leaves the render."""
    realization: EligibleRender
    source: SourceBinding

    def __post_init__(self):
        if not isinstance(self.realization, EligibleRender) or not isinstance(self.source, SourceBinding):
            raise TypeError('Expected an EligibleRender and a SourceBinding')


# --- The decision ---------------------------------------------------------------------------------------------

def eligible_render(plan, metadata, result):
    """Decide eligibility for `plan` (an edit plan v1) over the source `result` observed (an `ObservationResult`
    from one decoded observation of every stream) and its probe `metadata`, in the rejection order of issue #44.
    Returns an `EligibilityResult`."""
    if not isinstance(result, ObservationResult):
        raise TypeError('Expected an ObservationResult')
    observations = result.observations
    source = _check_source_evidence(plan, result)
    _check_metadata(metadata, observations)
    video_index, audio_indexes = _select_streams(metadata)
    anchor = next(stream.stream for stream in observations.streams if stream.stream.index == video_index)
    derivation = derive_source_time(observations, anchor)
    if not isinstance(derivation, SourceTimeDerivation):
        _reject(RejectionStep.ORIGIN, 'Source time origin is indeterminate for the video stream')
    if derivation.origin.zero_seconds != 0:
        _reject(RejectionStep.ANCHOR_START, 'Video does not start at stored time zero')
    keep = tuple(plan.keep)
    stream = derivation.origin.anchor_stream
    grid_test, rate = _grid(stream, keep)
    assessment = assess_grid(observations, video_index, grid_test)
    case, prefix = _prefix(stream, grid_test, assessment)
    audio = tuple(_admit_audio(derivation, index) for index in audio_indexes)
    frame_ranges = _frame_ranges(keep, rate, prefix)
    audio = tuple(_audio_segments(admitted, derivation, keep) for admitted in audio)
    video = VideoRealization(video_index, rate, grid_test, assessment, case, prefix, frame_ranges)
    realization = EligibleRender(keep, derivation, KeepBinding.SOURCE_MS_AT_ANCHOR_ZERO, video, audio)
    return EligibilityResult(realization, source)


# Steps 1-3: source evidence and metadata (C-D1).

def _check_source_evidence(plan, result):
    """Step 1 binds the observation to the plan's source: the same locator, compared exactly as recorded (no
    filesystem lookup), and the same size and mtime when observation began. Step 2: unchanged while observed."""
    binding = SourceBinding(FileLocator(plan.source), SizeMtimeEvidence(plan.size_bytes, plan.mtime_ns))
    if result.local.locator != binding.locator:
        _reject(RejectionStep.SIGNATURE, 'Observation is not of the plan source')
    if result.local.initial_evidence != binding.evidence:
        _reject(RejectionStep.SIGNATURE, 'Source signature changed since plan creation')
    if result.observations.evidence_outcome is not EvidenceOutcome.MATCH:
        _reject(RejectionStep.EVIDENCE, 'Source changed or became unavailable while it was observed')
    return binding


def _check_metadata(metadata, observations):
    """The probe metadata names exactly the observed streams, with the same codec types."""
    try:
        probed = [(s['index'], s['codec_type']) for s in metadata['streams']]
    except (TypeError, KeyError):
        probed = None
    observed = []
    for stream in observations.streams:
        codec_type = stream.get(Quantity.CODEC_TYPE)
        observed.append((stream.stream.index, codec_type.value if isinstance(codec_type, Reported) else None))
    if probed != observed:
        _reject(RejectionStep.METADATA, 'Probe metadata does not match the observed streams')


# Step 4: the disposition rule (C-D3).

def _select_streams(metadata):
    """One video stream that is not an attached picture, and every audio stream in source order."""
    streams = metadata['streams']
    video = [s for s in streams if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')]
    audio = [s['index'] for s in streams if s['codec_type'] == 'audio']
    if len(video) != 1 or not audio:
        _reject(RejectionStep.STREAMS, 'Render requires one video stream and at least one audio stream')
    return video[0]['index'], tuple(audio)


# Step 7: rate and boundaries (C-D4).

def _grid(stream, keep):
    """The grid test of the anchor for both reported rates, which must be equal, and its exact rate. Every keep
    boundary must be an exact grid point."""
    both = tuple(GridRateSource)
    grid_test = next((test for test in stream.grid_tests if test.sources == both), None)
    if grid_test is None or grid_test.anchor is not GridAnchor.FIRST_PRESENTED_PTS:
        _reject(RejectionStep.GRID, 'Video r_frame_rate and avg_frame_rate must be reported and equal')
    rate = stream.get(Quantity.R_FRAME_RATE).value
    for r in keep:
        for boundary in (r.start_ms, r.end_ms):
            if (ms_to_seconds(boundary) * rate).denominator != 1:
                _reject(RejectionStep.GRID, 'Keep range boundary is not on the video frame grid')
    return grid_test, rate


# Step 8: the uninterrupted prefix (C-D5).

def _measured_value(owner, quantity):
    value = owner.get(quantity)
    return value.value if isinstance(value, Measured) else None


def _prefix(stream, grid_test, assessment):
    """(PrefixCase, P): frames 0 … P−1 are each at the grid point equal to their index."""
    reject = lambda: _reject(RejectionStep.PREFIX, 'Video frames are not an uninterrupted run on the frame grid')
    if assessment.placement not in (GridPlacement.EXACT, GridPlacement.WITHIN_ONE_TICK) \
            or assessment.sequence is IndeterminateSequence.INDETERMINATE or assessment.evidence_limits:
        reject()
    if _measured_value(stream, Quantity.NON_INCREASING_PRESENTED_PTS_COUNT) != 0:
        reject()
    for quantity in (Quantity.GRID_OFF_POINT_FRAMES, Quantity.GRID_REPEATED_POINT_STEPS, Quantity.GRID_BACKWARD_STEPS):
        if _measured_value(grid_test, quantity) != 0:
            reject()
    frame_count = _measured_value(stream, Quantity.FRAME_COUNT)
    skips = _measured_value(grid_test, Quantity.GRID_SKIP_STEPS)
    if skips == 0:
        return PrefixCase.NO_DEPARTURES, frame_count
    if skips != 1:
        reject()
    # One skip, retained as the only skip example (min(3, count) are kept). Presented pts increased at every step
    # in encounter order, so the frame at the maximum pts is the last frame; every earlier step was regular.
    example = next(example for example in grid_test.examples if example.kind is GridExampleKind.SKIP)
    last, maximum = (stream.get(q) for q in (Quantity.LAST_PRESENTED_PTS, Quantity.MAX_PRESENTED_PTS))
    if not (isinstance(last, Measured) and isinstance(maximum, Measured)) \
            or not example.pts.value == last.value.value == maximum.value.value:
        reject()
    return PrefixCase.FINAL_FRAME_SKIP, frame_count - 1


# Step 9: audio admission (C-D6, C-D6a), per stream in index order.

def _admit_audio(derivation, index):
    """The stream's admission evidence, or a rejection. Segments are added per keep in step 10."""
    item = next(stream for stream in derivation.streams if stream.stream.index == index)
    stream = item.observed
    reject = lambda rule: _reject(RejectionStep.AUDIO, f'Audio stream {index} {rule}')
    if stream.decoded_inclusion is not DecodedInclusion.INCLUDED or not isinstance(item.first, SourcePosition):
        reject('has no decoded presentation')
    rate = stream.get(Quantity.SAMPLE_RATE)  # the provider reports integer rates only; checked here regardless
    if not isinstance(rate, Reported) or rate.value.denominator != 1:
        reject('has no reported integer sample rate')
    if _measured_value(stream, Quantity.CONTINUITY_BREAKS) != 0 \
            or _measured_value(stream, Quantity.CONTINUITY_UNTESTED_BOUNDARIES) != 0:
        reject('is not continuous')
    early, late = (stream.get(q) for q in (Quantity.CONTINUITY_MAX_EARLY_DRIFT, Quantity.CONTINUITY_MAX_LATE_DRIFT))
    if not (isinstance(early, Measured) and isinstance(late, Measured)):
        reject('has no measured timestamp drift')
    if any(d.value.value > 1 or d.value.seconds > DRIFT_CAP_SECONDS for d in (early, late)):
        reject('timestamp drift exceeds one tick or 1 ms')
    samples = stream.get(Quantity.DECODED_SAMPLE_COUNT)
    if not isinstance(samples, Measured) or samples.qualification.records_skipped or not samples.value:
        reject('has no complete decoded sample count')
    if not isinstance(item.terminal, SourcePosition) or not isinstance(item.terminal.observation, Inferred):
        reject('has no inferred terminal presentation')
    return AudioRealization(index, rate.value.numerator, item.first.time.seconds, samples, early, late, ())


# Step 10: keep ranges against the prefix and each audio stream.

def _frame_ranges(keep, rate, prefix):
    ranges = []
    for r in keep:
        start, end = (int(ms_to_seconds(t) * rate) for t in (r.start_ms, r.end_ms))
        if end > prefix:
            _reject(RejectionStep.KEEP_RANGES, 'Keep range exceeds the uninterrupted video frames')
        ranges.append((start, end))
    return tuple(ranges)


def _sample(value, index):
    """An exact sample position, or a rejection: no rounding is introduced."""
    if value.denominator != 1:
        _reject(RejectionStep.KEEP_RANGES, f'Keep range is not at a whole sample of audio stream {index}')
    return value.numerator


def _audio_segments(audio, derivation, keep):
    """Both end safeguards (C-C3), then one exact segment per keep (C-D7, C-C4)."""
    index, rate, first = audio.stream_index, audio.sample_rate, audio.first
    terminal = next(stream for stream in derivation.streams if stream.stream.index == index).terminal.time.seconds
    segments = []
    for r in keep:
        s, e = ms_to_seconds(r.start_ms), ms_to_seconds(r.end_ms)
        if e > terminal:
            _reject(RejectionStep.KEEP_RANGES, f'Keep range ends after the audio of stream {index}')
        gap = max(Fraction(0), min(e, first) - s)
        count = _sample((e - s) * rate, index)
        if e <= first:
            segments.append(AudioSegment(gap, count, None, count))
            continue
        n0, n1 = _sample((max(s, first) - first) * rate, index), _sample((e - first) * rate, index)
        if n1 > audio.decoded_sample_count.value:
            _reject(RejectionStep.KEEP_RANGES, f'Keep range ends after the decoded samples of audio stream {index}')
        segments.append(AudioSegment(gap, _sample(gap * rate, index), (n0, n1), count))
    return AudioRealization(index, rate, first, audio.decoded_sample_count, audio.early_drift, audio.late_drift,
                            tuple(segments))
