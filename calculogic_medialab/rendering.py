"""Compile bounded source ranges into an FFmpeg filter graph, and verify the rendered output."""
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from . import publication
from .media import inspect_media, probe_value, source_signature
from .temporal import ConversionOutcome, FrameGrid, FrameRate, ms_to_seconds


@dataclass(frozen=True)
class EligibleRender:
    """What render eligibility established for one plan and one probed source (docs/ARCHITECTURE.md,
    rendering.py, temporal eligibility). Command construction and output expectations both read it."""
    video_index: int
    audio_indexes: tuple         # in source order
    grid: FrameGrid              # probed video grid; no cell count, so no frame count is inferred
    frame_ranges: tuple          # ((first, last), ...) half-open cell ranges, one per keep range


def eligible_render(plan, metadata):
    """Make every render eligibility decision. Checks and messages are the v1 ones, in v1 order."""
    v, audio = _eligible_streams(plan, metadata)
    # Origin 0 is the bootstrap convention: a nonzero start_time was rejected and a missing one defaults
    # to zero. The rate is the probed one that passed the 30 fps check.
    # Applying a grid is the existing CFR assumption: a nominal rate is evidence, not proof.
    grid = FrameGrid(0, FrameRate(probe_value(v, 'r_frame_rate')))
    frame_ranges = []
    for r in plan.keep:
        conversion = grid.cells_for(ms_to_seconds(r.start_ms), ms_to_seconds(r.end_ms))
        if conversion.outcome is not ConversionOutcome.EXACT:  # unreachable for an edit plan v1
            raise ValueError(f'Keep range {r.start_ms}-{r.end_ms} ms is not on the source frame grid')
        frame_ranges.append(conversion.cells)
    return EligibleRender(v['index'], tuple(a['index'] for a in audio), grid, tuple(frame_ranges))


def _eligible_streams(plan, metadata):
    """Select the bootstrap's video and audio streams and enforce the v1 stream checks."""
    streams = metadata['streams']
    video = [s for s in streams if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')]
    audio = [s for s in streams if s['codec_type'] == 'audio']
    if len(video) != 1 or not audio:
        raise ValueError('Bootstrap requires one video stream and at least one audio stream')
    v = video[0]
    if any(probe_value(v, key) != 30 for key in ('r_frame_rate', 'avg_frame_rate')):
        raise ValueError('Bootstrap requires nominal 30 fps input')
    if any(probe_value(s, 'start_time', '0') != 0 for s in [v, *audio]):
        raise ValueError('Nonzero stream start not supported by bootstrap')
    for s in [v, *audio]:
        if 'duration' not in s:
            raise ValueError('Stream duration missing; bootstrap requires explicit stream durations')
        if probe_value(s, 'duration') * 1000 < plan.keep[-1].end_ms:
            raise ValueError('Keep range exceeds stream duration')
    return v, audio


def compile_render(plan, output, metadata, *, replace_reserved_output=False):
    """Build the FFmpeg command. FFmpeg refuses existing outputs (-n) unless the output is a staging
    file this process reserved exclusively (replace_reserved_output=True, -y)."""
    eligible = eligible_render(plan, metadata)
    filters = []
    inputs = []
    for i, (r, (start, end)) in enumerate(zip(plan.keep, eligible.frame_ranges, strict=True)):
        filters.append(f"[0:{eligible.video_index}]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS[v{i}]")
        inputs.append(f'[v{i}]')
        for j, a in enumerate(eligible.audio_indexes):  # audio trim formatting is v1's, unchanged by S5b
            filters.append(f"[0:{a}]atrim=start={r.start_ms/1000:.3f}:end={r.end_ms/1000:.3f},asetpts=PTS-STARTPTS[a{i}_{j}]")
            inputs.append(f'[a{i}_{j}]')
    audio_count = len(eligible.audio_indexes)
    outputs = ['[vout]', *[f'[aout{j}]' for j in range(audio_count)]]
    filters.append(''.join(inputs) + f'concat=n={len(plan.keep)}:v=1:a={audio_count}' + ''.join(outputs))
    args = ['ffmpeg', '-hide_banner', '-nostdin', '-y' if replace_reserved_output else '-n',
            '-i', plan.source, '-filter_complex', ';'.join(filters)]
    for label in outputs:
        args += ['-map', label]
    # Output metadata policy (docs/ARCHITECTURE.md): source chapters are in the source time domain and
    # descriptive tags describe the source, so no scope is inherited (global, per-stream, chapters);
    # muxer/encoder tags may still appear.
    args += ['-map_metadata', '-1', '-map_metadata:s', '-1', '-map_chapters', '-1']
    args += ['-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(output)]
    return args


# Output verification (docs/ARCHITECTURE.md, issue #8). Depends only on probe data, not on command
# construction above, so it can be extracted from this module without changing its contract.

@dataclass(frozen=True)
class OutputExpectations:
    video_frames: int
    duration: Fraction           # seconds
    frame_rate: Fraction         # expected output fps (currently the source rate); one frame is the tolerance
    stream_types: tuple          # e.g. ('video', 'audio', 'audio'), in output order


class OutputVerificationError(ValueError):
    def __init__(self, mismatches):
        self.mismatches = tuple(mismatches)
        super().__init__('Rendered output failed verification: ' + '; '.join(self.mismatches))


def derive_output_expectations(plan, metadata):
    eligible = eligible_render(plan, metadata)
    frames = sum(end - start for start, end in eligible.frame_ranges)
    return OutputExpectations(video_frames=frames, duration=Fraction(plan.duration_ms, 1000),
                              frame_rate=eligible.grid.rate.value,
                              stream_types=('video',) + ('audio',) * len(eligible.audio_indexes))


def _exact_seconds(value):
    """Format an exact duration to microseconds with integer arithmetic only (no float conversion)."""
    micros = round(value * 1_000_000)
    sign = '-' if micros < 0 else ''
    whole, frac = divmod(abs(micros), 1_000_000)
    return f'{sign}{whole}.{frac:06d}s'


def verify_output(expectations, output_probe):
    """Compare observed output structure with expectations; raise listing every mismatch.

    Structural only: confirms stream types and positions, not which content each stream carries.
    Only the consumed probe structure is checked (object, list of stream objects, format object).
    """
    if not isinstance(output_probe, dict):
        raise OutputVerificationError(['output probe is not an object'])
    mismatches = []
    streams = output_probe.get('streams')
    if not isinstance(streams, list) or not all(isinstance(s, dict) for s in streams):
        mismatches.append('output probe streams is not a list of objects')
        streams = []
    else:
        types = tuple(s.get('codec_type') for s in streams)
        if types != expectations.stream_types:
            mismatches.append(f'stream types {types} != expected {expectations.stream_types}')
    video = [s for s in streams if s.get('codec_type') == 'video']
    if len(video) == 1:
        try:
            frames = probe_value(video[0], 'nb_frames')
            if frames != expectations.video_frames:
                mismatches.append(f'video frames {frames} != expected {expectations.video_frames}')
        except ValueError as exc:
            mismatches.append(str(exc))
    container = output_probe.get('format', {})
    if not isinstance(container, dict):
        mismatches.append('output probe format is not an object')
    else:
        try:
            duration = probe_value(container, 'duration', label='Container')
            if abs(duration - expectations.duration) > 1 / expectations.frame_rate:
                mismatches.append(f'duration {_exact_seconds(duration)} differs from expected '
                                  f'{_exact_seconds(expectations.duration)} by more than one frame')
        except ValueError as exc:
            mismatches.append(str(exc))
    if mismatches:
        raise OutputVerificationError(mismatches)


def render(plan, output, *, publication_mechanism=publication.HARD_LINK):
    """Render, verify and publish without overwriting; only verified output reaches `output`.

    Lifecycle (docs/ARCHITECTURE.md): eligibility and expectations, then the publication capability
    preflight, then FFmpeg into a reserved staging file, probe, verify and publish. Any failure or
    handled interruption before the commit point (the successful publication link) removes the staging
    file and re-raises without creating `output`; after it, `output` holds the verified file and stays.
    """
    target = publication.destination_path(output)  # folder resolved; the final name is never followed
    if target.suffix.lower() != '.mp4':
        raise ValueError('Bootstrap renders MP4 only')
    if publication.entry_exists(target):
        raise FileExistsError(str(target))
    if source_signature(plan.source) != {'size_bytes': plan.size_bytes, 'mtime_ns': plan.mtime_ns}:
        raise ValueError('Source signature changed since plan creation')
    metadata = inspect_media(plan.source)
    expectations = derive_output_expectations(plan, metadata)
    publication.check_capability(target, publication_mechanism)
    staged = publication.reserve_staging(target)
    try:
        subprocess.run(compile_render(plan, staged, metadata, replace_reserved_output=True), check=True)
        result = inspect_media(staged)
        verify_output(expectations, result)
        publication.publish(staged, target, publication_mechanism)  # commit point inside: the link
    except BaseException:  # includes KeyboardInterrupt; the staging name is ours, the destination is not
        publication.discard(staged)  # never raises, so the original error is what propagates
        raise
    # Publication links rather than copies, so the verified probe describes the published file.
    result['format']['filename'] = str(target)
    return result
