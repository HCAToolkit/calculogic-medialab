"""Realize one eligible render as an FFmpeg filter graph, verify the rendered output, and run the render lifecycle.

Eligibility is decided once by render_eligibility.py (slice C, issue #44); this module only reads that result.
"""
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from . import publication
from .media import inspect_media, inspect_video_times, observe_stream_timing, probe_value, source_signature
from .media_observations import DecodeSelection
from .render_eligibility import EligibleRender, eligible_render


# --- Realization (C-D7) ---------------------------------------------------------------------------------------

def _audio_segment_filter(stream_index, segment):
    """One keep of one audio stream on its sample clock (`asetpts=N/SR/TB`, sample n at n/R), selected by sample
    index, never by timestamp. A generated segment is the stream's first sample silenced and padded, so it has the
    stream's own sample format and channel layout; it reads no source range."""
    head = f'[0:{stream_index}]asetpts=N/SR/TB,'
    if segment.generated:
        return head + f'atrim=end_sample=1,volume=0,apad=whole_len={segment.sample_count}'
    n0, n1 = segment.source_samples
    body = head + f'atrim=start_sample={n0}:end_sample={n1},asetpts=N/SR/TB'
    if segment.leading_samples:
        body += f',adelay=delays={segment.leading_samples}S:all=1'
    return body


def compile_render(plan, output, eligible, *, replace_reserved_output=False):
    """Build the FFmpeg command from one EligibleRender. FFmpeg refuses existing outputs (-n) unless the output is a
    staging file this process reserved exclusively (replace_reserved_output=True, -y).

    Input timestamps are kept as stored (-copyts). Video frames are selected by decoded index; each segment starts
    at 0, so concat sizes every segment by its selected frames rather than by stored positions (otherwise it pads
    the audio of a keep that does not start at 0). After concatenation the frames are numbered in a time base of
    one frame, so output frame i is at exactly i/r. Each audio segment
    is exactly (e − s)·R samples by construction: no stretching, resampling or trailing padding."""
    if not isinstance(eligible, EligibleRender):
        raise TypeError('Expected an EligibleRender')
    video = eligible.video
    filters, inputs = [], []
    for i, (start, end) in enumerate(video.frame_ranges):
        filters.append(f'[0:{video.stream_index}]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS[v{i}]')
        inputs.append(f'[v{i}]')
        for j, audio in enumerate(eligible.audio):
            filters.append(_audio_segment_filter(audio.stream_index, audio.segments[i]) + f'[a{i}_{j}]')
            inputs.append(f'[a{i}_{j}]')
    audio_outputs = [f'[aout{j}]' for j in range(len(eligible.audio))]
    filters.append(''.join(inputs) + f'concat=n={len(video.frame_ranges)}:v=1:a={len(eligible.audio)}[vcat]'
                   + ''.join(audio_outputs))
    rate = video.rate
    filters.append(f'[vcat]settb={rate.denominator}/{rate.numerator},setpts=N[vout]')
    args = ['ffmpeg', '-hide_banner', '-nostdin', '-y' if replace_reserved_output else '-n',
            '-copyts', '-i', plan.source, '-filter_complex', ';'.join(filters)]
    for label in ['[vout]', *audio_outputs]:
        args += ['-map', label]
    # Output metadata policy (docs/ARCHITECTURE.md): source chapters are in the source time domain and
    # descriptive tags describe the source, so no scope is inherited (global, per-stream, chapters);
    # muxer/encoder tags may still appear.
    args += ['-map_metadata', '-1', '-map_metadata:s', '-1', '-map_chapters', '-1']
    args += ['-fps_mode', 'passthrough', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-c:a', 'aac',
             '-b:a', '192k', '-movflags', '+faststart', str(output)]
    return args


# Output verification (docs/ARCHITECTURE.md, issue #8; slice C, C-D9). Depends only on probe data, not on command
# construction above, so it can be extracted from this module without changing its contract.

@dataclass(frozen=True)
class OutputExpectations:
    video_frames: int
    duration: Fraction           # seconds
    frame_rate: Fraction         # the output grid's rate (the source rate); one frame is the tolerance
    stream_types: tuple          # e.g. ('video', 'audio', 'audio'), in output order


class OutputVerificationError(ValueError):
    def __init__(self, mismatches):
        self.mismatches = tuple(mismatches)
        super().__init__('Rendered output failed verification: ' + '; '.join(self.mismatches))


def derive_output_expectations(eligible):
    if not isinstance(eligible, EligibleRender):
        raise TypeError('Expected an EligibleRender')
    return OutputExpectations(video_frames=eligible.video.frame_count, duration=eligible.duration,
                              frame_rate=eligible.video.rate,
                              stream_types=('video',) + ('audio',) * len(eligible.audio))


def _exact_seconds(value):
    """Format an exact duration to microseconds with integer arithmetic only (no float conversion)."""
    micros = round(value * 1_000_000)
    sign = '-' if micros < 0 else ''
    whole, frac = divmod(abs(micros), 1_000_000)
    return f'{sign}{whole}.{frac:06d}s'


def _check_duration(owner, label, expectations, mismatches):
    """A duration within one frame of the expected one; a missing or malformed duration is a mismatch."""
    try:
        duration = probe_value(owner, 'duration', label=label)
    except ValueError as exc:
        mismatches.append(str(exc))
        return
    if abs(duration - expectations.duration) > 1 / expectations.frame_rate:
        mismatches.append(f'{label} duration {_exact_seconds(duration)} differs from expected '
                          f'{_exact_seconds(expectations.duration)} by more than one frame')


def _check_video_times(expectations, video_times, mismatches):
    """Every output video presentation time, in presentation order, is exactly i/r (C-C1)."""
    expected = tuple(Fraction(i) / expectations.frame_rate for i in range(expectations.video_frames))
    if tuple(video_times) != expected:
        mismatches.append('video presentation timestamps are not exactly on the output frame grid')


def verify_output(expectations, output_probe, video_times):
    """Compare observed output structure and timing with expectations; raise listing every mismatch.

    Structural and timing only: confirms stream types, positions, the video frame count, the container and stream
    durations and the exact video presentation times, not which content each stream carries. `video_times` are the
    exact output video presentation times in seconds (media.inspect_video_times). Only the consumed probe structure
    is checked (object, list of stream objects, format object).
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
        _check_duration(video[0], 'Video stream', expectations, mismatches)
    for position, stream in enumerate(streams):
        if stream.get('codec_type') == 'audio':
            _check_duration(stream, f'Audio stream {position}', expectations, mismatches)
    container = output_probe.get('format', {})
    if not isinstance(container, dict):
        mismatches.append('output probe format is not an object')
    else:
        _check_duration(container, 'Container', expectations, mismatches)
    _check_video_times(expectations, video_times, mismatches)
    if mismatches:
        raise OutputVerificationError(mismatches)


# --- Lifecycle ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderResult:
    """A published render: the verified output probe (its filename is the published path) and the in-memory
    realization record (C-D8), which holds exact intended values only. Neither is serialized here (U1)."""
    probe: dict
    realization: EligibleRender


def _signature(plan):
    return {'size_bytes': plan.size_bytes, 'mtime_ns': plan.mtime_ns}


def render(plan, output, *, publication_mechanism=publication.HARD_LINK):
    """Render, verify and publish without overwriting; only verified output reaches `output`.

    Lifecycle (docs/ARCHITECTURE.md): one decoded observation of the source and one eligibility decision with
    output expectations, then the publication capability preflight, then FFmpeg into a reserved staging file, the
    source recheck, probe, verify and publish. Any failure or handled interruption before the commit point (the
    successful publication link) removes the staging file and re-raises without creating `output`; after it,
    `output` holds the verified file and stays.
    """
    target = publication.destination_path(output)  # folder resolved; the final name is never followed
    if target.suffix.lower() != '.mp4':
        raise ValueError('Bootstrap renders MP4 only')
    if publication.entry_exists(target):
        raise FileExistsError(str(target))
    # A cheap early form of rejection step 1, before the decoded observation reads the whole source.
    if source_signature(plan.source) != _signature(plan):
        raise ValueError('Source signature changed since plan creation')
    metadata = inspect_media(plan.source)
    observed = observe_stream_timing(plan.source, decode=DecodeSelection.ALL)
    eligible = eligible_render(plan, metadata, observed)
    expectations = derive_output_expectations(eligible)
    publication.check_capability(target, publication_mechanism)
    staged = publication.reserve_staging(target)
    try:
        subprocess.run(compile_render(plan, staged, eligible, replace_reserved_output=True), check=True)
        if source_signature(plan.source) != _signature(plan):
            raise ValueError('Source signature changed during render')
        result = inspect_media(staged)
        verify_output(expectations, result, inspect_video_times(staged))
        publication.publish(staged, target, publication_mechanism)  # commit point inside: the link
    except BaseException:  # includes KeyboardInterrupt; the staging name is ours, the destination is not
        publication.discard(staged)  # never raises, so the original error is what propagates
        raise
    # Publication links rather than copies, so the verified probe describes the published file.
    result['format']['filename'] = str(target)
    return RenderResult(result, eligible)
