"""Compile bounded source ranges into an FFmpeg filter graph."""
import subprocess
from pathlib import Path
from .media import inspect_media, probe_value, source_signature


def compile_render(plan, output, metadata):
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
    filters = []
    inputs = []
    for i, r in enumerate(plan.keep):
        start, end = r.frame_bounds_30()
        filters.append(f"[0:{v['index']}]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS[v{i}]")
        inputs.append(f'[v{i}]')
        for j, a in enumerate(audio):
            filters.append(f"[0:{a['index']}]atrim=start={r.start_ms/1000:.3f}:end={r.end_ms/1000:.3f},asetpts=PTS-STARTPTS[a{i}_{j}]")
            inputs.append(f'[a{i}_{j}]')
    outputs = ['[vout]', *[f'[aout{j}]' for j in range(len(audio))]]
    filters.append(''.join(inputs) + f'concat=n={len(plan.keep)}:v=1:a={len(audio)}' + ''.join(outputs))
    args = ['ffmpeg', '-hide_banner', '-nostdin', '-n', '-i', plan.source, '-filter_complex', ';'.join(filters)]
    for label in outputs:
        args += ['-map', label]
    # Output metadata policy (docs/ARCHITECTURE.md): source chapters are in the source time domain and
    # descriptive tags describe the source, so no scope is inherited (global, per-stream, chapters);
    # muxer/encoder tags may still appear.
    args += ['-map_metadata', '-1', '-map_metadata:s', '-1', '-map_chapters', '-1']
    args += ['-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(output)]
    return args


def render(plan, output):
    target = Path(output).resolve()
    if target.suffix.lower() != '.mp4':
        raise ValueError('Bootstrap renders MP4 only')
    if target.exists():
        raise FileExistsError(str(target))
    if source_signature(plan.source) != {'size_bytes': plan.size_bytes, 'mtime_ns': plan.mtime_ns}:
        raise ValueError('Source signature changed since plan creation')
    metadata = inspect_media(plan.source)
    subprocess.run(compile_render(plan, target, metadata), check=True)
    return inspect_media(target)
