"""Import FFmpeg Whisper segment observations with explicit source mapping."""
import json
from pathlib import Path
from .media import resolve_source_file
from .temporal import SourceRange


def import_whisper_ndjson(path, source, sample_start_ms):
    if type(sample_start_ms) is not int or sample_start_ms < 0:
        raise ValueError('Expected nonnegative integer sample offset')
    # Same regular-file rule as plans (media.py), checked before the observations are read.
    source_path = resolve_source_file(source)
    observations = []
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            r = SourceRange(item['start'], item['end'])
            if not isinstance(item['text'], str):
                raise ValueError('Expected text')
            observations.append({'sample_start_ms': r.start_ms, 'sample_end_ms': r.end_ms,
                'source_start_ms': r.start_ms + sample_start_ms, 'source_end_ms': r.end_ms + sample_start_ms,
                'text': item['text'], 'language': item.get('language')})
    return {'version': 1, 'provider': 'ffmpeg_whisper', 'timing_granularity': 'segment',
            'source': str(source_path), 'sample_offset_ms': sample_start_ms,
            'segments': observations}
