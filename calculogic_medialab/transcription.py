"""Import FFmpeg Whisper segment observations with explicit source mapping."""
import json
from pathlib import Path
from .identity import FileLocator, SourceBinding, check_evidence
from .media import observe_file_evidence, observe_regular_file, resolve_source_file
from .temporal import SourceRange


def import_whisper_ndjson(path, source, sample_start_ms):
    """Write transcript v2: v1 plus the source binding with weak evidence observed at import."""
    if type(sample_start_ms) is not int or sample_start_ms < 0:
        raise ValueError('Expected nonnegative integer sample offset')
    # Same regular-file rule as plans (media.py), checked before the observations are read.
    source_path = resolve_source_file(source)
    # The source as observed at import, not when the sample was extracted (docs/ARCHITECTURE.md, binding limits).
    # One stat supplies the evidence and shows it is still a regular file; if not, import fails.
    binding = SourceBinding(FileLocator(str(source_path)), observe_regular_file(source_path))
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
    return {'version': 2, 'provider': 'ffmpeg_whisper', 'timing_granularity': 'segment',
            'source': binding.to_dict(), 'sample_offset_ms': sample_start_ms,
            'segments': observations}


def transcript_source_binding(document):
    """The source binding a v1 or v2 transcript recorded. v1 recorded a locator only: no evidence is fabricated.
    Only the version and source are read; segments are not validated here."""
    version = document.get('version') if isinstance(document, dict) else None
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Unsupported transcript contract')
    if version == 1:
        return SourceBinding(FileLocator(document['source']))
    return SourceBinding.from_dict(document['source'])


def check_transcript_source(document):
    """Check the recorded binding against its locator now. Never rebinds and never modifies the document."""
    binding = transcript_source_binding(document)
    if binding.evidence is None:  # insufficient whatever the locator holds, so it is not read
        return check_evidence(None, None)
    return check_evidence(binding.evidence, observe_file_evidence(binding.locator))
