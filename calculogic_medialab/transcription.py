"""Import FFmpeg Whisper segment observations with explicit source mapping."""
import json
from dataclasses import dataclass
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


def _transcript_version(document):
    version = document.get('version') if isinstance(document, dict) else None
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Unsupported transcript contract')
    return version


def transcript_source_binding(document):
    """The source binding a v1 or v2 transcript recorded. v1 recorded a locator only: no evidence is fabricated.
    Only the version and source are read; segments are not validated here."""
    version = _transcript_version(document)
    if version == 1:
        return SourceBinding(FileLocator(document['source']))
    return SourceBinding.from_dict(document['source'])


def check_transcript_source(document):
    """Check the recorded binding against its locator now. Never rebinds and never modifies the document."""
    binding = transcript_source_binding(document)
    if binding.evidence is None:  # insufficient whatever the locator holds, so it is not read
        return check_evidence(None, None)
    return check_evidence(binding.evidence, observe_file_evidence(binding.locator))


# Segment observations for consumers (issue #24, S5d); docs/ARCHITECTURE.md (transcription.py).
# Each reader validates only what it returns and never modifies the document.

def _field(document, field, where='transcript'):
    try:
        return document[field]
    except KeyError:
        raise ValueError(f'Expected {field} in {where}') from None


def _recorded_segment(item, where):
    """The one validation of a recorded segment entry, shared by the reader and TranscriptObservation: exact,
    non-negative, nonempty integer sample and source ranges and string text. Offset checks need provenance."""
    if not isinstance(item, dict):
        raise ValueError(f'Expected {where} as an object')
    try:
        sample = SourceRange(_field(item, 'sample_start_ms', where), _field(item, 'sample_end_ms', where))
        source = SourceRange(_field(item, 'source_start_ms', where), _field(item, 'source_end_ms', where))
    except ValueError as exc:
        raise ValueError(f'Invalid times in {where}: {exc}') from None
    text = _field(item, 'text', where)
    if not isinstance(text, str):
        raise ValueError(f'Expected text as a string in {where}')
    return sample, source, text


def _nonnegative_int(value, what):
    if type(value) is not int or value < 0:
        raise ValueError(f'Expected {what} as a nonnegative integer, not {value!r}')
    return value


@dataclass(frozen=True)
class TranscriptProvenance:
    """Provider provenance. Only segment granularity is supported: there is no word timing."""
    provider: str
    timing_granularity: str
    sample_offset_ms: int

    def __post_init__(self):
        if type(self.provider) is not str or not self.provider:
            raise ValueError(f'Expected a nonempty provider, not {self.provider!r}')
        if self.timing_granularity != 'segment':
            raise ValueError(f'Expected segment timing granularity, not {self.timing_granularity!r}')
        _nonnegative_int(self.sample_offset_ms, 'sample_offset_ms')


@dataclass(frozen=True)
class TranscriptObservation:
    """One recognizer segment as recorded. `snapshot` is the whole original entry as JSON text, immutable at
    every depth; `record` returns a new detached dictionary on every access, so nothing can change it."""
    index: int
    source_range: SourceRange
    text: str
    snapshot: str

    def __post_init__(self):
        _nonnegative_int(self.index, 'an observation index')
        if not isinstance(self.source_range, SourceRange):
            raise ValueError(f'Expected a SourceRange, not {self.source_range!r}')
        if not isinstance(self.text, str):
            raise ValueError(f'Expected text as a string, not {self.text!r}')
        _, source, text = _recorded_segment(self.record, f'observation {self.index}')
        if (source, text) != (self.source_range, self.text):
            raise ValueError('Source range and text must equal the recorded entry')

    @property
    def record(self):
        if type(self.snapshot) is not str:
            raise ValueError('Expected the recorded entry as JSON text')
        try:
            return json.loads(self.snapshot)
        except ValueError:
            raise ValueError('Expected the recorded entry as JSON text') from None

    @property
    def sample_range(self):
        """The recorded sample range, as validated at construction."""
        return _recorded_segment(self.record, f'observation {self.index}')[0]


def transcript_provenance(document):
    """Provider provenance of a v1 or v2 transcript, validated by TranscriptProvenance."""
    _transcript_version(document)
    return TranscriptProvenance(_field(document, 'provider'), _field(document, 'timing_granularity'),
                                _field(document, 'sample_offset_ms'))


def transcript_observations(document):
    """The segments of a v1 or v2 transcript, in document order, with the consumed fields validated:
    integer sample and source ranges, source = sample + sample_offset_ms, and string text."""
    offset = transcript_provenance(document).sample_offset_ms
    segments = _field(document, 'segments')
    if type(segments) is not list:
        raise ValueError('Expected segments as a list')
    observations = []
    for index, item in enumerate(segments):
        where = f'segment {index}'
        sample, source, text = _recorded_segment(item, where)
        if (source.start_ms, source.end_ms) != (sample.start_ms + offset, sample.end_ms + offset):
            raise ValueError(f'Source times in {where} are not its sample times plus sample_offset_ms')
        try:
            snapshot = json.dumps(item, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Expected {where} to be JSON: {exc}') from None
        observations.append(TranscriptObservation(index, source, text, snapshot))
    return tuple(observations)
