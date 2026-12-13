"""Transcript import and source identity (issue #20, S5c): docs/ARCHITECTURE.md (identity.py, transcription.py)
and docs/TEMPORAL_AND_MEDIA_IDENTITY.md section 5. Synthetic fixtures only."""
import json
import tempfile
import unittest
from pathlib import Path
from calculogic_medialab.transcription import import_whisper_ndjson

LINES = [{'start': 0, 'end': 1500, 'text': 'synthetic one', 'language': 'en'},
         {'start': 2000, 'end': 2600, 'text': ' synthetic two'}]


class TranscriptImportCharacterizationTests(unittest.TestCase):
    """Import behavior that transcript v2 keeps: segment mapping, input handling and rejections."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.source = self.dir / 'source.mp4'
        self.source.write_bytes(b'synthetic media bytes')
        self.ndjson = self.dir / 'sample.whisper.ndjson'

    def write(self, text, encoding='utf-8'):
        self.ndjson.write_text(text, encoding=encoding)

    def test_segments_map_sample_time_to_source_time(self):
        # BOM and blank lines are accepted; language is optional.
        self.write('\n'.join(json.dumps(item) for item in LINES[:1]) + '\n\n' + json.dumps(LINES[1]) + '\n', 'utf-8-sig')
        result = import_whisper_ndjson(self.ndjson, self.source, 30000)
        self.assertEqual(result['segments'], [
            {'sample_start_ms': 0, 'sample_end_ms': 1500, 'source_start_ms': 30000, 'source_end_ms': 31500,
             'text': 'synthetic one', 'language': 'en'},
            {'sample_start_ms': 2000, 'sample_end_ms': 2600, 'source_start_ms': 32000, 'source_end_ms': 32600,
             'text': ' synthetic two', 'language': None}])
        for key, value in (('provider', 'ffmpeg_whisper'), ('timing_granularity', 'segment'), ('sample_offset_ms', 30000)):
            self.assertEqual(result[key], value)

    def test_rejections(self):
        line = json.dumps(LINES[0]) + '\n'
        cases = [
            (line, -1, self.source, ValueError, 'Expected nonnegative integer sample offset'),
            (line, True, self.source, ValueError, 'Expected nonnegative integer sample offset'),
            ('{"start": 1000, "end": 1000, "text": "a"}\n', 0, self.source, ValueError,
             'Expected a nonnegative, nonempty half-open range'),
            ('{"start": 0.5, "end": 1000, "text": "a"}\n', 0, self.source, ValueError, 'Range endpoints must be integer milliseconds'),
            ('{"start": 0, "end": 1000, "text": 5}\n', 0, self.source, ValueError, 'Expected text'),
            ('{"start": 0, "end": 1000}\n', 0, self.source, KeyError, "'text'"),
            (line, 0, self.dir, ValueError, None),                    # a directory is not a media file
            (line, 0, self.dir / 'missing.mp4', FileNotFoundError, None),
        ]
        for text, offset, source, error, message in cases:
            with self.subTest(text=text, offset=offset, source=source.name):
                self.write(text)
                with self.assertRaises(error) as caught:
                    import_whisper_ndjson(self.ndjson, source, offset)
                if message is not None:
                    self.assertEqual(str(caught.exception), message)

    def test_current_import_writes_transcript_v1(self):
        self.write(json.dumps(LINES[0]) + '\n')
        result = import_whisper_ndjson(self.ndjson, self.source, 0)
        self.assertEqual((result['version'], result['source']), (1, str(self.source.resolve())))


if __name__ == '__main__':
    unittest.main()
