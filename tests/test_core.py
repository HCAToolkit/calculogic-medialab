import json
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from calculogic_medialab.temporal import SourceRange
from calculogic_medialab.editing import create_plan, EditPlan
from calculogic_medialab.transcription import import_whisper_ndjson
from calculogic_medialab.rendering import render, compile_render
from calculogic_medialab.media import probe_value


class CoreTests(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(SourceRange(100, 1100).frame_bounds_30(), (3, 33))
        with self.assertRaises(ValueError): SourceRange(0, 1).frame_bounds_30()
        with self.assertRaises(ValueError): SourceRange(2, 2)

    def test_plan_round_trip_and_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'source'; f.touch()
            p = create_plan(f, [SourceRange(0, 1000), SourceRange(2000, 3000)])
            self.assertEqual(p, EditPlan.from_dict(p.to_dict()))
            self.assertEqual(p.duration_ms, 2000)
            with self.assertRaises(ValueError): create_plan(f, [SourceRange(0, 1000), SourceRange(500, 2000)])

    def test_plan_rejects_directory_source(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'Expected a media file'):
                create_plan(d, [SourceRange(0, 1000)])

    def test_probe_value_parses_exactly_and_rejects_invalid(self):
        self.assertEqual(probe_value({'r': '30000/1001'}, 'r') * 1001, 30000)
        self.assertEqual(probe_value({}, 'start_time', '0'), 0)
        self.assertEqual(probe_value({'r': '-0.021000'}, 'r'), Fraction(-21, 1000))
        self.assertEqual(probe_value({'r': 30}, 'r'), 30)
        malformed = ('0/0', '30/00', 'N/A', '', ' 30/1', '1e3', 'inf', 'nan', '1_000', '\u0663\u0660',
                     True, False, 30.0, float('inf'), float('nan'), [], {}, ['30/1'])
        for bad in malformed:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'invalid r metadata'):
                probe_value({'index': 0, 'r': bad}, 'r')
        with self.assertRaisesRegex(ValueError, 'no r metadata'):
            probe_value({'index': 0}, 'r')

    def test_undefined_frame_rate_is_rejected_by_render_eligibility(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'source'; f.touch()
            plan = create_plan(f, [SourceRange(0, 1000)])
            video = {'index': 0, 'codec_type': 'video', 'r_frame_rate': '30/1', 'avg_frame_rate': '0/0', 'start_time': '0', 'duration': '4'}
            audio = {'index': 1, 'codec_type': 'audio', 'start_time': '0', 'duration': '4'}
            with self.assertRaisesRegex(ValueError, "invalid avg_frame_rate metadata: '0/0'"):
                compile_render(plan, Path(d) / 'out.mp4', {'streams': [video, audio]})

    def test_transcript_offset(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'source'; f.touch()
            n = Path(d) / 'input.json'; n.write_text(json.dumps({'start': 35952, 'end': 44952, 'text': 'synthetic test', 'language': 'en'})+'\n')
            r = import_whisper_ndjson(n, f, 30000)
            self.assertEqual(r['segments'][0]['source_start_ms'], 65952)
            self.assertEqual(r['segments'][0]['source_end_ms'], 74952)
            self.assertEqual(r['source']['locator'], str(f.resolve()))  # v2 keeps the resolved path as the locator

    def test_transcript_rejects_directory_source(self):
        with tempfile.TemporaryDirectory() as d:
            n = Path(d) / 'input.whisper.ndjson'; n.write_text(json.dumps({'start': 0, 'end': 1000, 'text': 'synthetic'})+'\n')
            with self.assertRaisesRegex(ValueError, 'Expected a media file'):
                import_whisper_ndjson(n, d, 30000)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
    def test_two_audio_tracks_and_frame_count(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'source.mp4'; o = Path(d) / 'result.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x90:rate=30','-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-f','lavfi','-i','sine=frequency=880:sample_rate=48000','-t','4','-map','0:v','-map','1:a','-map','2:a','-c:v','libx264','-c:a','aac',str(f)], check=True)
            p = create_plan(f, [SourceRange(0, 1000), SourceRange(2000, 3500)])
            result = render(p, o)
            self.assertEqual(len([s for s in result['streams'] if s['codec_type']=='audio']), 2)
            self.assertEqual(int(result['streams'][0]['nb_frames']),75)
            self.assertAlmostEqual(float(result['format']['duration']),2.5,delta=.03)
            with self.assertRaises(FileExistsError): render(p,o)
            f.write_bytes(b'changed')
            with self.assertRaises(ValueError): render(p,Path(d)/'stale.mp4')
