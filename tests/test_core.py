import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from calculogic_medialab.temporal import SourceRange
from calculogic_medialab.editing import create_plan, EditPlan
from calculogic_medialab.transcription import import_whisper_ndjson
from calculogic_medialab.rendering import render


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

    def test_transcript_offset(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'source'; f.touch()
            n = Path(d) / 'input.json'; n.write_text(json.dumps({'start': 35952, 'end': 44952, 'text': 'synthetic test', 'language': 'en'})+'\n')
            r = import_whisper_ndjson(n, f, 30000)
            self.assertEqual(r['segments'][0]['source_start_ms'], 65952)
            self.assertEqual(r['segments'][0]['source_end_ms'], 74952)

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
