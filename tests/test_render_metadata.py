"""Output metadata policy (docs/ARCHITECTURE.md, rendering.py): no inherited chapters or descriptive metadata."""
import json
import shutil
import subprocess
import tempfile
import unittest
from array import array
from pathlib import Path
from calculogic_medialab.editing import create_plan
from calculogic_medialab.rendering import compile_render, render
from calculogic_medialab.temporal import SourceRange

DESCRIPTIVE = {'title': 'Synthetic title', 'artist': 'Synthetic artist', 'comment': 'Synthetic comment'}
FFMETADATA = ';FFMETADATA1\n' + ''.join(f'{k}={v}\n' for k, v in DESCRIPTIVE.items()) + (
    '[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1500\ntitle=Intro\n'
    '[CHAPTER]\nTIMEBASE=1/1000\nSTART=1500\nEND=4000\ntitle=Main\n')


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_chapters', '-show_streams', '-show_format', '-of', 'json', str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def dominant_hz(path, audio_index):
    """Estimate a pure tone's frequency from rising zero crossings of decoded 48 kHz mono samples."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', f'0:a:{audio_index}', '-ac', '1', '-ar', '48000',
                          '-f', 's16le', '-'], capture_output=True, check=True).stdout
    samples = array('h'); samples.frombytes(raw)
    crossings = sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)
    return crossings / (len(samples) / 48000)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class OutputMetadataPolicyTests(unittest.TestCase):
    def test_inherited_chapters_and_descriptive_metadata_are_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); src = d / 'source.mp4'; out = d / 'result.mp4'
            (d / 'meta.txt').write_text(FFMETADATA, encoding='utf-8')
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=30',
                            '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000',
                            '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=48000', '-i', str(d / 'meta.txt'),
                            '-t', '4', '-map', '0:v', '-map', '1:a', '-map', '2:a', '-map_metadata', '3', '-map_chapters', '3',
                            '-metadata:s:a:0', 'language=eng', '-metadata:s:a:1', 'language=fra',
                            '-c:v', 'libx264', '-c:a', 'aac', str(src)], check=True)

            source = probe(src)  # Preconditions: the fixture really carries what the policy must exclude.
            self.assertEqual(len(source['chapters']), 2)
            for key, value in DESCRIPTIVE.items():
                self.assertEqual(source['format']['tags'].get(key), value)
            self.assertEqual([s.get('tags', {}).get('language') for s in source['streams'] if s['codec_type'] == 'audio'], ['eng', 'fra'])

            result = probe(render(create_plan(src, [SourceRange(0, 1000), SourceRange(2000, 3500)]), out)['format']['filename'])
            self.assertEqual(result['chapters'], [])
            tags = result['format'].get('tags', {})
            for key in DESCRIPTIVE:
                self.assertNotIn(key, tags)
            self.assertEqual([s['codec_type'] for s in result['streams']], ['video', 'audio', 'audio'])
            for s in result['streams']:
                self.assertNotIn(s.get('tags', {}).get('language'), ('eng', 'fra'))
            self.assertEqual(int(result['streams'][0]['nb_frames']), 75)
            self.assertAlmostEqual(float(result['format']['duration']), 2.5, delta=.03)
            self.assertAlmostEqual(dominant_hz(out, 0), 440, delta=10)
            self.assertAlmostEqual(dominant_hz(out, 1), 880, delta=10)


class OutputMetadataCommandTests(unittest.TestCase):
    """The fixture alone cannot tell explicit exclusion from incidental loss, so check the command too."""

    def test_render_command_disables_each_inherited_mapping_scope(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'source'; src.touch()
            plan = create_plan(src, [SourceRange(0, 1000)])
            metadata = {'streams': [
                {'index': 0, 'codec_type': 'video', 'r_frame_rate': '30/1', 'avg_frame_rate': '30/1', 'start_time': '0', 'duration': '4'},
                {'index': 1, 'codec_type': 'audio', 'start_time': '0', 'duration': '4'}]}
            args = compile_render(plan, Path(d) / 'out.mp4', metadata)
            pairs = list(zip(args, args[1:]))
            for option in ('-map_metadata', '-map_metadata:s', '-map_chapters'):
                self.assertIn((option, '-1'), pairs)
            self.assertLess(args.index('-map_chapters'), len(args) - 1)  # output options precede the output path
