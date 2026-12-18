"""Rendered synchronization on generated OBS-like sources (slice C, issue #44, acceptance 1-4).

Fixtures are generated here with FFmpeg: 60 fps H.264 video from 0 and AAC with 1 kHz bursts in Matroska, with no
stream duration, as OBS writes. AAC priming puts the first decoded audio 21 ms before the audio's own start, so
`-itsoffset 0.042` gives a first decoded presentation at +21 ms (as in the owner's recordings) and no offset gives
-21 ms (as in fixture F1). A burst at audio-relative time a therefore sits at source time itsoffset + a.

Onsets are measured with silencedetect and must be within 1 ms of the correct onset: the keep's output position
plus the burst's source time minus the keep start. No footage is used.
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from calculogic_medialab.editing import create_plan
from calculogic_medialab.media import inspect_video_times
from calculogic_medialab.rendering import compile_render, render
from calculogic_medialab.temporal import SourceRange

BURSTS = (Fraction(3, 10), Fraction(13, 10))  # audio-relative burst times, 50 ms each
TOLERANCE = Fraction(1, 1000)


def _burst_source(index):
    return (f'aevalsrc=if(between(t\\,0.3\\,0.35)+between(t\\,1.3\\,1.35)\\,sin(2*PI*1000*t)\\,0):s=48000:d=3'
            f'[a{index}]')


def make_source(path, offsets):
    """60 fps video and one AAC stream per itsoffset (seconds, as text), each carrying BURSTS."""
    args = ['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=r=60:s=160x90:d=3']
    for offset in offsets:
        args += ['-itsoffset', offset, '-f', 'lavfi', '-i', _burst_source(0)[:-4]]
    args += ['-map', '0']
    for i in range(len(offsets)):
        args += ['-map', str(i + 1)]
    args += ['-c:v', 'libx264', '-g', '60', '-c:a', 'aac', str(path)]
    subprocess.run(args, check=True)


def onsets(path, audio_index):
    """Burst onsets (s) of one audio stream of a rendered file, from silencedetect, as exact decimals."""
    run = subprocess.run(['ffmpeg', '-nostats', '-i', str(path), '-map', f'0:a:{audio_index}', '-af',
                          'silencedetect=n=-30dB:d=0.1', '-f', 'null', '-'], capture_output=True, text=True, check=True)
    ends = [line.split('silence_end: ')[1].split()[0] for line in run.stderr.splitlines() if 'silence_end' in line]
    return [Fraction(end) for end in ends]


def sample_counts(path):
    """Decoded samples per audio stream, from frame records."""
    probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=index,codec_type:'
                                       'frame=stream_index,nb_samples', '-of', 'json', str(path)],
                                      capture_output=True, text=True, check=True).stdout)
    audio = [s['index'] for s in probe['streams'] if s['codec_type'] == 'audio']
    return [sum(f['nb_samples'] for f in probe['frames'] if f.get('stream_index') == i) for i in audio]


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class RenderSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cls.sources = {}
        for name, offsets in (('obs', ('0.042',)), ('plain', ('0',)), ('late', ('0.542',)),
                              ('three', ('0.042', '0.021', '0'))):
            cls.sources[name] = cls.dir / f'{name}.mkv'
            make_source(cls.sources[name], offsets)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def render(self, name, *keeps):
        plan = create_plan(self.sources[name], [SourceRange(*k) for k in keeps])
        out = Path(tempfile.mkdtemp(dir=self.dir)) / 'out.mp4'
        return plan, out, render(plan, out)

    def assertOnsets(self, out, audio_index, expected):
        measured = onsets(out, audio_index)[:len(expected)]
        self.assertEqual(len(measured), len(expected), measured)
        for got, want in zip(measured, expected):
            self.assertLessEqual(abs(got - want), TOLERANCE, (float(got), float(want)))

    def assertExactOutput(self, out, result, frames, duration):
        times = inspect_video_times(out)
        self.assertEqual(times, tuple(Fraction(i, 60) for i in range(frames)))
        streams = result.probe['streams']
        self.assertEqual(int(streams[0]['nb_frames']), frames)
        for stream in streams:
            self.assertLessEqual(abs(Fraction(stream['duration']) - duration), Fraction(1, 60))

    def test_obs_like_keep_at_zero_and_inside_the_audio(self):
        _, out, result = self.render('obs', (0, 500), (1000, 2000))
        record = result.realization
        self.assertEqual(record.audio[0].first, Fraction(21, 1000))
        self.assertEqual([(s.leading_gap, s.leading_samples, s.source_samples) for s in record.audio[0].segments],
                         [(Fraction(21, 1000), 1008, (0, 22992)), (0, 0, (46992, 94992))])
        self.assertOnsets(out, 0, [Fraction(342, 1000), Fraction(842, 1000)])
        self.assertExactOutput(out, result, 90, Fraction(3, 2))

    def test_plain_negative_offset(self):
        _, out, result = self.render('plain', (0, 2000))
        self.assertEqual(result.realization.audio[0].first, Fraction(-21, 1000))
        self.assertOnsets(out, 0, [Fraction(3, 10), Fraction(13, 10)])
        self.assertExactOutput(out, result, 120, Fraction(2))

    def test_keep_wholly_before_the_audio_is_silent(self):
        # First decoded audio at 521 ms: keep 0-500 is generated silence, keep 500-1000 starts with 21 ms of it.
        _, out, result = self.render('late', (0, 500), (500, 1000), (1000, 2000))
        segments = result.realization.audio[0].segments
        self.assertEqual([s.generated for s in segments], [True, False, False])
        self.assertEqual(segments[1].leading_samples, 1008)
        self.assertOnsets(out, 0, [Fraction(842, 1000), Fraction(1842, 1000)])
        self.assertExactOutput(out, result, 120, Fraction(2))

    def test_each_stream_of_a_multi_offset_source(self):
        _, out, result = self.render('three', (0, 500), (1000, 2000))
        self.assertEqual([a.first for a in result.realization.audio],
                         [Fraction(21, 1000), Fraction(0), Fraction(-21, 1000)])
        for index, first in enumerate((Fraction(342, 1000), Fraction(321, 1000), Fraction(3, 10))):
            with self.subTest(stream=index):
                self.assertOnsets(out, index, [first, Fraction(1, 2) + first])
        self.assertExactOutput(out, result, 90, Fraction(3, 2))

    def test_graph_sample_counts_are_exact_before_encoding(self):
        # AAC adds its own priming, so the graph's samples are counted as PCM, per stream and per segment.
        # A keep that does not start at 0 once made concat pad the audio to the stored video positions.
        for name, keeps in (('three', ((0, 500), (1000, 2000))), ('late', ((0, 500), (500, 1000), (1000, 2000))),
                            ('late', ((500, 1000), (1000, 2000))), ('three', ((1000, 2000),))):
            with self.subTest(name=name, keeps=keeps):
                plan, out, result = self.render(name, *keeps)
                pcm = out.with_suffix('.pcm.mkv')
                args = compile_render(plan, pcm, result.realization)
                args[args.index('aac')] = 'pcm_s16le'
                del args[args.index('-b:a'):args.index('-b:a') + 2]
                del args[args.index('-movflags'):args.index('-movflags') + 2]
                subprocess.run(args, check=True, capture_output=True)
                expected = [sum(s.sample_count for s in a.segments) for a in result.realization.audio]
                self.assertEqual(sample_counts(pcm), expected)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class ThirtyFpsOutputGridTests(unittest.TestCase):
    def test_mp4_source_at_30_fps_renders_on_the_exact_grid(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / 'source.mp4', Path(d) / 'out.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=30', '-f', 'lavfi',
                            '-i', 'sine=frequency=440:sample_rate=48000', '-t', '4', '-c:v', 'libx264', '-c:a', 'aac',
                            str(src)], check=True)
            render(create_plan(src, [SourceRange(0, 1000), SourceRange(2000, 3500)]), out)
            self.assertEqual(inspect_video_times(out), tuple(Fraction(i, 30) for i in range(75)))


if __name__ == '__main__':
    unittest.main()
