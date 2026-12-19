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

from calculogic_medialab.editing import create_plan, plan_source_binding
from calculogic_medialab.media import inspect_video_times
from calculogic_medialab.render_eligibility import EligibilityResult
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


def make_deviating_source(path):
    """Like an OBS-like source with one audio stream at +21 ms, but the video stores ms and every sixth frame is
    stored one ms later than its floor: frames stay within one tick of their grid points (2/3 ms at most)."""
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=r=60:s=160x90:d=3', '-itsoffset', '0.042',
                    '-f', 'lavfi', '-i', _burst_source(0)[:-4], '-map', '0', '-map', '1', '-vf',
                    'settb=1/1000,setpts=floor(N*1000/60)+eq(mod(N\\,6)\\,5)', '-fps_mode', 'passthrough',
                    '-enc_time_base:v', '1/1000', '-c:v', 'libx264', '-g', '60', '-c:a', 'aac', str(path)], check=True)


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


def frame_hashes(path):
    """MD5 of every decoded video frame, in output order."""
    run = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-f', 'framemd5', '-'],
                         capture_output=True, text=True, check=True)
    return [line.rsplit(',', 1)[1].strip() for line in run.stdout.splitlines() if not line.startswith('#')]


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
        cls.sources['deviating'] = cls.dir / 'deviating.mkv'
        make_deviating_source(cls.sources['deviating'])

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
        plan, out, result = self.render('obs', (0, 500), (1000, 2000))
        record = result.realization
        self.assertEqual(record.audio[0].first, Fraction(21, 1000))
        self.assertEqual([(s.leading_gap, s.leading_samples, s.source_samples) for s in record.audio[0].segments],
                         [(Fraction(21, 1000), 1008, (0, 22992)), (0, 0, (46992, 94992))])
        self.assertOnsets(out, 0, [Fraction(342, 1000), Fraction(842, 1000)])
        self.assertExactOutput(out, result, 90, Fraction(3, 2))
        text = repr(record)  # PR #45 review C-I5: the returned record is path-free
        for leaked in (plan.source, Path(plan.source).name, str(self.dir), str(plan.mtime_ns)):
            self.assertNotIn(leaked, text)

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
                expected = [sum(s.sample_count for s in a.segments) for a in result.realization.audio]
                self.assertEqual(self.pcm_samples(plan, result, out), expected)

    @staticmethod
    def bound(plan, result):
        """The returned record is path-free (C-I5), so a test pairs it with the plan's binding to rebuild the graph."""
        return EligibilityResult(result.realization, plan_source_binding(plan))

    def pcm_samples(self, plan, result, out):
        """Render the same graph with PCM audio (AAC adds its own priming) and count the samples per stream."""
        pcm = out.with_suffix('.pcm.mkv')
        args = compile_render(self.bound(plan, result), pcm)
        args[args.index('aac')] = 'pcm_s16le'
        del args[args.index('-b:a'):args.index('-b:a') + 2]
        del args[args.index('-movflags'):args.index('-movflags') + 2]
        subprocess.run(args, check=True, capture_output=True)
        return sample_counts(pcm)

    def test_video_timestamp_deviations_do_not_size_the_audio(self):
        # PR #45 review C-I1. Six frames stored from 0 to 84 ms span 100.8 ms by concat's mean-duration rule, so one
        # combined concat padded each 100 ms keep's audio to it (48342 samples in place of 48000 on FFmpeg 6.1.1).
        keeps = tuple((200 * k, 200 * k + 100) for k in range(10))
        plan, out, result = self.render('deviating', *keeps)
        self.assertEqual(result.realization.video.assessment.placement.name, 'WITHIN_ONE_TICK')
        self.assertEqual(self.pcm_samples(plan, result, out), [48000])
        self.assertExactOutput(out, result, 60, Fraction(1))

    def test_selected_frames_are_neither_dropped_nor_duplicated(self):
        # PR #45 review C-I2: the stated output rate and constant-rate sync keep every selected frame once. A
        # lossless encode of the same graph is compared, frame by frame, with the source frames it selects.
        for name in ('obs', 'deviating'):
            with self.subTest(source=name):
                plan, out, result = self.render(name, (0, 500), (1000, 2000))
                lossless = out.with_suffix('.lossless.mp4')
                args = compile_render(self.bound(plan, result), lossless)
                args[args.index('-crf'):args.index('-crf') + 2] = ['-qp', '0']
                run = subprocess.run(args[:1] + ['-progress', 'pipe:1'] + args[1:], check=True,
                                     capture_output=True, text=True)
                progress = dict(line.split('=', 1) for line in run.stdout.splitlines() if '=' in line)
                self.assertEqual((progress['dup_frames'], progress['drop_frames']), ('0', '0'))
                source = frame_hashes(self.sources[name])
                selected = [source[i] for start, end in result.realization.video.frame_ranges
                            for i in range(start, end)]
                self.assertEqual(len(selected), 90)
                self.assertEqual(frame_hashes(lossless), selected)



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

    def test_fractional_rate_with_compatible_boundaries(self):
        # 30000/1001 fps. Plan v1 boundaries are whole multiples of 100 ms, and a grid point of this rate is a
        # whole multiple of 1001 ms (30 frames), so the first compatible boundary after 0 is 100100 ms (3000 frames).
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / 'source.mp4', Path(d) / 'out.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=32x32:rate=30000/1001',
                            '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000', '-t', '101', '-c:v', 'libx264',
                            '-preset', 'ultrafast', '-c:a', 'aac', str(src)], check=True)
            result = render(create_plan(src, [SourceRange(0, 100100)]), out)
            self.assertEqual(result.realization.video.rate, Fraction(30000, 1001))
            self.assertEqual(result.realization.video.frame_ranges, ((0, 3000),))
            self.assertEqual(inspect_video_times(out), tuple(Fraction(1001 * i, 30000) for i in range(3000)))
            self.assertEqual(int(result.probe['streams'][0]['nb_frames']), 3000)


if __name__ == '__main__':
    unittest.main()
