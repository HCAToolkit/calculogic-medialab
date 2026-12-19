"""Output verification (docs/ARCHITECTURE.md, rendering.py; issue #8 PR 1; slice C, issue #44, C-D9): structural and
timing checks against expectations."""
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock
from calculogic_medialab import rendering
from calculogic_medialab.editing import create_plan
from calculogic_medialab.rendering import (OutputExpectations, OutputVerificationError, derive_output_expectations,
                                           render, verify_output)
from calculogic_medialab.render_eligibility import eligible_render
from calculogic_medialab.temporal import SourceRange
import render_support as rs

EXPECTED = OutputExpectations(video_frames=75, duration=Fraction(5, 2), frame_rate=Fraction(30), stream_types=('video', 'audio', 'audio'))
TIMES = tuple(Fraction(i, 30) for i in range(75))


def output_probe(types=('video', 'audio', 'audio'), nb_frames='75', duration='2.500000', stream_duration='2.500000'):
    streams = [{'index': i, 'codec_type': t} for i, t in enumerate(types)]
    for s in streams:
        if s['codec_type'] == 'video' and nb_frames is not None:
            s['nb_frames'] = nb_frames
        if stream_duration is not None:
            s['duration'] = stream_duration
    return {'streams': streams, 'format': {} if duration is None else {'duration': duration}}


def verify(probe, times=TIMES, expectations=EXPECTED):
    verify_output(expectations, probe, times)


class OutputExpectationsTests(unittest.TestCase):
    def test_expectations_derive_from_the_eligible_render(self):
        metadata, observed = rs.build([rs.video(), rs.audio(1), rs.audio(2)])
        eligible = eligible_render(rs.plan((0, 1000), (2000, 3500)), metadata, observed).realization
        self.assertEqual(derive_output_expectations(eligible), OutputExpectations(
            video_frames=150, duration=Fraction(5, 2), frame_rate=Fraction(60), stream_types=('video', 'audio', 'audio')))

    def test_expectations_are_immutable(self):
        with self.assertRaises(Exception):
            EXPECTED.video_frames = 1


class VerifyOutputTests(unittest.TestCase):
    def test_matching_output_passes(self):
        verify(output_probe())

    def test_duration_within_one_frame_passes_and_beyond_fails(self):
        verify(output_probe(duration='2.533333'))   # 2.5 + 0.033333 <= 1/30
        verify(output_probe(duration='2.466667'))
        with self.assertRaisesRegex(OutputVerificationError, 'more than one frame'):
            verify(output_probe(duration='2.533334'))

    def test_mismatches_are_reported(self):
        cases = {
            'frame count': (output_probe(nb_frames='74'), 'video frames 74 != expected 75'),
            'extra data stream': (output_probe(types=('video', 'audio', 'audio', 'data')), 'stream types'),
            'missing audio': (output_probe(types=('video', 'audio')), 'stream types'),
            'reordered streams': (output_probe(types=('audio', 'video', 'audio')), 'stream types'),
            'missing nb_frames': (output_probe(nb_frames=None), 'no nb_frames metadata'),
            'malformed nb_frames': (output_probe(nb_frames='N/A'), 'invalid nb_frames metadata'),
            'missing duration': (output_probe(duration=None), 'Container has no duration metadata'),
            'malformed duration': (output_probe(duration='N/A'), "Container has invalid duration metadata: 'N/A'"),
            'no streams key': ({'format': {'duration': '2.5'}}, 'streams is not a list of objects'),
            'empty streams': ({'streams': [], 'format': {'duration': '2.5'}}, 'stream types'),
        }
        for name, (probe, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(OutputVerificationError, message):
                verify(probe)

    def test_malformed_probe_structure_is_a_verification_failure(self):
        cases = {
            'probe is None': (None, 'output probe is not an object'),
            'probe is a list': ([], 'output probe is not an object'),
            'streams is an object': ({'streams': {}, 'format': {'duration': '2.5'}}, 'streams is not a list of objects'),
            'stream is None': ({'streams': [None], 'format': {'duration': '2.5'}}, 'streams is not a list of objects'),
            'format is a list': ({'streams': output_probe()['streams'], 'format': []}, 'format is not an object'),
        }
        for name, (probe, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(OutputVerificationError, message):
                verify(probe)

    def test_durations_are_reported_exactly_without_float_conversion(self):
        huge = '9' * 310 + '.5'
        with self.assertRaises(OutputVerificationError) as caught:
            verify(output_probe(duration=huge))
        self.assertIn(f'duration {huge}00000s differs from expected 2.500000s', str(caught.exception))
        with self.assertRaisesRegex(OutputVerificationError, r'duration 2\.533334s differs from expected 2\.500000s'):
            verify(output_probe(duration='2.533334'))

    def test_stream_durations_are_checked_within_one_frame(self):
        with self.assertRaises(OutputVerificationError) as caught:
            verify(output_probe(stream_duration='2.533334'))
        self.assertEqual(caught.exception.mismatches, (
            'Video stream duration 2.533334s differs from expected 2.500000s by more than one frame',
            'Audio stream 1 duration 2.533334s differs from expected 2.500000s by more than one frame',
            'Audio stream 2 duration 2.533334s differs from expected 2.500000s by more than one frame'))
        verify(output_probe(stream_duration='2.466667'))
        with self.assertRaisesRegex(OutputVerificationError, 'Video stream has no duration metadata'):
            verify(output_probe(stream_duration=None))

    def test_video_times_must_be_exactly_on_the_output_grid(self):
        message = 'video presentation timestamps are not exactly on the output frame grid'
        cases = {'one tick late': TIMES[:-1] + (TIMES[-1] + Fraction(1, 15360),),
                 'one frame missing': TIMES[:-1], 'one frame extra': TIMES + (Fraction(75, 30),),
                 'nonzero start': tuple(t + Fraction(1, 30) for t in TIMES), 'none': ()}
        for name, times in cases.items():
            with self.subTest(name), self.assertRaises(OutputVerificationError) as caught:
                verify(output_probe(), times)
            self.assertEqual(caught.exception.mismatches, (message,))

    def test_all_mismatches_are_listed_and_error_is_a_value_error(self):
        with self.assertRaises(ValueError) as caught:
            verify(output_probe(nb_frames='74', duration='3.0'))
        self.assertEqual(len(caught.exception.mismatches), 2)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class RenderVerificationIntegrationTests(unittest.TestCase):
    def _source(self, d):
        f = Path(d) / 'source.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=30', '-f', 'lavfi',
                        '-i', 'sine=frequency=440:sample_rate=48000', '-t', '4', '-c:v', 'libx264', '-c:a', 'aac', str(f)], check=True)
        return create_plan(f, [SourceRange(0, 1000), SourceRange(2000, 3500)])

    def test_real_render_passes_verification(self):
        with tempfile.TemporaryDirectory() as d:
            result = render(self._source(d), Path(d) / 'out.mp4')
            self.assertEqual([s['codec_type'] for s in result.probe['streams']], ['video', 'audio'])

    def test_failed_verification_raises_and_never_publishes(self):
        # Issue #8 PR 2: verification happens on the staging file, so a failing output never reaches out.
        with tempfile.TemporaryDirectory() as d:
            plan, out = self._source(d), Path(d) / 'out.mp4'
            real = rendering.inspect_media

            def tampered(path):
                probe = real(path)
                if Path(path) != Path(plan.source):
                    probe['streams'][0]['nb_frames'] = '1'
                return probe
            with mock.patch.object(rendering, 'inspect_media', side_effect=tampered):
                with self.assertRaisesRegex(OutputVerificationError, 'video frames 1 != expected 75'):
                    render(plan, out)
            self.assertFalse(out.exists())
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ['source.mp4'])
