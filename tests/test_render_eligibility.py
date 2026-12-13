"""Renderer temporal eligibility (issue #18, S5b): docs/ARCHITECTURE.md (rendering.py, temporal eligibility).

The characterization tests pin v1 behavior that S5b must preserve: compiled commands, output expectations,
rejection messages and check order. Command construction and output expectations must agree on each case.
"""
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from calculogic_medialab.editing import create_plan
from calculogic_medialab.rendering import compile_render, derive_output_expectations
from calculogic_medialab.temporal import SourceRange


def video(**changes):
    stream = {'index': 0, 'codec_type': 'video', 'r_frame_rate': '30/1', 'avg_frame_rate': '30/1',
              'start_time': '0', 'duration': '4'}
    return {**stream, **changes}


def audio(index, **changes):
    return {**{'index': index, 'codec_type': 'audio', 'start_time': '0', 'duration': '4'}, **changes}


def without(stream, key):
    return {k: v for k, v in stream.items() if k != key}


def metadata(*streams):
    return {'streams': list(streams)}


STANDARD = metadata(video(), audio(1), audio(2))
FILTER_GRAPH = ';'.join([
    '[0:0]trim=start_frame=0:end_frame=30,setpts=PTS-STARTPTS[v0]',
    '[0:1]atrim=start=0.000:end=1.000,asetpts=PTS-STARTPTS[a0_0]',
    '[0:2]atrim=start=0.000:end=1.000,asetpts=PTS-STARTPTS[a0_1]',
    '[0:0]trim=start_frame=60:end_frame=105,setpts=PTS-STARTPTS[v1]',
    '[0:1]atrim=start=2.000:end=3.500,asetpts=PTS-STARTPTS[a1_0]',
    '[0:2]atrim=start=2.000:end=3.500,asetpts=PTS-STARTPTS[a1_1]',
    '[v0][a0_0][a0_1][v1][a1_0][a1_1]concat=n=2:v=1:a=2[vout][aout0][aout1]'])
ENCODING = ['-map_metadata', '-1', '-map_metadata:s', '-1', '-map_chapters', '-1',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart', 'out.mp4']

# (case, metadata, exact error message). A message naming a stream index shows which check ran first.
REJECTIONS = [
    ('no audio', metadata(video()), 'Bootstrap requires one video stream and at least one audio stream'),
    ('two videos', metadata(video(), video(index=1), audio(2)),
     'Bootstrap requires one video stream and at least one audio stream'),
    ('only an attached picture', metadata(video(disposition={'attached_pic': 1}), audio(1)),
     'Bootstrap requires one video stream and at least one audio stream'),
    ('undefined r_frame_rate', metadata(video(r_frame_rate='0/0'), audio(1)),
     "Stream 0 has invalid r_frame_rate metadata: '0/0'"),
    ('missing r_frame_rate', metadata(without(video(), 'r_frame_rate'), audio(1)), 'Stream 0 has no r_frame_rate metadata'),
    ('undefined avg_frame_rate', metadata(video(avg_frame_rate='0/0'), audio(1)),
     "Stream 0 has invalid avg_frame_rate metadata: '0/0'"),
    ('r_frame_rate checked before avg_frame_rate', metadata(video(r_frame_rate='25/1', avg_frame_rate='0/0'), audio(1)),
     'Bootstrap requires nominal 30 fps input'),
    ('NTSC rate', metadata(video(r_frame_rate='30000/1001', avg_frame_rate='30000/1001'), audio(1)),
     'Bootstrap requires nominal 30 fps input'),
    ('avg_frame_rate differs', metadata(video(avg_frame_rate='2997/100'), audio(1)), 'Bootstrap requires nominal 30 fps input'),
    ('decimal 29.97', metadata(video(r_frame_rate='29.97'), audio(1)), 'Bootstrap requires nominal 30 fps input'),
    ('rate before start', metadata(video(r_frame_rate='25/1', start_time='1'), audio(1)), 'Bootstrap requires nominal 30 fps input'),
    ('nonzero video start', metadata(video(start_time='0.033333'), audio(1)), 'Nonzero stream start not supported by bootstrap'),
    ('negative audio start', metadata(video(), audio(1, start_time='-0.021000')), 'Nonzero stream start not supported by bootstrap'),
    ('malformed audio start', metadata(video(), audio(1), audio(2, start_time='N/A')),
     "Stream 2 has invalid start_time metadata: 'N/A'"),
    ('start before duration', metadata(video(start_time='1'), without(audio(1), 'duration')),
     'Nonzero stream start not supported by bootstrap'),
    ('missing audio duration', metadata(video(), audio(1), without(audio(2), 'duration')),
     'Stream duration missing; bootstrap requires explicit stream durations'),
    ('insufficient video duration', metadata(video(duration='3.4'), audio(1)), 'Keep range exceeds stream duration'),
    ('insufficient audio duration', metadata(video(), audio(1, duration='3.499')), 'Keep range exceeds stream duration'),
    ('durations checked per stream: short video first', metadata(video(duration='3'), without(audio(1), 'duration')),
     'Keep range exceeds stream duration'),
    ('durations checked per stream: missing video first', metadata(without(video(), 'duration'), audio(1, duration='3')),
     'Stream duration missing; bootstrap requires explicit stream durations'),
    ('malformed duration', metadata(video(duration='N/A'), audio(1)), "Stream 0 has invalid duration metadata: 'N/A'"),
]


class RenderEligibilityCharacterizationTests(unittest.TestCase):
    """v1 behavior that S5b preserves; passes before and after the eligibility result is introduced."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        source = Path(self.tmp.name) / 'source'
        source.touch()
        self.plan = create_plan(source, [SourceRange(0, 1000), SourceRange(2000, 3500)])

    def test_compiled_command_for_two_ranges_and_two_audio_streams(self):
        args = compile_render(self.plan, Path('out.mp4'), STANDARD)
        self.assertEqual(args, ['ffmpeg', '-hide_banner', '-nostdin', '-n', '-i', self.plan.source,
                                '-filter_complex', FILTER_GRAPH,
                                '-map', '[vout]', '-map', '[aout0]', '-map', '[aout1]', *ENCODING])
        reserved = compile_render(self.plan, Path('out.mp4'), STANDARD, replace_reserved_output=True)
        self.assertEqual(reserved[3], '-y')

    def test_output_expectations_for_two_ranges_and_two_audio_streams(self):
        expectations = derive_output_expectations(self.plan, STANDARD)
        self.assertEqual((expectations.video_frames, expectations.duration, expectations.frame_rate,
                          expectations.stream_types), (75, Fraction(5, 2), Fraction(30), ('video', 'audio', 'audio')))

    def test_accepted_metadata_variants(self):
        variants = {
            'missing start times count as zero': metadata(without(video(), 'start_time'), without(audio(1), 'start_time')),
            'rate in another form': metadata(video(r_frame_rate='60/2', avg_frame_rate='30'), audio(1)),
            'duration exactly covers the last range': metadata(video(duration='3.5'), audio(1, duration='3.500000')),
            'attached picture is not the video stream': metadata(video(index=0, disposition={'attached_pic': 1}),
                                                                video(index=1), audio(2)),
        }
        for case, meta in variants.items():
            with self.subTest(case):
                expectations = derive_output_expectations(self.plan, meta)
                self.assertEqual(expectations.video_frames, 75)
                self.assertEqual(expectations.frame_rate, 30)
                self.assertIn('trim=start_frame=60:end_frame=105', compile_render(self.plan, Path('out.mp4'), meta)[7])
        graph = compile_render(self.plan, Path('out.mp4'), variants['attached picture is not the video stream'])[7]
        self.assertTrue(graph.startswith('[0:1]trim=start_frame=0:end_frame=30'))

    def test_rejections_keep_their_messages_and_order(self):
        for case, meta, message in REJECTIONS:
            for consumer in ('compile_render', 'derive_output_expectations'):
                with self.subTest(case, consumer=consumer), self.assertRaises(ValueError) as caught:
                    if consumer == 'compile_render':
                        compile_render(self.plan, Path('out.mp4'), meta)
                    else:
                        derive_output_expectations(self.plan, meta)
                self.assertEqual(str(caught.exception), message)


if __name__ == '__main__':
    unittest.main()
