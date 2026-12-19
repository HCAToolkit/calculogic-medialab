"""Render eligibility and realization intent (slice C, issue #44): render_eligibility.py and command construction.

Sources are synthetic observation results from `render_support` (generated frame records, no media). Every
rejection of the issue's order 1-10 has a fixed-text reason and a test; accepted cases pin the exact intended
values of the realization record (frame ranges, leading gaps, sample ranges and counts).
"""
import ast
import dataclasses
import unittest
from fractions import Fraction
from pathlib import Path

import render_support as rs
from calculogic_medialab.identity import FileLocator, SizeMtimeEvidence, SourceBinding
from calculogic_medialab import render_eligibility
from calculogic_medialab.render_eligibility import (
    AudioSegment, EligibilityResult, EligibleRender, KeepBinding, PrefixCase, RejectionStep as Step, RenderRejection, eligible_render)
from calculogic_medialab.rendering import compile_render, derive_output_expectations
from calculogic_medialab.source_time import SourceTimeDerivation


def decide_bound(specs, *ranges, plan=None, metadata=None, **build):
    """The whole EligibilityResult: the realization record and the machine-local source binding."""
    probe, result = rs.build(specs, **build)
    return eligible_render(plan or rs.plan(*ranges), probe if metadata is None else metadata, result)


def decide(specs, *ranges, **options):
    """The path-free realization record of the decision."""
    return decide_bound(specs, *ranges, **options).realization


def video_pts(steps, period=256, start=0):
    """Video pts from point steps: each step advances that many grid points."""
    pts, point = [start], 0
    for step in steps:
        point += step
        pts.append(start + point * period)
    return pts


def segment(gap, leading, source, count):
    return AudioSegment(Fraction(gap), leading, source, count)


class AcceptedTests(unittest.TestCase):
    def test_standard_source_gives_the_exact_realization_record(self):
        result = decide(rs.standard())
        self.assertIsInstance(result, EligibleRender)
        self.assertIsInstance(result.derivation, SourceTimeDerivation)
        self.assertEqual(result.anchor.index, 0)
        self.assertIs(result.binding, KeepBinding.SOURCE_MS_AT_ANCHOR_ZERO)
        self.assertEqual((result.tool_version, result.evidence_outcome), ('6.1.1', rs.MATCH))
        self.assertEqual(result.duration, Fraction(3, 2))
        video = result.video
        self.assertEqual((video.stream_index, video.rate, video.prefix_case, video.prefix_frames),
                         (0, 60, PrefixCase.NO_DEPARTURES, 240))
        self.assertEqual(video.frame_ranges, ((0, 30), (60, 120)))
        self.assertEqual(video.frame_count, 90)
        (audio,) = result.audio
        self.assertEqual((audio.stream_index, audio.sample_rate, audio.first), (1, 48000, Fraction(21, 1000)))
        self.assertEqual(audio.decoded_sample_count.value, 190 * 1024)
        self.assertEqual((audio.early_drift.value.value, audio.late_drift.value.value), (0, 0))
        self.assertEqual(audio.segments, (segment(Fraction(21, 1000), 1008, (0, 22992), 24000),
                                          segment(0, 0, (46992, 94992), 48000)))
        self.assertTrue(all(not s.generated for s in audio.segments))

    def test_result_is_immutable(self):
        result = decide(rs.standard())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.video = None

    def test_final_frame_skip_gives_a_prefix_one_frame_short(self):
        pts = video_pts([1] * 238 + [3])  # 240 frames; the last frame skips two points
        result = decide([rs.video(pts=pts), rs.audio()], (0, 500), (3000, 3950))
        self.assertEqual((result.video.prefix_case, result.video.prefix_frames), (PrefixCase.FINAL_FRAME_SKIP, 239))

    def test_keep_up_to_the_prefix_end_is_accepted_and_past_it_rejected(self):
        pts = video_pts([1] * 238 + [3])  # P = 239: frames 0 … 238; 3950 ms is frame 237
        audio = rs.audio(frames=200)
        self.assertEqual(decide([rs.video(pts=pts), audio], (3900, 3950)).video.frame_ranges, ((234, 237),))
        with self.assertRaises(RenderRejection) as caught:
            decide([rs.video(pts=pts), audio], (3900, 4000))  # end cell 240 > 239
        self.assertEqual((caught.exception.step, str(caught.exception)),
                         (Step.KEEP_RANGES, 'Keep range exceeds the uninterrupted video frames'))

    def test_attached_picture_is_not_the_video_stream(self):
        picture = rs.video(1, pts=[0], disposition={'attached_pic': 1})
        result = decide([rs.video(), picture, rs.audio(2)])
        self.assertEqual((result.video.stream_index, [a.stream_index for a in result.audio]), (0, [2]))

    def test_every_audio_stream_is_used_in_source_order_with_its_own_offset(self):
        streams = [rs.video(), rs.audio(1, first=1008), rs.audio(2, first=0), rs.audio(3, first=-1008)]
        result = decide(streams, (0, 500))
        self.assertEqual([a.first for a in result.audio], [Fraction(21, 1000), 0, Fraction(-21, 1000)])
        self.assertEqual([a.segments for a in result.audio], [
            (segment(Fraction(21, 1000), 1008, (0, 22992), 24000),),
            (segment(0, 0, (0, 24000), 24000),),
            (segment(0, 0, (1008, 25008), 24000),)])

    def test_keep_wholly_before_the_audio_is_generated_silence_with_no_source_range(self):
        result = decide([rs.video(), rs.audio(first=28800, frames=150)], (0, 500), (500, 1000), (1000, 2000))
        self.assertEqual(result.audio[0].segments, (
            segment(Fraction(1, 2), 24000, None, 24000),
            segment(Fraction(1, 10), 4800, (0, 19200), 24000),
            segment(0, 0, (19200, 67200), 48000)))
        self.assertEqual([s.generated for s in result.audio[0].segments], [True, False, False])

    def test_drift_of_exactly_one_tick_is_admitted(self):
        # 984 samples are 20.5 ms at 48 kHz; pts rounded up then down: cumulative drift 0.5, 1, 0.5 ticks.
        result = decide([rs.video(), rs.audio(time_base='1/1000', pts=[0, 21, 42, 62], samples=984)], (0, 50))
        audio = result.audio[0]
        self.assertEqual((audio.early_drift.value.value, audio.late_drift.value.value), (0, 1))


class RejectionTests(unittest.TestCase):
    """The first failing step of the issue's order is the one reported, with fixed text."""

    def assertRejected(self, step, message, specs, *ranges, **options):
        with self.assertRaises(RenderRejection) as caught:
            decide(specs, *ranges, **options)
        self.assertEqual((caught.exception.step, str(caught.exception)), (step, message))
        self.assertIsInstance(caught.exception, ValueError)
        self.assertNotIn(rs.LOCATOR, str(caught.exception))

    # 1-3: source evidence and metadata (C-D1)
    def test_1_plan_signature_differs_from_the_observed_source(self):
        self.assertRejected(Step.SIGNATURE, 'Source signature changed since plan creation', rs.standard(),
                            plan=rs.plan(signature=(1, 2)))

    def test_1_observation_of_another_source_with_the_same_signature(self):
        # PR #45 review C-I4: matching size and mtime do not bind an observation of a different locator.
        other = str(Path(rs.LOCATOR).with_name('other-source.mkv'))
        self.assertRejected(Step.SIGNATURE, 'Observation is not of the plan source', rs.standard(),
                            plan=rs.plan(source=other))
        self.assertNotIn(other, 'Observation is not of the plan source')

    def test_1_locator_is_compared_before_the_signature(self):
        other = str(Path(rs.LOCATOR).with_name('other-source.mkv'))
        self.assertRejected(Step.SIGNATURE, 'Observation is not of the plan source', rs.standard(),
                            plan=rs.plan(source=other, signature=(1, 2)))

    def test_2_source_changed_while_observed(self):
        self.assertRejected(Step.EVIDENCE, 'Source changed or became unavailable while it was observed',
                            rs.standard(), final=(4097, rs.SIGNATURE[1]))

    def test_3_metadata_does_not_reconcile(self):
        message = 'Probe metadata does not match the observed streams'
        for name, streams in (('codec type', [{'index': 0, 'codec_type': 'video'}, {'index': 1, 'codec_type': 'video'}]),
                              ('missing stream', [{'index': 0, 'codec_type': 'video'}]),
                              ('extra stream', [{'index': 0, 'codec_type': 'video'}, {'index': 1, 'codec_type': 'audio'},
                                                {'index': 2, 'codec_type': 'audio'}]),
                              ('no index', [{'codec_type': 'video'}, {'index': 1, 'codec_type': 'audio'}])):
            with self.subTest(name):
                self.assertRejected(Step.METADATA, message, rs.standard(), metadata={'streams': streams})

    # 4: streams (C-D3)
    def test_4_one_usable_video_and_at_least_one_audio_stream(self):
        message = 'Render requires one video stream and at least one audio stream'
        self.assertRejected(Step.STREAMS, message, [rs.video()])
        self.assertRejected(Step.STREAMS, message, [rs.video(), rs.video(1), rs.audio(2)])

    # 5-6: origin (C-D2)
    def test_5_origin_indeterminate(self):
        message = 'Source time origin is indeterminate for the video stream'
        self.assertRejected(Step.ORIGIN, message, [rs.video(pts=[]), rs.audio()])
        self.assertRejected(Step.ORIGIN, message, rs.standard(), end=False)

    def test_6_anchor_not_at_zero(self):
        self.assertRejected(Step.ANCHOR_START, 'Video does not start at stored time zero',
                            [rs.video(pts=video_pts([1] * 239, start=256)), rs.audio()])

    # 7: rate and boundaries (C-D4)
    def test_7_rates_unequal_or_unreported(self):
        message = 'Video r_frame_rate and avg_frame_rate must be reported and equal'
        self.assertRejected(Step.GRID, message, [rs.video(avg='30/1'), rs.audio()])
        self.assertRejected(Step.GRID, message, [rs.video(rate='0/0', pts=video_pts([1] * 239)), rs.audio()])

    def test_7_boundary_off_the_grid_depends_on_the_plan_not_a_rate_list(self):
        at_24 = rs.video(rate='24/1', pts=video_pts([1] * 95, period=640))
        self.assertEqual(decide([at_24, rs.audio()], (0, 500), (1000, 2000)).video.frame_ranges, ((0, 12), (24, 48)))
        self.assertRejected(Step.GRID, 'Keep range boundary is not on the video frame grid', [at_24, rs.audio()],
                            (0, 100))

    # 8: the uninterrupted prefix (C-D5)
    def test_8_departures_other_than_one_final_frame_skip(self):
        message = 'Video frames are not an uninterrupted run on the frame grid'
        cases = {
            'skip that is not the last frame': video_pts([1] * 100 + [2] + [1] * 138),
            'two skips': video_pts([1] * 237 + [2, 2]),
            'repeated point': video_pts([1] * 100 + [0] + [1] * 138),
            'backward step': video_pts([1] * 100 + [-1, 2] + [1] * 137),
            'off point': [p + (128 if i == 50 else 0) for i, p in enumerate(video_pts([1] * 239))],
        }
        for name, pts in cases.items():
            with self.subTest(name):
                self.assertRejected(Step.PREFIX, message, [rs.video(pts=pts), rs.audio()])

    def test_8_skip_retained_but_not_at_the_maximum_pts(self):
        # A final skip after a backward step: the skip is the last frame, but the backward step fails first.
        pts = video_pts([1] * 100 + [-1, 2] + [1] * 136 + [3])
        self.assertRejected(Step.PREFIX, 'Video frames are not an uninterrupted run on the frame grid',
                            [rs.video(pts=pts), rs.audio()])

    # 9: audio admission (C-D6, C-D6a)
    def test_9_audio_break(self):
        pts = [1008 + k * 1024 + (1 if k >= 5 else 0) for k in range(190)]
        self.assertRejected(Step.AUDIO, 'Audio stream 1 is not continuous', [rs.video(), rs.audio(pts=pts)])

    def test_9_drift_beyond_one_tick_without_breaks(self):
        message = 'Audio stream 1 timestamp drift exceeds one tick or 1 ms'
        reviewer = [22 * k for k in range(60)]  # ⅔ ms gap per boundary, no break, drift growing without bound
        cancelling = [22 * k for k in range(7)] + [132 + 21 * k for k in range(1, 13)]  # +4 then back to 0
        for name, pts in (('22 ms steps', reviewer), ('cancelling', cancelling)):
            with self.subTest(name):
                self.assertRejected(Step.AUDIO, message, [rs.video(), rs.audio(time_base='1/1000', pts=pts)], (0, 100))

    def test_9_coarse_time_base_is_capped_at_one_millisecond(self):
        # 240 samples are half a 10 ms tick: drift reaches one tick, which is 10 ms.
        self.assertRejected(Step.AUDIO, 'Audio stream 1 timestamp drift exceeds one tick or 1 ms',
                            [rs.video(), rs.audio(time_base='1/100', pts=[0, 1, 2], samples=240)], (0, 50))

    def test_9_missing_final_sample_count(self):
        audio = rs.audio(nb_samples=[1024] * 189 + [None])
        self.assertRejected(Step.AUDIO, 'Audio stream 1 has no measured timestamp drift', [rs.video(), audio])

    def test_9_sample_rate_not_a_reported_integer(self):
        # The provider reports only integer rates: a decimal or rational sample rate is malformed (Unknown).
        for rate in ('44100.5', '88201/2', None):
            with self.subTest(rate=rate):
                audio = rs.audio(time_base='1/1000', sample_rate=rate, pts=[0], samples=1024)
                self.assertRejected(Step.AUDIO, 'Audio stream 1 has no reported integer sample rate',
                                    [rs.video(), audio], (0, 50))

    def test_9_audio_without_decoded_frames(self):
        self.assertRejected(Step.AUDIO, 'Audio stream 1 has no decoded presentation', [rs.video(), rs.audio(pts=[])])

    def test_9_streams_are_checked_in_index_order(self):
        broken = [1008 + k * 1024 + (1 if k >= 5 else 0) for k in range(190)]
        self.assertRejected(Step.AUDIO, 'Audio stream 2 is not continuous',
                            [rs.video(), rs.audio(1), rs.audio(2, pts=broken), rs.audio(3, pts=[])])

    # 10: keep ranges (C-D5, C-C3, C-C4)
    def test_10_keep_past_the_audio_terminal(self):
        self.assertRejected(Step.KEEP_RANGES, 'Keep range ends after the audio of stream 1',
                            [rs.video(), rs.audio(frames=100)], (0, 500), (1000, 2500))

    def test_10_both_end_safeguards_apply_independently(self):
        # 984 samples are 20.5 ms. Late drift of one tick at the last frame: the terminal (800.5 ms) admits
        # a keep ending at 800 ms, but the decoded samples (799.5 ms of them) do not.
        late = [0 if k == 0 else int(Fraction(41, 2) * k + Fraction(1, 2) * (k % 2)) for k in range(38)] + [780]
        self.assertRejected(Step.KEEP_RANGES, 'Keep range ends after the decoded samples of audio stream 1',
                            [rs.video(), rs.audio(time_base='1/1000', pts=late, samples=984)], (0, 800))
        # Early drift of one tick from a first presentation at 1 ms: the samples reach 800.5 ms, the terminal
        # only 799.5 ms.
        early = [1 + int(Fraction(41, 2) * k - Fraction(1, 2) * (k % 2)) for k in range(38)] + [779]
        self.assertRejected(Step.KEEP_RANGES, 'Keep range ends after the audio of stream 1',
                            [rs.video(), rs.audio(time_base='1/1000', pts=early, samples=984)], (0, 800))

    def test_10_sample_positions_must_be_whole(self):
        # First presentation at 1/3000 s and 44.1 kHz: the leading gap is 14.7 samples.
        pts = [1 + round(Fraction(k * 1024 * 3000, 44100)) for k in range(10)]
        audio = rs.audio(time_base='1/3000', sample_rate='44100', pts=pts)
        self.assertRejected(Step.KEEP_RANGES, 'Keep range is not at a whole sample of audio stream 1',
                            [rs.video(), audio], (0, 50))

    def test_earlier_step_wins(self):
        self.assertRejected(Step.SIGNATURE, 'Source signature changed since plan creation', [rs.video()],
                            plan=rs.plan(signature=(1, 2)))
        self.assertRejected(Step.STREAMS, 'Render requires one video stream and at least one audio stream',
                            [rs.video(pts=[])])

    def test_requires_an_observation_result(self):
        with self.assertRaises(TypeError):
            eligible_render(rs.plan(), {'streams': []}, None)


class CommandTests(unittest.TestCase):
    """Command construction and output expectations read the one EligibleRender."""

    def test_graph_for_two_keeps_and_three_audio_offsets(self):
        streams = [rs.video(), rs.audio(1, first=1008), rs.audio(2, first=28800, frames=150), rs.audio(3, first=-1008)]
        eligible = decide_bound(streams, (0, 500), (1000, 2000))
        args = compile_render(eligible, Path('out.mp4'))
        graph = args[args.index('-filter_complex') + 1].split(';')
        self.assertEqual(graph, [
            "[0:0]select='between(n,0,29)+between(n,60,119)',settb=1/60,setpts=N[vout]",
            '[0:1]asetpts=N/SR/TB,atrim=start_sample=0:end_sample=22992,asetpts=N/SR/TB,adelay=delays=1008S:all=1[a0_0]',
            '[0:1]asetpts=N/SR/TB,atrim=start_sample=46992:end_sample=94992,asetpts=N/SR/TB[a0_1]',
            '[a0_0][a0_1]concat=n=2:v=0:a=1,asetpts=N/SR/TB[aout0]',
            '[0:2]asetpts=N/SR/TB,atrim=end_sample=1,volume=0,apad=whole_len=24000[a1_0]',
            '[0:2]asetpts=N/SR/TB,atrim=start_sample=19200:end_sample=67200,asetpts=N/SR/TB[a1_1]',
            '[a1_0][a1_1]concat=n=2:v=0:a=1,asetpts=N/SR/TB[aout1]',
            '[0:3]asetpts=N/SR/TB,atrim=start_sample=1008:end_sample=25008,asetpts=N/SR/TB[a2_0]',
            '[0:3]asetpts=N/SR/TB,atrim=start_sample=49008:end_sample=97008,asetpts=N/SR/TB[a2_1]',
            '[a2_0][a2_1]concat=n=2:v=0:a=1,asetpts=N/SR/TB[aout2]'])
        self.assertEqual(args[:9], ['ffmpeg', '-hide_banner', '-nostdin', '-n', '-copyts', '-i', rs.LOCATOR,
                                    '-filter_complex', args[8]])
        maps = [args[i + 1] for i, a in enumerate(args) if a == '-map']
        self.assertEqual(maps, ['[vout]', '[aout0]', '[aout1]', '[aout2]'])
        pairs = list(zip(args, args[1:]))
        self.assertIn(('-r', '60/1'), pairs)
        self.assertIn(('-fps_mode', 'cfr'), pairs)
        reserved = compile_render(eligible, Path('out.mp4'), replace_reserved_output=True)
        self.assertEqual(reserved[3], '-y')

    def test_output_grid_time_base_is_one_frame(self):
        eligible = decide_bound([rs.video(rate='24/1', pts=video_pts([1] * 95, period=640)), rs.audio()], (0, 500))
        args = compile_render(eligible, Path('out.mp4'))
        self.assertEqual(args[8].split(';')[0], "[0:0]select='between(n,0,11)',settb=1/24,setpts=N[vout]")
        self.assertIn(('-r', '24/1'), list(zip(args, args[1:])))

    def test_expectations_come_from_the_same_result(self):
        eligible = decide([rs.video(), rs.audio(1), rs.audio(2)])
        expectations = derive_output_expectations(eligible)
        self.assertEqual((expectations.video_frames, expectations.duration, expectations.frame_rate,
                          expectations.stream_types), (90, Fraction(3, 2), 60, ('video', 'audio', 'audio')))

    def test_command_reads_the_established_source_binding(self):
        # PR #45 review C-I4: the command's input is the binding eligibility established, not a separate argument.
        decided = decide_bound(rs.standard())
        self.assertEqual(decided.source, SourceBinding(FileLocator(rs.LOCATOR), SizeMtimeEvidence(*rs.SIGNATURE)))
        args = compile_render(decided, Path('out.mp4'))
        self.assertEqual(args[args.index('-i') + 1], decided.source.locator.path)
        with self.assertRaises(TypeError):  # the realization record alone does not name the source
            compile_render(decided.realization, Path('out.mp4'))

    def test_realization_record_is_path_free(self):
        # PR #45 review C-I5: the record holds no locator, file name or machine-local signature, in any field or
        # in its representation. The binding stays in the EligibilityResult.
        plan = rs.plan(signature=(4099, 1_712_345_678_901_234_567))
        decided = decide_bound(rs.standard(), plan=plan, signature=(plan.size_bytes, plan.mtime_ns))
        record = decided.realization
        text = repr(record)
        for leaked in (rs.LOCATOR, Path(rs.LOCATOR).name, Path(rs.LOCATOR).stem, str(Path(rs.LOCATOR).parent),
                       str(plan.mtime_ns), str(plan.size_bytes)):
            self.assertNotIn(leaked, text)
        local = (SourceBinding, FileLocator, SizeMtimeEvidence)
        seen, stack = set(), [record]
        while stack:
            value = stack.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            self.assertNotIsInstance(value, local)
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                stack.extend(getattr(value, f.name) for f in dataclasses.fields(value))
            elif isinstance(value, (tuple, list)):
                stack.extend(value)
        self.assertEqual(decided.source.locator.path, rs.LOCATOR)  # the binding is still there to execute

    def test_consumers_accept_only_an_eligible_render(self):
        with self.assertRaises(TypeError):
            compile_render({'streams': []}, Path('out.mp4'))
        with self.assertRaises(TypeError):
            EligibilityResult({'streams': []}, SourceBinding(FileLocator(rs.LOCATOR)))
        with self.assertRaises(TypeError):
            derive_output_expectations({'streams': []})


class OwnershipTests(unittest.TestCase):
    def test_eligibility_imports_only_its_declared_dependencies(self):
        tree = ast.parse(Path(render_eligibility.__file__).read_text(encoding='utf-8'))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.add(('.' * node.level) + (node.module or ''))
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
        self.assertEqual(imported, {'dataclasses', 'enum', 'fractions', '.media_observations', '.presentation_cadence',
                                    '.source_time', '.temporal', '.identity'})


if __name__ == '__main__':
    unittest.main()
