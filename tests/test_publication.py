"""Publication contract (docs/ARCHITECTURE.md, publication.py) and the staged render lifecycle (issue #8 PR 2)."""
import errno
import logging
import os
import shutil
import subprocess
import tempfile
import unittest
import warnings
from fractions import Fraction
from pathlib import Path
from unittest import mock
from calculogic_medialab import publication, rendering
from calculogic_medialab.editing import create_plan
from calculogic_medialab.publication import PublicationUnsupportedError, check_capability, discard, publish, reserve_staging
from calculogic_medialab.media import source_signature
from calculogic_medialab.render_eligibility import EligibleRender, RenderRejection
from calculogic_medialab.rendering import OutputVerificationError, render
from calculogic_medialab.temporal import SourceRange
import render_support as rs


class UnsupportedMechanism:
    """Stands in for a filesystem without hard links (for example exFAT)."""
    name = 'unsupported'

    def link(self, source, destination):
        raise OSError(errno.EPERM, 'Operation not permitted')


class SquattingMechanism:
    """Hard link whose first link name is already taken by a file this invocation did not create."""
    name = 'hard link'

    def __init__(self):
        self.squatted = None

    def link(self, source, destination):
        if self.squatted is None:
            self.squatted = Path(destination); self.squatted.write_bytes(b'not ours')
        os.link(source, destination)


class InterruptAfterCommit:
    """Links successfully, then the process is interrupted before cleanup."""
    name = 'hard link'

    def link(self, source, destination):
        os.link(source, destination)
        if not Path(destination).name.startswith('.'):  # the real destination, not the preflight probe
            raise KeyboardInterrupt


def names(directory):
    return sorted(p.name for p in Path(directory).iterdir())


class FailingHandler(logging.Handler):
    """A logging handler that fails while emitting, as a broken caller configuration might."""

    def emit(self, record):
        raise RuntimeError('logging handler failed')


def failing_log_handler(test):
    """Attach a FailingHandler to the publication logger for the rest of the test."""
    logger = logging.getLogger('calculogic_medialab.publication')
    handler = FailingHandler(); logger.addHandler(handler)
    test.addCleanup(logger.removeHandler, handler)


class PublicationContractTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.dir)
        self.dest = self.dir / 'result.mp4'

    def test_staging_is_a_unique_reserved_sibling_keeping_the_extension(self):
        a, b = reserve_staging(self.dest), reserve_staging(self.dest)
        self.assertNotEqual(a, b)
        for staged in (a, b):
            self.assertEqual(staged.parent, self.dir)
            self.assertRegex(staged.name, r'^\.result\.partial-[0-9a-f]{12}\.mp4$')
            self.assertEqual(staged.stat().st_size, 0)

    def test_preflight_passes_and_leaves_nothing_behind(self):
        check_capability(self.dest)
        self.assertEqual(names(self.dir), [])

    def test_preflight_fails_explicitly_when_unsupported_and_cleans_up(self):
        with self.assertRaisesRegex(PublicationUnsupportedError, 'unsupported publication is not supported'):
            check_capability(self.dest, UnsupportedMechanism())
        self.assertEqual(names(self.dir), [])

    def test_preflight_refuses_an_existing_destination(self):
        self.dest.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):
            check_capability(self.dest)

    def test_publish_moves_content_and_removes_staging_name(self):
        staged = reserve_staging(self.dest); staged.write_bytes(b'verified')
        publish(staged, self.dest)
        self.assertEqual(self.dest.read_bytes(), b'verified')
        self.assertEqual(names(self.dir), ['result.mp4'])

    def test_publish_never_overwrites_an_existing_destination(self):
        self.dest.write_bytes(b'existing')
        staged = reserve_staging(self.dest); staged.write_bytes(b'new')
        with self.assertRaises(FileExistsError):
            publish(staged, self.dest)
        self.assertEqual(self.dest.read_bytes(), b'existing')
        self.assertTrue(staged.exists())  # left for the caller's discard()

    def test_publish_does_not_fall_back_when_the_mechanism_fails(self):
        staged = reserve_staging(self.dest); staged.write_bytes(b'new')
        with self.assertRaises(PublicationUnsupportedError):
            publish(staged, self.dest, UnsupportedMechanism())
        self.assertFalse(self.dest.exists())

    def test_cleanup_failure_after_publication_is_reported_but_publication_stands(self):
        staged = reserve_staging(self.dest); staged.write_bytes(b'verified')
        with mock.patch.object(publication, '_remove', return_value=OSError(errno.EACCES, 'denied')), \
                warnings.catch_warnings(), self.assertLogs('calculogic_medialab.publication', 'WARNING') as logs:
            warnings.simplefilter('error')  # P2: warning configuration must not change the outcome
            outcome = publish(staged, self.dest)
        self.assertEqual(self.dest.read_bytes(), b'verified')
        self.assertEqual(outcome.destination, self.dest)
        self.assertEqual(outcome.leftover_staging, staged)
        self.assertIn('never edit or truncate it', logs.output[0])

    def test_failing_log_handler_cannot_fail_publication_or_preflight(self):
        failing_log_handler(self)  # diagnostics are best effort
        with mock.patch.object(publication, '_remove', return_value=OSError(errno.EACCES, 'denied')):
            check_capability(self.dest)
            staged = reserve_staging(self.dest); staged.write_bytes(b'verified')
            outcome = publish(staged, self.dest)
            discard(staged)
        self.assertEqual(self.dest.read_bytes(), b'verified')
        self.assertEqual(outcome.leftover_staging, staged)

    def test_preflight_never_removes_a_link_name_it_did_not_create(self):
        squatter = SquattingMechanism()
        check_capability(self.dest, squatter)  # retries a fresh link name and succeeds
        self.assertEqual(squatter.squatted.read_bytes(), b'not ours')
        self.assertEqual(names(self.dir), [squatter.squatted.name])

    def test_existing_destination_entries_including_links_are_refused(self):
        other = self.dir / 'other.mp4'
        try:
            self.dest.symlink_to(other)  # dangling link named as the output
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f'symbolic links unavailable: {exc}')
        with self.assertRaises(FileExistsError):
            check_capability(self.dest)
        staged = reserve_staging(self.dest); staged.write_bytes(b'new')
        with self.assertRaises(FileExistsError):
            publish(staged, self.dest)
        self.assertFalse(other.exists())
        self.assertTrue(self.dest.is_symlink())

    def test_discard_removes_staging_and_tolerates_absence(self):
        staged = reserve_staging(self.dest)
        discard(staged); discard(staged)
        self.assertEqual(names(self.dir), [])


def good_output_probe(path):
    # The synthetic source is 60 fps: keeps 0-1000 and 2000-3500 ms select 150 frames.
    return {'streams': [{'index': 0, 'codec_type': 'video', 'nb_frames': '150', 'duration': '2.500000'},
                        {'index': 1, 'codec_type': 'audio', 'duration': '2.500000'}],
            'format': {'filename': str(path), 'duration': '2.500000'}}


GOOD_VIDEO_TIMES = tuple(Fraction(i, 60) for i in range(150))


class RenderLifecycleTests(unittest.TestCase):
    """Lifecycle with FFmpeg, ffprobe and the source observation substituted, so each failure point runs on any
    machine. The observation is a synthetic OBS-like source (render_support) bound to the plan's signature."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.dir)
        source = self.dir / 'source.mp4'; source.write_bytes(b'synthetic source')
        self.plan = create_plan(source, [SourceRange(0, 1000), SourceRange(2000, 3500)])
        self.out = self.dir / 'out.mp4'
        self.commands = []
        signature = source_signature(source)
        self.source_probe, self.observed = rs.build(rs.standard(), source=self.plan.source,
                                                    signature=(signature['size_bytes'], signature['mtime_ns']))

    def fake_ffmpeg(self, effect=None):
        def run(args, check):
            self.commands.append(args)
            Path(args[-1]).write_bytes(b'rendered')  # FFmpeg writes only to the staging path it is given
            if effect:
                effect()
        return run

    def probe(self, output_probe=good_output_probe):
        return lambda path: self.source_probe if Path(path) == Path(self.plan.source) else output_probe(path)

    def render(self, ffmpeg=None, probe=None, video_times=GOOD_VIDEO_TIMES, **kwargs):
        with mock.patch.object(rendering.subprocess, 'run', side_effect=ffmpeg or self.fake_ffmpeg()), \
                mock.patch.object(rendering, 'inspect_media', side_effect=probe or self.probe()), \
                mock.patch.object(rendering, 'observe_stream_timing', return_value=self.observed) as observe, \
                mock.patch.object(rendering, 'inspect_video_times', return_value=video_times):
            result = render(self.plan, self.out, **kwargs)
        self.assertEqual(observe.call_count, 1)  # one observation per render (C-D1)
        return result

    def assert_nothing_published_or_left(self):
        self.assertFalse(self.out.exists())
        self.assertEqual(names(self.dir), ['source.mp4'])

    def test_success_publishes_verified_output_and_reports_the_final_path(self):
        result = self.render()
        self.assertEqual(self.out.read_bytes(), b'rendered')
        self.assertEqual(result.probe['format']['filename'], str(self.out.resolve()))
        self.assertIsInstance(result.realization, EligibleRender)
        self.assertEqual(result.realization.video.frame_ranges, ((0, 60), (120, 210)))
        text = repr(result.realization)  # PR #45 review C-I5: the returned record is path-free
        for leaked in (self.plan.source, Path(self.plan.source).name, str(self.dir), str(self.plan.mtime_ns)):
            self.assertNotIn(leaked, text)
        self.assertEqual(names(self.dir), ['out.mp4', 'source.mp4'])
        staged = Path(self.commands[0][-1])
        self.assertRegex(staged.name, r'^\.out\.partial-[0-9a-f]{12}\.mp4$')
        self.assertIn('-y', self.commands[0]); self.assertNotIn('-n', self.commands[0])

    def test_render_failure_cleans_up(self):
        def fail():
            raise subprocess.CalledProcessError(1, 'ffmpeg')
        with self.assertRaises(subprocess.CalledProcessError):
            self.render(ffmpeg=self.fake_ffmpeg(fail))
        self.assert_nothing_published_or_left()

    def test_verification_failure_cleans_up(self):
        bad = lambda path: {**good_output_probe(path), 'streams': [{'index': 0, 'codec_type': 'video', 'nb_frames': '1'}]}
        with self.assertRaises(OutputVerificationError):
            self.render(probe=self.probe(bad))
        self.assert_nothing_published_or_left()

    def test_off_grid_output_video_times_fail_verification_and_clean_up(self):
        times = GOOD_VIDEO_TIMES[:-1] + (GOOD_VIDEO_TIMES[-1] + Fraction(1, 15360),)
        with self.assertRaisesRegex(OutputVerificationError, 'not exactly on the output frame grid'):
            self.render(video_times=times)
        self.assert_nothing_published_or_left()

    def test_source_changed_during_render_is_never_published(self):
        source = Path(self.plan.source)

        def change_source():
            source.write_bytes(b'synthetic source, changed')
        with self.assertRaisesRegex(ValueError, '^Source signature changed during render$'):
            self.render(ffmpeg=self.fake_ffmpeg(change_source))
        self.assertFalse(self.out.exists())
        self.assertEqual(names(self.dir), ['source.mp4'])

    def test_source_change_during_output_verification_is_never_published(self):
        # PR #45 review C-I4: the final source evidence check runs after verification, just before publication.
        source, calls = Path(self.plan.source), []

        def times_then_change(path):
            calls.append('verify')
            source.write_bytes(b'synthetic source, changed while verifying')
            return GOOD_VIDEO_TIMES
        with mock.patch.object(rendering, 'inspect_video_times', side_effect=times_then_change), \
                mock.patch.object(rendering.subprocess, 'run', side_effect=self.fake_ffmpeg()), \
                mock.patch.object(rendering, 'inspect_media', side_effect=self.probe()), \
                mock.patch.object(rendering, 'observe_stream_timing', return_value=self.observed), \
                self.assertRaisesRegex(ValueError, '^Source signature changed during render$'):
            render(self.plan, self.out)
        self.assertEqual(calls, ['verify'])
        self.assert_nothing_published_or_left()

    def test_interruption_cleans_up(self):
        def interrupt():
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.render(ffmpeg=self.fake_ffmpeg(interrupt))
        self.assert_nothing_published_or_left()

    def test_destination_appearing_after_preflight_is_left_untouched(self):
        def competing_writer():
            self.out.write_bytes(b'someone else')
        with self.assertRaises(FileExistsError):
            self.render(ffmpeg=self.fake_ffmpeg(competing_writer))
        self.assertEqual(self.out.read_bytes(), b'someone else')
        self.assertEqual(names(self.dir), ['out.mp4', 'source.mp4'])

    def test_cleanup_failure_never_replaces_the_original_error(self):
        def fail():
            raise subprocess.CalledProcessError(1, 'ffmpeg')
        with mock.patch.object(publication, '_remove', return_value=OSError(errno.EACCES, 'denied')), \
                warnings.catch_warnings(), self.assertLogs('calculogic_medialab.publication', 'WARNING'):
            warnings.simplefilter('error')
            with self.assertRaises(subprocess.CalledProcessError):
                self.render(ffmpeg=self.fake_ffmpeg(fail))
        self.assertFalse(self.out.exists())

    def test_failing_log_handler_never_replaces_the_original_error(self):
        def fail():
            raise subprocess.CalledProcessError(1, 'ffmpeg')
        failing_log_handler(self)
        with mock.patch.object(publication, '_remove', return_value=OSError(errno.EACCES, 'denied')):
            with self.assertRaises(subprocess.CalledProcessError):
                self.render(ffmpeg=self.fake_ffmpeg(fail))
        self.assertFalse(self.out.exists())

    def test_symlink_named_as_output_is_refused_and_not_followed(self):
        other = self.dir / 'other.mp4'
        try:
            self.out.symlink_to(other)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f'symbolic links unavailable: {exc}')
        with self.assertRaises(FileExistsError):
            self.render()
        self.assertFalse(other.exists())
        self.assertTrue(self.out.is_symlink())
        self.assertEqual(self.commands, [])

    def test_interruption_after_commit_point_keeps_the_published_output(self):
        with self.assertRaises(KeyboardInterrupt):
            self.render(publication_mechanism=InterruptAfterCommit())
        self.assertEqual(self.out.read_bytes(), b'rendered')
        self.assertEqual(names(self.dir), ['out.mp4', 'source.mp4'])

    def test_unsupported_publication_fails_before_rendering(self):
        with self.assertRaises(PublicationUnsupportedError):
            self.render(publication_mechanism=UnsupportedMechanism())
        self.assertEqual(self.commands, [])
        self.assert_nothing_published_or_left()

    def test_ineligible_source_fails_before_preflight_or_staging(self):
        signature = (self.plan.size_bytes, self.plan.mtime_ns)
        self.source_probe, self.observed = rs.build([rs.video()], signature=signature, source=self.plan.source)
        with self.assertRaisesRegex(RenderRejection, 'one video stream'):
            self.render()
        self.assertEqual(self.commands, [])
        self.assert_nothing_published_or_left()

    def test_source_stream_without_index_fails_without_running_ffmpeg_or_leaving_staging(self):
        probe = {'streams': [{k: v for k, v in s.items() if k != 'index'} for s in self.source_probe['streams']]}
        with self.assertRaisesRegex(RenderRejection, 'Probe metadata does not match the observed streams'):
            self.render(probe=lambda path: probe)
        self.assertEqual(self.commands, [])
        self.assert_nothing_published_or_left()


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools unavailable')
class RealRenderPublicationTests(unittest.TestCase):
    def test_real_render_publishes_and_leaves_no_staging_file(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / 'source.mp4', Path(d) / 'out.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=30', '-f', 'lavfi',
                            '-i', 'sine=frequency=440:sample_rate=48000', '-t', '4', '-c:v', 'libx264', '-c:a', 'aac', str(src)],
                           check=True)
            result = render(create_plan(src, [SourceRange(0, 1000), SourceRange(2000, 3500)]), out)
            self.assertEqual(result.probe['format']['filename'], str(out.resolve()))
            self.assertEqual(names(d), ['out.mp4', 'source.mp4'])
            with self.assertRaises(FileExistsError):
                render(create_plan(src, [SourceRange(0, 1000)]), out)
            self.assertEqual(names(d), ['out.mp4', 'source.mp4'])
