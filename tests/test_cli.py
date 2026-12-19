"""CLI error contract: invalid input exits 1 with a controlled message, never a traceback."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from calculogic_medialab.__main__ import main
from calculogic_medialab.editing import create_plan
from calculogic_medialab.media import source_signature
from calculogic_medialab.temporal import SourceRange
import render_support as rs


def run_cli(*argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch('sys.argv', ['medialab', *argv]), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main()
    return code, stdout.getvalue(), stderr.getvalue()


class CliErrorContractTests(unittest.TestCase):
    def test_plan_with_directory_source_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'x.plan.json'
            code, _, err = run_cli('plan', d, '--keep', '0:1000', '--output', str(out))
            self.assertEqual(code, 1)
            self.assertTrue(err.startswith('Media Lab: Expected a media file'), err)
            self.assertFalse(out.exists())

    def test_import_transcript_with_directory_source_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            ndjson = Path(d) / 'input.whisper.ndjson'
            ndjson.write_text(json.dumps({'start': 0, 'end': 1000, 'text': 'synthetic'}) + '\n')
            out = Path(d) / 'x.transcript.json'
            code, _, err = run_cli('import-transcript', str(ndjson), d, '--sample-start-ms', '0', '--output', str(out))
            self.assertEqual(code, 1)
            self.assertTrue(err.startswith('Media Lab: Expected a media file'), err)
            self.assertFalse(out.exists())

    def test_symlink_loop_source_fails_cleanly(self):
        # Issue #22: before Python 3.13 the loop surfaced as an uncaught RuntimeError traceback.
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a', Path(d) / 'b'
            try:
                os.symlink(b, a)
                os.symlink(a, b)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f'cannot create symbolic links here: {exc}')
            ndjson = Path(d) / 'input.whisper.ndjson'
            ndjson.write_text(json.dumps({'start': 0, 'end': 1000, 'text': 'synthetic'}) + '\n')
            commands = {
                'inspect': (('inspect', str(a)), None),
                'plan': (('plan', str(a), '--keep', '0:1000', '--output', str(Path(d) / 'x.plan.json')), Path(d) / 'x.plan.json'),
                'import-transcript': (('import-transcript', str(ndjson), str(a), '--sample-start-ms', '0',
                                       '--output', str(Path(d) / 'x.transcript.json')), Path(d) / 'x.transcript.json'),
            }
            for name, (argv, out) in commands.items():
                with self.subTest(command=name):
                    code, stdout, err = run_cli(*argv)
                    self.assertEqual(code, 1)
                    self.assertEqual(stdout, '')
                    self.assertTrue(err.startswith('Media Lab: '), err)
                    self.assertNotIn('Traceback', err)
                    if out is not None:
                        self.assertFalse(out.exists())

    def test_render_with_undefined_frame_rate_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'source'; src.touch()
            plan_path = Path(d) / 'x.plan.json'
            plan_path.write_text(json.dumps(create_plan(src, [SourceRange(0, 1000)]).to_dict()))
            # Substitute the probe and the observation: a real file with 0/0 rates is not portable to synthesize.
            signature = source_signature(src)
            metadata, observed = rs.build(
                [rs.video(rate='0/0', pts=[i * 256 for i in range(240)]), rs.audio()],
                signature=(signature['size_bytes'], signature['mtime_ns']), source=str(src.resolve()))
            with mock.patch('calculogic_medialab.rendering.inspect_media', return_value=metadata), \
                    mock.patch('calculogic_medialab.rendering.observe_stream_timing', return_value=observed):
                code, _, err = run_cli('render', str(plan_path), str(Path(d) / 'out.mp4'))
            self.assertEqual(code, 1)
            self.assertEqual(err, 'Media Lab: Video r_frame_rate and avg_frame_rate must be reported and equal\n')
            self.assertTrue(err.startswith('Media Lab: '), err)
            self.assertFalse((Path(d) / 'out.mp4').exists())
