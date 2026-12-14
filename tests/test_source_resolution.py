"""Source resolution contract (media.resolve_source_file, issue #22).

A missing path and a symbolic-link loop are reported as OSError on every supported
Python version; before Python 3.13 a symbolic-link loop made Path.resolve raise
RuntimeError("Symlink loop from ..."). Only that legacy diagnostic is converted: any
other exception from building or resolving the path keeps its type.
Ordinary resolution and the existing rejection messages are unchanged.
"""
import errno
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from calculogic_medialab.media import resolve_source_file


def make_symlink_loop(directory):
    """Create a -> b -> a in directory and return a; skip where symbolic links are unavailable."""
    a, b = Path(directory) / 'a', Path(directory) / 'b'
    try:
        os.symlink(b, a)
        os.symlink(a, b)
    except (OSError, NotImplementedError) as exc:
        raise unittest.SkipTest(f'cannot create symbolic links here: {exc}')
    return a


class SourceResolutionTests(unittest.TestCase):
    def test_symlink_loop_raises_oserror_eloop(self):
        with tempfile.TemporaryDirectory() as d:
            loop = make_symlink_loop(d)
            with self.assertRaises(OSError) as caught:
                resolve_source_file(loop)
            self.assertNotIsInstance(caught.exception, RuntimeError)
            if os.name == 'posix':
                self.assertEqual(caught.exception.errno, errno.ELOOP)

    def test_symlink_to_file_resolves_to_target(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'source'; target.touch()
            link = Path(d) / 'link'
            try:
                os.symlink(target, link)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f'cannot create symbolic links here: {exc}')
            self.assertEqual(resolve_source_file(link), target.resolve())

    def test_regular_file_resolves(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'source'; target.touch()
            self.assertEqual(resolve_source_file(str(target)), target.resolve())

    def test_missing_path_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                resolve_source_file(Path(d) / 'missing')

    def test_directory_keeps_expected_media_file_message(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, '^Expected a media file, not a directory or special file: '):
                resolve_source_file(d)


class UnrelatedFailuresTests(unittest.TestCase):
    """Exceptions other than the legacy loop diagnostic propagate unchanged (review of PR #23)."""

    def assert_propagates(self, error, source='synthetic-source'):
        with self.assertRaises(type(error)) as caught:
            resolve_source_file(source)
        self.assertIs(caught.exception, error)

    def test_path_construction_runtime_error_propagates(self):
        error = RuntimeError('unrelated path conversion failure')

        class FailingPathLike:
            def __fspath__(self):
                raise error

        self.assert_propagates(error, FailingPathLike())

    def test_unrelated_resolve_runtime_error_propagates(self):
        error = RuntimeError('unrelated resolver failure')
        with mock.patch.object(Path, 'resolve', side_effect=error):
            self.assert_propagates(error)

    def test_resolve_recursion_error_propagates(self):
        error = RecursionError('maximum recursion depth exceeded')
        with mock.patch.object(Path, 'resolve', side_effect=error):
            self.assert_propagates(error)

    def test_runtime_error_subclass_with_loop_message_propagates(self):
        # Only the exact RuntimeError type carries the legacy diagnostic.
        error = RecursionError("Symlink loop from 'synthetic-source'")
        with mock.patch.object(Path, 'resolve', side_effect=error):
            self.assert_propagates(error)

    @unittest.skipUnless(sys.version_info < (3, 13), 'legacy diagnostic exists only before Python 3.13')
    def test_legacy_loop_diagnostic_is_converted(self):
        legacy = RuntimeError("Symlink loop from 'synthetic-source'")
        with mock.patch.object(Path, 'resolve', side_effect=legacy):
            with self.assertRaises(OSError) as caught:
                resolve_source_file('synthetic-source')
        self.assertEqual(caught.exception.errno, errno.ELOOP)
        self.assertIs(caught.exception.__cause__, legacy)

    @unittest.skipIf(sys.version_info < (3, 13), 'Python 3.13+ reports a loop as OSError itself')
    def test_loop_message_is_not_converted_from_python_3_13(self):
        error = RuntimeError("Symlink loop from 'synthetic-source'")
        with mock.patch.object(Path, 'resolve', side_effect=error):
            self.assert_propagates(error)


if __name__ == '__main__':
    unittest.main()
