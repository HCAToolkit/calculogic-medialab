"""Source resolution contract (media.resolve_source_file, issue #22).

A path that cannot be resolved is reported as OSError on every supported Python
version; before Python 3.13 a symbolic-link loop made Path.resolve raise RuntimeError.
Ordinary resolution and the existing rejection messages are unchanged.
"""
import errno
import os
import tempfile
import unittest
from pathlib import Path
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


if __name__ == '__main__':
    unittest.main()
