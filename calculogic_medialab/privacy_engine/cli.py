"""Command-line front end shared by consumers (format sections 10 to 12).

A consumer passes its trusted definitions directory; no option names a definition. Ordinary output is the
summary only, safe to capture. Values behind findings are shown only by --reveal, which needs an interactive
terminal, warns that recordings, scrollback and capture can keep what it shows, asks for a typed confirmation,
and marks its output NOT SHAREABLE (P-D5, P-C3).

Exit status: 0 clean (or a sanitized copy published), 1 not clean or not written, 2 a usage or input error.
"""
import argparse
import sys

from . import safe_json
from .check import inspect_file, load_trusted
from .local_names import LocalNames
from .sanitize import Refusal, sanitize_file
from .summary import render, render_sanitization

NAMES_FILE_LIMIT = 64 * 1024
REVEAL_WORD = 'reveal'
REVEAL_WIDTH = 200
REVEAL_WARNING = (
    'WARNING: --reveal prints the values behind the findings to this terminal. Terminal recording, scrollback '
    'and any external capture, report capture included, can keep them. They are not shareable.')


class UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """argparse's own errors repeat the arguments given, which can hold a name or a path (P-I3): replace them
    with fixed text."""

    def error(self, message):
        raise UsageError()


USAGE_ERROR = 'The arguments were not understood; nothing was checked. Run with --help for usage.'


def _parser(prog):
    parser = _Parser(
        prog=prog, description='Check a report locally before sharing it. Nothing is sent anywhere.')
    parser.add_argument('report', help='the report file to check')
    parser.add_argument('--name', action='append', default=[], metavar='TEXT',
                        help='a local name to look for (repeatable; a names file keeps names out of shell history)')
    parser.add_argument('--names-file', metavar='FILE', help='UTF-8 file of local names, one per line')
    parser.add_argument('--sanitized-copy', metavar='DESTINATION',
                        help='write a sanitized copy there, only if its exact bytes pass a recheck')
    parser.add_argument('--reveal', action='store_true',
                        help='after the summary, show the values behind the findings on this terminal only')
    return parser


def _names(arguments, stderr):
    texts = list(arguments.name)
    if arguments.names_file is not None:
        try:
            data = safe_json.read_bounded(arguments.names_file, NAMES_FILE_LIMIT)
            # utf-8-sig: Windows PowerShell 5.1 writes a byte order mark, which must not become part of a name
            texts.extend(line for line in data.decode('utf-8-sig').splitlines() if line.strip())
        except (safe_json.ReadingStop, UnicodeDecodeError):
            stderr.write('The names file could not be used: it must be UTF-8 text of at most 64 KiB.\n')
            return None
    try:
        return LocalNames(texts)
    except ValueError as error:  # the message is fixed and holds no name
        stderr.write(f'Local names could not be used: {error}.\n')
        return None


def _reveal(findings, stdin, stdout):
    shown = [f for f in findings if f.detail is not None]
    if not shown:
        stdout.write('Nothing to reveal.\n')
        return
    if not (stdin.isatty() and stdout.isatty()):
        stdout.write('Reveal skipped: it runs only in an interactive terminal.\n')
        return
    stdout.write(REVEAL_WARNING + '\n')
    stdout.write(f'Type {REVEAL_WORD} to show them: ')
    stdout.flush()
    if stdin.readline().strip() != REVEAL_WORD:
        stdout.write('Nothing revealed.\n')
        return
    stdout.write('---- NOT SHAREABLE: revealed values ----\n')
    for finding in shown:
        text = finding.detail
        clipped = text[:REVEAL_WIDTH] + ('...' if len(text) > REVEAL_WIDTH else '')
        stdout.write(f'  {finding.location}  {finding.kind.value}: {ascii(clipped)}\n')
    stdout.write('---- NOT SHAREABLE: end ----\n')


def main(argv=None, *, definitions_dir, prog=None, stdin=None, stdout=None, stderr=None):
    stdin, stdout, stderr = stdin or sys.stdin, stdout or sys.stdout, stderr or sys.stderr
    try:
        arguments = _parser(prog).parse_args(argv)
    except UsageError:
        stderr.write(USAGE_ERROR + '\n')
        return 2
    names = _names(arguments, stderr)
    if names is None:
        return 2
    if arguments.sanitized_copy is not None:
        outcome = sanitize_file(arguments.report, arguments.sanitized_copy, definitions_dir, names)
        stdout.write(render(outcome.original))
        stdout.write(render_sanitization(outcome))
        if arguments.reveal:
            recheck = outcome.unresolved if outcome.refusal is Refusal.RECHECK else ()
            _reveal(outcome.original.findings + tuple(recheck), stdin, stdout)
        return 0 if outcome.published else 1
    result = inspect_file(arguments.report, load_trusted(definitions_dir), names).result
    stdout.write(render(result))
    if arguments.reveal:
        _reveal(result.findings, stdin, stdout)
    return 0 if result.clean else 1
