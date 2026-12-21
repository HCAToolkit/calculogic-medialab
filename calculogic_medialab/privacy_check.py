"""Media Lab's local privacy check before sharing a report (issue #40).

Run: python -m calculogic_medialab.privacy_check REPORT [--names-file FILE] [--sanitized-copy DEST] [--reveal]

The generic engine is `privacy_engine` (contract: docs/PRIVACY_RULE_DEFINITION_FORMAT.md). Media Lab owns only
its definitions, as data files in `privacy_definitions/`, and this entry point, which passes that directory as
the one trusted location. A report cannot name or supply a definition.
"""
import sys
from pathlib import Path

from .privacy_engine.cli import main as _engine_main

DEFINITIONS_DIR = Path(__file__).resolve().parent / 'privacy_definitions'
PROG = 'python -m calculogic_medialab.privacy_check'


def main(argv=None):
    return _engine_main(argv, definitions_dir=DEFINITIONS_DIR, prog=PROG)


if __name__ == '__main__':
    sys.exit(main())
