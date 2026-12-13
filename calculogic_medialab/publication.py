"""Filesystem publication of finished files; independent of FFmpeg and media verification.

Contract (docs/ARCHITECTURE.md, publication.py): never overwrite an existing destination, never
expose an incomplete or unverified file at the destination, fail explicitly when the guarantees
cannot be met (no fallback to a less safe mechanism), and clean up owned temporary files.
The mechanism that satisfies the contract is separate and passed in.
"""
import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

_RESERVE_ATTEMPTS = 16
# Cleanup diagnostics use logging, not warnings: a caller's warning filters (for example warnings as
# errors) must never turn a published output into a failure or replace a primary error.
_log = logging.getLogger(__name__)


class PublicationUnsupportedError(OSError):
    """The publication mechanism cannot provide its guarantees at this destination."""


class HardLinkMechanism:
    """Publish by hard link: atomically fails with FileExistsError if the destination exists."""
    name = 'hard link'

    def link(self, source, destination):
        os.link(source, destination)


HARD_LINK = HardLinkMechanism()


@dataclass(frozen=True)
class PublicationOutcome:
    destination: Path
    leftover_staging: Path = None   # set only if the staging name could not be removed after publication


def destination_path(output):
    """Normalize a requested output: resolve its folder, keep its final name as given (never followed)."""
    output = Path(output)
    if output.name in ('', '.', '..'):
        raise ValueError(f'Output must name a file: {output}')
    return output.parent.resolve() / output.name


def entry_exists(path):
    """True for any existing directory entry, including symbolic and dangling links."""
    return os.path.lexists(path)


def _candidate(destination, tag, suffix):
    return destination.with_name(f'.{destination.stem}.{tag}-{secrets.token_hex(6)}{suffix}')


def _reserve_sibling(destination, tag, suffix):
    """Exclusively create a new empty file next to destination; return its path."""
    for _ in range(_RESERVE_ATTEMPTS):
        candidate = _candidate(destination, tag, suffix)
        try:
            with candidate.open('xb'):
                return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f'Could not reserve a unique {tag} file next to {destination}')


def _remove(path):
    """Remove an owned temporary file; return the OSError instead of raising it."""
    try:
        path.unlink(missing_ok=True)
        return None
    except OSError as exc:
        return exc


def _report_leftover(path, exc):
    # Best effort: a secondary diagnostic must not change the primary outcome, so a failure while
    # emitting it (for example a failing logging handler) is suppressed. Exception excludes
    # KeyboardInterrupt and SystemExit, which still propagate.
    try:
        _log.warning('Temporary file could not be removed; delete it once no FFmpeg process is writing it, '
                     'and never edit or truncate it: %s (%s)', path, exc)
    except Exception:
        pass


def check_capability(destination, mechanism=HARD_LINK):
    """Advisory preflight in the destination folder; raise PublicationUnsupportedError if unsupported.

    Passing does not guarantee the final publication: publish() enforces no-overwrite on its own.
    Only names this invocation created are removed.
    """
    destination = Path(destination)
    if entry_exists(destination):
        raise FileExistsError(str(destination))
    probe = _reserve_sibling(destination, 'publish-check', '')
    owned = [probe]
    try:
        for _ in range(_RESERVE_ATTEMPTS):
            linked = _candidate(destination, 'publish-check-link', '')
            try:
                mechanism.link(probe, linked)
            except FileExistsError:
                continue  # an existing name is not ours: never remove it, try another
            except OSError as exc:
                raise PublicationUnsupportedError(
                    f'{mechanism.name} publication is not supported in {destination.parent}: {exc}') from exc
            owned.append(linked)
            return
        raise FileExistsError(f'Could not find an unused preflight link name next to {destination}')
    finally:
        for path in reversed(owned):
            if (error := _remove(path)) is not None:
                _report_leftover(path, error)


def reserve_staging(destination):
    """Reserve a unique staging file beside the destination, keeping its media extension."""
    destination = Path(destination)
    return _reserve_sibling(destination, 'partial', destination.suffix)


def publish(staged, destination, mechanism=HARD_LINK):
    """Publish a verified staged file at destination without overwriting; return the outcome.

    The successful link is the commit point. Before it, FileExistsError (destination entry exists,
    left untouched) or PublicationUnsupportedError is raised and the staged file is left for the
    caller's discard(). After it, the destination holds the verified file and nothing here raises:
    failing to remove the staging name is logged and returned in the outcome.
    """
    staged, destination = Path(staged), Path(destination)
    try:
        mechanism.link(staged, destination)
    except FileExistsError:
        raise
    except OSError as exc:
        raise PublicationUnsupportedError(f'{mechanism.name} publication failed for {destination}: {exc}') from exc
    # Commit point passed: the destination is published.
    error = _remove(staged)
    if error is not None:
        _report_leftover(staged, error)
    return PublicationOutcome(destination, staged if error is not None else None)


def discard(staged):
    """Remove an owned staging file after a failure; never raises, so it cannot mask the original error."""
    staged = Path(staged)
    if (error := _remove(staged)) is not None:
        _report_leftover(staged, error)
