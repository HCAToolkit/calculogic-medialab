"""Filesystem publication of finished files; independent of FFmpeg and media verification.

Contract (docs/ARCHITECTURE.md, publication.py): never overwrite an existing destination, never
expose an incomplete or unverified file at the destination, fail explicitly when the guarantees
cannot be met (no fallback to a less safe mechanism), and clean up owned temporary files.
The mechanism that satisfies the contract is separate and passed in.
"""
import os
import secrets
import warnings
from pathlib import Path

_RESERVE_ATTEMPTS = 16


class PublicationUnsupportedError(OSError):
    """The publication mechanism cannot provide its guarantees at this destination."""


class HardLinkMechanism:
    """Publish by hard link: atomically fails with FileExistsError if the destination exists."""
    name = 'hard link'

    def link(self, source, destination):
        os.link(source, destination)


HARD_LINK = HardLinkMechanism()


def _reserve_sibling(destination, tag, suffix):
    """Exclusively create a new empty file next to destination; return its path."""
    for _ in range(_RESERVE_ATTEMPTS):
        candidate = destination.with_name(f'.{destination.stem}.{tag}-{secrets.token_hex(6)}{suffix}')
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


def _warn_leftover(path, exc):
    warnings.warn(f'Temporary staging file could not be removed and is safe to delete: {path} ({exc})',
                  RuntimeWarning, stacklevel=3)


def check_capability(destination, mechanism=HARD_LINK):
    """Advisory preflight in the destination folder; raise PublicationUnsupportedError if unsupported.

    Passing does not guarantee the final publication: publish() enforces no-overwrite on its own.
    """
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(str(destination))
    probe = _reserve_sibling(destination, 'publish-check', '')
    linked = probe.with_name(probe.name + '-link')
    try:
        mechanism.link(probe, linked)
    except OSError as exc:
        raise PublicationUnsupportedError(
            f'{mechanism.name} publication is not supported in {destination.parent}: {exc}') from exc
    finally:
        for owned in (linked, probe):
            if (error := _remove(owned)) is not None:
                _warn_leftover(owned, error)


def reserve_staging(destination):
    """Reserve a unique staging file beside the destination, keeping its media extension."""
    destination = Path(destination)
    return _reserve_sibling(destination, 'partial', destination.suffix)


def publish(staged, destination, mechanism=HARD_LINK):
    """Publish a verified staged file at destination without overwriting.

    Raises FileExistsError if the destination exists (it is left untouched) and
    PublicationUnsupportedError if the mechanism fails otherwise; the staged file is then left for
    the caller's discard(). After success, a failure to remove the staging name only warns.
    """
    staged, destination = Path(staged), Path(destination)
    try:
        mechanism.link(staged, destination)
    except FileExistsError:
        raise
    except OSError as exc:
        raise PublicationUnsupportedError(f'{mechanism.name} publication failed for {destination}: {exc}') from exc
    if (error := _remove(staged)) is not None:
        _warn_leftover(staged, error)


def discard(staged):
    """Remove an owned staging file after a failure; never masks the caller's original error."""
    staged = Path(staged)
    if (error := _remove(staged)) is not None:
        _warn_leftover(staged, error)
