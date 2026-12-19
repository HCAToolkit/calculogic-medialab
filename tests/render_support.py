"""Synthetic render sources for tests (slice C, issue #44): one observation result and its probe metadata, built from
generated frame records as media.py would observe them. No media, no real paths.

A source is a list of stream specs. `video(...)` and `audio(...)` give the frame pts explicitly or by a regular
pattern; `build` runs interpretation and assembly through `observation_support` and wraps the observation set in an
`ObservationResult` whose local evidence is the given signature (the plan's, by default).
"""
from pathlib import Path
from types import SimpleNamespace

from calculogic_medialab.identity import EvidenceOutcome, FileLocator, SizeMtimeEvidence, check_evidence
from calculogic_medialab.media_observations import (
    DecodeSelection, LocalObservationContext, ObservationOperation, ObservationResult)
from calculogic_medialab.temporal import SourceRange
from observation_support import frame, metadata_json, observe_decoded, stream

SIGNATURE = (4096, 1_700_000_000_000_000_000)  # size_bytes, mtime_ns of every synthetic plan
LOCATOR = str(Path(__file__).resolve().parent / 'synthetic-source.mkv')  # never opened


def video(index=0, *, rate='60/1', avg=None, time_base='1/15360', frames=240, pts=None, disposition=None):
    """A video stream; `pts` defaults to frame i at grid point i of `rate` (exact at the default time base)."""
    if pts is None:
        period = 15360 // 60 if (rate, time_base) == ('60/1', '1/15360') else None
        if period is None:
            raise ValueError('Give explicit pts for this rate and time base')
        pts = [i * period for i in range(frames)]
    meta = stream(index, 'video', 'h264', time_base=time_base, r_frame_rate=rate,
                  avg_frame_rate=rate if avg is None else avg)
    lines = [line for p in pts for line in frame(index, p, 'N/A')]
    probe = {'index': index, 'codec_type': 'video'}
    if disposition:
        probe['disposition'] = disposition
    return SimpleNamespace(meta=meta, lines=lines, probe=probe)


def audio(index=1, *, time_base='1/48000', sample_rate='48000', first=1008, frames=190, samples=1024, pts=None,
          nb_samples=None):
    """An audio stream; `pts` defaults to gapless frames of `samples` samples from `first` (ticks of 1/48000).
    `nb_samples` overrides the per-frame sample counts (None in the list omits the key for that frame)."""
    if pts is None:
        if time_base != '1/48000' or sample_rate != '48000':
            raise ValueError('Give explicit pts for this time base and sample rate')
        pts = [first + k * samples for k in range(frames)]
    counts = nb_samples if nb_samples is not None else [samples] * len(pts)
    meta = stream(index, 'audio', 'aac', time_base=time_base, sample_rate=sample_rate, channels=2)
    lines = [line for p, n in zip(pts, counts) for line in frame(index, p, nb_samples=n)]
    return SimpleNamespace(meta=meta, lines=lines, probe={'index': index, 'codec_type': 'audio'})


def standard(**audio_fields):
    """60 fps video over 4 s at 1/15360 and one AAC stream starting at 21 ms (1008/48000), as an OBS recording."""
    return [video(), audio(**audio_fields)]


def build(specs, *, signature=SIGNATURE, final=None, version='6.1.1', end=True, source=LOCATOR):
    """(probe metadata, ObservationResult of the file at `source`). `final` is the after-pass evidence (default: equal to `signature`);
    a different one gives the mismatch outcome. `end=False` stops the decoded pass before its end."""
    initial = SizeMtimeEvidence(*signature)
    final = initial if final is None else SizeMtimeEvidence(*final)
    check = check_evidence(initial, final)
    operation = ObservationOperation.new()
    lines = [line for spec in specs for line in spec.lines]
    observations, _ = observe_decoded(metadata_json(*(spec.meta for spec in specs), version=version), lines,
                                      DecodeSelection.ALL, outcome=check.outcome, operation=operation, end=end)
    local = LocalObservationContext(operation, FileLocator(source), initial, final, check)
    return {'streams': [spec.probe for spec in specs]}, ObservationResult(observations, local)


def plan(*ranges, signature=SIGNATURE, source=LOCATOR):
    """A stand-in for an edit plan v1: only what eligibility reads (keep, size_bytes, mtime_ns, source)."""
    keep = tuple(SourceRange(*r) for r in (ranges or ((0, 500), (1000, 2000))))
    return SimpleNamespace(source=source, size_bytes=signature[0], mtime_ns=signature[1], keep=keep,
                           duration_ms=sum(r.duration_ms for r in keep))


MATCH = EvidenceOutcome.MATCH
