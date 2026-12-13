# Media Lab architecture

## Current implementation reality (bootstrap)
A dependency-light local CLI inspects media, creates explicit source-relative edit plans, renders a bounded single-source cut, and imports FFmpeg Whisper NDJSON observations. The plan is not an observation or a transcript. Original media is read only. No network calls, AI API calls, or MCP server are implemented.

### Ownership and contracts
- `media.py`: FFprobe inspection, stream metadata, external process boundary for probing. Owns source-file resolution: a media source must be an existing regular file, and directories are rejected. Owns parsing of FFprobe rational and decimal values. Accepted representations are strings in rational form `[+-]N/D` (for example `30/1`, `30000/1001`) or decimal form `[+-]N[.N]` (for example `0.000000`, `-0.021000`), and Python `int` (but not `bool`). Everything else raises `ValueError` naming the field: a missing value, a zero denominator (`0/0`), text such as `N/A`, exponents, other types (floats including non-finite values, lists, objects, booleans). Parsing proves only that a value is well formed, not that it is eligible for any particular use; eligibility belongs to the caller (for example `rendering.py`).
- `temporal.py`: integer-millisecond, half-open source ranges. Ranges have explicit source context through the plan, are sorted and non-overlapping, and must be on the 30 fps frame grid for this renderer. No rounding is implicit.
- `editing.py`: versioned immutable plan data (source path and stat signature, keep ranges), validation and duration calculation. Plan creation resolves its source through `media.py`, so the same regular-file rule applies. No FFmpeg command knowledge. Plan paths are machine-local and must not be committed.
- `rendering.py`: compile and execute the bounded FFmpeg plan; re-probe source, read stream timing through the `media.py` value parser (so invalid metadata is rejected rather than crashing), reject stale source signature, restrict to one zero-start 30 fps video with zero-start audio, preserve all audio streams in their order. Exact frame alignment assumes CFR input; variable frame rate is outside this slice and reported rates alone cannot establish CFR. Audio stream roles and creative sync require playback checks. No data/timecode stream in outputs. Encode H.264 and AAC, no overwrite. A failed process can leave a partial output; it is not a successful render.
- `transcription.py`: import observed segment-level millisecond timings from NDJSON; map them to source-relative time via explicit sample start and source path, preserving original text and sample timestamps. No invented word timestamps or automatic edits. Recognition accuracy is not verified by import.
- `__main__.py`: CLI argument handling and composition, no domain logic. Error contract: domain modules signal invalid input with `ValueError` (or the `OSError`, `KeyError`, `TypeError` and `CalledProcessError` raised at their own boundaries); the CLI reports these as `Media Lab: <message>` with exit status 1. Other exception types are defects to fix at the owning boundary, not to suppress here. Local user is the trust boundary; do not expose this CLI as a remote service.

## Generated artifacts
Generated project data holds machine-local paths and, for transcripts, recognized speech. It must not be committed. The primary privacy boundary is storage location: keep generated artifacts outside the repository, or inside the ignored `work/` workspace at the repository root. Targeted `.gitignore` rules are an additional safeguard for the recommended names below, not the boundary itself. Outside an ignored workspace, a file saved under another name is not necessarily ignored, and ignore rules never protect files that are already tracked or added with `git add --force`.

| Artifact | Recommended name | Producer |
|---|---|---|
| Edit plan | `*.plan.json` | `plan` command |
| Normalized transcript (source-relative segments) | `*.transcript.json` | `import-transcript` command |
| Raw Whisper observations (sample-relative NDJSON) | `*.whisper.ndjson` | FFmpeg `whisper` filter, outside Media Lab |

These names are a project-level decision recorded on issue #1, not a canonical Calculogic Validator convention. They are recommended, not enforced: the CLI accepts any output name. Runtime suffix enforcement is a separate, undecided question.

## Target architecture (proposed, not current runtime truth)
Independent asset/stream identity, multi-file session mapping, observation providers (speech, silence, VAD, alignment), edit policies, persistent edit revisions, composition, render jobs, output verification, CLI and MCP adapters. Project roots and authorized directories, bounded result pagination and explicit job cancellation precede remote integration. AI peer review is a separate optional integration, not a rendering dependency. No browser scraping.

## Bootstrap limits
Only one source per edit, 1–32 ordered keep intervals, 30 fps nominal input, H.264/AAC output, mono/stereo or other FFmpeg-supported audio layouts, no transitions, no vertical composition or direct transcription in CLI yet. Source signature (size + mtime) detects ordinary edits, not adversarial content changes. An input with incorrect nominal frame rate or variable timestamps needs a future frame-index verification path. The CLI is not a security sandbox. No public licensing decision is made.
