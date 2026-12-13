# Calculogic Media Lab

An experimental local, AI-first media editing engine. Bootstrap proposal, not a production editor. Read [architecture](docs/ARCHITECTURE.md) and [agent guidelines](AGENTS.md). No remote access or MCP server is implemented in this slice.

## Quick start (PowerShell 5.1)

From the extracted repository root, with Python 3.10+ and FFmpeg/FFprobe on PATH:

```powershell
python -m unittest discover -s tests -v
python -m calculogic_medialab --help
```

Reuse the previously tested source and keep ranges (all times are **source-relative integer milliseconds**, not sample-relative or embedded timecode):

```powershell
$video = (Read-Host 'Full path to your 30 fps source video').Trim('"')
$work = Join-Path $HOME 'MediaLabTesting'
python -m calculogic_medialab inspect "$video"
python -m calculogic_medialab plan "$video" --keep 30000:46000 --keep 50000:52000 --keep 56000:90000 --output "$work\bootstrap.plan.json"
python -m calculogic_medialab render "$work\bootstrap.plan.json" "$work\bootstrap-edited.mp4"
Invoke-Item "$work\bootstrap-edited.mp4"
```

Expected: 52 seconds, 1560 video frames, one audio track. Source-specific paths, plans and exports remain local: keep generated artifacts outside the repository (as `$work` does here) or in the ignored `work/` folder. See [generated artifacts](docs/ARCHITECTURE.md#generated-artifacts) for the recommended names. Output names cannot be reused without renaming or deliberately removing the old output yourself. During a render, a temporary staging file named like `.bootstrap-edited.partial-<random>.mp4` appears next to the output; it is removed automatically, but an abruptly killed process can leave one behind. Delete a leftover staging file once no FFmpeg process is still writing it; never edit or truncate it, because after a successful render it can share the published file's content. The output folder must be on a filesystem that supports hard links (for example NTFS, ext4 or APFS); on exFAT or FAT32 drives, rendering stops before it starts with an explicit error.

Import the prior recognition result (the sample began 30 seconds into the source). Raw Whisper output saved earlier as `.json` is not covered by `.gitignore`: either rename it to `*.whisper.ndjson`, or keep it outside the repository and substitute its existing filename (for example `test-cpu.json`) in the command below:

```powershell
python -m calculogic_medialab import-transcript "$work\test-cpu.whisper.ndjson" "$video" --sample-start-ms 30000 --output "$work\bootstrap.transcript.json"
```

The initial renderer reads the full source with a bounded graph. It is intentionally not optimized for hours-long jobs. Test a short input first; long-session splicing, segmentation, rendering jobs, provider benchmarking, word alignment, vertical composition, and MCP follow in separate reviewed slices. Validator installation and Python naming adoption are unresolved. No license selected yet.

## Bootstrap verification

`python -m unittest discover -s tests -v` passed all four bootstrap tests on both platforms:

- **Linux** (preparation environment, Python 3.13.5, FFmpeg available), including a synthetic two-audio-track render: 75 frames, 2.5 seconds within 30 ms, and two audio streams.
- **Windows** (owner run, recorded in issue #1). The owner's PowerShell log for that session, cited in the PR #5 review, shows FFmpeg 9.1 (Gyan full build) and all four tests passing in 0.278 s. The Python version for that test run was not captured.

The owner also reported, in issue #1, a real-world 1080p render with the expected 52-second duration and 1,560 frames, and manual horizontal and vertical rendering experiments that passed playback review.

None of this is a general frame-accuracy or A/V sync test, or a long-duration performance benchmark. Audio track content and order were checked only with synthetic tones, during the issue #1 review.
