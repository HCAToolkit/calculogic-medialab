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

Transcripts imported from issue #20 onward use transcript version 2. Its `source` is an object, not a path string: the path is `source.locator`, next to the weak size and modification-time evidence observed at import (`source.evidence`). Update any script that reads `source` as a string. Version 1 transcripts remain readable, but they recorded no evidence, so their source cannot be checked (see [transcription.py](docs/ARCHITECTURE.md)).

The initial renderer reads the full source with a bounded graph. It is intentionally not optimized for hours-long jobs. Test a short input first; long-session splicing, segmentation, rendering jobs, provider benchmarking, word alignment, vertical composition, and MCP follow in separate reviewed slices. Validator installation and Python naming adoption are unresolved. No license selected yet.

## Privacy check before sharing a report (issue #40)

A local check that does the mechanical part of the inspection before you share a report. It needs no network and reads only the report, Media Lab's own rule definitions and the names you give it. It supports your decision; it does not make a report safe to share. The rules are in [the rule definition format](docs/PRIVACY_RULE_DEFINITION_FORMAT.md).

```powershell
$report = (Read-Host 'Full path to the report').Trim('"')
$names = Join-Path $HOME 'MediaLabTesting\names.txt'  # one name per line: your name, user name, machine name
python -m calculogic_medialab.privacy_check "$report" --names-file "$names"
```

A clean result names the report's SHA-256 digest and applies only to the file with that digest. `--sanitized-copy <name>.sanitized.json` writes a marked copy with the flagged free-text values withheld, only if the copy's exact bytes pass a second check; the original is never changed. `--reveal` shows the flagged values on the terminal only, after a warning and a typed confirmation; never capture or share that output.

## Bootstrap verification

`python -m unittest discover -s tests -v` passed all four bootstrap tests on both platforms:

- **Linux** (preparation environment, Python 3.13.5, FFmpeg available), including a synthetic two-audio-track render: 75 frames, 2.5 seconds within 30 ms, and two audio streams.
- **Windows** (owner run, recorded in issue #1). The owner's PowerShell log for that session, cited in the PR #5 review, shows FFmpeg 9.1 (Gyan full build) and all four tests passing in 0.278 s. The Python version for that test run was not captured.

The owner also reported, in issue #1, a real-world 1080p render with the expected 52-second duration and 1,560 frames, and manual horizontal and vertical rendering experiments that passed playback review.

None of this is a general frame-accuracy or A/V sync test, or a long-duration performance benchmark. Audio track content and order were checked only with synthetic tones, during the issue #1 review.

## Publication verification (issue #8, PR #10)

Commit `a49028a`, with `python -W error -m unittest discover -s tests -v` and synthetic `testsrc2` and `sine` sources only:

- **Linux** (implementation environment, Python 3.13.18, FFmpeg 6.1.1, ext4): 46 tests passed. A real SIGINT during rendering left no output and no staging file. A SIGKILL left an orphaned staging file, which the surviving FFmpeg child kept writing until it finished; a retry to the same output name then succeeded. This is the implementer's run. No independent reviewer test execution is recorded for PR #10: the reviewer withdrew its earlier claim of independent Linux test execution (PR #12 review).
- **Windows** (owner run, Windows 11 Home, version 10.0.26300, build 26300; Python 3.13.13; FFmpeg 9.1, Gyan full build; NTFS):
  - Tests: 46 run, 44 passed, 2 skipped, exit code 0. The two symbolic-link tests were skipped because creating symbolic links needs a privilege the account did not hold (`WinError 1314`), so destination symbolic-link refusal is not verified on Windows.
  - Publication: a 3-second render exited 0 with 90 video frames, after FFmpeg wrote to a `.short.partial-<random>.mp4` staging file. A second render to the same name exited 1 with `Media Lab: <path>`, and the existing output's SHA-256 hash was unchanged. No staging file remained. A 59-second render (1770 frames) also published normally.
  - Interruption: Ctrl+C during a 119-second 1080p render. FFmpeg reported `Exiting normally, received signal 2`; Media Lab raised `KeyboardInterrupt` while waiting for FFmpeg, and exited with `-1073741510` (`0xC000013A`). No output was published and no staging file remained. The signal arrived after FFmpeg had written all 3570 frames, during finalization, so this shows cleanup when an interruption comes before verification and publication; it does not show an interruption early in encoding.

Not covered: filesystems without hard links (exFAT, FAT32), network drives, cloud-synchronized folders and macOS.
