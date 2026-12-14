# Media Lab architecture

## Current implementation reality (bootstrap)
A dependency-light local CLI inspects media, creates explicit source-relative edit plans, renders a bounded single-source cut, and imports FFmpeg Whisper NDJSON observations. The plan is not an observation or a transcript. Original media is read only. No network calls, AI API calls, or MCP server are implemented.

### Ownership and contracts
- `media.py`: FFprobe inspection, stream metadata, external process boundary for probing. Owns source-file resolution: a media source must be an existing regular file, and directories are rejected. `resolve_source_file` reports a missing path and a symbolic-link loop as `OSError` on every supported Python version (issue #22). A missing path raises `FileNotFoundError`. A symbolic-link loop raises `OSError` with `errno.ELOOP`: from Python 3.13, `Path.resolve(strict=True)` raises that itself; before 3.13 it raises `RuntimeError("Symlink loop from ...")`. `resolve_source_file` converts only that exception, from the resolve call alone, and only when the type is exactly `RuntimeError`, the message is CPython's legacy loop diagnostic and Python is older than 3.13. Any other exception from building or resolving the path propagates unchanged, including any other `RuntimeError` and a `RecursionError`. A malformed path argument can therefore raise other exceptions, for example `TypeError`. A directory or special file still raises `ValueError` with the existing "Expected a media file" message. So the CLI's existing `OSError` handling reports a loop as `Media Lab: ...` with exit status 1 for `inspect`, `plan` and `import-transcript`. The CLI does not catch `RuntimeError`, so a `RuntimeError` from anywhere else still shows as a traceback. Owns parsing of FFprobe rational and decimal values. Accepted representations are strings in rational form `[+-]N/D` (for example `30/1`, `30000/1001`) or decimal form `[+-]N[.N]` (for example `0.000000`, `-0.021000`), and Python `int` (but not `bool`). Everything else raises `ValueError` naming the field: a missing value, a zero denominator (`0/0`), text such as `N/A`, exponents, other types (floats including non-finite values, lists, objects, booleans). Parsing proves only that a value is well formed, not that it is eligible for any particular use; eligibility belongs to the caller (for example `rendering.py`). Collects revision evidence (issue #20, S5c). `observe_regular_file(path)` takes one stat of the path, follows symbolic links, and returns `SizeMtimeEvidence` from that same stat result only if it shows a regular file. Otherwise it raises: `ValueError` (the existing "Expected a media file" message) for a directory or special file, or the stat's `OSError` (for example a vanished file). Size and modification time therefore always describe the regular file that was observed. This does not make the source immutable or remove every path race: the file can change right after the stat. `observe_file_evidence(locator)` observes the locator's path directly, without resolving it: the path is already absolute and the stat follows symbolic links. It returns `None` instead of raising when that stat fails or does not show a regular file (missing, vanished, a symbolic-link loop, a directory or a special file). Not resolving also keeps it independent of `Path.resolve`, which raises `RuntimeError` for a symbolic-link loop before Python 3.13. Collecting evidence is I/O and stays here; the values and their comparison belong to `identity.py`.
- `identity.py` (issue #20, S5c; contract in [TEMPORAL_AND_MEDIA_IDENTITY.md](TEMPORAL_AND_MEDIA_IDENTITY.md) §5): pure media identity values with no I/O and no dependency on temporal values. Edit plans already record source evidence and transcripts now do too, so this is the second consumer that §5.2 named as the extraction point.
  - `FileLocator(path)`: where a revision can be read on this machine now. It holds an absolute path string, judged absolute by the host platform's path rules; locators are machine-local and not reconciled across platforms or machines. It is machine-local, never committed, and never an identity: a moved file has a new locator, and two locators can name one file.
  - `SizeMtimeEvidence(size_bytes, mtime_ns)`: **weak** revision evidence. It is a change detector, not content identity: content can change while both values are kept, and a copy or a coarser filesystem can change `mtime_ns` without changing content. Serialized as `{"kind": "size_mtime", "size_bytes": ..., "mtime_ns": ...}`; reading a different kind or extra keys raises `ValueError`.
  - `check_evidence(recorded, observed)` returns an `EvidenceCheck` with the outcome and both evidence values. Each argument is `SizeMtimeEvidence` or `None` (`None` observed means the locator gave no evidence); anything else raises `ValueError`. With one evidence kind there is nothing to reconcile between kinds; a second kind would define how it compares when it is added. Outcomes are decided in this order:
    1. `insufficient`: nothing was recorded, so reading the locator cannot help;
    2. `unavailable`: the locator does not resolve to a regular file now;
    3. `mismatch`: the evidence differs, so content or only metadata changed;
    4. `match`: the evidence agrees. With weak evidence this is not proof of identical content.

    No outcome binds, rebinds or rewrites anything. Acting on an outcome is the consumer's decision and, for rebinding, the user's.
  - `EvidenceCheck` validates itself when constructed: the outcome is an `EvidenceOutcome` member, each evidence value is `SizeMtimeEvidence` or `None`, and the outcome is the one the rule above gives for that evidence. The rule has one owner, so a result built directly cannot disagree with `check_evidence`.
  - `SourceBinding(locator, evidence=None)`: what an artifact recorded about its source. It has **no revision identity**: the asset and revision identifier scheme (U4) is undecided, so none is assigned or fabricated. Hashing (U5) and a registry (U6) are also not part of this module.
  - In these terms, an edit plan v1 records `SourceBinding(FileLocator(source), SizeMtimeEvidence(size_bytes, mtime_ns))`. Edit plan v1 and the renderer's signature check are unchanged in this slice.
- `temporal.py`: integer-millisecond, half-open source ranges. Ranges have explicit source context through the plan, are sorted and non-overlapping, and must be on the 30 fps frame grid for this renderer. No rounding is implicit.
  - Exact temporal values (issue #16, S5a; contract in [TEMPORAL_AND_MEDIA_IDENTITY.md](TEMPORAL_AND_MEDIA_IDENTITY.md) §3.4–3.6). These are pure values with no I/O and no consumer yet; `SourceRange`, the edit plan and the renderer are unchanged.
    - Times are exact seconds: Python `int` or `Fraction`. Floats, `bool`, strings and other types raise `ValueError`. Millisecond conversion is exact or raises; no rounding policy for milliseconds exists until a consumer needs one.
    - `FrameRate` is a positive exact rational. A nominal rate is evidence, not proof of constant frame rate.
    - `FrameGrid(origin, rate, cell_count=None)` maps cell index `n` to `origin + n/rate`. Cell `n` is `[origin + n/rate, origin + (n+1)/rate)`. A cell is mathematical: it is where a frame would be on an ideal constant-rate stream, not evidence that a frame exists. `cell_count`, when known, bounds the grid. `FrameGrid.time_of(n)` takes a boundary index, not a frame: `n` runs from 0 to `cell_count`, `time_of(cell_count)` is the end of the last cell (for a zero-cell grid, the origin), and it does not assert that a frame is present.
    - `FrameGrid.cells_for(start, end, policy)` converts a half-open time range to a half-open cell range under a named policy: `exact` (default), `inward` or `outward`. It returns a result that records the requested range, the policy, the outcome, the cell range and the exact residuals at each end (cell boundary time minus requested time). Outcomes are checked in this order:
      1. `out_of_bounds`: the requested range starts before the origin or ends after the last cell's end;
      2. `not_on_grid`: the `exact` policy, with either endpoint not on a cell boundary;
      3. `no_eligible_frames`: `inward` leaves no whole cell;
      4. `exact` or `quantized`: the range converted. `exact` means both residuals are zero, under any policy; `quantized` means at least one is non-zero, which only `inward` or `outward` can produce.

      Only the last two carry a cell range. A malformed request (an empty or reversed range, or an invalid value) raises `ValueError` instead of returning an outcome.
    - The result (`CellConversion`) validates its own invariants when constructed, so a result built directly cannot hold a state `cells_for` would never return. Each check uses only the result's own fields; it does not check the result against a grid. Invalid values raise `ValueError`:
      - the requested range is exact and nonempty, and the policy and outcome are the enum members;
      - `exact` and `quantized` carry cells as a tuple `(first, last)` of non-`bool` integers with `0 <= first < last`, and both residuals as exact values; the other outcomes carry neither;
      - `exact` has both residuals zero; `quantized` has a non-zero residual and the `inward` or `outward` policy, with residual signs matching it (`inward`: start ≥ 0, end ≤ 0; `outward`: start ≤ 0, end ≥ 0);
      - the realized interval `[requested_start + start_residual, requested_end + end_residual)` has positive duration, and its duration divided by `last - first` is the implied cell width; each residual's magnitude is less than that width, because each policy picks the nearest boundary in its direction.
      - `not_on_grid` occurs only with `exact`, `no_eligible_frames` only with `inward`, and `out_of_bounds` with any policy.

      A consumer keeps the grid and the provenance that a result belongs to.
    - These values are domain-free numbers on one grid's timeline, and the caller keeps track of which timeline that is.
  - Time domains (issue #24, S5d; contract in [TEMPORAL_AND_MEDIA_IDENTITY.md](TEMPORAL_AND_MEDIA_IDENTITY.md) §3.1, §3.2 and §3.7). These are pure values, and temporal values do not depend on identity or provider modules.
    - `DomainKind` names the six kinds of §3.2: `sample`, `source`, `session`, `edited`, `output` and `published`. A kind carries no behavior.
    - `OperationScope(label)` is an **operation-local** scope.
      - It equals only itself (identity equality), so two scopes with the same label are different scopes.
      - The label is for display only.
      - It lasts as long as the Python objects of one operation. It is never serialized, never a path or stat tuple, never an asset or revision identity, and never compared across operations.
      - It is the bounded stand-in while revision identity (U4) is undecided. A later revision-backed scope would be a new scope type, not a change to this one.
    - `DomainKey(kind, scope)` is opaque and comparable: two keys are equal only when the kind and the scope object are the same. Temporal code never interprets a scope.
    - `MediaTime(domain, seconds)` is an exact time in one domain.
    - `TimeRange(domain, start, end)` is a half-open, nonempty, exact range in one domain.
    - Seconds follow `exact_seconds`: `int` or `Fraction`; floats, `bool` and other types raise `ValueError`. A negative time is not rejected here, because §3.1 lets some domains allow one; bounds belong to the producer of each domain.
    - Comparing or combining values from different domains is rejected by the consumers below. Removed material is never an empty range.
- `mapping.py` (issue #24, S5d; contract in [TEMPORAL_AND_MEDIA_IDENTITY.md](TEMPORAL_AND_MEDIA_IDENTITY.md) §3.7 and §4.4): pure translation mappings between two domains. It depends only on `temporal.py`.
  - `MappingSegment(occurrence, from_range, to_range)`: one occurrence of a constant-offset translation. Its invariants:
    - the occurrence is a nonempty string;
    - both ranges are `TimeRange`s in different domains, with equal durations.

    `offset` is `to_range.start - from_range.start`. A translation cannot describe a rate change, frame duplication or dropping, or composition.
  - `TranslationMapping(from_domain, to_domain, segments)`: an ordered tuple of segments. Its invariants:
    - the two domains differ;
    - every segment's ranges are in those domains;
    - occurrences are unique.

    Segment order is the declared order, and every result follows it. Overlap is not rejected on either side, so partial and many-valued relations (reuse §4.4, overlapping sources §4.5) can be represented. An empty mapping is valid: a known relation with nothing mapped.
  - **Lookups.** Each lookup rejects a query from another domain with `ValueError`, so a domain mismatch never reads as "unmapped".
    - `forward(time)` and `reverse(time)` return a `PointLookup`: the query, the destination domain `to_domain`, and zero or more `PointMapping(occurrence, time)` results in that domain, in segment order. Zero results means unmapped (removed or unplaced material), never snapped to the nearest mapped point. An empty result still names the relation it was looked up in, through its query domain and `to_domain`.
    - Ranges are half-open on both sides. A point on a cut belongs to the segment that starts there, and a range's end is never mapped.
  - **Range projection.** `project(range)` returns a `RangeProjection`:
    - the query, and the destination domain `to_domain`;
    - `fragments`, at most one `RangeFragment(occurrence, from_range, to_range)` per segment, in segment order, each the part of that segment the query covers;
    - `unmapped`, the parts of the query no segment covers, as maximal ranges in position order.

    Fragments are never merged or stretched across a gap, even when they are adjacent in both domains.
  - `inverse()` swaps the two domains of every segment and keeps occurrences and order. A reverse range projection is `inverse().project(range)`.
  - Every result type validates its own invariants when constructed, using only its own fields:
    - a `PointLookup`'s `to_domain` differs from its query's domain, and every result is in `to_domain`, with unique occurrences;
    - a `RangeProjection`'s fragments map from the query's domain into `to_domain` and lie inside the query, with unique occurrences;
    - fragments may overlap one another (a many-valued relation); the unmapped parts are sorted, maximal and disjoint from every fragment;
    - fragments plus unmapped parts cover the query exactly.
  - All arithmetic is exact `Fraction` arithmetic, with no rounding. A mapping is not evidence: an observation mapped through it keeps the accuracy it had.
  - **Distinctions:** an unmapped result (a known mapping, no applicable segment) differs from a relationship that is not established. A not-established relationship has no mapping object, and `projection.py` refuses to produce one without a basis.
  - Not implemented: composition, rate scaling (U9), sessions and serialization (U1).
- `editing.py`: versioned immutable plan data (source path and stat signature, keep ranges), validation and duration calculation. Plan creation resolves its source through `media.py`, so the same regular-file rule applies. No FFmpeg command knowledge. Plan paths are machine-local and must not be committed.
  - Read-only adaptation (issue #24, S5d). Edit plan v1, its validation and its 100 ms grid restriction are unchanged.
    - `plan_source_binding(plan)` returns what the plan recorded, `SourceBinding(FileLocator(source), SizeMtimeEvidence(size_bytes, mtime_ns))`. It assigns no identity.
    - `edit_mapping(plan)` builds the source → edited `TranslationMapping` of the plan's keep ranges:
      - the domains are `DomainKey(source, scope)` and `DomainKey(edited, scope)`, where `scope` is a new `OperationScope` made by every call. A caller cannot supply a scope, so no two adaptations, of the same plan or of different plans, share a domain. Generic `TranslationMapping` construction can still share keys explicitly where a later consumer establishes a relationship;
      - the edited timeline starts at 0, and the keep ranges are laid end to end in plan order;
      - keep range `n` (1-based, plan order) is occurrence `kn`, with exact source times `ms/1000` s;
      - adjacent keep ranges stay separate segments with separate occurrences.
    - The mapping records **edit intent, not render realization**. An edited position is not an output frame position: the renderer, its eligibility checks and its quantization are not consulted, and no probe or file is read.
- `rendering.py`: compile and execute the bounded FFmpeg plan; re-probe source, read stream timing through the `media.py` value parser (so invalid metadata is rejected rather than crashing), reject stale source signature, restrict to one zero-start 30 fps video with zero-start audio, preserve all audio streams in their order. Exact frame alignment assumes CFR input; variable frame rate is outside this slice and reported rates alone cannot establish CFR. Audio stream roles and creative sync require playback checks. No data/timecode stream in outputs. Output metadata policy (approved on issue #1): inherited source chapters and inherited container and stream descriptive metadata (for example `title`, `artist`, `comment`, stream `language`) are excluded explicitly, not left to FFmpeg defaults or to the filter graph incidentally dropping stream tags, because source chapter times are in the source time domain, not the edited timeline. The render command disables each inherited mapping scope separately: global metadata, per-stream metadata and chapters. These metadata mapping options do not alter the technical encoding configuration (codec parameters, dimensions, frame rate, sample rate, channel layout, colour properties); this is not a promise that re-encoding preserves every source technical property. Muxer- and encoder-generated tags (for example `major_brand`, `encoder`) may appear; they describe the output, not the source. Chapter remapping and configurable metadata preservation are future capabilities built on temporal mappings. Encode H.264 and AAC. No-overwrite, staging and cleanup belong to `publication.py` (see below); FFmpeg writes only to the exclusively reserved staging file.
  - Temporal eligibility (issue #18, S5b): `eligible_render(plan, metadata)` makes every eligibility decision and returns an immutable `EligibleRender`. Both command construction and output expectations consume it, so they share one interpretation of the eligible frame ranges.
    - The checks and their messages are unchanged, and run in this order:
      1. one video stream that is not an attached picture, and at least one audio stream;
      2. `r_frame_rate`, then `avg_frame_rate`, each nominally 30;
      3. a zero `start_time` for each used stream, video first (a missing value counts as 0);
      4. for each used stream in turn, an explicit duration covering the last keep range.
    - The result holds:
      - the video stream index and the audio stream indexes, in order;
      - the grid on the probed video stream: `FrameGrid(0, FrameRate(r_frame_rate))`. Origin 0 is the accepted bootstrap convention: an explicit nonzero `start_time` is rejected, and a missing one keeps the existing zero-default assumption, so origin 0 is not an observed value in that case. The rate is the probed value that passed the nominal 30 fps check;
      - each keep range's frame range, converted to that grid with the S5a `exact` policy.
    - Applying the grid is the existing constant-frame-rate assumption. A nominal rate is evidence, not proof of CFR.
    - The grid has no cell count: no frame count is inferred from the nominal rate and the stream duration, and the duration check stays the bound.
    - Edit plan v1 still validates its 100 ms restriction with `SourceRange.frame_bounds_30()`. That is edit-intent validation of the serialized contract; renderer eligibility converts on the probed grid. Every v1 plan is therefore on the grid. A conversion that is not exact raises `ValueError`; no v1 plan reaches it.
    - Compatibility exception (approved by the owner on PR #19 at `7475ee4`): the result records each used stream's `index`, so a used stream without one now raises `KeyError('index')` from both consumers. Before S5b only `compile_render` raised it, and `derive_output_expectations` succeeded. Such metadata could never render. The CLI reports it the same way (`Media Lab: 'index'`, exit 1), but a render now stops before the publication preflight and staging instead of after them. Complete FFprobe output always has indexes. No other metadata validation is added.
    - Grid arithmetic stays in `temporal.py`, and probe parsing stays in `media.py`. The audio trim keeps its existing millisecond formatting.
  - Output verification (issue #8, PR 1): before rendering, the renderer derives an immutable `OutputExpectations` from the edit plan and the eligible source streams (exact video frame count, expected duration, expected output frame rate, and the expected stream types in order). The output frame rate is currently the rate of the eligible source grid, because the renderer keeps the 30 fps grid; when composition allows a different output rate, it should come from the output configuration. After rendering, `verify_output(expectations, output_probe)` compares the observed output probe with those expectations: the exact video frame count (container-reported `nb_frames`, not a decoded frame count), the stream types and count in order, and the overall container duration within ±1 video frame (AAC encoder padding prevents exact duration equality). Missing or malformed required output metadata is a verification failure, including a malformed structure in the small part of the probe that verification reads: the probe must be an object, `streams` a list of objects, and `format` an object. This is a bounded check of consumed fields, not a general FFprobe schema. Durations stay exact in comparisons and in error messages; they are never converted to floating point. A failure raises `OutputVerificationError`, a `ValueError` that lists every mismatch. Expectations and verification depend only on probe data, not on FFmpeg command construction, so they can be extracted from `rendering.py` later without changing their contract.
  - Verification is structural. It confirms that streams of the expected types are in the expected positions, but it cannot establish that their content was not swapped (for example microphone and desktop audio). Content order is covered by synthetic tone tests; stream roles belong to future stream identity work.
  - Render lifecycle (issue #8, PR 2): after the cheap eligibility checks and before the expensive render, `render()` runs the publication capability preflight in the destination folder. It then reserves a staging file, has FFmpeg write only to that file, probes and verifies it, and publishes it through `publication.py`. Only verified output reaches the requested path. Publication has an explicit commit point: the successful no-overwrite link of the verified staging file to the requested path. Before it, any ordinary failure or handled interruption (render failure, verification failure, destination collision, unsupported publication, `KeyboardInterrupt`) removes the staging file and re-raises, and the requested path is never created or modified. After it, the requested path holds the complete verified output and is never removed; a later interruption or cleanup problem is still reported (an interruption re-raises) but does not undo or invalidate the publication. The returned probe describes the published file: its `format.filename` is the requested path, not the removed staging file (the content is identical, because publication links rather than copies).
- `publication.py`: filesystem publication, independent of FFmpeg and media verification. Contract: never overwrite an existing destination entry, including a symbolic link or a dangling symbolic link: the destination's folder is resolved, but its final name is used as given and never followed, so a link named as the output is refused rather than written through; never expose an incomplete or unverified output at the destination; fail explicitly when the guarantees cannot be met, with no fallback to a less safe mechanism; clean up owned temporary files. Mechanism: separate from the contract and passed in, so other safe mechanisms can be added later without changing rendering semantics. The initial mechanism is a hard link (`os.link`), which atomically refuses an existing destination on filesystems that support hard links. Capability preflight: before rendering, create a throwaway file in the actual destination folder and hard-link it to a second fresh name, then remove only the names this invocation created (a link name that already existed is never removed, and another fresh name is tried); failure raises `PublicationUnsupportedError` (an `OSError`). The preflight is advisory evidence, not a guarantee, so the final publication enforces no-overwrite independently. A destination that appears between preflight and publication raises `FileExistsError` and is left untouched. Staging: a uniquely reserved sibling `.<stem>.partial-<random><suffix>` (for example `.result.partial-3f9a1c2b7d4e.mp4`), created exclusively in the destination folder so it is on the same filesystem; the media extension is kept so FFmpeg infers the format. These are temporary staging files, not hidden files: a leading dot does not hide a file on Windows. Cleanup: only files this invocation created are removed. After a successful publication the staging name is removed; if that removal fails, the output is still published, and the leftover is reported in the publication outcome and logged. Cleanup diagnostics go to `logging`, not `warnings`, so a caller's warning configuration (for example warnings treated as errors) can neither turn a successful publication into a failure nor replace a primary error with a cleanup error. Diagnostics are best effort: if emitting one fails (for example a failing logging handler), that failure is suppressed, because a secondary diagnostic must not change the primary outcome; `KeyboardInterrupt` and `SystemExit` are not suppressed. Abrupt process termination, power loss or an operating system crash can leave orphaned staging files. Delete one only after confirming no FFmpeg process is still writing it. A staging file left after a successful publication is a second name for the published file's content: delete it, never edit or truncate it. If the Media Lab process itself is killed abruptly, the FFmpeg child it started may keep writing into the orphaned staging file until it finishes; it never publishes, and the destination is not touched. Platform support: verified on Linux; Windows (NTFS) must be verified before cross-platform support is claimed. Filesystems without hard links (for example exFAT and FAT32) are expected to fail the preflight explicitly.
- `transcription.py`: import observed segment-level millisecond timings from NDJSON; map them to source-relative time via explicit sample start and source path, preserving original text and sample timestamps. The source is resolved through `media.py`, so the same regular-file rule as plans applies: a directory or special file is rejected before the NDJSON is read. No invented word timestamps or automatic edits. Recognition accuracy is not verified by import.
  - Transcript v2 (issue #20, S5c): import writes `version: 2`. The only change from v1 is `source`: an object `{"locator": <resolved path>, "evidence": <size_mtime evidence>}` (a serialized `SourceBinding`) instead of the path string. The evidence is observed when the source is resolved, before the NDJSON is read. `provider`, `timing_granularity`, `sample_offset_ms` and `segments` are unchanged.
  - Import resolves the source with the existing rules and messages, then records evidence from `observe_regular_file`. If the source vanished or stopped being a regular file in between, import fails instead of writing a binding without regular-file evidence.
  - `transcript_source_binding(document)` reads the source binding of a v1 or v2 document and rejects other versions. A v1 document gives `SourceBinding(FileLocator(source))` with no evidence; nothing is fabricated. Only the version and the source are read. It is not a transcript validator: segments are not validated.
  - `check_transcript_source(document)` returns `insufficient` without touching the filesystem when the binding recorded no evidence (every v1 transcript), because reading the locator cannot change that outcome. Otherwise it observes the binding's locator through `media.py`. It never modifies the document.
  - Binding limits:
    - The user names the source at import. Nothing establishes that the recognizer heard a sample of that file: the sample is extracted outside Media Lab, and `sample_offset_ms` is an asserted extraction offset, not checked.
    - v2 evidence describes the source as observed at import, not when the sample was extracted. A change between extraction and import is not detected.
    - A `match` is weak-evidence agreement, not proof of identical content (`identity.py`).
    - A moved source gives `unavailable` at the recorded locator. Finding the file elsewhere and rebinding to it needs explicit confirmation and is not implemented.
  - Segment observations for consumers (issue #24, S5d). These readers validate only what they return, for v1 and v2 documents alike. Neither modifies the document. Each raises `ValueError`, naming the segment index for a segment and the field when one is missing.
    - `transcript_provenance(document)` returns `TranscriptProvenance(provider, timing_granularity, sample_offset_ms)`. The value validates itself when constructed:
      - `provider` is a nonempty string;
      - `timing_granularity` must be `segment`, because consumers rely on segment granularity: there is no word timing;
      - `sample_offset_ms` is a non-negative integer, not `bool`.
    - `transcript_observations(document)` returns one `TranscriptObservation` per entry of `segments`, in document order:
      - `segments` is a list, and each entry is an object;
      - `sample_start_ms`, `sample_end_ms`, `source_start_ms` and `source_end_ms` are integer milliseconds forming nonempty `SourceRange`s;
      - each source time equals its sample time plus `sample_offset_ms`, which is the recorded sample → source relation;
      - `text` is a string.
    - `TranscriptObservation(index, source_range, text, snapshot)` keeps the original entry as `snapshot`, a JSON text of the whole entry: sample boundaries, text, language and any other field, nothing discarded. A string cannot be changed, so the stored entry is immutable at every depth. Changing the document afterwards does not change it.
      - `record` returns a new, detached dictionary parsed from the snapshot on every access. Changing a returned record, including nested objects and lists, never changes the observation or any later `record`.
      - An entry that cannot be written as JSON raises `ValueError`. JSON documents always can.
      - The value validates itself when constructed:
        - `index` is a non-negative integer, not `bool`;
        - `source_range` is a `SourceRange`, and `text` is a string;
        - the snapshot is a JSON object that passes the same recorded-segment validation as the reader: its `sample_start_ms`, `sample_end_ms`, `source_start_ms` and `source_end_ms` form `SourceRange`s, so each is an `int` (not `bool` or `float`), non-negative, and each range is nonempty; its `text` is a string. Missing fields raise `ValueError`;
        - the recorded source range, as a `SourceRange`, equals `source_range`, and the recorded text equals `text`. Values that are merely equal, such as `31000.0` or `False`, are rejected by the validation above, not accepted by equality.

        `sample_range` returns the recorded sample range as a `SourceRange`. The validation is one function in `transcription.py`, shared by the reader and the constructor.

        The sample → source check needs `sample_offset_ms`, so the reader and `TranscriptProjection` make it.
- `projection.py` (issue #24, S5d): read-only transcript projection onto an edit plan's edited timeline. It is pure: it reads no file. Current evidence is observed by the caller through `media.observe_file_evidence`, so collecting evidence stays in `media.py`.
  - **Binding policy (proposed in #24; P1–P3 approved by the owner on PR #25 at `0bd0522`, [owner approval](https://github.com/HCAToolkit/calculogic-medialab/pull/25#issuecomment-7693648536)).** The approval authorizes read-only historical projection only. It does not authorize automatic rebinding, content identity verification, extraction provenance or render eligibility.
    - P1, assessment facts. `assess_transcript_binding(plan, document, current)` returns a `BindingAssessment`. It compares **recorded source bindings**, the plan's and the transcript's, not whole plans or transcripts.
      - `current` is required, and the caller states it explicitly:
        - `SizeMtimeEvidence`: what an attempted observation of the plan's locator returned;
        - `None`: an attempted observation returned no evidence (unavailable);
        - `NOT_CHECKED`: no observation was attempted. Projection does no I/O itself.

      The assessment reports three separate facts:
      1. `locator_relation`: `same` or `different`, by recorded locator string. The same string does not prove the same file, and different strings do not prove different files (copies, hard links, moves).
      2. `recorded`: the transcript's recorded evidence checked against the plan's recorded evidence with `identity.check_evidence`. A v1 transcript, or a v2 source record whose evidence is `null`, gives `insufficient`; otherwise a v2 transcript gives `match` or `mismatch`.
      3. `current_check`: the plan's evidence checked against `current`, giving `match`, `mismatch` or `unavailable`. It is `None` when `current` is `NOT_CHECKED`.
    - P2, status, derived from the recorded facts only:
      - `corroborated`: the same locator and a `match` of recorded weak evidence;
      - `contradicted`: a recorded `mismatch`;
      - `unverified`: everything else, which covers every v1 transcript, a v2 transcript without recorded evidence, and different locators with matching evidence (a copy, §5.3).

      `current_check` is reported but never changes the status. The projection relates two recorded artifacts and needs neither the file nor its current state. An unavailable file is not a deleted one (§5.3), and a source changed since both were recorded is the renderer's signature concern.
    - P3, authorization. `project_transcript(plan, document, assessment, assert_same_source=False)`:
      - projects a `corroborated` binding with basis `corroborated`;
      - for any other status, requires `assert_same_source=True`, the caller's explicit statement that the transcript's source times are times in the plan's source, and records basis `asserted`. The flag must be a `bool`; any other value raises `ValueError`;
      - otherwise raises `ValueError` naming the status, and the relationship stays not established;
      - also raises when the plan's or the transcript's recorded source binding differs from the one the assessment compared. An assessment can be reused for other plans or transcripts with the same recorded bindings. The assertion is not part of the assessment: it applies to that one call only, and it is never stored or transferred.
    - No status or basis establishes asset identity, revision identity or extraction provenance. A `corroborated` binding is weak-evidence agreement only, and an `asserted` one is only the caller's statement. Nothing is rebound, stored, or written back to the plan or transcript.
  - **Projection.** The result is a `TranscriptProjection` holding:
    - the assessment and basis;
    - the transcript provenance;
    - the plan's `edit_mapping`;
    - one `ObservationProjection` per observation, in document order. Each holds the observation and the `RangeProjection` of its source range, mapped from milliseconds exactly.
  - `retention` is `retained` (no unmapped part), `removed` (no fragment) or `partially_retained` (both).
  - `fragments` are `TranscriptFragment(observation, fragment)` values. Each references its original observation and its mapping occurrence, and they are ordered by observation, then segment order.
  - **Result invariants.** A result value cannot be constructed in a contradictory state; each checks only its own fields:
    - `TranscriptFragment`: the fragment maps a `source`-kind domain to an `edited`-kind domain, and its `from_range` lies within the observation's source range.
    - `ObservationProjection`: the projection's query is in a `source`-kind domain and is exactly the observation's source range, in seconds; its `to_domain` is `edited`-kind.

      These standalone checks cover domain kinds only. Whether the domains are this plan's mapping's is checked by `TranscriptProjection`, which compares every projection with its mapping.
    - `TranscriptProjection`:
      - the basis is `corroborated` exactly when the assessment's status is `corroborated`, and `asserted` otherwise;
      - the mapping is source → edited;
      - observation indices are `0, 1, …` in order;
      - each observation's `sample_range` plus the provenance's `sample_offset_ms` equals its source range (the ranges themselves are already valid, from the observation's own checks);
      - each range projection is in the mapping's source domain and equals `mapping.project` of its own query, which checks destination domain, occurrences and translation against the mapping.

      A result is not proof that a caller made an assertion. It only cannot claim a basis that its own assessment contradicts.
  - **Text is never split, distributed, duplicated or truncated.** A fragment carries no text of its own; the observation's whole text stays with the observation. For a `partially_retained` observation that text is context only: the recognizer gave segment timing, so which words survived is unknown. Word-level alignment is deferred.
  - Not implemented: serialization or CLI output for projections, automatic transcript editing, persistent bindings, rebinding, and sessions.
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

The temporal and media identity contracts (issue #11, S5) are in [TEMPORAL_AND_MEDIA_IDENTITY.md](TEMPORAL_AND_MEDIA_IDENTITY.md).
- The owner approved them, and the recommendations for U1–U11, at `6f8f5dd` ([PR #12, owner approval](https://github.com/HCAToolkit/calculogic-medialab/pull/12#issuecomment-7675918493)).
- Approving a contract does not implement it, and approving a recommendation to defer a decision does not resolve that decision.
- Only what reviewed slices implemented (U11 and S5a–S5d) is current behavior, and the sections above remain the record of it. The rest of that document is approved design, not current runtime behavior.

## Bootstrap limits
Only one source per edit, 1–32 ordered keep intervals, 30 fps nominal input, H.264/AAC output, mono/stereo or other FFmpeg-supported audio layouts, no transitions, no vertical composition or direct transcription in CLI yet. Source signature (size + mtime) detects ordinary edits, not adversarial content changes. An input with incorrect nominal frame rate or variable timestamps needs a future frame-index verification path. The CLI is not a security sandbox. No public licensing decision is made.
