# Temporal and media identity contracts (proposed)

**Status: proposed design for issue #11 (S5). Not implemented.** Base commit: `933ca81`. Nothing in this document changes runtime behavior, the v1 edit plan or the v1 transcript. Section 1 records what the code does today. Sections 2 to 9 propose contracts for review and owner approval. A proposal here is not a commitment to any module, schema or storage mechanism.

Approved directions ([issue #1, owner decision](https://github.com/HCAToolkit/calculogic-medialab/issues/1#issuecomment-7670518627)):
- Separate media time, frame references and temporal mappings, using exact representations and explicit conversion rules.
- Separate asset identity, asset locator, revision evidence and stream identity.

The open review findings this addresses are O1 (a renderer restriction lives in the plan and temporal contracts) and O3 (source identity is split between plan and transcript).

## 1. Current implementation inventory

### 1.1 Temporal representations

| Representation | Owner | What it is today |
|---|---|---|
| `SourceRange` | `temporal.py` | Half-open interval `[start_ms, end_ms)` of Python `int` milliseconds (not `bool`), `0 <= start_ms < end_ms`. `frame_bounds_30()` accepts only endpoints where `ms * 30` is a multiple of 1000, which for integers means multiples of 100 ms, and returns frame indices `ms * 30 // 1000`. |
| Edit plan v1 | `editing.py` | `version: 1`, `time_domain: "source_ms"`, 1 to 32 keep ranges, ordered and non-overlapping (adjacent ranges are allowed). Plan validation calls `frame_bounds_30()` on every range, so the 30 fps renderer grid is part of the serialized v1 contract. |
| Render graph | `rendering.py` | Video is cut by frame index (`trim=start_frame:end_frame`, from `frame_bounds_30()`). Audio is cut by time (`atrim=start:end`, seconds printed as `ms/1000` to three decimals, which is exact for integer milliseconds). Each piece is reset to zero (`setpts`/`asetpts`) and concatenated. |
| Render eligibility | `rendering.py` | One video stream that is not an attached picture, at least one audio stream; `r_frame_rate` and `avg_frame_rate` exactly 30; `start_time` 0 for every used stream (a missing value counts as 0); explicit stream durations at least as long as the last keep range. |
| Output expectations | `rendering.py` | Exact frame count (sum of frame bounds), duration `Fraction(plan.duration_ms, 1000)`, tolerance one output frame. |
| Transcript v1 | `transcription.py` | Each FFmpeg Whisper NDJSON segment becomes a `SourceRange` in the sample's milliseconds. Source time is `sample time + sample_offset_ms` (a non-negative `int`). Sample times, text and language are preserved. `provider: "ffmpeg_whisper"`, `timing_granularity: "segment"`. |

### 1.2 Identity representations

| Representation | Owner | What it is today |
|---|---|---|
| Plan source | `editing.py`, through `media.py` | `source` is the resolved absolute path (symbolic links resolved). `size_bytes` and `mtime_ns` come from `media.source_signature`. The render refuses a source whose signature changed. The path is both the locator and the only identity: there is no identity apart from it. |
| Transcript source | `transcription.py` | `source` is the resolved path only. No size or modification time, and no record of the extracted sample the recognizer actually heard. |
| Streams | `rendering.py` | Selected by `codec_type` and FFprobe `index`. Output keeps audio streams in source order. No stream has a recorded role. |

### 1.3 Guarantees, restrictions, assumptions and risks

**Guarantees (enforced and tested):** integer arithmetic with no implicit rounding; validated, ordered, non-overlapping ranges; exact output frame count and one-frame duration tolerance; stale-plan refusal when size or modification time changes.

**Restrictions (deliberate bootstrap limits):** nominal 30 fps only; the 100 ms grid; zero-start streams only; one source per plan.

**Assumptions (relied on, not verified by the code):**
- Nominal 30 fps means constant frame rate with frame `n` presented at `n/30` s. Reported rates cannot establish that (already stated in `ARCHITECTURE.md`).
- `source_ms` is measured from a zero origin shared by the container and every used stream. Only `start_time == 0` checks this; it does not rule out an MP4 edit list or other timestamp shifts.
- The transcript's `sample_offset_ms` is exactly where the sample begins in the source. The sample is cut outside Media Lab, so the accuracy of that cut is not checked.
- Recognizer timestamps are treated as observations. Their accuracy is not verified by import (already stated in `ARCHITECTURE.md`).

**Unverified risks and inconsistencies:**
- `import-transcript` accepts a directory as its source. It resolves the path with `Path.resolve(strict=True)` instead of `media.resolve_source_file`, so the regular-file rule that plans follow does not apply. Reproduced at `933ca81`. Not fixed here (documentation-only slice). See follow-up S5c.
- A transcript cannot detect that its source was edited, replaced or moved, because it records no revision evidence (O3).
- Embedded timecode (for example a QuickTime `tmcd` track reading `01:00:00:00`) is a label, not media time. It is currently neither used nor carried into outputs. Nothing defines how it relates to source time.
- Modification-time resolution differs between filesystems, so a copy can change `mtime_ns` without changing content, or keep it while content changes.

## 2. Principles for the proposed contracts

1. **Exact values.** Times, durations and rates are exact rationals. Floating point never carries a media time. Integer milliseconds remain a valid representation wherever they are exact.
2. **Every time belongs to a domain.** A bare number never crosses a module boundary. Values from different domains are related only through an explicit mapping.
3. **Explicit conversions.** Every lossy conversion names its policy, and the caller that needs the result chooses it. The only implicit policy is "exact, or fail".
4. **Observations are not decisions.** A recognizer segment, an FFprobe index and a nominal frame rate are evidence from a named provider. They are not identities and not edit intent (`AGENTS.md`).
5. **Proposed is not implemented.** Nothing here may be cited as current behavior until a reviewed implementation slice lands.

## 3. Proposed temporal contracts

### 3.1 Media time and duration

- `MediaTime`: an exact rational number of seconds within one named time domain. It can be negative only where a domain allows it (for example a stream that starts before the container origin).
- `Duration`: an exact non-negative rational number of seconds, with no domain. It is the difference of two times in the same domain.
- Conversions:
  - Integer milliseconds to time: always exact (`ms/1000`).
  - Time to milliseconds: exact only when `t * 1000` is an integer. Otherwise the caller names a rounding policy (section 3.6).
- Serialization is undecided (U1). Candidates are a reduced `"n/d"` string, a `{num, den}` object, or integer milliseconds where exact. Whichever is chosen must round-trip without loss and reject non-reduced or zero-denominator forms, as `probe_value` already does.

### 3.2 Time domains

| Domain | Meaning | Identified by |
|---|---|---|
| Sample | Time inside an extracted derivative, for example a 16 kHz mono WAV given to a recognizer | The derived artifact |
| Source | Time inside one revision of one asset | Asset, revision and origin policy (3.3) |
| Session | One logical recording session that spans several source files | Session |
| Edited | The retained intervals of an edit, laid end to end | Edit revision |
| Output | The composed and rendered result, after output frame-rate and sample-rate quantization | Render configuration and output artifact |
| Published | The externally published media, after any platform-side trims | Publication record |

Each `TimeRange` and each time point carries its domain key. Comparing or adding values across domains is a type error. Moving a value between domains always goes through a mapping (3.7).

### 3.3 Timestamp origins and time bases

- A provider reports stream timestamps as an integer `pts` and a rational `time_base`. `pts * time_base` is exact. These are provider observations, not source time.
- The origin of source time must be explicit. The candidates are:
  - (a) the container timeline as stored, including any non-zero start;
  - (b) normalized so that the earliest presented sample of the asset is 0;
  - (c) a separate origin per stream.
- Edit plan v1 avoids the question because eligibility requires every used stream to start at 0, so all three coincide.
- Recommendation: use (a) as the canonical source time and record each stream's start offset. Express normalization as a mapping, never as rewritten values. This is open decision U2, and it becomes pressing for OBS/MKV sources (S6).
- Do not assume a time base:
  - At 30 fps with time base `1/15360`, one frame is exactly 512 ticks.
  - At 30000/1001 fps with that time base, one frame would be 64064/125 ticks. That is not an integer, so such files use another time base, typically `1/30000`.

### 3.4 Frame rates and frame references

- `FrameRate`: a positive exact rational such as `30/1` or `30000/1001`. "29.97" is not 30000/1001: `2997/100` differs from it by `3/100100`. A nominal rate from metadata is evidence about a stream, not a guarantee of constant frame rate.
- `FrameRef`: a stream identity (5.1) plus a **presentation-order frame index**. An index is not a timestamp. It identifies which frame; turning it into a time needs a frame grid (3.5) or a frame index table.
- A frame index table lists each frame's presentation timestamp. It is the general mechanism and works for variable frame rate. Building one (for example from packet or frame probing) is a separate slice and is out of scope here.

### 3.5 Frame grids and eligibility

- `FrameGrid(origin, rate)` maps index `n` to time `origin + n/rate`. Frame `n` occupies the half-open interval `[origin + n/rate, origin + (n+1)/rate)`.
- A grid is one mapping mechanism. It is valid only for a stream whose constant frame rate has been verified or explicitly asserted. It is not a universal representation.
- Ownership (resolves O1 in direction; the details need approval):
  - Grid arithmetic is pure and lives with temporal.
  - Evidence that a grid applies to a stream comes from media inspection or a frame index provider.
  - Whether a plan is renderable on a given grid is **renderer eligibility**, decided at render time against the probed stream. It is not edit-intent validation.

### 3.6 Conversion rules

| Conversion | Exact? | Rule |
|---|---|---|
| Frame index to time (on a grid) | Always | `origin + n/rate` |
| Integer milliseconds to time | Always | `ms/1000` |
| Time to frame containing it | Always defined | `floor((t - origin) * rate)` under half-open frames |
| Time to frame boundary | Only if `(t - origin) * rate` is an integer | Otherwise a named policy is required |
| Time range to frame range | Only if both ends are boundaries | Policies below |
| Time to milliseconds | Only if `t * 1000` is an integer | Otherwise a named policy is required |
| Time to audio sample position | Only if `t * sample_rate` is an integer | Otherwise a named policy is required |

Range-to-frame policies:
- **exact**: reject unless both ends are boundaries. This is the default and matches current behavior.
- **inward**: whole frames inside the range only (`ceil` start, `floor` end).
- **outward**: every frame the range touches (`floor` start, `ceil` end).
- **nearest**: needs an explicit tie rule, so it is not proposed as a default.

Ownership of conversions:
- The temporal contract provides the functions.
- The consumer that needs frames or samples chooses the policy (the renderer, or a future editing policy) and records it with the result, so the quantization can be inspected afterwards.
- A conversion that loses information reports what it lost: the requested range, the resulting range and the difference.

### 3.7 Ranges and mappings

- `TimeRange`: a half-open, non-empty range in one domain. Removed or unmapped material is represented by the **absence** of a range, never by an empty one.
- `TimelineMapping` from domain A to domain B: an ordered list of segments, each mapping an A range to a B start by translation.
  - Speed changes (a rational scale) are deferred until a feature needs them (U9).
  - A point at a cut maps by the half-open convention: an edited point on a cut belongs to the segment that **starts** there.
- Required properties:
  - **Partial:** points in removed intervals have no image. The result is an explicit "unmapped", never the nearest mapped point.
  - **Not necessarily invertible:** the same source range used twice in an edit, or two recordings overlapping in a session, make the reverse map one-to-many.
  - **Composable:** sample → source → session → edited → output → published. Composing partial maps gives a partial map.
  - **Range splitting:** mapping a range can return several fragments, plus the parts that had no image.
- Different domains need not share an origin, and no mapping is assumed to exist until a producer creates one.
- Producers of mappings:

| Mapping | Produced by |
|---|---|
| Sample → source | Extraction provenance |
| Source → session | Session placement |
| Source → edited | The edit plan |
| Edited → output | The render configuration, including quantization |
| Output → published | Publication evidence supplied by the user, for example a platform trim list |

- A mapping is exact arithmetic. It does not make an observation more accurate. A recognizer segment mapped through any number of exact mappings is still the recognizer's estimate.

## 4. Worked synthetic examples

### 4.1 One frame boundary at 30 fps

- Frame 1 begins at `1/30` s = `100/3` ms = 33.333… ms. Neither 33 ms nor 34 ms is that boundary:
  - 33 ms lies in frame 0 (`floor(0.99) = 0`);
  - 34 ms lies in frame 1 (`floor(1.02) = 1`).
- Integer milliseconds hit a 30 fps boundary only every 3 frames (100 ms). That is why edit plan v1 needs the 100 ms grid.
- The range `[33 ms, 67 ms)` under each policy:
  - exact: rejected;
  - inward: frames `[1, 2)`, one frame;
  - outward: frames `[0, 3)`, three frames.
- A frame reference (stream, index 1) states the boundary exactly with no rounding question.

### 4.2 Fractional rate, 30000/1001

- Frame `n` begins at `n * 1001/30000` s. Frame 1 begins at `1001/30` ms = 33.3666… ms.
- Integer milliseconds hit a boundary only every 30 frames (1001 ms). One hour holds `108000000/1001` ≈ 107892.11 frames, which is not a whole number.
- The range `[1 s, 2 s)` is `[29.97…, 59.94…)` in frames:
  - exact: rejected;
  - inward: frames `[30, 59)`, 29 frames = `29029/30000` s ≈ 0.96763 s;
  - outward: frames `[29, 60)`, 31 frames = `31031/30000` s ≈ 1.03437 s.

  Neither policy result lasts 1 s. The plan must record which one was used.
- At 48 kHz, one frame lasts `8008/5` = 1601.6 audio samples. A video cut on a frame boundary falls between audio samples, so the audio cut needs its own sample-rounding policy. At 30 fps, one frame is exactly 1600 samples and 100 ms is 4800, so v1 cuts are exact for both.
- AAC encodes in 1024-sample frames (`64/3` ms at 48 kHz) and adds priming. Output audio duration is therefore quantized by the encoder whatever the cut. This is the "Output" domain's concern, not edit intent.

### 4.3 A transcript sample that begins 30 seconds into a source

- The sample is cut from source time 30 s and resampled to 16 kHz (30 s = 480000 samples, exact).
- A recognizer segment at sample `[0 ms, 7000 ms)` maps to source `[30000 ms, 37000 ms)`. That is the current v1 transcript behavior.
- What is exact and what is not:
  - **Exact:** the offset arithmetic.
  - **Assumed:** that the cut really began at source 30 s. This depends on the extraction tool and its seek behavior; the future sample → source mapping should come from recorded extraction provenance, not a typed-in number.
  - **Estimated:** the segment boundaries themselves. A recognizer can also chunk its input (for example into about 30-second windows), which produces segment boundaries tied to the provider's chunking rather than to anything in the source.

### 4.4 Discontinuous keep ranges on a contiguous edited timeline

This uses the keep ranges from the README quick start.

| Source range | Edited range | Mapping |
|---|---|---|
| `[30 s, 46 s)` | `[0 s, 16 s)` | `e = s − 30` |
| `[50 s, 52 s)` | `[16 s, 18 s)` | `e = s − 34` |
| `[56 s, 90 s)` | `[18 s, 52 s)` | `e = s − 38` |

- Source 47 s is **unmapped**; it has no edited position.
- Edited 16 s maps to source 50 s, not 46 s, because of the half-open convention.
- A transcript segment at source `[44 s, 51 s)` maps to two fragments:
  - `[44 s, 46 s)` → edited `[14 s, 16 s)`;
  - `[50 s, 51 s)` → edited `[16 s, 17 s)`.

  The middle `[46 s, 50 s)` is reported as unmapped. Words spoken there have no edited position. The mapping must not stretch or merge the fragments to hide this.

### 4.5 Several recordings in one session

- Recording A (1800 s) and recording B (1200 s) are split files from one session. Each has its own source time starting at 0.
- Session placement is evidence, not arithmetic. A user assertion, recorder metadata or audio alignment might say that B starts at session 1805 s. Then:
  - A `[0 s, 1800 s)` → session `[0 s, 1800 s)`;
  - B `[0 s, 1200 s)` → session `[1805 s, 3005 s)`;
  - session `[1800 s, 1805 s)` has **no source**.
- A separate camera recording C placed at session 600 s overlaps A. From session 600 s onward, the session → source map is one-to-many, so it is not invertible.
- Who supplies placement evidence, and how certain it is, is undecided (U7). This slice does not decide placement, only that a placement is a recorded mapping with recorded evidence.

### 4.6 A published timeline with a platform-side trim

- The output is 52 s long. A platform trim removes output `[10 s, 15 s)`, so the published media is 47 s long:
  - output `[0 s, 10 s)` → published `[0 s, 10 s)`;
  - output `[15 s, 52 s)` → published `[10 s, 47 s)`;
  - output 12 s is unmapped.
- Composed with 4.4 (the output equals the edited timeline here):

| Source | Edited | Published |
|---|---|---|
| 31 s | 1 s | 1 s |
| 41 s | 11 s | unmapped (removed by the platform) |
| 56 s | 18 s | 13 s |
| 47 s | unmapped | unmapped |

- Published 20 s maps back to output 25 s, edited 25 s and source 63 s.
- A transcript segment at source `[44 s, 46 s)` (edited `[14 s, 16 s)`) survives publication only as `[15 s, 16 s)` → published `[10 s, 11 s)`.

### 4.7 Removed intervals

- In every example above, a removed interval is represented by the **absence** of a mapping segment.
- Reverse lookups from removed material return "unmapped", and range lookups report the removed part separately.
- Nothing is mapped to the nearest surviving point, because that would silently attach an observation or decision to the wrong content.

## 5. Proposed media identity contracts

### 5.1 Concepts

| Concept | Responsibility | Notes |
|---|---|---|
| Asset identity | Which logical recording is meant | A project-level identity. "The same recording" is a user decision, informed by evidence. Not a path and not a hash. |
| Asset locator | Where the asset can be read on this machine now | Machine-local and never committed. One asset can have several locators (copies, hard links), or none while offline. |
| Revision evidence | Whether the content still matches what was observed | Typed evidence recorded at observation time. Size plus `mtime_ns` is **weak** evidence: a change detector, not content identity, and no guarantee of immutability. Stronger evidence (a partial or full hash) is optional, and its need is unproven. |
| Stream identity | Which stream within one asset revision | An asset revision plus a stream key. The FFprobe `index` is provider evidence for the key, valid for that container revision; a remux can renumber streams. |
| Stream role | What the stream represents (microphone, desktop audio, game, camera) | A semantic label assigned by the user, or by a provider that records its evidence (for example a recorder's track names). Never inferred from stream order alone. |
| Provenance | How an observation or derived artifact relates to its inputs | Inputs (asset revisions, stream identities, derived artifacts), producer (provider, version, parameters), time domain, and creation time. |

### 5.2 Shared ownership boundary

- One provider-neutral media identity boundary owns these value types and their comparison rules. Edit plans, transcripts, other observations, session mappings and render configurations all consume it.
- Its responsibility starts next to `media.py`, which already owns source resolution and `source_signature`. Extraction into its own module should follow the first real second consumer (the transcript), not anticipate it.
- Provider-specific code stays at its own boundary:
  - FFprobe JSON parsing and `probe_value` stay with media inspection;
  - Whisper NDJSON parsing stays with its importer.

  Each produces observations that reference identities. Neither defines identity.
- Dependency direction:
  - temporal values depend on nothing;
  - identity values depend on nothing temporal;
  - a source time domain key is built from an identity, so temporal treats domain keys as opaque, comparable values.

  This avoids a cycle between the two boundaries.

### 5.3 Expected behavior by scenario

| Scenario | Evidence | Expected conceptual behavior |
|---|---|---|
| Moved or renamed | Old locator missing; a file elsewhere with matching evidence | The same asset may be rebound to the new locator, but only with explicit confirmation. Never rebind silently. |
| Copied | Two locators with matching evidence | Ambiguous: one asset with two locators, or two assets with identical content. The project decides. |
| Hard-linked | Two paths, one file | Two locators for the same revision. Editing through either changes both. |
| Replaced at the same path | Same locator, different evidence | The old revision is stale. Artifacts that reference it are flagged, never migrated automatically. |
| Modified in place | Same locator, different evidence | Same as replaced. |
| Content changed, size and mtime preserved | Same weak evidence | **Not detectable with weak evidence.** This is a documented limit, not a guarantee. |
| Metadata touched, content unchanged | mtime changed | Flagged as possibly stale. A conservative false positive, resolved by confirmation or stronger evidence. |
| Copied to a coarser-timestamp filesystem | mtime rounded | Same as metadata touched. |
| Remuxed (same essence, new container) | New size, mtime and stream numbering | A new revision. Stream keys may change, so roles must be re-bound with evidence. |
| Locator unavailable (offline or unplugged drive) | No evidence obtainable | Unavailable, not deleted. Dependent artifacts are kept. |
| Several streams of the same type | Distinct stream keys | Each stream is referenced by key. Roles are separate labels. Today's renderer keeps order but knows no roles (`ARCHITECTURE.md`). |

### 5.4 Deliberately undecided

- **Asset identifier scheme (U4):** a random ID, a project-scoped name or a derived value.
- **Mandatory full-file hashing (U5):** for multi-gigabyte recordings, its cost needs measurement before it becomes a requirement.
- **A persistent registry or project store (U6),** and where it lives (it is machine-local data, so outside the repository).

Each needs a demonstrated requirement and a tradeoff evaluation in its own slice.

## 6. Compatibility

- **Edit plan v1 stays valid and unchanged.** In the terms above, its meaning is:
  - source domain = the asset at `source`, with weak revision evidence `size_bytes` and `mtime_ns`;
  - origin = 0, guaranteed by the zero-start eligibility check;
  - times are exact integer milliseconds.

  The 100 ms grid is a **restriction of the serialized v1 contract** and stays part of v1, so every v1 plan remains loadable. A future plan version would hold exact source times with their domain and identity references. The frame-grid check would move to renderer eligibility against the probed stream, and the plan would record any conversion policy it relied on.
- **Transcript v1 stays valid and unchanged.** Its source binding has no revision evidence, so binding a v1 transcript to an asset is **unverified**. A future version would add an asset reference, revision evidence and extraction provenance (the sample → source mapping).
- **Where each current restriction belongs:**

| Restriction | Belongs to |
|---|---|
| Integer milliseconds, 100 ms grid | Edit plan v1 serialized contract (kept for v1) |
| Nominal 30 fps, zero start, one video stream, explicit durations | Renderer eligibility |
| One source per plan | Bootstrap scope; future session mapping |
| Segment granularity, millisecond sample times | The Whisper NDJSON provider |
| `provider: "ffmpeg_whisper"` | Provider provenance, not semantic identity |

- **Migration:** none in this slice. Later versions should read old versions, write only the new version, and convert only through an explicit command that reports what it could not carry over. Nothing is ever rewritten silently.

## 7. Recommended future ownership and extraction boundaries

These are recommendations for later slices. No module is created now.

- **Temporal values:** media time, duration, frame rate, frame grid, time range, domain key, mapping, and conversion with named policies. Pure, no I/O.
- **Media identity values:** asset identity, locator, revision evidence, stream identity, stream role, provenance. Pure, no I/O. Evidence collection (stat, probing) stays in media inspection.
- **Providers:** media inspection (FFprobe), recognizers (Whisper), and later silence detection, voice activity detection and alignment. They parse provider output into observations that reference the two value boundaries above.
- **Consumers:** editing (intent), sessions (placement), rendering (eligibility, quantization and output mapping), and publication records (published mapping).

## 8. Unresolved decisions

| ID | Decision | Notes |
|---|---|---|
| U1 | How exact rationals are serialized | Must round-trip losslessly and reject malformed forms |
| U2 | Source time origin policy | Recommendation (a), container time as stored; needed for S6 |
| U3 | Default range-to-frame policy for future editing | `exact` stays the default unless the owner approves another |
| U4 | Asset identifier scheme | No UUID or registry commitment yet |
| U5 | When stronger revision evidence is required | Measure hashing cost on large recordings first |
| U6 | Persistent project store | Machine-local, outside the repository |
| U7 | Session placement evidence and its certainty | User assertion, recorder metadata, audio alignment |
| U8 | How stream roles are assigned | User labels, recorder track names, provider evidence |
| U9 | Rational speed scaling in mappings | Deferred until a feature needs it |
| U10 | Zero-length recognizer segments | v1 rejects `start == end`; decide whether an observation may be instantaneous |
| U11 | When to fix directory acceptance in `import-transcript` | Proposed for S5c; the owner may prefer a smaller earlier fix |

## 9. Proposed follow-up slices

Each needs its own issue, review and owner approval.

- **S5a — temporal value types.** Exact media time, frame rate, frame grid, conversion functions with named policies, and tests from section 4. Pure code; no schema or CLI change.
- **S5b — renderer eligibility on the probed grid (O1).** The renderer checks plan ranges against the source's grid at compile time. The v1 plan keeps its 100 ms restriction. No new plan version.
- **S5c — shared identity for transcripts (O3).** Identity and revision-evidence values; a transcript version that records them; the regular-file rule for transcript sources. Includes v1 read compatibility.
- **S5d — read-only mapping projection.** Source → edited mapping derived from a plan; projecting transcript segments onto the edited timeline with explicit unmapped reporting.
- **Later, separately scoped:** a plan version with exact times; session placement; frame index construction (with S6); published-trim records.
