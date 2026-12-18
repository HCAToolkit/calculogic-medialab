# Temporal and media identity contracts

**Status: approved design for issue #11 (S5), implemented only in part.**
- **Approval.** The owner approved the S5 architectural contracts and the recommendations for U1–U11 as documented at `6f8f5dd` ([PR #12, owner approval](https://github.com/HCAToolkit/calculogic-medialab/pull/12#issuecomment-7675918493)).
  - Approving a contract does not implement it.
  - Approving a recommendation to defer a decision does not resolve that decision. Deferred decisions remain unresolved (section 8).
  - The approval does not finalize serialization, storage mechanisms, identifier schemes or implementation details.
- **Implementation.** Only what a reviewed slice implemented is current behavior: U11 (issue #14), S5a (#16), S5b (#18), S5c (#20), S5d (#24) and slice B2 (#42, the source time derivation of 3.3.1 and 3.3.2). That behavior is recorded in `ARCHITECTURE.md` under current implementation reality. Everything else here is approved design that is not implemented.
- **Baseline.** Section 1 is the implementation inventory at base commit `933ca81` and stays that historical baseline; it is not updated as slices land. This document itself changes no runtime behavior, edit plan or transcript. A contract here is not a commitment to any module, schema or storage mechanism.
- **Pending qualification.** The nonblocking §4.5 qualification recorded on issue #11 is still to be applied before session work: camera C overlaps A only over their actual shared interval, and multi-source reverse lookups aggregate explicitly keyed placements, each pairwise mapping keeping its own domain keys.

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
| Render graph | `rendering.py` | Video is cut by frame index (`trim=start_frame:end_frame`, from `frame_bounds_30()`). Audio is cut by time (`atrim=start:end`). The seconds are computed by floating-point division `ms/1000` and printed to three decimals. For realistic durations this prints the exact decimal, but it is not exact arithmetic: at extreme values it prints the wrong value (`90071992547409100` ms prints as `90071992547409.094`). Each piece is reset to zero (`setpts`/`asetpts`) and concatenated. |
| Render eligibility | `rendering.py` | One video stream that is not an attached picture, at least one audio stream; `r_frame_rate` and `avg_frame_rate` exactly 30; `start_time` 0 for every used stream (a missing value counts as 0); explicit stream durations at least as long as the last keep range. |
| Output expectations | `rendering.py` | An exact expected frame count (sum of frame bounds), compared with the **container-reported** `nb_frames`; duration `Fraction(plan.duration_ms, 1000)` with a one-output-frame tolerance. |
| FFprobe values | `media.py` | `probe_value` parses rational and decimal strings exactly into `Fraction`. It accepts non-reduced fractions and normalizes them (`60/2` becomes 30); it rejects a zero denominator. |
| Transcript v1 | `transcription.py` | Each FFmpeg Whisper NDJSON segment becomes a `SourceRange` in the sample's milliseconds. Source time is `sample time + sample_offset_ms` (a non-negative `int`). Sample times, text and language are preserved. `provider: "ffmpeg_whisper"`, `timing_granularity: "segment"`. |

### 1.2 Identity representations

| Representation | Owner | What it is today |
|---|---|---|
| Plan source | `editing.py`, through `media.py` | `create_plan` stores the resolved absolute path (symbolic links resolved), with `size_bytes` and `mtime_ns` from `media.source_signature`. Loading a plan only requires an absolute path and does not resolve it again. The render compares the signature **before rendering**; this refuses a stale plan but does not prove that the source cannot change during or after the render. The path is both the locator and the only identity. |
| Transcript source | `transcription.py` | `source` is the resolved path only. No size or modification time, and no record of the extracted sample the recognizer actually heard. |
| Streams | `rendering.py` | Selected by `codec_type` and FFprobe `index`. Output keeps audio streams in source order. No stream has a recorded role. |

### 1.3 Guarantees, restrictions, assumptions and risks

**Guarantees (enforced and tested):**
- Range, grid and output-expectation arithmetic is exact (integers and `Fraction`). The audio trim command text is the exception described in 1.1.
- Ranges are validated, ordered and non-overlapping.
- The container-reported output frame count must match exactly, and duration must be within one output frame. Decoded frame count and frame content are not checked.
- A plan whose source size or modification time changed is refused before rendering.

**Restrictions (deliberate bootstrap limits):** nominal 30 fps only; the 100 ms grid; zero-start streams only; one source per plan.

**Assumptions (relied on, not verified by the code):**
- Nominal 30 fps means constant frame rate with frame `n` presented at `n/30` s. Reported rates cannot establish that (already stated in `ARCHITECTURE.md`).
- `source_ms` is measured from a zero origin shared by the container and every used stream. The only check is `start_time == 0`, and a missing `start_time` counts as 0. That establishes neither the container origin nor actual timestamp alignment between streams (for example under an MP4 edit list).
- The transcript's `sample_offset_ms` is exactly where the sample begins in the source. The sample is cut outside Media Lab, so the accuracy of that cut is not checked.
- Recognizer timestamps are treated as observations. Their accuracy is not verified by import (already stated in `ARCHITECTURE.md`).

**Verified inconsistency:**
- `import-transcript` accepts a directory as its source. It resolves the path with `Path.resolve(strict=True)` instead of `media.resolve_source_file`, so the regular-file rule that plans follow does not apply. Reproduced at `933ca81` and confirmed in review. Not fixed here (documentation-only slice); see section 9. Addressed by issue #14, which reuses `media.resolve_source_file`; the rest of this inventory remains as of `933ca81`.

**Unverified risks:**
- A transcript cannot detect that its source was edited, replaced or moved, because it records no revision evidence (O3).
- Embedded timecode (for example a QuickTime `tmcd` track reading `01:00:00:00`) is a label, not media time. It is currently neither used nor carried into outputs. Nothing defines how it relates to source time.
- Modification-time resolution differs between filesystems, so a copy can change `mtime_ns` without changing content, or keep it while content changes.

## 2. Principles for the proposed contracts

1. **Exact values.** Times, durations and rates are exact rationals. Floating point never carries a media time. Integer milliseconds remain a valid representation wherever they are exact.
2. **Every time belongs to a domain.** A bare number never crosses a module boundary. Values from different domains are related only through an explicit mapping.
3. **Explicit conversions.** Every lossy conversion names its policy. The boundary that performs a conversion chooses the policy and records it. The only implicit policy is "exact, or fail".
4. **Observations are not decisions.** A recognizer segment, an FFprobe index and a nominal frame rate are evidence from a named provider. They are not identities and not edit intent (`AGENTS.md`).
5. **Proposed is not implemented.** Nothing here may be cited as current behavior until a reviewed implementation slice lands.

## 3. Proposed temporal contracts

### 3.1 Media time and duration

- `MediaTime`: an exact rational number of seconds within one named time domain. It can be negative only where a domain allows it (for example a stream that starts before the chosen origin).
- `Duration`: an exact non-negative rational number of seconds, with no domain. It is the difference of two times in the same domain.
- Conversions:
  - Integer milliseconds to time: always exact (`ms/1000`).
  - Time to milliseconds: exact only when `t * 1000` is an integer. Otherwise the caller names a rounding policy (section 3.6).
- Serialization is undecided (U1). Candidates are a reduced `"n/d"` string, a `{num, den}` object, or integer milliseconds where exact. Any choice must round-trip without loss and reject a zero denominator. Whether non-reduced input is rejected or normalized is part of U1. It is a separate boundary from `probe_value`, which normalizes provider output.

### 3.2 Time domains

| Domain | Meaning | Identified by |
|---|---|---|
| Sample | Time inside an extracted derivative, for example a 16 kHz mono WAV given to a recognizer | The derived artifact |
| Source | Time inside one revision of one asset | Revision identity (5.1) and origin convention (3.3) |
| Session | One logical recording session that spans several source files | Session |
| Edited | The retained intervals of an edit, laid end to end | Edit revision |
| Output | The rendered result | Render configuration and output artifact |
| Published | The externally published media, after any platform-side trims | Publication record |

Each `TimeRange` and each time point carries its domain key. Comparing or adding values across domains is a type error. Moving a value between domains always goes through an explicit relationship (3.7).

### 3.3 Timestamp origins and time bases

- A provider reports stream timestamps as an integer `pts` and a rational `time_base`. `pts * time_base` is exact. These are provider observations, not source time. The raw values are preserved.
- The origin of source time is a **coordinate convention**, not a reason to normalize away real offsets between streams. Candidates are:
  - (a) the container timeline as stored, including any non-zero start;
  - (b) normalized so that the earliest presented sample of the asset is 0;
  - (c) a separate origin per stream.
- Edit plan v1 avoids the question because eligibility requires every used stream to report a zero start (1.3 records what that does not establish).
- Whatever is chosen, raw timestamps and time bases are preserved, and any normalization is an explicit origin mapping, never rewritten values. The choice stayed open (U2) until S6 provided evidence about demuxed timestamps, edit lists, non-zero and negative starts and per-stream offsets.
  - S6 evidence (issue #27, slice A) is recorded in [MEDIA_TIMELINE_EVIDENCE.md](MEDIA_TIMELINE_EVIDENCE.md).
  - The owner decided U2 on that evidence in slice B1 (issue #39): an anchor-stream origin, recorded in 3.3.1. Candidates (a)–(c) are rejected there with their reasons.
- A time base need not divide a frame evenly:
  - At 30 fps with time base `1/15360`, one frame is exactly 512 ticks.
  - At 30000/1001 fps, an ideal frame is 64064/125 ticks in that time base, which is not an integer. A muxer may then choose another time base, or quantize each timestamp to whole ticks. Neither can be assumed; the observed timestamps decide.

### 3.3.1 Adopted source time origin (U2; slice B1, issue #39)

**Status: owner decision, implemented by slice B2 (issue #42)** as `source_time.py`; `ARCHITECTURE.md` records the implementation under current implementation reality. Nothing in this subsection changes edit plan v1 or any observation contract. Evidence references are to [MEDIA_TIMELINE_EVIDENCE.md](MEDIA_TIMELINE_EVIDENCE.md) sections.

**Evidence that decided it:**
- The video first presented pts is 0 in R1, R1a and R2 on FFprobe 9.1 (13.3).
- The signed offset Δ (first decoded audio presentation minus first decoded video presentation) depends on the file **and** on the FFprobe version (5.4, 12.4, 13.3):

| Δ in ms | F1 | F2 | F3 | F4 | F5 | F6 | R1, R2 | R1a |
|---|---|---|---|---|---|---|---|---|
| FFprobe 6.1.1, 7.1.1 | −21 | 0 | −21 | +250 | no audio | −21 | not observed | not observed |
| FFprobe 9.1 | 0 | 0 | 0 | +250 | no audio | −21 | +21 | 0 |

- R1a exposes its AAC start differently from R1 and R2 on the same FFprobe version (packet pts −21 against 0, `start_time` 0 against 21/1000), although the owner reports the same OBS settings for all three (13.3).
- F3 stores a container start of 3/2 s and F6 has an MP4 edit list (5.4).
- G8 (raw H.264, no container) completes a decoded pass with every pts `N/A` (12.5).

**Options considered:**

| Option | Zero is | Why rejected or adopted |
|---|---|---|
| (a) Container as stored | The stored timeline zero | Rejected: needs a native reader per container, changes after a remux (F6), not observable through FFprobe alone |
| (b) Earliest presented sample | The earliest decoded presentation of any used stream | Rejected: moves with how AAC priming is exposed, by file and FFprobe version (F1 on 6.1.1 against R1 on 9.1) |
| (c) Per stream | Each stream's own first presentation | Rejected: loses inter-stream alignment |
| **(v) Anchor stream** | The first decoded presented pts of the anchor video stream | **Adopted (B-D1).** Keeps whatever Δ the observations give. It does not make Δ equal across FFprobe versions, and nothing claims it does |

**Invariants:**
1. Signed offsets are preserved. Δ may be negative, zero or positive, and may differ by FFprobe version. Nothing clamps, drops or re-zeros an offset.
2. A terminal position is not a duration (3.3.2).
3. Evidence qualifications carry through. Tiers, qualifications, the observing tool version and the source observation's evidence outcome carry into every derived value and are never upgraded. `match` means only that size and modification time agreed before and after the passes; it does not imply identical content, and nothing derived claims otherwise (U4 and U5 unchanged).
4. Existing edit plans keep their meaning (B-D5 below).

**Mapping (B-D1).** For a stream *s* with presented position *p_s* in time base *b_s*, and an anchor *a* with first decoded presented pts *p_a* in time base *b_a*:

    t_source = p_s · b_s − p_a · b_a

- All arithmetic is exact rational arithmetic, with no rounding at any step. Origin inputs are integer pts. *p_s* may be a rational tick count, because inferred terminal positions can be fractional ticks (R1's audio terminal is 47296/3 at 1/1000). The inputs stay as recorded evidence: `Ticks` and `RationalTicks` values are preserved unchanged with their time bases.
- The mapped source-coordinate position is exact media time, in rational seconds (3.1), not a provider tick type. Provider ticks belong to a stream's time base; source time does not. (This clarifies B-C2 after review of PR #41; the decision is unchanged.)
- A stream's signed offset is Δ_s = (first decoded presented pts of *s*) · b_s − p_a · b_a.
- Each derived value names both inputs, by operation-local stream reference and quantity, and carries both inputs' tier, qualification and coordinate system. A value derived from an inferred input is inferred.
- Raw pts and time bases are never rewritten. The mapping is a recorded relation, not a transformation of observations.

**Source domain per derivation (B2-D2, issue #42).** Each successful derivation maps into a fresh operation-local source domain (`DomainKey(SOURCE, scope)` with a new `OperationScope`), keeping the observation operation and the selected anchor as provenance.
- The origin creates its domain when it is constructed; a caller cannot supply one. Every new origin, including one built from another by changing its anchor, has its own domain, while results rebuilt from one unchanged origin keep that origin's domain (PR #43 review, B2-I5).
- Two derivations never share a domain, even from one observation operation with the same anchor; one operation with two video streams can give two derivations with different zeros. A caller that needs comparable positions uses one derivation.
- Positions from different observation operations never compare; relating them needs revision identity (U4), which is not resolved here.
- The scope is never serialized and is not an asset, revision or stream identity.

**Candidate and selected anchors (B-D2):**
- A **candidate anchor** is a stream of the same observation operation whose reported `codec_type` is `video`. Inclusion, completeness and pts usability are checked afterwards as outcomes; they do not choose among candidates.
- **One candidate:** it is the anchor. This is a structural count, not a stream role (U8).
- **Several candidates:** the anchor must be selected explicitly; otherwise `ambiguous_anchor`.
- An **explicit selection** is an operation-local stream reference. It must belong to the same observation operation and name a video stream; otherwise `invalid_anchor_selection`. It is not a persistent stream identity, is not stored as one, and resolves neither U8 nor U4.
- **Recorded limit:** the observations carry no `disposition`, so an attached picture (cover art) cannot be told apart from video. The renderer excludes attached pictures by disposition (`rendering.py`), but the derivation cannot rely on information the observations lack. A source whose only video stream is an attached picture would get that picture as its anchor; a video stream plus cover art gives `ambiguous_anchor`, which is safe. Observing `disposition` is a provider change outside B, to be proposed separately if C needs it.

**Which first presentation counts (B-D3):**
- Zero is the anchor's first decoded presented pts, measured.
- The reported `start_time` and the first packet pts are kept as evidence and never define zero (R1a).
- An unavailable input gives the matching outcome below, never a fallback to a reported value.

**Outcomes.** Each derivation returns a value or a named indeterminate outcome with its reason. It never silently falls back to a reported value.

| Outcome | Scope | When |
|---|---|---|
| `no_candidate_anchor` | Origin | No video stream in the observation operation (for example an audio-only Ogg Opus file) |
| `ambiguous_anchor` | Origin | More than one candidate and no explicit selection |
| `invalid_anchor_selection` | Origin | The explicit selection is not in this observation operation, or is not a video stream |
| `anchor_excluded` | Origin | The anchor's decoded pass was not selected, or the stream was excluded from decoding (`decoded_inclusion`) |
| `anchor_pass_incomplete` | Origin | The decoded pass did not complete, was stopped, or has unattributed records |
| `anchor_empty` | Origin | The anchor has no decoded frames |
| `anchor_pts_unavailable` | Origin | The anchor has frames but no usable first presented pts (G8) |
| `time_base_unusable` | Origin or stream | The anchor's or the stream's time base is missing or not a positive rational |
| `stream_unavailable` | Stream | One mapped stream is excluded from decoding or has no decoded frames. The origin itself may still be determinate. A missing first presented pts on an included, non-empty stream is `first_unavailable` instead (B-C1; aligned in issue #42) |
| `first_unavailable` | Stream extent | The stream's first presentation is unavailable (3.3.2) |
| `terminal_unavailable` | Stream extent | The stream's terminal presentation is unavailable, for example when every input to `max_presented_end` lacks a duration or sample count (3.3.2) |
| `negative_observed_difference` | Stream extent | Both ends are known but terminal minus first is negative, so no valid observed span exists; the signed difference is kept as a diagnostic (3.3.2; added by B2-D7, issue #42) |

**Relation to edit plan v1 (B-D5):**
- The v1 plan contract and `source_ms` are not modified or reinterpreted (section 6).
- **Numerical coincidence:** when every used stream passes v1 bootstrap eligibility and the anchor's first decoded presentation is 0, a v1 `source_ms` value and the adopted source coordinate denote the same time **after exact unit conversion** (`source_ms/1000` seconds, 3.6). For example, `source_ms` 1000 corresponds to 1 s; the raw numbers differ.
- That coincidence is not an **established temporal relationship**. It does not prove that a v1 plan and the derived coordinate refer to the same presentation, because v1 eligibility checks only the reported `start_time` (1.3). No mapping between them is assumed.
- Plan intent (what a plan asks for) and render realization (what a render produced) stay distinct. Slice C owns realization: leading silence, gaps and timestamp resets.
- **Render-time binding (slice C, issue #44; owner decision, implemented by issue #44).** At render time the renderer checks the coincidence on decoded observations instead of reported `start_time`. A v1 plan's `source_ms/1000` is used as the source coordinate only when the explicitly selected anchor's first decoded presentation is 0, and a plan over any other source is rejected. The plan contract and `source_ms` are unchanged. The binding is a render-time check, recorded in the render's in-memory realization record. It is not a mapping between domains.

### 3.3.2 Presentation extent and the duration fallback (slice B1, issue #39)

**Status: owner decision (B-D4, with B-C1, B2-D7), implemented by slice B2 (issue #42).**

No stream `duration` is reported in any OBS Matroska recording observed. The video `DURATION` tag and the format duration equal the inferred video terminal position; the audio tag exceeds the audio terminal position by 62/3 ms in R1, R1a and R2 (13.3). Terminal positions also differ between FFprobe versions (F6 video 32341 against 32336 at 1/16000; F6 AAC 97272 against 97256 at 1/48000; 12.4).

Per stream, in source coordinates (3.3.1):

| Term | Meaning | Tier |
|---|---|---|
| First presentation | The first decoded presented pts encountered. Not necessarily the minimum when presentation order is disrupted; the minimum is a separate observation (`min_presented_pts`) kept beside it | Measured |
| Terminal presentation | `max_presented_end`, with its method (`max_pts_plus_duration` or `max_pts_plus_samples`) and inputs | Inferred |
| Observed first-to-terminal span | Terminal presentation minus first presentation. Example: first presented at 21 ms, terminal at 1021 ms, span 1000 ms. It is **not** the stream's complete bounds | Inferred |
| Observed continuity and cadence | Continuity counts and breaks; cadence and grid evidence. They describe what was observed and tested and do not establish continuous coverage across the span | Measured, with qualification |

**Rules:**
- **Independent ends (B-C1).** First and terminal presentation are each a value or their own outcome (`first_unavailable`, `terminal_unavailable`). The span is available only when both ends are; otherwise it carries the outcome of the missing end, or both outcomes when both are missing. A known end is never discarded because the other is unknown.
- **Negative difference (B2-D7, issue #42).** In a disrupted stream with incomplete duration evidence, terminal minus first can be negative (first encountered pts 100 with no usable duration; a later frame at pts 0 ending at 1 gives −99). The signed exact difference is kept as a diagnostic, and the span is `negative_observed_difference`. Nothing clamps, reorders or corrects the ends, and the difference is never used for eligibility.
- **Duration fallback.** Where no stream `duration` is reported, the terminal presentation is the extent candidate. It is labeled inferred, with its method, inputs and the observing tool version, and is never called a duration. A reported `duration`, where present, is kept beside it, and a disagreement is surfaced as one of two distinct comparisons, each named and carrying both sides' qualifications:
  - reported duration against the observed first-to-terminal span (a length against a length). The signed result `reported_duration_minus_span` may be negative; a negative value is a valid discrepancy. Without a valid span (unavailable, or a negative observed difference) the comparison states that no valid observed span exists;
  - a reported end, where one exists, against the terminal presentation (a position against a position). Current observations hold no reported end (a `start_time` plus `duration` would be computed, not reported), so this comparison is not produced until such an observation exists.

  A reported duration is never compared directly with a terminal position. Neither comparison, agreeing or not, establishes coverage.
- **Tags.** `DURATION` tags are evidence only.
- **Tool version.** Extents carry the observing tool version as provenance; equality across versions is not assumed.
- **Coverage.** Coverage is never inferred from a terminal position, from the observed span, from a duration comparison or from counts. An inferred terminal position establishes neither coverage nor render eligibility.
- **Combining streams.** No policy here combines several streams' bounds into source bounds. That policy belongs to slice C, which knows which streams a render uses.
- **Slice C (issue #44; owner decision, implemented by issue #44).** Each keep must lie within the anchor's uninterrupted video prefix. For each audio stream, it must also satisfy both end safeguards: the requested source samples exist, and the keep end is at or before the inferred terminal presentation. A keep that starts before an audio stream's first presentation is realized with leading silence of exactly `max(0, min(keep_end, first) − keep_start)`. Nothing is realized as silence inside or after an audio stream's presentation. None of these conditions establishes coverage.

### 3.4 Frame rates and frame references

- `FrameRate`: a positive exact rational such as `30/1` or `30000/1001`. "29.97" is not 30000/1001: `2997/100` differs from it by `3/100100`. A nominal rate from metadata is evidence about a stream, not a guarantee of constant frame rate.
- `FrameRef`: a stream identity (5.1) plus a **presentation-order frame index**. An index is not a timestamp. It identifies which frame; turning it into a time needs a frame grid (3.5) or a frame timestamp table.
- A frame timestamp table lists each actual frame's presentation timestamp. It is the general mechanism and works for variable frame rate. Before it can establish which frame occupies a given time, it needs each frame's duration or a terminal end time, and a policy for duplicate or missing timestamps. Building one is a separate slice and out of scope here.

### 3.5 Frame grids and eligibility

- `FrameGrid(origin, rate)` maps index `n` to time `origin + n/rate`. Grid cell `n` is the half-open interval `[origin + n/rate, origin + (n+1)/rate)`.
- A grid cell is mathematical. It shows where a frame **would** be on an ideal constant-rate stream, not that a frame is actually present there. Only evidence (a verified constant frame rate, or a frame timestamp table) connects cells to real frames.
- A grid is one mapping mechanism, valid only for a stream whose constant frame rate has been verified or explicitly asserted. It is not a universal representation.
- Ownership (resolves O1 in direction; the details need approval):
  - Grid arithmetic is pure and lives with temporal.
  - Evidence that a grid applies to a stream comes from media inspection or a frame timestamp provider.
  - Whether a plan is renderable on a given grid is **renderer eligibility**, decided at render time against the probed stream. It is not edit-intent validation.
  - Slice C (issue #44; owner decision, implemented by issue #44) decides renderer eligibility from decoded observations and the PO-3 grid assessment of the anchor.
    - Every keep boundary must be an exact grid point. Acceptance depends on the plan's actual boundaries; there is no supported-rate list.
    - Frames must lie inside an uninterrupted prefix: either no departures, or a single skip at the last frame. Other patterns are rejected; frame timestamp tables stay out of scope.
    - Selected frames are realized on the exact output grid, frame `i` at `i/r`, with no frame duplicated or dropped.

### 3.6 Conversion rules

| Conversion | Exact? | Rule |
|---|---|---|
| Frame index to time (on a grid) | Always | `origin + n/rate` |
| Integer milliseconds to time | Always | `ms/1000` |
| Time to grid cell containing it | Always defined | `floor((t - origin) * rate)` |
| Time to frame boundary | Only if `(t - origin) * rate` is an integer | Otherwise a named policy is required |
| Time range to frame range | Only if both ends are boundaries | Policies below |
| Time to milliseconds | Only if `t * 1000` is an integer | Otherwise a named policy is required |
| Time to audio sample position | Only if `(t - stream origin) * sample_rate` is an integer | Measured from the audio stream's own origin, not the video's |

Range-to-frame policies:
- **exact**: reject unless both ends are boundaries. This is the default and matches current behavior.
- **inward**: whole cells inside the range only (`ceil` start, `floor` end).
- **outward**: every cell the range touches (`floor` start, `ceil` end).
- **nearest**: needs an explicit tie rule, so it is not proposed as a default.

Results that are not a valid range are explicit outcomes, never a malformed or empty range:
- **No eligible frames**: inward quantization can give zero or negative width (for example `[10 ms, 20 ms)` at 30 fps lies inside cell 0).
- **Out of bounds**: an index before the origin, or a range beyond the stream's known end. Streams are finite, and their bounds come from evidence.

Ownership of conversions:
- The temporal contract provides the functions.
- The boundary that performs a conversion chooses its policy and records it with the result. An edit-time conversion is recorded by the edit. A render-time conversion is recorded by the render. A record never claims a conversion that boundary did not perform.
- A lossy conversion reports what it lost: the requested range, the resulting range and the exact residuals at each end.

### 3.7 Timeline mappings, quantization and render realization

These are three distinct contracts. One generic mapping type does not carry all three.

| Contract | Answers | Example | Status |
|---|---|---|---|
| Timeline mapping | Where does a time in one domain appear in another? | Source 50 s appears at edited 16 s | Proposed (translation only) |
| Quantization | Which representable boundary did a requested boundary become? | A cut requested at 33 ms becomes `1/30` s at 30 fps | Proposed as conversion results (3.6) |
| Render realization | Which source frames and audio samples actually appear in the output? | Output frame 42 came from source frame 342 | Deferred; recorded at the render boundary |

**Timeline mapping** (the initial model for edits, sessions and published trims):
- `TimeRange`: a half-open, non-empty range in one domain. Removed or unmapped material is represented by the **absence** of a mapping segment, never by an empty range.
- A mapping from domain A to domain B is an ordered list of **segments**. Each segment has an identity (its occurrence), an A range and a B start, and translates by a constant offset, preserving duration. Translation cannot describe rate change, frame duplication or dropping, composition, or per-stream realization; those are outside this contract.
- **Cardinality is explicit in both directions.** A lookup returns zero, one or many results. Each result names the segment it came from, and results come in a deterministic order: segment order, then domain position. Nothing selects "the first match".
  - Zero results: the point is in removed or unplaced material ("unmapped"), never snapped to the nearest mapped point.
  - Many results forward: the same source interval is used twice in an edit (4.4).
  - Many results in reverse: two sources overlap in a session (4.5).
- At a cut, the half-open convention applies: an edited point on a cut belongs to the segment that **starts** there.
- Mapping a range can return several fragments, each tagged with its segment, plus the parts with no image.
- Composition (sample → source → session → edited → output → published) composes segment lists. Composing partial or many-valued relations gives a partial or many-valued relation, with segment provenance kept from each step.
- Domains need not share an origin, and no mapping is assumed to exist until a producer creates one.
- Producers:

| Mapping | Produced by | Status |
|---|---|---|
| Sample → source | Extraction provenance | Proposed |
| Source → session | Session placement | Deferred with sessions |
| Session → edited | An edit made against a session | Deferred with sessions |
| Source → edited | A single-source edit plan (the v1 case) | Implemented read-only (S5d, issue #24; `ARCHITECTURE.md`) |
| Edited → output | A translation **only** where the render configuration justifies it (for example the current renderer, within its quantization); otherwise "not known" | Deferred |
| Output → published | Publication evidence supplied by the user, for example a platform trim list | Proposed |

- A mapping is exact arithmetic. It does not make an observation more accurate. A recognizer segment mapped through any number of exact mappings is still the recognizer's estimate.
- Implementation status (S5d, issue #24): translation mappings, operation-local domain keys, the source → edited adapter for edit plan v1 and read-only transcript projection are implemented as described in `ARCHITECTURE.md` (`temporal.py`, `mapping.py`, `editing.py`, `transcription.py`, `projection.py`). The owner approved its binding policy (P1–P3) and fresh operation-local domain keys for every plan adaptation on PR #25 at `0bd0522` ([owner approval](https://github.com/HCAToolkit/calculogic-medialab/pull/25#issuecomment-7693648536)). That approval authorizes read-only historical projection only, not automatic rebinding, content identity verification, extraction provenance or render eligibility. Composition, the other producers, sessions, rate scaling and serialization are not implemented. Domain keys are operation-local, not revision-backed: they establish no persistent revision identity, and U4 stays open.

## 4. Worked synthetic examples

### 4.1 One frame boundary at 30 fps

- Frame 1 begins at `1/30` s = `100/3` ms = 33.333… ms. Neither 33 ms nor 34 ms is that boundary:
  - 33 ms lies in cell 0 (`floor(0.99) = 0`);
  - 34 ms lies in cell 1 (`floor(1.02) = 1`).
- Integer milliseconds hit a 30 fps boundary only every 3 frames (100 ms). That is why edit plan v1 needs the 100 ms grid.
- The range `[33 ms, 67 ms)` under each policy:
  - exact: rejected;
  - inward: cells `[1, 2)`, one frame;
  - outward: cells `[0, 3)`, three frames.

  Inward on `[10 ms, 20 ms)` gives no eligible frames.
- A frame reference (stream, index 1) identifies the frame exactly, with no rounding question. Its exact presentation time depends on the grid or frame timestamp table that applies to the stream: here `1/30` s, only if a 30 fps grid applies.

### 4.2 Fractional rate, 30000/1001

- Frame `n` begins at `n * 1001/30000` s. Frame 1 begins at `1001/30` ms = 33.3666… ms.
- Integer milliseconds hit a boundary only every 30 frames (1001 ms). One hour holds `108000000/1001` ≈ 107892.11 frames, which is not a whole number.
- The range `[1 s, 2 s)` is `[29.97…, 59.94…)` in cells:
  - exact: rejected;
  - inward: cells `[30, 59)`, 29 frames = `29029/30000` s ≈ 0.96763 s;
  - outward: cells `[29, 60)`, 31 frames = `31031/30000` s ≈ 1.03437 s.

  Neither policy result lasts 1 s. The boundary that performed the quantization must record which policy it used.
- At 48 kHz, one frame lasts `8008/5` = 1601.6 audio samples. A video cut on a frame boundary falls between audio samples, so the audio cut needs its own sample policy, measured from the audio stream's origin. At 30 fps, one frame is exactly 1600 samples and 100 ms is 4800, so v1 cut boundaries are exact for both.
- Encoder framing is a separate concern again:
  - AAC codes 1024-sample blocks (`64/3` ms at 48 kHz) and adds priming and padding.
  - The container can trim priming and padding from the presented duration.
  - Codec block size, priming, padding and presented container duration therefore stay distinct. None of them is edit intent, and none of them automatically determines the presented duration.

### 4.3 A transcript sample that begins 30 seconds into a source

- The sample is cut from source time 30 s and resampled to 16 kHz (30 s = 480000 samples, exact).
- A recognizer segment at sample `[0 ms, 7000 ms)` maps to source `[30000 ms, 37000 ms)`. That is the current v1 transcript behavior.
- What is exact and what is not:
  - **Exact:** the offset arithmetic.
  - **Assumed:** that the cut really began at source 30 s. This depends on the extraction tool and its seek behavior; the future sample → source mapping should come from recorded extraction provenance, not a typed-in number.
  - **Estimated:** the segment boundaries themselves. A recognizer can also chunk its input (for example into about 30-second windows), which produces segment boundaries tied to the provider's chunking rather than to anything in the source.

### 4.4 Discontinuous keep ranges on a contiguous edited timeline

This uses the keep ranges from the README quick start.

| Segment | Source range | Edited range | Mapping |
|---|---|---|---|
| k1 | `[30 s, 46 s)` | `[0 s, 16 s)` | `e = s − 30` |
| k2 | `[50 s, 52 s)` | `[16 s, 18 s)` | `e = s − 34` |
| k3 | `[56 s, 90 s)` | `[18 s, 52 s)` | `e = s − 38` |

- Forward lookup of source 47 s returns **zero results**: it is removed material.
- Edited 16 s maps to source 50 s (segment k2), not 46 s, because of the half-open convention.
- A transcript segment at source `[44 s, 51 s)` maps to two fragments:
  - `[44 s, 46 s)` → edited `[14 s, 16 s)` (k1);
  - `[50 s, 51 s)` → edited `[16 s, 17 s)` (k2).

  The middle `[46 s, 50 s)` is reported as unmapped. Words spoken there have no edited position. The mapping must not stretch or merge the fragments to hide this.

**Reused source material.** This is a separate hypothetical edit. Edit plan v1 forbids it, because its ranges must be ordered and non-overlapping.

| Segment | Source range | Edited range |
|---|---|---|
| r1 | `[10 s, 15 s)` | `[0 s, 5 s)` |
| r2 | `[10 s, 15 s)` | `[8 s, 13 s)` |

- Forward lookup of source 12 s returns **two results**, edited 2 s (r1) and edited 10 s (r2), in segment order.
- Each edited point maps back to exactly one source point.
- A transcript segment in `[10 s, 15 s)` appears twice in the edited timeline, once per occurrence.

### 4.5 Several recordings in one session

- Recording A (1800 s) and recording B (1200 s) are split files from one session. Each has its own source time starting at 0.
- Session placement is evidence, not arithmetic. A user assertion, recorder metadata or audio alignment might say that B starts at session 1805 s. Then:
  - A `[0 s, 1800 s)` → session `[0 s, 1800 s)`;
  - B `[0 s, 1200 s)` → session `[1805 s, 3005 s)`;
  - session `[1800 s, 1805 s)` has **no source** (zero results).
- A separate camera recording C placed at session 600 s overlaps A. A session time after 600 s returns **two source results**, one in A and one in C, each tagged with its placement segment.
- Who supplies placement evidence, and how certain it is, is undecided (U7). This slice does not decide placement, only that a placement is a recorded mapping with recorded evidence.

### 4.6 A published timeline with a platform-side trim

- The output is 52 s long. This hypothetical case **assumes** that edited → output is the identity (a translation by 0). The current structural verifier checks stream types, frame count and duration only; it does not establish that mapping in general.
- A platform trim removes output `[10 s, 15 s)`, so the published media is 47 s long:
  - output `[0 s, 10 s)` → published `[0 s, 10 s)` (p1);
  - output `[15 s, 52 s)` → published `[10 s, 47 s)` (p2);
  - output 12 s has zero results in the published timeline.
- Composed with 4.4:

| Source | Edited and output | Published |
|---|---|---|
| 31 s | 1 s | 1 s |
| 41 s | 11 s | none (removed by the platform) |
| 56 s | 18 s | 13 s |
| 47 s | none | none |

- Published 20 s maps back to output and edited 25 s (p2), and then to source 63 s (k3).
- A transcript segment at source `[44 s, 46 s)` is edited and output `[14 s, 16 s)`. After the trim:
  - its surviving part, source `[45 s, 46 s)` (edited and output `[15 s, 16 s)`), is published `[10 s, 11 s)`;
  - source `[44 s, 45 s)` has no published position.

### 4.7 Removed intervals

- In every example above, removed material is represented by the **absence** of a mapping segment.
- A forward lookup of removed material returns zero results, and a range lookup reports the removed part separately.
- Nothing is mapped to the nearest surviving point, because that would silently attach an observation or decision to the wrong content.

## 5. Proposed media identity contracts

### 5.1 Concepts

| Concept | Responsibility | Notes |
|---|---|---|
| Asset identity | Which logical recording is meant | A project-level identity. "The same recording" is a user decision, informed by evidence. Not a path and not a hash. |
| Revision identity | Which particular revision of that asset | Stable once assigned. Time domains, stream identities and provenance refer to it, never to a mutable stat tuple or a hash. |
| Revision evidence | How a revision can be checked | Typed evidence attached to a revision identity. Evidence can be added or strengthened without changing the revision identity. Size plus `mtime_ns` is **weak** evidence: a change detector, not content identity, and no guarantee of immutability. Stronger evidence (a partial or full hash) is optional, and its need is unproven. |
| Asset locator | Where a revision can be read on this machine now | Machine-local and never committed. A revision can have several locators (copies, hard links), or none while offline. |
| Stream identity | Which stream within one revision | A revision identity plus a stream key. The FFprobe `index` is provider evidence for the key, valid for that container revision; a remux can renumber streams. |
| Stream role | What the stream represents (microphone, desktop audio, game, camera) | An explicit assignment with provenance: by the user, or by a provider that records its evidence (for example a recorder's track names). Never inferred from stream order alone. |
| Provenance | How an observation or derived artifact relates to its inputs | Inputs (revision identities, stream identities, derived artifacts), producer (provider, version, parameters), time domain, and creation time. |

**Evidence outcomes.** Checking a locator against a revision's evidence has four distinct outcomes. None of them is proof by itself:
- **Unavailable:** the locator cannot be read.
- **Mismatch:** the evidence differs. The content may have changed, or only metadata may have changed.
- **Insufficient:** the evidence is too weak or absent to decide.
- **Match:** the evidence agrees. A weak match is not proof of identical content.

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
  - a source time domain key is built from a revision identity, so temporal treats domain keys as opaque, comparable values.

  This avoids a cycle between the two boundaries.

### 5.3 Expected behavior by scenario

| Scenario | Evidence outcome | Expected conceptual behavior |
|---|---|---|
| Moved or renamed | Old locator unavailable; a file elsewhere matches | Rebinding the revision to the new locator needs explicit confirmation. Never rebind silently. |
| Copied | Two locators, both match | Two locators with matching evidence. That is not necessarily matching content (weak evidence cannot establish it), and nothing is bound automatically. Whether they are one asset with two locators or two assets is a project decision. |
| Hard-linked | Two paths, one underlying file | They share one underlying file, so editing through either changes both. That does not by itself establish project-level logical identity; associations stay user-confirmed. |
| Replaced at the same path | Mismatch | Treated as a possible new revision. Artifacts that reference the old revision are flagged, never migrated automatically. |
| Modified in place | Mismatch | Same as replaced. |
| Content changed, size and mtime preserved | Weak match | **Not detectable with weak evidence.** This is a documented limit, not a guarantee. |
| Metadata touched, content unchanged | Mismatch | A conservative false positive. It is resolved by confirmation or stronger evidence, not assumed to be a content change. |
| Copied to a coarser-timestamp filesystem | Mismatch (mtime rounded) | Same as metadata touched. |
| Remuxed (same essence, new container) | A different file | A different container representation and a separate revision candidate. Linking it to the same logical asset needs confirmation. Stream keys may change, so roles are re-bound with evidence. |
| Locator unavailable (offline or unplugged drive) | Unavailable | Unavailable, not deleted. Dependent artifacts are kept. |
| Evidence never recorded (for example a v1 transcript) | Insufficient | The binding stays unverified. It is never upgraded by assumption. |
| Several streams of the same type | Distinct stream keys | Each stream is referenced by key. Roles are separate assignments. Today's renderer keeps order but knows no roles (`ARCHITECTURE.md`). |

### 5.4 Deliberately undecided

- **Asset and revision identifier scheme (U4):** a random ID, a project-scoped name or a derived value.
- **Mandatory full-file hashing (U5):** for multi-gigabyte recordings, its cost needs measurement before it becomes a requirement. Required evidence should match what an operation needs.
- **A persistent registry or project store (U6),** and where it lives (it is machine-local data, so outside the repository).

Each needs a demonstrated requirement and a tradeoff evaluation in its own slice. The semantic distinctions in 5.1 do not depend on any of them.

## 6. Compatibility

- **Edit plan v1 stays valid and unchanged.** In the terms above, its meaning is:
  - the source is the revision at `source`, with weak revision evidence `size_bytes` and `mtime_ns` and no separate revision identity;
  - the origin is whatever zero the source reports, subject to the zero-start eligibility check and its limits (1.3);
  - times are exact integer milliseconds.

  The 100 ms grid is a **restriction of the serialized v1 contract** and stays part of v1, so every v1 plan remains loadable. A future plan version would hold exact source times with their domain and identity references, and the frame-grid check would move to renderer eligibility against the probed stream. Edit-time conversions are recorded by the edit; render-time quantization and realization are recorded at the render boundary (3.6, 3.7).
- **Transcript v1 stays valid and unchanged.** Its source binding has no revision evidence, so binding a v1 transcript to an asset is **unverified**. Reading a v1 transcript never fabricates provenance it did not record. A future version would add a revision reference, revision evidence and extraction provenance (the sample → source mapping).
  - Transcript v2 (S5c, issue #20) adds only the revision evidence, as weak evidence observed at import, inside a source binding. It has no revision reference, because the identifier scheme (U4) is undecided. Extraction provenance stays the asserted `sample_offset_ms`, as in v1. Import writes v2; v1 documents remain readable (`ARCHITECTURE.md`, `transcription.py`).
- **Where each current restriction belongs:**

| Restriction | Belongs to |
|---|---|
| Integer milliseconds, 100 ms grid | Edit plan v1 serialized contract (kept for v1) |
| Ordered, non-overlapping keep ranges (no reuse) | Edit plan v1 serialized contract |
| Nominal 30 fps, zero start, one video stream, explicit durations | Renderer eligibility |
| One source per plan | Bootstrap scope; future session mapping |
| Segment granularity, millisecond sample times | The Whisper NDJSON provider |
| `provider: "ffmpeg_whisper"` | Provider provenance, not semantic identity |

- **Migration:** none in this slice. Later versions should read old versions, write only the new version, and convert only through an explicit command that reports what it could not carry over. Nothing is ever rewritten silently.

## 7. Recommended future ownership and extraction boundaries

These are recommendations for later slices. No module is created now.

- **Temporal values:** media time, duration, frame rate, frame grid, time range, domain key, translation mapping with segment identity, and conversion with named policies and explicit outcomes. Pure, no I/O.
- **Media identity values:** asset identity, revision identity, revision evidence and evidence outcomes, locator, stream identity, stream role, provenance. Pure, no I/O. Evidence collection (stat, probing) stays in media inspection.
- **Providers:** media inspection (FFprobe), recognizers (Whisper), and later silence detection, voice activity detection, alignment and frame timestamp tables. They parse provider output into observations that reference the two value boundaries above.
- **Consumers:** editing (intent and edit-time conversions), sessions (placement), rendering (eligibility, quantization and render realization records), and publication records (published mapping).

## 8. Unresolved decisions

The owner approved the reviewer's recommendations from the PR #12 review, as documented at `6f8f5dd` ([PR #12, owner approval](https://github.com/HCAToolkit/calculogic-medialab/pull/12#issuecomment-7675918493)).
- Approving a recommendation to defer a decision does not resolve that decision. Each deferred decision below stays open until a slice of its own resolves it with its own review and approval.
- Recommendations that set a direction guide the slices that implement them. For example, U3's exact-or-fail default is used by S5a, and U11 was addressed by issue #14.

| ID | Decision | Reviewer recommendation |
|---|---|---|
| U1 | How exact rationals are serialized | Defer the wire format until the first new schema needs it |
| U2 | Source time origin convention | Keep open; preserve raw timestamps and explicit origin mappings; let S6 supply evidence (S6 evidence: [MEDIA_TIMELINE_EVIDENCE.md](MEDIA_TIMELINE_EVIDENCE.md), issue #27). **Decided by the owner in slice B1 (issue #39):** anchor-stream origin with explicit outcomes (3.3.1); implemented by slice B2 (issue #42) |
| U3 | Default range-to-frame policy | Exact-or-fail by default; explicit, consumer-owned quantization when needed |
| U4 | Asset and revision identifier scheme | Defer implementation; establish the semantics now (5.1) |
| U5 | When stronger revision evidence is required | Evidence appropriate to each operation; measure hashing cost later |
| U6 | Persistent project store | Defer until persistent projects are needed |
| U7 | Session placement evidence and its certainty | State evidence requirements; do not implement placement yet |
| U8 | How stream roles are assigned | Explicit assignments with provenance; never from stream order alone |
| U9 | Rational speed scaling in mappings | Defer |
| U10 | Zero-length recognizer segments | Distinguish instantaneous observations from non-empty ranges in future contracts (v1 rejects `start == end`) |
| U11 | Directory acceptance in `import-transcript` | Fix soon in a small separate PR that reuses `resolve_source_file`, with a focused regression test |

## 9. Proposed follow-up slices

Each needs its own issue, review and owner approval. The order follows the review's recommendation.

1. **Transcript source validation fix (U11).** Reuse `media.resolve_source_file`, with a regression test. Independent of the identity design.
2. **S5a — temporal value types (issue #16).** Exact media time, frame rate, frame grid, conversion functions with named policies and explicit outcomes, and tests from section 4. Pure code; no schema or CLI change.
3. **S5b — renderer eligibility on the probed grid (O1; issue #18).** Only if it establishes a real, reusable eligibility seam: the renderer checks plan ranges against the source's grid at compile time, keeping v1 behavior. No new plan version and no expansion of accepted frame rates.
4. **S5c — shared identity for transcripts (O3; issue #20).** Revision identity and evidence values and a transcript version that records them, without being forced to introduce a persistent registry or identifier scheme that no binding requires. Reads v1 without fabricating provenance.
5. **S5d — read-only v1 projection (issue #24).** A source → edited mapping derived from a v1 plan; projecting transcript segments onto the edited timeline, with explicit unmapped results and the binding limits stated. Needs no new identity storage.

**Separately scoped:** S6 (OBS/MKV investigation) can proceed independently and supplies evidence for U2. Slice B1 (issue #39) records the owner's U2 decision and the extent vocabulary (3.3.1, 3.3.2); B2 implements the derivation and C owns render eligibility and realization, each separately authorized. Later work: a plan version with exact times, session placement, frame timestamp tables, render realization records, and published-trim records.
