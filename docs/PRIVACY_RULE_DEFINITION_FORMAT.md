# Privacy rule definition format, revision 1

Status: the contract for the local privacy check of issue #40 (owner decisions P-D1 to P-D7, clarifications P-C1 to P-C3). It is written for extraction: nothing in it depends on Media Lab. Media Lab is its first consumer and owns its own definitions.

## 1. Parts and ownership

| Part | Owns | Knows report formats? |
|---|---|---|
| This format | The shape of a rule definition, the checks it drives, the findings and the summary | No |
| The engine | Bounded reading and parsing, definition loading, structure and category checks, the privacy scan, sanitization, the summary | No |
| A consumer | Its definitions (data files), the trusted location they are read from, and the command that runs the engine with that location | Yes |

Boundary rules:
- The engine imports nothing from any consumer and nothing from report capture. It uses only the language's standard library and never the network.
- A definition is data. The engine and a consumer meet only through this format, the findings and the summary.
- **Trusted definitions only.** The engine reads definitions only from the location its consumer gives it. A definition embedded in, or named by, the report being checked is never read or used.
- **Fail closed.** A clean result needs all of the following: every trusted definition is valid; the report was read and parsed within limits; it matches exactly one definition; and no finding remains. Anything else is not clean.

The first implementation is in Media Lab (`calculogic_medialab/privacy_engine/`, Python standard library only). The engine and this format move to their own repository, with their history, when a second consumer needs them (P-D6 defers the shared runtime until then).

## 2. Definition files

A definition is one UTF-8 JSON file, `*.json`, in the consumer's trusted directory. The engine loads every such file in that directory, in file-name order. If any file is not a valid definition, if there is none, or if two share a `name`, the check stops with a `definition_invalid` finding and is not clean, whatever the report contains. This holds for every kind of malformed content, including a value of an unexpected type anywhere in a definition and a pattern the regular expression engine cannot compile (for example a repetition count too large for it): no exception or its message reaches the output.

Definitions are read with the same bounded parser as reports (section 4), under fixed engine limits: at most 1 MiB, nesting depth 32, 20,000 values, strings of 4,096 characters, integers of 20 digits.

Every key below is required unless marked optional. A key that is not listed makes the definition invalid.

| Key | Value |
|---|---|
| `format` | The text `calculogic-privacy-rule-definition` |
| `format_revision` | The integer `1` |
| `name` | The definition's name: `[a-z0-9][a-z0-9-]{0,63}`. It is shown in the summary |
| `recognition` | An object of 1 to 8 top-level report keys, each with the exact text or integer value the report must carry there (section 5) |
| `limits` | The report limits (section 4) |
| `categories` | An object of named value categories (section 6) |
| `types` | An object of named, reusable schemas (section 7); may be empty |
| `root` | The schema of the whole report; it must be an object schema |
| `sanitized` | Optional. The sanitized representation (section 11). Without it, sanitization is refused |

Names of categories and types match `[a-z][a-z0-9_]{0,63}`.

## 3. Terms

- **Location**: a safe reference to a place in a report (section 9).
- **Finding**: a kind, from a fixed list, and a location (section 10). A finding never carries report text into ordinary output.
- **Free text**: a string whose matched category allows free text. Only free text, and text that fails its category, is scanned for path-like content.

## 4. Reading, parsing and limits (P-C1)

`limits` holds five integers. A definition cannot raise any of them above the engine maximum:

| Key | Meaning | Engine maximum |
|---|---|---|
| `max_bytes` | File size | 67,108,864 |
| `max_depth` | Nesting depth; the root value is depth 1 | 64 |
| `max_items` | Values in the whole report, containers included | 5,000,000 |
| `max_string_length` | Characters in any string, keys included | 1,048,576 |
| `max_integer_digits` | Digits in an integer literal, sign excluded | 100 |

Each must be at least 1.

- **Bounded read.** The engine reads at most the largest `max_bytes` of the trusted definitions, plus one byte. A file larger than that is rejected without being read whole; a size check before reading is not relied on. The file is read without a buffering layer, so no more than the limit plus one byte is read from the file itself, not only requested from it (PR #46 review P-I5).
- **One read.** The report's bytes are read once. The digest, the parsing and every check use those bytes (P-C3).
- **Text.** The bytes must be strict UTF-8 without a byte order mark.
- **Parsing** follows JSON (RFC 8259), with these rejections, each a finding:
  - a key repeated in one object (`duplicate_key`);
  - `NaN`, `Infinity` or `-Infinity`, and any number literal whose value is not finite, such as `1e999` (`non_finite_number`);
  - an integer literal longer than `max_integer_digits`, or any other number literal longer than 64 characters (`number_too_long`);
  - nesting too deep for the parser itself (`depth_limit`).
- **Numbers.** Every number keeps its exact literal text, as written in the report. Checks use its value; a sanitized copy repeats the text unchanged (section 11), so a decimal such as `0.123456789012345678901` is never rounded and `-0` or `1E5` is never rewritten (P-I4).
- **Structural bounds.** Depth, value count and string lengths are checked after parsing, in a bounded walk that stops at the first violation (`depth_limit`, `item_limit`, `string_limit`). The bounded read is what limits parsing cost.
- Parsing uses the most permissive limits among the trusted definitions. After recognition, the size and structural bounds are checked again under the recognized definition's own `limits`.

## 5. Recognition

The report's root must be an object. For each trusted definition, every key in its `recognition` must be present at the report's top level with exactly that value and JSON type (an integer is never matched by `true` or `1.0`).

- Exactly one definition matches: the report is recognized under it.
- No definition matches: `not_recognized`; no further checks run and the result is not clean.
- More than one matches: `definitions_ambiguous`; the result is not clean.

## 6. Categories

A category is one of two forms:

- **Pattern**: `{"pattern": P, "max_length": N, "free_text": B}`.
  - The whole string must match `P`, and it must be at most `N` characters long (checked before matching). `N` is at least 1 and at most 4,096.
  - `P` is a regular expression in the common subset of Python and ECMAScript syntax: literals, escapes, character classes, groups `(...)`, alternation and the quantifiers `?`, `*`, `+`, `{m}`, `{m,n}`. It is at most 512 characters, and must not use `(?`, backreferences or flags. Patterns are trusted consumer data; keeping them free of nested unbounded quantifiers is a review obligation.
  - `free_text` is `true` when a matching value can hold arbitrary text, so it is scanned for path-like content.
- **Enumeration**: `{"values": [...]}`, 1 to 1,024 distinct strings of 1 to 256 characters. A value must be one of them exactly. An enumeration is never free text. A single value is a fixed text.

## 7. Schemas

A schema is an object with a `type`, or a reference `{"ref": name}` to an entry of `types`. Unknown keys make the definition invalid.

| `type` | Accepts | Further keys |
|---|---|---|
| `null` | `null` | |
| `boolean` | `true`, `false` | |
| `integer` | An integer literal | `minimum`, `maximum` (optional integers) |
| `number` | Any finite number literal | |
| `string` | A string in `category` | `category` (required); `replace_with` (optional, section 11) |
| `object` | An object with exactly the declared keys | `properties` (name to schema, required); `optional` (names that may be absent); `omit_when_sanitizing` (optional names, section 11) |
| `map` | An object whose keys are data, all in `keys`, each value matching `values` | `keys` (a category name, required); `values` (schema, required); `max_entries` (optional) |
| `array` | An array whose elements match `items` | `items` (schema, required); `max_items` (optional) |
| `one_of` | A value matching one of `options` | `options` (2 to 16 schemas, required) |

Rules:
- Every reference must name an entry of `types`, and every category name an entry of `categories`.
- A chain of references that leads back to itself without passing through an `object`, `map` or `array` makes the definition invalid. Recursion through containers is allowed; the report's depth limit bounds it.
- `one_of` options are tried in order. The first option the value matches with no structure finding is chosen, and the value's checks continue under it. If none matches, the value gets one `no_permitted_form` finding and its contents are treated as unvalidated (section 8).
- `minimum` is not greater than `maximum`. Every name in `optional` and `omit_when_sanitizing` is a declared property, and every name in `omit_when_sanitizing` is also in `optional`.

## 8. Checks

**Structure** (against the recognized definition):
- `undeclared_key`: a key that an object schema does not declare.
- `missing_key`: a declared, non-optional key that is absent.
- `wrong_type`: a value of another JSON type than its schema's.
- `out_of_category`: a string, or a map key, that is not in its category.
- `out_of_range`: an integer outside `minimum` or `maximum`, or an array or map longer than its `max_items` or `max_entries`.
- `no_permitted_form`: a value that matches none of a `one_of`'s options.

**Privacy scan** (engine rules, the same for every definition):
- **Path-like text** (`path_like_text`) is looked for in free text, in text that failed its category or its `one_of`, in map keys that failed their category, and in undeclared keys and everything beneath them. Text that matched a category that is not free text is not scanned, so an exact fraction such as `47296/3` is never a finding. Revision 1 detects:
  - a backslash;
  - a drive prefix, such as `C:\` or `c:/`;
  - a URL scheme, such as `https://`, or `file:`;
  - a slash or `~/`, `./`, `../` at the start of the text or after a space, quote, `=`, `(`, `,`, `;` or `:`;
  - a slash next to a segment that contains a letter, such as `media/a` or `N/A`;
  - an environment reference, such as `%USERPROFILE%`, `$HOME` or `${HOME}`.
- **Local names** (`local_name`): names the owner supplies locally for this run are looked for in every string value and every key, declared or not. Matching is case-insensitive and Unicode-aware: names and text are both normalized with NFKC and case folding, then compared as substrings. A name must be at least 3 characters after normalization. Names are never written to any output, file or finding.

Unvalidated content (undeclared keys, values of the wrong type and values without a permitted form) gets the privacy scan only; its findings are reported at the location of the undeclared key or the value. A privacy finding is reported once per kind and location.

## 9. Locations

- The root is `$`. An array element is `[index]`, counted from 0.
- A declared property is `.name`, by the name the definition declares, unless that name holds a local name. It is then `<key #n>`, the n-th key of that object in document order, from 1 (P-I3). A missing required property has no place in the report: when its name holds a local name it is `<missing property #n>`, the n-th property the definition declares for that object, from 1, so the reference is fixed by the definition and discloses nothing (PR #46 re-review). The same rule decides every declared-name location, present or missing.
- A map key is shown as `.key` only if its category is an enumeration, the key is one of its values, and it holds no local name: then its text is fixed by the definition. A key matched by a pattern is report data, even when the pattern cannot hold a path, so it is always `<key #n>`, the n-th key of that map in document order, from 1 (P-I3).
- Every location beneath a withheld key is built on its `<key #n>` reference, never on the key's text.
- An undeclared key is `<undeclared key #n under LOCATION>`, the n-th undeclared key of that object, from 1. Its text is never shown; nothing beneath it gets a deeper location.
- Findings from parsing have the location `$`.

Example: `$.streams[1].decoded.<key #3>`.

## 10. Findings and summary

Each finding kind has one fixed explanation. Ordinary output names the kind, its explanation and the location. It never includes a report value, key text, file name, path, local name or exception message.

| Group | Kinds |
|---|---|
| Reading | `not_readable`, `file_too_large`, `not_utf8`, `invalid_json`, `duplicate_key`, `non_finite_number`, `number_too_long`, `depth_limit`, `item_limit`, `string_limit` |
| Definitions | `definition_invalid`, `definitions_ambiguous` |
| Recognition | `not_recognized` |
| Structure | `undeclared_key`, `missing_key`, `wrong_type`, `out_of_category`, `out_of_range`, `no_permitted_form` |
| Privacy | `path_like_text`, `local_name` |
| Engine | `check_failed` (an unexpected internal error; its message is not shown) |

The summary for a clean result is:

    Privacy check complete
     [ok] Recognized report and revision (definition <name>)
     [ok] Structure and permitted values checked
     [ok] No additional privacy findings (path-like text; <n> local names)
    No issues detected within the scope of this check.
    Report: sha256:<digest of the checked bytes>
    This result applies only to the file with this digest. If the file changes, check it again.
    Review this summary and confirm this is the report you intend to share.

The markers are ASCII (`[ok]`, `[!!]`, `[--]` for a step that did not run) so that every console can show them; this replaces the check marks of the issue's sample output, which a Windows PowerShell 5.1 console may not be able to encode. At most 50 findings are listed per group, followed by the number not listed. A result that is not clean says `Not clean: <n> findings need your decision.`, lists the findings by group and location, and never claims that anything is safe or private. A clean result never claims more than its scope.

## 11. Sanitized copies (P-R4, P-C2)

`sanitized` is `{"marker_key": K, "marker_value": V, "file_suffix": S}`:
- `K` must be declared by the root object schema as an optional property whose schema is a string in an enumeration with exactly the one value `V`.
- `S` is a file name ending such as `.sanitized.json`, 6 to 64 characters of `[A-Za-z0-9._-]`, starting with `.`. The destination's file name must end with it.

Authorized actions:
- `replace_with` on a string schema: the replacement text. It must be in the schema's category and must not itself be path-like.
- `omit_when_sanitizing` on an object schema: optional properties that may be removed.

Procedure:
1. The report must be recognized, within limits and under valid definitions. Otherwise sanitization is refused. A definition without `sanitized` refuses it.
2. Only privacy findings can be resolved. A string with a privacy finding is replaced if its chosen schema has `replace_with`; otherwise it is omitted if it is the direct value of a property in `omit_when_sanitizing`. Any other finding, including any structure finding, leaves the copy refused, and no file is written.
3. The copy gets the marker key with its value at the top level (added last, or kept in place if present) and is serialized as JSON with every non-ASCII character escaped, so the bytes are ASCII and therefore UTF-8: two-space indentation, keys in their original order, a final newline. Every number is written with its original literal text (section 4); only the authorized replacements and omissions, and the marker, differ from the original's values.
4. Those bytes are written to a new temporary file beside the destination, read back and checked again, from those exact bytes, against the same trusted definitions and local names.
5. Only a clean recheck lets the temporary file be linked to the destination name. An existing destination is never replaced. On any finding or error the temporary file is removed, and no file appears under the destination name.

The original report is never modified. The summary lists the changed locations and their action, and the digest of the published copy.

## 12. Revealing values (P-D5)

Values behind findings are shown only by an explicit local option. It runs only when both standard input and standard output are an interactive terminal; it first warns that terminal recording, scrollback and external capture (report capture included) can keep the revealed values, and it continues only after the owner types `reveal`. Its output is marked `NOT SHAREABLE`, goes to the terminal only, and is never written to a file. Revealed text is shown with non-printable and non-ASCII characters escaped.

## 13. The command

A consumer runs the engine's command with its trusted directory; no option names a definition. Media Lab's is:

    python -m calculogic_medialab.privacy_check REPORT [--name TEXT ...] [--names-file FILE] [--sanitized-copy DESTINATION] [--reveal]

- `--name` adds a local name; `--names-file` reads names from a UTF-8 file of at most 64 KiB, one per line, which keeps them out of shell history. A leading byte order mark is accepted and removed, as Windows PowerShell 5.1 writes one (P-I2); reports and definitions still must not start with one. A name that is too short or too long stops the command with a message that does not repeat it.
- `--sanitized-copy` runs section 11 and prints the original's summary, then what happened to the copy.
- `--reveal` runs section 12 after the summary.
- A usage error prints a fixed message and never repeats the arguments given, which can hold a name or a path (P-I3).
- Exit status: 0 for a clean result or a published copy, 1 for a result that is not clean or a copy not written, 2 for a usage or input error.

## 14. Not in revision 1

Consumer validators (P-D7) and their registration, plugins, rule inheritance, remote or report-supplied definitions, configurable path rules, key renaming during sanitization, and any network access.
