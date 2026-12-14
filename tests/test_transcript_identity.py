"""Transcript import and source identity (issue #20, S5c): docs/ARCHITECTURE.md (identity.py, transcription.py)
and docs/TEMPORAL_AND_MEDIA_IDENTITY.md section 5. Synthetic fixtures only."""
import copy
import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from calculogic_medialab.transcription import import_whisper_ndjson

LINES = [{'start': 0, 'end': 1500, 'text': 'synthetic one', 'language': 'en'},
         {'start': 2000, 'end': 2600, 'text': ' synthetic two'}]


class TranscriptImportCharacterizationTests(unittest.TestCase):
    """Import behavior that transcript v2 keeps: segment mapping, input handling and rejections."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.source = self.dir / 'source.mp4'
        self.source.write_bytes(b'synthetic media bytes')
        self.ndjson = self.dir / 'sample.whisper.ndjson'

    def write(self, text, encoding='utf-8'):
        self.ndjson.write_text(text, encoding=encoding)

    def test_segments_map_sample_time_to_source_time(self):
        # BOM and blank lines are accepted; language is optional.
        self.write('\n'.join(json.dumps(item) for item in LINES[:1]) + '\n\n' + json.dumps(LINES[1]) + '\n', 'utf-8-sig')
        result = import_whisper_ndjson(self.ndjson, self.source, 30000)
        self.assertEqual(result['segments'], [
            {'sample_start_ms': 0, 'sample_end_ms': 1500, 'source_start_ms': 30000, 'source_end_ms': 31500,
             'text': 'synthetic one', 'language': 'en'},
            {'sample_start_ms': 2000, 'sample_end_ms': 2600, 'source_start_ms': 32000, 'source_end_ms': 32600,
             'text': ' synthetic two', 'language': None}])
        for key, value in (('provider', 'ffmpeg_whisper'), ('timing_granularity', 'segment'), ('sample_offset_ms', 30000)):
            self.assertEqual(result[key], value)

    def test_rejections(self):
        line = json.dumps(LINES[0]) + '\n'
        cases = [
            (line, -1, self.source, ValueError, 'Expected nonnegative integer sample offset'),
            (line, True, self.source, ValueError, 'Expected nonnegative integer sample offset'),
            ('{"start": 1000, "end": 1000, "text": "a"}\n', 0, self.source, ValueError,
             'Expected a nonnegative, nonempty half-open range'),
            ('{"start": 0.5, "end": 1000, "text": "a"}\n', 0, self.source, ValueError, 'Range endpoints must be integer milliseconds'),
            ('{"start": 0, "end": 1000, "text": 5}\n', 0, self.source, ValueError, 'Expected text'),
            ('{"start": 0, "end": 1000}\n', 0, self.source, KeyError, "'text'"),
            (line, 0, self.dir, ValueError, None),                    # a directory is not a media file
            (line, 0, self.dir / 'missing.mp4', FileNotFoundError, None),
        ]
        for text, offset, source, error, message in cases:
            with self.subTest(text=text, offset=offset, source=source.name):
                self.write(text)
                with self.assertRaises(error) as caught:
                    import_whisper_ndjson(self.ndjson, source, offset)
                if message is not None:
                    self.assertEqual(str(caught.exception), message)

    def test_import_writes_transcript_v2_with_source_binding(self):
        # Replaces the v1 output characterization: import now writes v2 (docs/ARCHITECTURE.md, transcription.py).
        from calculogic_medialab.identity import FileLocator, SizeMtimeEvidence, SourceBinding
        self.write(json.dumps(LINES[0]) + '\n')
        result = import_whisper_ndjson(self.ndjson, self.source, 0)
        stat = self.source.stat()
        self.assertEqual(result['version'], 2)
        self.assertEqual(result['source'], {'locator': str(self.source.resolve()), 'evidence':
                                            {'kind': 'size_mtime', 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}})
        self.assertEqual(SourceBinding.from_dict(result['source']),
                         SourceBinding(FileLocator(str(self.source.resolve())), SizeMtimeEvidence(stat.st_size, stat.st_mtime_ns)))
        self.assertEqual(sorted(result), ['provider', 'sample_offset_ms', 'segments', 'source', 'timing_granularity', 'version'])


def evidence_of(path):
    from calculogic_medialab.identity import SizeMtimeEvidence
    stat = Path(path).stat()
    return SizeMtimeEvidence(stat.st_size, stat.st_mtime_ns)


class IdentityValueTests(unittest.TestCase):
    def setUp(self):
        from calculogic_medialab import identity
        self.id = identity
        self.locator = identity.FileLocator(str(Path(tempfile.gettempdir()).resolve() / 'synthetic.mp4'))

    def test_locator_is_an_absolute_path_string(self):
        self.assertEqual(self.locator.path, str(Path(tempfile.gettempdir()).resolve() / 'synthetic.mp4'))
        for bad in ('relative/source.mp4', '', Path(self.locator.path), None, b'/x'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.id.FileLocator(bad)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.locator.path = '/elsewhere'

    def test_size_mtime_evidence_is_validated_and_serialized(self):
        evidence = self.id.SizeMtimeEvidence(21, -5)  # mtime before 1970 is representable
        self.assertEqual(evidence.to_dict(), {'kind': 'size_mtime', 'size_bytes': 21, 'mtime_ns': -5})
        self.assertEqual(self.id.SizeMtimeEvidence.from_dict(evidence.to_dict()), evidence)
        self.assertEqual(self.id.SizeMtimeEvidence.STRENGTH, 'weak')
        for size, mtime in ((-1, 0), (True, 0), (1.0, 0), ('1', 0), (0, False), (0, 1.5), (0, None)):
            with self.subTest(size=size, mtime=mtime), self.assertRaises(ValueError):
                self.id.SizeMtimeEvidence(size, mtime)
        for data in ({'kind': 'sha256', 'size_bytes': 1, 'mtime_ns': 1}, {'size_bytes': 1, 'mtime_ns': 1},
                     {'kind': 'size_mtime', 'size_bytes': 1}, {'kind': 'size_mtime', 'size_bytes': 1, 'mtime_ns': 1, 'hash': 'x'},
                     {'kind': 'size_mtime', 'size_bytes': True, 'mtime_ns': 1}, [], None):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.id.SizeMtimeEvidence.from_dict(data)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            evidence.size_bytes = 0

    def test_evidence_outcomes_and_their_order(self):
        O, check = self.id.EvidenceOutcome, self.id.check_evidence
        recorded = self.id.SizeMtimeEvidence(21, 100)
        cases = [((None, None), O.INSUFFICIENT),                                     # nothing recorded, locator gone
                 ((None, recorded), O.INSUFFICIENT),                                 # nothing recorded, file present
                 ((recorded, None), O.UNAVAILABLE),
                 ((recorded, self.id.SizeMtimeEvidence(22, 100)), O.MISMATCH),
                 ((recorded, self.id.SizeMtimeEvidence(21, 101)), O.MISMATCH),       # metadata-only change still mismatches
                 ((recorded, self.id.SizeMtimeEvidence(21, 100)), O.MATCH)]
        for (rec, obs), outcome in cases:
            with self.subTest(recorded=rec, observed=obs):
                result = check(rec, obs)
                self.assertEqual((result.outcome, result.recorded, result.observed), (outcome, rec, obs))
        for rec, obs in (({'kind': 'size_mtime'}, None), (recorded, (21, 100)), ('weak', recorded)):
            with self.subTest(rec=rec, obs=obs), self.assertRaises(ValueError):
                check(rec, obs)

    def test_source_binding_has_no_revision_identity_and_round_trips(self):
        evidence = self.id.SizeMtimeEvidence(21, 100)
        binding = self.id.SourceBinding(self.locator, evidence)
        self.assertEqual([f.name for f in dataclasses.fields(binding)], ['locator', 'evidence'])
        data = binding.to_dict()
        self.assertEqual(data, {'locator': self.locator.path, 'evidence': evidence.to_dict()})
        self.assertEqual(self.id.SourceBinding.from_dict(json.loads(json.dumps(data))), binding)
        unverified = self.id.SourceBinding(self.locator)
        self.assertEqual(unverified.to_dict(), {'locator': self.locator.path, 'evidence': None})
        self.assertEqual(self.id.SourceBinding.from_dict(unverified.to_dict()), unverified)
        for bad in (dict(locator=self.locator.path, evidence=evidence), dict(locator=self.locator, evidence=evidence.to_dict())):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.id.SourceBinding(**bad)
        for data in ({'locator': 'relative', 'evidence': None}, {'locator': self.locator.path},
                     {'locator': self.locator.path, 'evidence': None, 'revision': 'r1'}, 'path'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.id.SourceBinding.from_dict(data)

    def test_evidence_check_validates_its_own_invariants(self):
        # PR #21 review, P2: a result built directly cannot disagree with check_evidence.
        O, Check, E = self.id.EvidenceOutcome, self.id.EvidenceCheck, self.id.SizeMtimeEvidence
        a, b = E(21, 100), E(22, 100)
        for outcome, recorded, observed in ((O.INSUFFICIENT, None, None), (O.INSUFFICIENT, None, a), (O.UNAVAILABLE, a, None),
                                            (O.MISMATCH, a, b), (O.MATCH, a, E(21, 100))):
            self.assertEqual(Check(outcome, recorded, observed), self.id.check_evidence(recorded, observed))
        for outcome, recorded, observed in ((O.MATCH, None, None), (O.MATCH, a, b), (O.MISMATCH, a, a), (O.UNAVAILABLE, None, None),
                                            (O.INSUFFICIENT, a, a), (O.MATCH, a, None), ('match', a, a),
                                            (O.MATCH, a.to_dict(), a.to_dict()), (O.UNAVAILABLE, a, (21, 100))):
            with self.subTest(outcome=outcome, recorded=recorded, observed=observed), self.assertRaises(ValueError):
                Check(outcome, recorded, observed)

    def test_shape_checks_raise_value_error_for_any_keys(self):
        for data in ({1: 'x', 'kind': 'size_mtime', 'size_bytes': 1}, {None: 1, 'locator': '/x'}):
            for reader in (self.id.SizeMtimeEvidence.from_dict, self.id.SourceBinding.from_dict):
                with self.subTest(data=data, reader=reader.__qualname__), self.assertRaises(ValueError):
                    reader(data)


class EvidenceCollectionTests(unittest.TestCase):
    def test_observe_file_evidence(self):
        from calculogic_medialab.identity import FileLocator
        from calculogic_medialab.media import observe_file_evidence
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            f = d / 'source.mp4'; f.write_bytes(b'synthetic')
            self.assertEqual(observe_file_evidence(FileLocator(str(f))), evidence_of(f))
            self.assertIsNone(observe_file_evidence(FileLocator(str(d / 'missing.mp4'))))
            self.assertIsNone(observe_file_evidence(FileLocator(str(d))))  # a directory is not a media file
            with self.assertRaises(ValueError):
                observe_file_evidence(str(f))  # a locator value, not a bare path

    def test_observe_regular_file_takes_evidence_from_a_regular_file_stat(self):
        from calculogic_medialab.media import observe_regular_file
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            f = d / 'source.mp4'; f.write_bytes(b'synthetic')
            self.assertEqual(observe_regular_file(f), evidence_of(f))
            with self.assertRaisesRegex(ValueError, 'Expected a media file, not a directory or special file'):
                observe_regular_file(d)
            with self.assertRaises(FileNotFoundError):
                observe_regular_file(d / 'missing.mp4')

    def test_observe_file_evidence_stats_the_locator_without_resolving_it(self):
        # PR #21 re-review: Path.resolve raises RuntimeError for a symbolic-link loop before Python 3.13.
        from calculogic_medialab.identity import FileLocator
        from calculogic_medialab.media import observe_file_evidence
        with tempfile.TemporaryDirectory() as d:
            f = Path(d).resolve() / 'source.mp4'; f.write_bytes(b'synthetic')
            with mock.patch('calculogic_medialab.media.resolve_source_file', side_effect=RuntimeError('resolved')):
                self.assertEqual(observe_file_evidence(FileLocator(str(f))), evidence_of(f))

    def test_symbolic_links_are_followed_and_a_loop_gives_no_evidence(self):
        from calculogic_medialab.identity import FileLocator
        from calculogic_medialab.media import observe_file_evidence
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            f = d / 'source.mp4'; f.write_bytes(b'synthetic')
            try:
                (d / 'link.mp4').symlink_to(f)
                (d / 'loop_a').symlink_to(d / 'loop_b')
                (d / 'loop_b').symlink_to(d / 'loop_a')
            except OSError as exc:  # for example Windows without the symbolic-link privilege
                self.skipTest(f'symbolic links unavailable: {exc}')
            self.assertEqual(observe_file_evidence(FileLocator(str(d / 'link.mp4'))), evidence_of(f))
            self.assertIsNone(observe_file_evidence(FileLocator(str(d / 'loop_a'))))

    def test_import_fails_if_the_source_changes_after_resolution(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            f = d / 'source.mp4'; f.write_bytes(b'synthetic')
            ndjson = d / 'sample.whisper.ndjson'; ndjson.write_text(json.dumps(LINES[0]) + '\n', encoding='utf-8')
            for changed, error in ((d / 'vanished.mp4', FileNotFoundError), (d, ValueError)):
                with self.subTest(changed=changed.name), \
                        mock.patch('calculogic_medialab.transcription.resolve_source_file', return_value=changed), \
                        self.assertRaises(error):
                    import_whisper_ndjson(ndjson, f, 0)


class TranscriptSourceBindingTests(unittest.TestCase):
    """Reading and checking v1 and v2 transcript source bindings; checks never rebind or rewrite."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()
        self.source = self.dir / 'source.mp4'
        self.source.write_bytes(b'synthetic media bytes')
        ndjson = self.dir / 'sample.whisper.ndjson'
        ndjson.write_text(json.dumps(LINES[0]) + '\n', encoding='utf-8')
        self.v2 = json.loads(json.dumps(import_whisper_ndjson(ndjson, self.source, 30000)))  # as written to disk
        self.v1 = {'version': 1, 'provider': 'ffmpeg_whisper', 'timing_granularity': 'segment',
                   'source': str(self.source), 'sample_offset_ms': 30000, 'segments': self.v2['segments']}

    def check(self, document):
        from calculogic_medialab.transcription import check_transcript_source
        before = copy.deepcopy(document)
        result = check_transcript_source(document)
        self.assertEqual(document, before)  # checking never rewrites the transcript
        return result

    def test_v1_reads_as_a_locator_without_evidence(self):
        from calculogic_medialab.identity import EvidenceOutcome as O, FileLocator, SourceBinding
        from calculogic_medialab.transcription import transcript_source_binding
        self.assertEqual(transcript_source_binding(self.v1), SourceBinding(FileLocator(str(self.source))))
        self.assertEqual(self.check(self.v1).outcome, O.INSUFFICIENT)  # even though the file is unchanged
        self.source.unlink()
        self.assertEqual(self.check(self.v1).outcome, O.INSUFFICIENT)

    def test_no_recorded_evidence_is_checked_without_filesystem_access(self):
        # PR #21 review, P1: insufficient first must also hold at the I/O boundary.
        from calculogic_medialab.identity import EvidenceOutcome as O
        v2_without_evidence = {**self.v2, 'source': {'locator': str(self.source), 'evidence': None}}
        with mock.patch('calculogic_medialab.transcription.observe_file_evidence', side_effect=AssertionError('observed')) as observe:
            for document in (self.v1, v2_without_evidence):
                with self.subTest(version=document['version']):
                    result = self.check(document)
                    self.assertEqual((result.outcome, result.recorded, result.observed), (O.INSUFFICIENT, None, None))
            observe.assert_not_called()

    def test_v2_round_trip(self):
        from calculogic_medialab.identity import FileLocator, SourceBinding
        from calculogic_medialab.transcription import transcript_source_binding
        binding = transcript_source_binding(self.v2)
        self.assertEqual(binding, SourceBinding(FileLocator(str(self.source)), evidence_of(self.source)))
        self.assertEqual(binding.to_dict(), self.v2['source'])

    def test_unsupported_documents_are_rejected(self):
        from calculogic_medialab.transcription import transcript_source_binding
        for document in ({**self.v2, 'version': 3}, {**self.v2, 'version': True}, {k: v for k, v in self.v2.items() if k != 'version'},
                         {**self.v2, 'source': str(self.source)}, {**self.v1, 'source': self.v2['source']}, []):
            with self.subTest(document=str(document)[:60]), self.assertRaises(ValueError):
                transcript_source_binding(document)

    def test_unchanged_source_matches(self):
        from calculogic_medialab.identity import EvidenceOutcome as O
        result = self.check(self.v2)
        self.assertEqual((result.outcome, result.observed), (O.MATCH, evidence_of(self.source)))

    def test_changed_content_and_touched_metadata_mismatch(self):
        from calculogic_medialab.identity import EvidenceOutcome as O
        recorded = self.v2['source']['evidence']['mtime_ns']
        self.source.write_bytes(b'synthetic media bytes, edited')
        os.utime(self.source, ns=(recorded, recorded))
        self.assertEqual(self.check(self.v2).outcome, O.MISMATCH)
        self.source.write_bytes(b'synthetic media bytes')
        os.utime(self.source, ns=(recorded + 1_000_000_000, recorded + 1_000_000_000))  # content restored, mtime touched
        self.assertEqual(self.check(self.v2).outcome, O.MISMATCH)

    def test_weak_match_on_different_content_binds_nothing(self):
        # Same size and mtime, different bytes: the documented limit of weak evidence.
        from calculogic_medialab.identity import EvidenceOutcome as O, SizeMtimeEvidence
        recorded = self.v2['source']['evidence']['mtime_ns']
        self.source.write_bytes(b'SYNTHETIC MEDIA BYTES')
        os.utime(self.source, ns=(recorded, recorded))
        result = self.check(self.v2)
        self.assertEqual(result.outcome, O.MATCH)
        self.assertEqual(SizeMtimeEvidence.STRENGTH, 'weak')
        self.assertEqual(sorted(f.name for f in dataclasses.fields(result)), ['observed', 'outcome', 'recorded'])

    def test_moved_source_is_unavailable_and_is_not_rebound(self):
        from calculogic_medialab.identity import EvidenceOutcome as O, FileLocator, check_evidence
        from calculogic_medialab.media import observe_file_evidence
        from calculogic_medialab.transcription import transcript_source_binding
        moved = self.dir / 'renamed.mp4'
        self.source.rename(moved)
        self.assertEqual(self.check(self.v2).outcome, O.UNAVAILABLE)
        recorded = transcript_source_binding(self.v2).evidence
        self.assertEqual(check_evidence(recorded, observe_file_evidence(FileLocator(str(moved)))).outcome, O.MATCH)
        self.assertEqual(transcript_source_binding(self.v2).locator, FileLocator(str(self.source)))  # still the old locator

    def test_directory_at_the_locator_is_unavailable(self):
        from calculogic_medialab.identity import EvidenceOutcome as O
        self.source.unlink()
        self.source.mkdir()
        self.assertEqual(self.check(self.v2).outcome, O.UNAVAILABLE)


if __name__ == '__main__':
    unittest.main()
