"""Edit plan adaptation and read-only transcript projection (issue #24, S5d).

Contract: docs/ARCHITECTURE.md (editing.py, transcription.py, projection.py) and
docs/TEMPORAL_AND_MEDIA_IDENTITY.md sections 3.7, 4.4, 4.7, 5.3 and 6. Synthetic plans and transcripts
only; no file is read or written, so locators are synthetic absolute paths.
"""
import copy
import json
import os
import unittest
from fractions import Fraction
from calculogic_medialab.editing import EditPlan, edit_mapping, plan_source_binding
from calculogic_medialab.identity import EvidenceOutcome, FileLocator, SizeMtimeEvidence, SourceBinding
from calculogic_medialab.mapping import PointMapping, RangeFragment, RangeProjection, TranslationMapping
from calculogic_medialab.projection import (NOT_CHECKED, BindingStatus, LocatorRelation, ObservationProjection,
                                            ProjectionBasis, Retention, TranscriptFragment, TranscriptProjection,
                                            assess_transcript_binding, project_transcript)
from calculogic_medialab.temporal import DomainKey, DomainKind, MediaTime, OperationScope, SourceRange, TimeRange
from calculogic_medialab.transcription import (TranscriptObservation, TranscriptProvenance, transcript_observations,
                                               transcript_provenance)

LOCATOR = os.path.abspath('synthetic-source.mp4')
OTHER_LOCATOR = os.path.abspath('synthetic-copy.mp4')
EVIDENCE = SizeMtimeEvidence(1000, 123)
README_KEEP = (SourceRange(30000, 46000), SourceRange(50000, 52000), SourceRange(56000, 90000))
OFFSET = 30000


def readme_plan(source=LOCATOR, keep=README_KEEP):
    return EditPlan(source, EVIDENCE.size_bytes, EVIDENCE.mtime_ns, keep)


def segment(start_ms, end_ms, text, language='en'):
    return {'sample_start_ms': start_ms - OFFSET, 'sample_end_ms': end_ms - OFFSET,
            'source_start_ms': start_ms, 'source_end_ms': end_ms, 'text': text, 'language': language}


SEGMENTS = (segment(31000, 35000, 'fully retained'), segment(44000, 51000, 'crosses a cut'),
            segment(46500, 49000, 'fully removed'))


def transcript(version=2, locator=LOCATOR, evidence=EVIDENCE, segments=SEGMENTS):
    source = locator if version == 1 else {'locator': locator, 'evidence': None if evidence is None else evidence.to_dict()}
    return {'version': version, 'provider': 'ffmpeg_whisper', 'timing_granularity': 'segment',
            'source': source, 'sample_offset_ms': OFFSET, 'segments': [dict(s) for s in segments]}


def s(seconds):
    return Fraction(seconds)


class EditMappingTests(unittest.TestCase):
    def test_readme_keep_ranges_give_exactly_52_edited_seconds(self):
        mapping = edit_mapping(readme_plan())
        self.assertEqual([seg.occurrence for seg in mapping.segments], ['k1', 'k2', 'k3'])
        self.assertEqual([(seg.from_range.start, seg.from_range.end) for seg in mapping.segments],
                         [(30, 46), (50, 52), (56, 90)])
        self.assertEqual([(seg.to_range.start, seg.to_range.end) for seg in mapping.segments],
                         [(0, 16), (16, 18), (18, 52)])
        total = sum((seg.to_range.duration for seg in mapping.segments), Fraction(0))
        self.assertEqual(total, Fraction(52))
        self.assertEqual(mapping.segments[-1].to_range.end, Fraction(readme_plan().duration_ms, 1000))

    def test_domains_are_operation_local(self):
        first, second = edit_mapping(readme_plan()), edit_mapping(readme_plan())
        self.assertEqual((first.from_domain.kind, first.to_domain.kind), (DomainKind.SOURCE, DomainKind.EDITED))
        self.assertIs(first.from_domain.scope, first.to_domain.scope)
        self.assertNotEqual(first.from_domain, second.from_domain)
        with self.assertRaises(ValueError):
            first.forward(MediaTime(second.from_domain, 31))

    def test_different_plans_never_share_domains(self):
        # Review of PR #25: a caller-supplied scope let two different plans share domain keys.
        plan_a = readme_plan()
        plan_b = readme_plan(source=OTHER_LOCATOR, keep=(SourceRange(0, 1000),))
        a, b = edit_mapping(plan_a), edit_mapping(plan_b)
        self.assertNotEqual(a.from_domain, b.from_domain)
        self.assertNotEqual(a.to_domain, b.to_domain)
        for call in (lambda: b.forward(MediaTime(a.from_domain, Fraction(1, 2))),
                     lambda: b.reverse(MediaTime(a.to_domain, Fraction(1, 2)))):
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()
        with self.assertRaises(TypeError):
            edit_mapping(plan_a, OperationScope('caller scope'))

    def test_lookups_through_the_plan_mapping(self):
        mapping = edit_mapping(readme_plan())
        src, edt = mapping.from_domain, mapping.to_domain
        self.assertEqual(mapping.forward(MediaTime(src, 31)).results, (PointMapping('k1', MediaTime(edt, 1)),))
        self.assertEqual(mapping.forward(MediaTime(src, 47)).results, ())
        self.assertEqual(mapping.forward(MediaTime(src, 90)).results, ())
        self.assertEqual(mapping.reverse(MediaTime(edt, 16)).results, (PointMapping('k2', MediaTime(src, 50)),))
        self.assertEqual(mapping.reverse(MediaTime(edt, 18)).results, (PointMapping('k3', MediaTime(src, 56)),))
        self.assertEqual(mapping.reverse(MediaTime(edt, 52)).results, ())

    def test_adjacent_keep_ranges_stay_separate_occurrences(self):
        plan = readme_plan(keep=(SourceRange(0, 1000), SourceRange(1000, 2000)))
        mapping = edit_mapping(plan)
        self.assertEqual([seg.occurrence for seg in mapping.segments], ['k1', 'k2'])
        projection = mapping.project(TimeRange(mapping.from_domain, Fraction(1, 2), Fraction(3, 2)))
        self.assertEqual([f.occurrence for f in projection.fragments], ['k1', 'k2'])

    def test_adaptation_does_not_change_the_plan(self):
        plan = readme_plan()
        before = copy.deepcopy(plan.to_dict())
        edit_mapping(plan)
        self.assertEqual(plan.to_dict(), before)
        self.assertEqual(EditPlan.from_dict(before), plan)
        for bad in (before, None, 'plan'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit_mapping(bad)

    def test_plan_source_binding_is_what_the_plan_recorded(self):
        self.assertEqual(plan_source_binding(readme_plan()), SourceBinding(FileLocator(LOCATOR), EVIDENCE))
        with self.assertRaises(ValueError):
            plan_source_binding(readme_plan().to_dict())


class TranscriptReaderTests(unittest.TestCase):
    def test_v1_and_v2_observations_preserve_original_records(self):
        for version in (1, 2):
            with self.subTest(version=version):
                document = transcript(version)
                observations = transcript_observations(document)
                self.assertEqual([o.index for o in observations], [0, 1, 2])
                self.assertEqual(observations[1].source_range, SourceRange(44000, 51000))
                self.assertEqual(observations[1].text, 'crosses a cut')
                self.assertEqual(dict(observations[1].record), SEGMENTS[1])
                self.assertEqual(transcript_provenance(document), TranscriptProvenance('ffmpeg_whisper', 'segment', OFFSET))

    def test_records_are_detached_copies_at_every_depth(self):
        # Review of PR #25: nested values were mutable through a read-only outer mapping.
        nested = dict(segment(31000, 35000, 'nested'), language={'code': 'en'}, metadata={'tags': ['a'], 'score': 1})
        expected = copy.deepcopy(nested)  # transcript() copies segments shallowly, so nested values are shared
        document = transcript(segments=(nested,))
        observation = transcript_observations(document)[0]
        record = observation.record
        record['language']['code'] = 'fr'
        record['metadata']['tags'].append('b')
        record['metadata']['extra'] = True
        self.assertEqual(observation.record, expected)  # nested values first: the reviewed defect
        record['text'] = 'changed'
        self.assertEqual(observation.record, expected)
        self.assertIsNot(observation.record, observation.record)
        document['segments'][0]['language']['code'] = 'de'
        document['segments'][0]['metadata']['tags'].append('c')
        self.assertEqual(observation.record, expected)
        self.assertEqual(observation.text, 'nested')

    def test_extra_fields_are_kept(self):
        extra = dict(segment(31000, 35000, 'extra'), speaker=None, confidence=[0.5, {'n': 2}])
        self.assertEqual(transcript_observations(transcript(segments=(extra,)))[0].record, extra)

    def test_entry_that_cannot_be_json_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'segment 0'):
            transcript_observations(transcript(segments=(dict(segment(31000, 35000, 'x'), tags={'a'}),)))

    def test_sample_range_is_the_recorded_sample_range(self):
        self.assertEqual(transcript_observations(transcript())[1].sample_range, SourceRange(14000, 21000))

    def test_observation_and_provenance_invariants(self):
        good = transcript_observations(transcript())[0]

        def snapshot(**changes):
            return json.dumps(dict(SEGMENTS[0], **changes))
        self.assertEqual(TranscriptObservation(good.index, good.source_range, good.text, good.snapshot), good)
        observation_cases = {
            'bool index': lambda: TranscriptObservation(True, good.source_range, good.text, good.snapshot),
            'negative index': lambda: TranscriptObservation(-1, good.source_range, good.text, good.snapshot),
            'range not SourceRange': lambda: TranscriptObservation(0, (31000, 35000), good.text, good.snapshot),
            'text not a string': lambda: TranscriptObservation(0, good.source_range, None, good.snapshot),
            'range disagrees with record': lambda: TranscriptObservation(0, SourceRange(31000, 36000), good.text, good.snapshot),
            'text disagrees with record': lambda: TranscriptObservation(0, good.source_range, 'other', good.snapshot),
            'snapshot not JSON': lambda: TranscriptObservation(0, good.source_range, good.text, '{not json'),
            'snapshot not an object': lambda: TranscriptObservation(0, good.source_range, good.text, '[]'),
            'snapshot not a string': lambda: TranscriptObservation(0, good.source_range, good.text, dict(SEGMENTS[0])),
            # Re-review of PR #25: direct construction must follow the reader's recorded-segment validation.
            'float source endpoints': lambda: TranscriptObservation(0, good.source_range, good.text, snapshot(
                source_start_ms=31000.0, source_end_ms=35000.0)),
            'bool source endpoint': lambda: TranscriptObservation(0, SourceRange(0, 4000), 'x', json.dumps(
                {'sample_start_ms': 0, 'sample_end_ms': 4000, 'source_start_ms': False, 'source_end_ms': 4000, 'text': 'x'})),
            'negative sample start': lambda: TranscriptObservation(0, good.source_range, good.text, snapshot(
                sample_start_ms=-1000, sample_end_ms=3000)),
            'float sample endpoint': lambda: TranscriptObservation(0, good.source_range, good.text, snapshot(sample_start_ms=1000.0)),
            'string sample endpoint': lambda: TranscriptObservation(0, good.source_range, good.text, snapshot(sample_start_ms='1000')),
            'empty sample range': lambda: TranscriptObservation(0, good.source_range, good.text, snapshot(sample_end_ms=1000)),
            'missing sample times': lambda: TranscriptObservation(0, good.source_range, good.text, json.dumps(
                {'source_start_ms': 31000, 'source_end_ms': 35000, 'text': 'fully retained'})),
            'missing text': lambda: TranscriptObservation(0, good.source_range, good.text, json.dumps(
                {k: v for k, v in SEGMENTS[0].items() if k != 'text'})),
        }
        provenance_cases = {
            'empty provider': lambda: TranscriptProvenance('', 'segment', 0),
            'word granularity': lambda: TranscriptProvenance('ffmpeg_whisper', 'word', 0),
            'bool offset': lambda: TranscriptProvenance('ffmpeg_whisper', 'segment', False),
            'negative offset': lambda: TranscriptProvenance('ffmpeg_whisper', 'segment', -1),
        }
        for name, build in {**observation_cases, **provenance_cases}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                build()

    def test_empty_segment_list_gives_no_observations(self):
        self.assertEqual(transcript_observations(transcript(segments=())), ())

    def test_malformed_consumed_fields_rejected(self):
        def with_segment(**changes):
            document = transcript()
            document['segments'][0].update(changes)
            return document

        def without(field):
            document = transcript()
            del document['segments'][0][field]
            return document

        cases = {
            'segments not a list': dict(transcript(), segments={'0': SEGMENTS[0]}),
            'segment not an object': dict(transcript(), segments=[['not', 'an', 'object']]),
            'missing source_start_ms': without('source_start_ms'),
            'missing sample_end_ms': without('sample_end_ms'),
            'missing text': without('text'),
            'float time': with_segment(source_start_ms=31000.0, sample_start_ms=1000.0),
            'bool time': with_segment(sample_start_ms=True, source_start_ms=30001),
            'empty range': with_segment(source_end_ms=31000, sample_end_ms=1000),
            'reversed range': with_segment(source_end_ms=30000, sample_end_ms=0),
            'negative time': with_segment(sample_start_ms=-1, source_start_ms=29999),
            'source not sample plus offset': with_segment(source_start_ms=31001),
            'text not a string': with_segment(text=None),
            'unsupported version': dict(transcript(), version=3),
            'not a document': ['segments'],
        }
        for name, document in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                transcript_observations(document)

    def test_malformed_provenance_rejected(self):
        cases = {
            'word granularity': dict(transcript(), timing_granularity='word'),
            'empty provider': dict(transcript(), provider=''),
            'missing provider': {k: v for k, v in transcript().items() if k != 'provider'},
            'bool offset': dict(transcript(), sample_offset_ms=True),
            'negative offset': dict(transcript(), sample_offset_ms=-1),
            'unsupported version': dict(transcript(), version=0),
        }
        for name, document in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                transcript_provenance(document)


class BindingAssessmentTests(unittest.TestCase):
    def assess(self, document, current=EVIDENCE, plan=None):
        return assess_transcript_binding(plan or readme_plan(), document, current)

    def test_v2_same_locator_matching_evidence_is_corroborated(self):
        assessment = self.assess(transcript())
        self.assertEqual(assessment.locator_relation, LocatorRelation.SAME)
        self.assertIs(assessment.recorded.outcome, EvidenceOutcome.MATCH)
        self.assertIs(assessment.current_check.outcome, EvidenceOutcome.MATCH)
        self.assertIs(assessment.status, BindingStatus.CORROBORATED)

    def test_current_evidence_is_reported_but_never_changes_status(self):
        unavailable = self.assess(transcript(), current=None)
        self.assertIs(unavailable.current_check.outcome, EvidenceOutcome.UNAVAILABLE)
        self.assertIs(unavailable.status, BindingStatus.CORROBORATED)
        changed = self.assess(transcript(), current=SizeMtimeEvidence(1000, 999))
        self.assertIs(changed.current_check.outcome, EvidenceOutcome.MISMATCH)
        self.assertIs(changed.status, BindingStatus.CORROBORATED)
        v1_unavailable = self.assess(transcript(1), current=None)
        self.assertIs(v1_unavailable.status, BindingStatus.UNVERIFIED)

    def test_v2_evidence_mismatch_is_contradicted(self):
        assessment = self.assess(transcript(evidence=SizeMtimeEvidence(1000, 124)))
        self.assertIs(assessment.recorded.outcome, EvidenceOutcome.MISMATCH)
        self.assertIs(assessment.status, BindingStatus.CONTRADICTED)
        other_place = self.assess(transcript(locator=OTHER_LOCATOR, evidence=SizeMtimeEvidence(2, 3)))
        self.assertIs(other_place.status, BindingStatus.CONTRADICTED)

    def test_current_evidence_not_checked_is_distinct_from_unavailable(self):
        # Review of PR #25: None meant both "not observed" and "observation returned nothing".
        not_checked = self.assess(transcript(), current=NOT_CHECKED)
        self.assertIsNone(not_checked.current_check)
        self.assertIs(not_checked.status, BindingStatus.CORROBORATED)
        self.assertIs(self.assess(transcript(), current=None).current_check.outcome, EvidenceOutcome.UNAVAILABLE)
        with self.assertRaises(TypeError):
            assess_transcript_binding(readme_plan(), transcript())

    def test_v2_without_recorded_evidence_is_unverified(self):
        assessment = self.assess(transcript(evidence=None))
        self.assertIs(assessment.recorded.outcome, EvidenceOutcome.INSUFFICIENT)
        self.assertIs(assessment.status, BindingStatus.UNVERIFIED)

    def test_v1_transcript_is_unverified(self):
        for locator in (LOCATOR, OTHER_LOCATOR):
            with self.subTest(locator=locator):
                assessment = self.assess(transcript(1, locator=locator))
                self.assertIs(assessment.recorded.outcome, EvidenceOutcome.INSUFFICIENT)
                self.assertIsNone(assessment.transcript_binding.evidence)
                self.assertIs(assessment.status, BindingStatus.UNVERIFIED)

    def test_matching_evidence_at_a_different_locator_is_unverified(self):
        assessment = self.assess(transcript(locator=OTHER_LOCATOR))
        self.assertEqual(assessment.locator_relation, LocatorRelation.DIFFERENT)
        self.assertIs(assessment.recorded.outcome, EvidenceOutcome.MATCH)
        self.assertIs(assessment.status, BindingStatus.UNVERIFIED)

    def test_invalid_inputs_rejected(self):
        for build in (lambda: self.assess(transcript(), current=(1000, 123)),
                      lambda: self.assess(transcript(), current='not checked'),
                      lambda: self.assess(transcript(), plan=readme_plan().to_dict()),
                      lambda: self.assess(dict(transcript(), version=3))):
            with self.subTest(build=build), self.assertRaises(ValueError):
                build()


class AuthorizationTests(unittest.TestCase):
    def test_corroborated_projects_without_assertion(self):
        plan, document = readme_plan(), transcript()
        projection = project_transcript(plan, document, assess_transcript_binding(plan, document, EVIDENCE))
        self.assertIs(projection.basis, ProjectionBasis.CORROBORATED)
        asserted_anyway = project_transcript(plan, document, assess_transcript_binding(plan, document, None),
                                             assert_same_source=True)
        self.assertIs(asserted_anyway.basis, ProjectionBasis.CORROBORATED)

    def test_other_statuses_need_an_explicit_assertion(self):
        plan = readme_plan()
        for name, document in (('unverified', transcript(1)), ('unverified', transcript(locator=OTHER_LOCATOR)),
                               ('contradicted', transcript(evidence=SizeMtimeEvidence(5, 6)))):
            with self.subTest(document=document['source']):
                assessment = assess_transcript_binding(plan, document, EVIDENCE)
                with self.assertRaisesRegex(ValueError, name):
                    project_transcript(plan, document, assessment)
                projection = project_transcript(plan, document, assessment, assert_same_source=True)
                self.assertIs(projection.basis, ProjectionBasis.ASSERTED)
                self.assertIs(projection.assessment, assessment)
                self.assertEqual(projection.assessment.status.value, name)

    def test_assertion_flag_must_be_a_bool(self):
        plan, document = readme_plan(), transcript(1)
        assessment = assess_transcript_binding(plan, document, EVIDENCE)
        for flag in (1, 'yes', None):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, 'bool'):
                project_transcript(plan, document, assessment, assert_same_source=flag)

    def test_assessment_must_compare_the_same_recorded_bindings(self):
        plan, document = readme_plan(), transcript()
        assessment = assess_transcript_binding(plan, document, EVIDENCE)
        other_plan = readme_plan(source=OTHER_LOCATOR)
        for call in (lambda: project_transcript(other_plan, document, assessment, assert_same_source=True),
                     lambda: project_transcript(plan, transcript(1), assessment, assert_same_source=True)):
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, 'recorded source binding'):
                call()
        with self.assertRaises(ValueError):
            project_transcript(plan, document, 'corroborated')

    def test_assessment_is_reusable_for_the_same_recorded_bindings(self):
        # An assessment compares recorded bindings, not whole artifacts (review of PR #25).
        plan, document = readme_plan(), transcript()
        assessment = assess_transcript_binding(plan, document, NOT_CHECKED)
        other_cut = readme_plan(keep=(SourceRange(31000, 35000),))
        other_segments = transcript(segments=(segment(56000, 57000, 'other transcript'),))
        projection = project_transcript(other_cut, other_segments, assessment)
        self.assertIs(projection.basis, ProjectionBasis.CORROBORATED)
        self.assertEqual([s.occurrence for s in projection.mapping.segments], ['k1'])
        self.assertEqual(projection.observations[0].retention, Retention.REMOVED)

    def test_assertion_is_per_call_only(self):
        plan, document = readme_plan(), transcript(1)
        assessment = assess_transcript_binding(plan, document, EVIDENCE)
        project_transcript(plan, document, assessment, assert_same_source=True)
        with self.assertRaisesRegex(ValueError, 'unverified'):
            project_transcript(plan, document, assessment)


class TranscriptProjectionTests(unittest.TestCase):
    def project(self, document=None, plan=None):
        plan, document = plan or readme_plan(), document or transcript()
        return project_transcript(plan, document, assess_transcript_binding(plan, document, EVIDENCE),
                                  assert_same_source=True)

    def test_retention_of_each_observation(self):
        projection = self.project()
        self.assertEqual([o.retention for o in projection.observations],
                         [Retention.RETAINED, Retention.PARTIALLY_RETAINED, Retention.REMOVED])

    def test_segment_crossing_removed_material(self):
        projection = self.project()
        src, edt = projection.mapping.from_domain, projection.mapping.to_domain
        crossing = projection.observations[1]
        self.assertEqual(crossing.projection.query, TimeRange(src, 44, 51))
        self.assertEqual([f.fragment for f in crossing.fragments], [
            RangeFragment('k1', TimeRange(src, 44, 46), TimeRange(edt, 14, 16)),
            RangeFragment('k2', TimeRange(src, 50, 51), TimeRange(edt, 16, 17))])
        self.assertEqual(crossing.unmapped, (TimeRange(src, 46, 50),))
        for fragment in crossing.fragments:
            self.assertIs(fragment.observation, crossing.observation)

    def test_fully_removed_and_fully_retained(self):
        projection = self.project()
        src, edt = projection.mapping.from_domain, projection.mapping.to_domain
        retained, removed = projection.observations[0], projection.observations[2]
        self.assertEqual([f.fragment for f in retained.fragments],
                         [RangeFragment('k1', TimeRange(src, 31, 35), TimeRange(edt, 1, 5))])
        self.assertEqual(retained.unmapped, ())
        self.assertEqual(removed.fragments, ())
        self.assertEqual(removed.unmapped, (TimeRange(src, Fraction(93, 2), 49),))

    def test_text_is_never_split_or_duplicated(self):
        projection = self.project()
        crossing = projection.observations[1]
        self.assertEqual(crossing.observation.text, 'crosses a cut')
        for fragment in crossing.fragments:
            self.assertFalse(hasattr(fragment, 'text'))
            self.assertFalse(hasattr(fragment.fragment, 'text'))
            self.assertEqual(fragment.observation.text, 'crosses a cut')

    def test_flat_fragments_ordered_by_observation_then_segment(self):
        projection = self.project()
        self.assertEqual([(f.observation.index, f.fragment.occurrence) for f in projection.fragments],
                         [(0, 'k1'), (1, 'k1'), (1, 'k2')])

    def test_exact_millisecond_mapping(self):
        projection = self.project(transcript(segments=(segment(45999, 50001, 'one millisecond each side'),)))
        fragments = [f.fragment for f in projection.observations[0].fragments]
        self.assertEqual([(f.to_range.start, f.to_range.end) for f in fragments],
                         [(Fraction(15999, 1000), 16), (16, Fraction(16001, 1000))])
        self.assertTrue(all(type(f.to_range.start) is Fraction for f in fragments))

    def test_provenance_and_mapping_are_carried(self):
        projection = self.project(transcript(1))
        self.assertEqual(projection.provenance, TranscriptProvenance('ffmpeg_whisper', 'segment', OFFSET))
        self.assertEqual(dict(projection.observations[1].observation.record), SEGMENTS[1])
        self.assertEqual([s.occurrence for s in projection.mapping.segments], ['k1', 'k2', 'k3'])
        self.assertEqual(projection.observations[0].projection.query.domain, projection.mapping.from_domain)

    def test_plan_and_transcript_are_not_modified(self):
        for version in (1, 2):
            with self.subTest(version=version):
                plan, document = readme_plan(), transcript(version)
                plan_before, document_before = copy.deepcopy(plan.to_dict()), copy.deepcopy(document)
                self.project(document, plan)
                self.assertEqual(plan.to_dict(), plan_before)
                self.assertEqual(document, document_before)

    def test_results_are_deterministic(self):
        first, second = self.project(), self.project()
        shape = lambda p: [(o.retention, [(f.fragment.occurrence, f.fragment.from_range.start, f.fragment.to_range.end)
                                          for f in o.fragments], [(u.start, u.end) for u in o.unmapped])
                           for o in p.observations]
        self.assertEqual(shape(first), shape(second))

    def test_result_constructors_reject_contradictions(self):
        # Review of PR #25: projection results were constructible in contradictory states.
        unverified = self.project(transcript(1))
        corroborated = project_transcript(readme_plan(), transcript(), assess_transcript_binding(readme_plan(), transcript(), EVIDENCE))
        crossing = corroborated.observations[1]
        retained = corroborated.observations[0]
        mapping = corroborated.mapping
        foreign = edit_mapping(readme_plan())
        scope = OperationScope('other kinds')
        sample, output = DomainKey(DomainKind.SAMPLE, scope), DomainKey(DomainKind.OUTPUT, scope)
        fields = lambda p: (p.assessment, p.basis, p.provenance, p.mapping, p.observations)
        self.assertEqual(TranscriptProjection(*fields(corroborated)), corroborated)
        self.assertEqual(TranscriptProjection(*fields(unverified)), unverified)

        def replace(p, **changes):
            values = dict(zip(('assessment', 'basis', 'provenance', 'mapping', 'observations'), fields(p)))
            values.update(changes)
            return lambda: TranscriptProjection(**values)

        tampered_fragment = RangeFragment('k1', TimeRange(mapping.from_domain, 31, 35), TimeRange(mapping.to_domain, 2, 6))
        tampered = ObservationProjection(retained.observation, RangeProjection(
            retained.projection.query, mapping.to_domain, (tampered_fragment,), ()))
        cases = {
            'corroborated basis, unverified assessment': replace(unverified, basis=ProjectionBasis.CORROBORATED),
            'asserted basis, corroborated assessment': replace(corroborated, basis=ProjectionBasis.ASSERTED),
            'observations out of order': replace(corroborated, observations=tuple(reversed(corroborated.observations))),
            'observation missing': replace(corroborated, observations=corroborated.observations[1:]),
            'observations not a tuple': replace(corroborated, observations=list(corroborated.observations)),
            'projection disagrees with mapping': replace(corroborated, observations=(tampered,) + corroborated.observations[1:]),
            'projection from another mapping': replace(corroborated, mapping=foreign),
            'mapping not source to edited': replace(corroborated, mapping=mapping.inverse()),
            'offset disagrees with samples': replace(corroborated, provenance=TranscriptProvenance('ffmpeg_whisper', 'segment', OFFSET + 1)),
            'assessment not an assessment': replace(corroborated, assessment='corroborated'),
            'basis not a basis': replace(corroborated, basis='corroborated'),
            'observation projection, other query': lambda: ObservationProjection(retained.observation, crossing.projection),
            'observation projection, not a projection': lambda: ObservationProjection(retained.observation, None),
            'fragment outside observation': lambda: TranscriptFragment(retained.observation, crossing.projection.fragments[1]),
            'fragment not a fragment': lambda: TranscriptFragment(retained.observation, 'k1'),
            'fragment not source to edited': lambda: TranscriptFragment(retained.observation, RangeFragment(
                'k1', TimeRange(sample, 31, 35), TimeRange(output, 1, 5))),
            'projection not source to edited': lambda: ObservationProjection(retained.observation, RangeProjection(
                TimeRange(sample, 31, 35), output, (), (TimeRange(sample, 31, 35),))),
        }
        for name, build in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                build()

    def test_malformed_segments_rejected_before_projection(self):
        document = transcript()
        document['segments'][1]['source_end_ms'] = 'later'
        with self.assertRaises(ValueError):
            self.project(document)


if __name__ == '__main__':
    unittest.main()
