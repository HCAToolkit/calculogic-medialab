"""Edit plan adaptation and read-only transcript projection (issue #24, S5d).

Contract: docs/ARCHITECTURE.md (editing.py, transcription.py, projection.py) and
docs/TEMPORAL_AND_MEDIA_IDENTITY.md sections 3.7, 4.4, 4.7, 5.3 and 6. Synthetic plans and transcripts
only; no file is read or written, so locators are synthetic absolute paths.
"""
import copy
import os
import unittest
from fractions import Fraction
from calculogic_medialab.editing import EditPlan, edit_mapping, plan_source_binding
from calculogic_medialab.identity import EvidenceOutcome, FileLocator, SizeMtimeEvidence, SourceBinding
from calculogic_medialab.mapping import PointMapping, RangeFragment
from calculogic_medialab.projection import (BindingStatus, LocatorRelation, ProjectionBasis, Retention,
                                            assess_transcript_binding, project_transcript)
from calculogic_medialab.temporal import DomainKind, MediaTime, OperationScope, SourceRange, TimeRange
from calculogic_medialab.transcription import (TranscriptProvenance, transcript_observations,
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
        scope = OperationScope('caller scope')
        self.assertIs(edit_mapping(readme_plan(), scope).from_domain.scope, scope)
        with self.assertRaises(ValueError):
            edit_mapping(readme_plan(), 'scope')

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

    def test_records_are_read_only_copies(self):
        document = transcript()
        observation = transcript_observations(document)[0]
        with self.assertRaises(TypeError):
            observation.record['text'] = 'changed'
        document['segments'][0]['text'] = 'changed after reading'
        self.assertEqual(observation.record['text'], 'fully retained')
        self.assertEqual(observation.text, 'fully retained')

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

    def test_assessment_must_belong_to_the_plan_and_transcript(self):
        plan, document = readme_plan(), transcript()
        assessment = assess_transcript_binding(plan, document, EVIDENCE)
        other_plan = readme_plan(source=OTHER_LOCATOR)
        for call in (lambda: project_transcript(other_plan, document, assessment, assert_same_source=True),
                     lambda: project_transcript(plan, transcript(1), assessment, assert_same_source=True),
                     lambda: project_transcript(plan, document, 'corroborated')):
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()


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

    def test_malformed_segments_rejected_before_projection(self):
        document = transcript()
        document['segments'][1]['source_end_ms'] = 'later'
        with self.assertRaises(ValueError):
            self.project(document)


if __name__ == '__main__':
    unittest.main()
