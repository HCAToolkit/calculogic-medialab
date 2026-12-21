"""Generic privacy engine (issue #40; docs/PRIVACY_RULE_DEFINITION_FORMAT.md).

These tests use a small synthetic definition, written to a temporary trusted directory, so they exercise the
format and the engine without any Media Lab report knowledge. Every report here is synthetic; the identifying
strings planted in them are made up.
"""
import ast
import builtins
import copy
import hashlib
import io
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from calculogic_medialab.privacy_engine import (DefinitionError, FindingKind, LocalNames, Refusal, check_bytes,
                                                check_file, load_definitions, sanitize_file)
from calculogic_medialab.privacy_engine import check as check_module
from calculogic_medialab.privacy_engine import cli, safe_json
from calculogic_medialab.privacy_engine import definition as definition_module
from calculogic_medialab.privacy_engine.definition import build_definition
from calculogic_medialab.privacy_engine.summary import CLEAN_LINE, render, render_sanitization

ENGINE_DIR = Path(__file__).resolve().parents[1] / 'calculogic_medialab' / 'privacy_engine'
MARKER = 'sanitized test copy'

DEFINITION = {
    'format': 'calculogic-privacy-rule-definition', 'format_revision': 1, 'name': 'test-report-r1',
    'recognition': {'kind': 'test report', 'revision': 1},
    'limits': {'max_bytes': 4096, 'max_depth': 6, 'max_items': 200, 'max_string_length': 64,
               'max_integer_digits': 6},
    'categories': {
        'kind': {'values': ['test report']},
        'fraction': {'pattern': '-?[0-9]{1,20}(/[1-9][0-9]{0,19})?', 'max_length': 41, 'free_text': False},
        'free': {'pattern': '[^\\n\\t]{1,64}', 'max_length': 64, 'free_text': True},
        'label': {'pattern': '[a-z_]{1,16}', 'max_length': 16, 'free_text': False},
        'pair': {'pattern': '[a-z]+/[a-z]+', 'max_length': 32, 'free_text': False},
        'marker': {'values': [MARKER]},
        'quantity': {'values': ['alpha', 'beta', 'gamma']},
    },
    'types': {'note': {'type': 'string', 'category': 'free', 'replace_with': '<withheld>'}},
    'root': {
        'type': 'object',
        'properties': {
            'kind': {'type': 'string', 'category': 'kind'},
            'revision': {'type': 'integer', 'minimum': 1, 'maximum': 1},
            'ratio': {'type': 'string', 'category': 'fraction'},
            'pair': {'type': 'string', 'category': 'pair'},
            'note': {'ref': 'note'},
            'comment': {'type': 'string', 'category': 'free'},
            'label': {'type': 'string', 'category': 'label'},
            'count': {'type': 'integer', 'minimum': 0, 'maximum': 100},
            'values': {'type': 'map', 'keys': 'label', 'max_entries': 8, 'values': {
                'type': 'one_of', 'options': [{'type': 'integer'}, {'type': 'string', 'category': 'fraction'},
                                              {'ref': 'note'}]}},
            'items': {'type': 'array', 'items': {'type': 'number'}, 'max_items': 4},
            'flag': {'type': 'boolean'},
            'nothing': {'type': 'null'},
            'sanitized': {'type': 'string', 'category': 'marker'},
            'counts': {'type': 'map', 'keys': 'quantity', 'values': {'type': 'integer', 'maximum': 9}},
        },
        'optional': ['comment', 'sanitized', 'counts'],
        'omit_when_sanitizing': ['comment'],
    },
    'sanitized': {'marker_key': 'sanitized', 'marker_value': MARKER, 'file_suffix': '.sanitized.json'},
}

REPORT = {
    'kind': 'test report', 'revision': 1, 'ratio': '47296/3', 'pair': 'media/a', 'note': 'plain note',
    'label': 'alpha', 'count': 3, 'values': {'alpha': 1, 'beta': '1/1000', 'gamma': 'text'},
    'items': [1, 2.5], 'flag': True, 'nothing': None,
}

PLANTED = ('Zebulon', 'C:\\Users\\Zebulon', '/home/zebulon', 'Secretkey', 'https://example.invalid/zebulon')


def definition(**changes):
    raw = copy.deepcopy(DEFINITION)
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def kinds(result):
    return [f.kind for f in result.findings]


def encoded(report):
    return json.dumps(report).encode('utf-8')


class Workspace(unittest.TestCase):
    """A temporary trusted directory with the test definition, and a place for reports and outputs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trusted = self.root / 'trusted'
        self.trusted.mkdir()
        self.write_definition(DEFINITION)
        self.out = self.root / 'out'
        self.out.mkdir()

    def write_definition(self, raw, name='test.json'):
        (self.trusted / name).write_text(json.dumps(raw), encoding='utf-8')

    def write_report(self, report, name='report.json'):
        path = self.root / name
        path.write_bytes(report if type(report) is bytes else encoded(report))
        return path

    def check(self, report, names=()):
        return check_file(self.write_report(report), self.trusted, LocalNames(names))

    def run_cli(self, *argv, stdin=None, stdout=None):
        stdout = stdout or io.StringIO()
        stderr = io.StringIO()
        code = cli.main(list(argv), definitions_dir=self.trusted, prog='check', stdin=stdin or io.StringIO(),
                        stdout=stdout, stderr=stderr)
        return code, stdout.getvalue(), stderr.getvalue()

    def definitions(self):
        return load_definitions(self.trusted)


class ParsingLimitsTests(Workspace):
    """P-C1: bounded reads, hooks during parsing, and a bounded walk after it."""

    def assert_stops(self, data, kind):
        result = check_bytes(data, self.definitions())
        self.assertFalse(result.clean)
        self.assertEqual(kinds(result), [kind])
        self.assertFalse(result.recognized)

    def test_valid_report_is_clean(self):
        result = self.check(REPORT)
        self.assertTrue(result.clean, result.findings)
        self.assertEqual(result.definition, 'test-report-r1')

    def test_duplicate_keys_are_rejected(self):
        self.assert_stops(b'{"kind": "test report", "revision": 1, "revision": 1}', FindingKind.DUPLICATE_KEY)
        self.assert_stops(b'{"values": {"a": 1, "a": 2}}', FindingKind.DUPLICATE_KEY)

    def test_nan_and_infinity_are_rejected(self):
        for literal in (b'NaN', b'Infinity', b'-Infinity'):
            with self.subTest(literal=literal):
                self.assert_stops(b'{"items": [' + literal + b']}', FindingKind.NON_FINITE_NUMBER)

    def test_overflowing_number_literals_are_rejected(self):
        for literal in (b'1e999', b'-1e999'):
            with self.subTest(literal=literal):
                self.assert_stops(b'{"items": [' + literal + b']}', FindingKind.NON_FINITE_NUMBER)

    def test_over_long_number_literals_are_rejected(self):
        self.assert_stops(b'{"count": 1234567}', FindingKind.NUMBER_TOO_LONG)
        self.assert_stops(b'{"count": -1234567}', FindingKind.NUMBER_TOO_LONG)
        self.assert_stops(b'{"items": [0.' + b'1' * 70 + b']}', FindingKind.NUMBER_TOO_LONG)
        self.assertEqual(check_bytes(b'{"count": -123456}', self.definitions()).findings[0].kind,
                         FindingKind.NOT_RECOGNIZED)

    def test_oversize_file_is_rejected_without_a_full_read(self):
        class Counting(io.RawIOBase):
            def __init__(self):
                self.read_bytes = 0

            def readable(self):
                return True

            def readinto(self, buffer):
                self.read_bytes += len(buffer)
                buffer[:] = b' ' * len(buffer)
                return len(buffer)

        stream = Counting()
        with self.assertRaises(safe_json.ReadingStop) as caught:
            safe_json.read_bounded_stream(stream, 4096)
        self.assertEqual(caught.exception.kind, FindingKind.FILE_TOO_LARGE)
        self.assertEqual(stream.read_bytes, 4097)
        result = self.check(b' ' * 4097 + encoded(REPORT))
        self.assertEqual(kinds(result), [FindingKind.FILE_TOO_LARGE])
        self.assertIsNone(result.digest)
        self.assertIn('Report: not read in full', render(result))

    def test_depth_items_and_string_length_are_bounded_after_parsing(self):
        self.assert_stops(b'{"items": [[[[[[1]]]]]]}', FindingKind.DEPTH_LIMIT)
        self.assert_stops(('{"items": [' + ','.join('1' for _ in range(300)) + ']}').encode(),
                          FindingKind.ITEM_LIMIT)
        self.assert_stops(b'{"note": "' + b'a' * 65 + b'"}', FindingKind.STRING_LIMIT)
        self.assert_stops(b'{"' + b'k' * 65 + b'": 1}', FindingKind.STRING_LIMIT)

    def test_nesting_beyond_the_parsers_recursion_limit_is_a_depth_violation(self):
        deep = b'[' * 100_000 + b']' * 100_000
        result = check_bytes(deep, (build_definition(definition(limits={**DEFINITION['limits'],
                                                                         'max_bytes': 1_000_000})),))
        self.assertEqual(kinds(result), [FindingKind.DEPTH_LIMIT])

    def test_text_encoding_and_syntax(self):
        self.assert_stops(b'\xef\xbb\xbf' + encoded(REPORT), FindingKind.NOT_UTF8)
        self.assert_stops(b'{"note": "\xff"}', FindingKind.NOT_UTF8)
        self.assert_stops(b'{"kind": ', FindingKind.INVALID_JSON)

    def test_the_recognized_definitions_own_limits_apply_after_recognition(self):
        larger = definition(name='other-report', recognition={'kind': 'other'},
                            limits={**DEFINITION['limits'], 'max_string_length': 1000})
        self.write_definition(larger, 'other.json')
        report = dict(REPORT, note='a' * 100)
        result = self.check(report)
        self.assertTrue(result.recognized)
        self.assertEqual(kinds(result), [FindingKind.STRING_LIMIT])
        self.assertFalse(result.clean)

    def test_digest_is_the_sha256_of_the_checked_bytes(self):
        data = encoded(REPORT)
        self.assertEqual(self.check(data).digest, hashlib.sha256(data).hexdigest())
        changed = data.replace(b'plain note', b'plain notes')
        self.assertNotEqual(self.check(changed).digest, hashlib.sha256(data).hexdigest())


class DefinitionTrustTests(Workspace):

    def assert_invalid(self, raw):
        with self.assertRaises(DefinitionError):
            build_definition(raw)

    def test_invalid_definitions_are_rejected(self):
        root = DEFINITION['root']
        categories = DEFINITION['categories']
        cases = {
            'unknown top-level key': dict(definition(), extra=1),
            'wrong format revision': definition(format_revision=2),
            'limit above the engine maximum': definition(limits={**DEFINITION['limits'], 'max_depth': 65}),
            'missing limit': definition(limits={'max_bytes': 10}),
            'pattern with (?': definition(categories={**categories, 'label': {
                'pattern': '(?i)[a-z]+', 'max_length': 8, 'free_text': False}}),
            'escape outside the subset': definition(categories={**categories, 'label': {
                'pattern': '\\bword', 'max_length': 8, 'free_text': False}}),
            'unknown category': definition(types={'note': {'type': 'string', 'category': 'nope'}}),
            'unknown reference': definition(root={**root, 'properties': {**root['properties'], 'x': {'ref': 'y'}}}),
            'reference cycle': definition(types={'a': {'ref': 'b'}, 'b': {'type': 'one_of', 'options': [
                {'ref': 'a'}, {'type': 'null'}]}, 'note': DEFINITION['types']['note']}),
            'replacement outside its category': definition(types={'note': {
                'type': 'string', 'category': 'label', 'replace_with': '<withheld>'}}),
            'path-like replacement': definition(types={'note': {
                'type': 'string', 'category': 'free', 'replace_with': '/tmp/x'}}),
            'omit of a required property': definition(root={**root, 'omit_when_sanitizing': ['note']}),
            'undeclared marker': definition(sanitized={**DEFINITION['sanitized'], 'marker_key': 'other'}),
            'bad suffix': definition(sanitized={**DEFINITION['sanitized'], 'file_suffix': 'sanitized'}),
            'non-object root': definition(root={'type': 'array', 'items': {'type': 'null'}}),
        }
        for name, raw in cases.items():
            with self.subTest(name):
                self.assert_invalid(raw)

    def test_recursion_through_a_container_is_allowed(self):
        build_definition(definition(types={'tree': {'type': 'array', 'items': {'ref': 'tree'}},
                                           'note': DEFINITION['types']['note']}))

    def test_an_invalid_trusted_definition_makes_every_result_not_clean(self):
        self.write_definition(definition(format_revision=2), 'broken.json')
        result = self.check(REPORT)
        self.assertEqual(kinds(result), [FindingKind.DEFINITION_INVALID])
        self.assertFalse(result.clean)

    def test_an_oversize_or_unparsable_definition_is_invalid(self):
        (self.trusted / 'big.json').write_bytes(b' ' * (1024 * 1024 + 1))
        self.assertEqual(kinds(self.check(REPORT)), [FindingKind.DEFINITION_INVALID])
        (self.trusted / 'big.json').write_bytes(b'{"format": 1, "format": 1}')
        self.assertEqual(kinds(self.check(REPORT)), [FindingKind.DEFINITION_INVALID])

    def test_no_definition_is_not_clean(self):
        (self.trusted / 'test.json').unlink()
        self.assertEqual(kinds(self.check(REPORT)), [FindingKind.DEFINITION_INVALID])

    def test_unknown_kind_or_revision_is_not_recognized(self):
        for change in ({'kind': 'another report'}, {'revision': 2}, {'revision': True}, {'revision': '1'},
                       {'revision': 1.0}):
            with self.subTest(change=change):
                result = self.check(dict(REPORT, **change))
                self.assertEqual(kinds(result), [FindingKind.NOT_RECOGNIZED])
                self.assertFalse(result.structure_checked)
        self.assertEqual(kinds(self.check([REPORT])), [FindingKind.NOT_RECOGNIZED])

    def test_two_matching_definitions_are_ambiguous(self):
        self.write_definition(definition(name='twin'), 'twin.json')
        self.assertEqual(kinds(self.check(REPORT)), [FindingKind.DEFINITIONS_AMBIGUOUS])

    def test_a_definition_named_by_the_report_is_never_read(self):
        permissive = self.root / 'permissive.json'
        permissive.write_text(json.dumps(definition(root={'type': 'object', 'properties': {}})), encoding='utf-8')
        report = dict(REPORT, definition=str(permissive))
        opened = []
        real_open = open

        def tracking_open(file, *args, **kwargs):
            opened.append(Path(file).resolve())
            return real_open(file, *args, **kwargs)

        with mock.patch('builtins.open', tracking_open):
            result = self.check(report)
        self.assertNotIn(permissive.resolve(), opened)
        self.assertEqual(kinds(result), [FindingKind.UNDECLARED_KEY, FindingKind.PATH_LIKE_TEXT])
        self.assertFalse(result.clean)


class FindingTests(Workspace):

    def test_structure_findings_with_safe_locations(self):
        report = dict(REPORT, Zebulon='x', count='3', ratio='a/b', label='Zebulon', items=[1, 2, 3, 4, 5])
        del report['flag']
        report['values'] = {'alpha': [], 'Zebulon': 1}
        result = self.check(report)
        found = {(f.kind, f.location) for f in result.findings}
        self.assertEqual(found, {
            (FindingKind.UNDECLARED_KEY, '<undeclared key #1 under $>'),
            (FindingKind.MISSING_KEY, '$.flag'),
            (FindingKind.WRONG_TYPE, '$.count'),
            (FindingKind.OUT_OF_CATEGORY, '$.ratio'),
            (FindingKind.PATH_LIKE_TEXT, '$.ratio'),
            (FindingKind.OUT_OF_CATEGORY, '$.label'),
            (FindingKind.OUT_OF_RANGE, '$.items'),
            (FindingKind.NO_PERMITTED_FORM, '$.values.<key #1>'),
            (FindingKind.OUT_OF_CATEGORY, '$.values.<key #2>'),
        })
        self.assertFalse(result.clean)
        self.assertNotIn('Zebulon', render(result))

    def test_out_of_range_integers_and_map_entries(self):
        report = dict(REPORT, count=101, values={f'k{"abcdefghi"[i]}': i for i in range(9)})
        found = {(f.kind, f.location) for f in self.check(report).findings}
        self.assertEqual(found, {(FindingKind.OUT_OF_RANGE, '$.count'), (FindingKind.OUT_OF_RANGE, '$.values')})

    def test_path_like_free_text(self):
        cases = ['C:\\Users\\someone', 'c:/media/take1', '\\\\server\\share', '/home/someone', '~/clips',
                 'see ./clips', 'https://example.invalid/x', 'file:///x', '%USERPROFILE%', '$HOME',
                 '${HOME}', 'media/a', 'N/A']
        for text in cases:
            with self.subTest(text=text):
                result = self.check(dict(REPORT, note=text))
                self.assertEqual([(f.kind, f.location) for f in result.findings],
                                 [(FindingKind.PATH_LIKE_TEXT, '$.note')])

    def test_text_in_a_category_that_cannot_hold_a_path_is_not_scanned(self):
        """P-R1: fractions, and a category declared not free text, are never path findings."""
        for ratio in ('47296/3', '1/1000', '21/1000', '-7'):
            with self.subTest(ratio=ratio):
                self.assertTrue(self.check(dict(REPORT, ratio=ratio)).clean)
        self.assertTrue(self.check(dict(REPORT, pair='media/a')).clean)
        for text in ('Linux', '6.1.1-3ubuntu5', 'matroska,webm', '00:00:03.000000000', '47296/3'):
            with self.subTest(text=text):
                self.assertTrue(self.check(dict(REPORT, note=text)).clean)

    def test_local_names_in_values_and_keys_unicode_aware(self):
        names = ['José Example']
        for text in ('JOSÉ EXAMPLE', 'jose\u0301 example', 'by José Example', 'ＪＯＳＥ\u0301 example'):
            with self.subTest(text=text):
                result = self.check(dict(REPORT, note=text), names)
                self.assertEqual([(f.kind, f.location) for f in result.findings],
                                 [(FindingKind.LOCAL_NAME, '$.note')])
        in_undeclared_key = self.check(dict(REPORT, **{'JOSÉ EXAMPLE notes': 1}), names)
        self.assertIn((FindingKind.LOCAL_NAME, '<undeclared key #1 under $>'),
                      {(f.kind, f.location) for f in in_undeclared_key.findings})
        in_map_key = self.check(dict(REPORT, values={'jose_example': 1}), ['jose_ex'])
        self.assertEqual([(f.kind, f.location) for f in in_map_key.findings],
                         [(FindingKind.LOCAL_NAME, '$.values.<key #1>')])
        self.assertTrue(self.check(REPORT, names).clean)

    def test_local_names_must_be_long_enough(self):
        for bad in (['ab'], [' a '], ['x' * 257]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                LocalNames(bad)
        self.assertNotIn('Zebulon', repr(LocalNames(['Zebulon'])))

    def test_planted_identifying_strings_never_reach_the_output(self):
        report = dict(REPORT, note=PLANTED[1], comment=PLANTED[2])
        report[PLANTED[4]] = {PLANTED[3]: [PLANTED[0]]}
        report['values'] = {'alpha': PLANTED[0]}
        result = self.check(report, ['Zebulon'])
        self.assertFalse(result.clean)
        output = render(result) + repr(result) + ''.join(repr(f) for f in result.findings)
        for planted in PLANTED + ('zebulon', 'report.json', str(self.root)):
            self.assertNotIn(planted, output)

    def test_unexpected_internal_errors_fail_closed_without_their_message(self):
        with mock.patch.object(check_module, 'inspect', side_effect=RuntimeError(PLANTED[2])):
            result = self.check(REPORT)
        self.assertEqual(kinds(result), [FindingKind.CHECK_FAILED])
        self.assertNotIn(PLANTED[2], render(result))

    def test_wording_never_claims_a_guarantee(self):
        outputs = [render(self.check(REPORT)), render(self.check(dict(REPORT, note='/x'))),
                   render(self.check(b'{'))]
        for output in outputs:
            for word in ('safe', 'private', 'guarantee', 'secure'):
                self.assertNotIn(word, output.lower())
        self.assertIn(CLEAN_LINE, outputs[0])
        self.assertNotIn(CLEAN_LINE, outputs[1])


class SanitizeTests(Workspace):

    def setUp(self):
        super().setUp()
        self.report = dict(REPORT, note='C:\\Users\\Zebulon', comment='notes by Zebulon',
                           values={'alpha': 1, 'beta': '1/1000', 'gamma': '/home/zebulon'})
        self.source = self.write_report(self.report)
        self.original_bytes = self.source.read_bytes()
        self.destination = self.out / 'report.sanitized.json'

    def sanitize(self, names=('Zebulon',), destination=None):
        return sanitize_file(self.source, destination or self.destination, self.trusted, LocalNames(names))

    def assert_nothing_published(self):
        self.assertFalse(os.path.lexists(self.destination))
        self.assertEqual(sorted(os.listdir(self.out)), [])
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_only_authorized_fields_change_and_the_copy_is_marked_and_rechecked(self):
        outcome = self.sanitize()
        self.assertTrue(outcome.published, outcome)
        self.assertEqual(self.source.read_bytes(), self.original_bytes)
        data = self.destination.read_bytes()
        copied = json.loads(data)
        expected = dict(self.report, note='<withheld>', sanitized=MARKER,
                        values={'alpha': 1, 'beta': '1/1000', 'gamma': '<withheld>'})
        del expected['comment']
        self.assertEqual(copied, expected)
        self.assertEqual(list(copied)[-1], 'sanitized')
        self.assertEqual(outcome.recheck.digest, hashlib.sha256(data).hexdigest())
        self.assertTrue(outcome.recheck.clean)
        self.assertEqual(sorted(outcome.changes), [('$.comment', 'omitted'), ('$.note', 'replaced'),
                                                   ('$.values.<key #3>', 'replaced')])
        self.assertEqual(sorted(os.listdir(self.out)), ['report.sanitized.json'])
        self.assertTrue(check_file(self.destination, self.trusted, LocalNames(['Zebulon'])).clean)
        for planted in ('Zebulon', 'zebulon', 'Users'):
            self.assertNotIn(planted, render_sanitization(outcome) + data.decode('ascii'))

    def test_a_copy_never_appears_unless_its_exact_bytes_pass_the_recheck(self):
        """The replacement itself holds a local name: the recheck fails, the temporary file is removed,
        and nothing was ever linked under the destination name."""
        links = []
        real_link = os.link

        def recording_link(source, destination):
            links.append(destination)
            return real_link(source, destination)

        with mock.patch.object(os, 'link', recording_link):
            outcome = self.sanitize(names=('Zebulon', 'withheld'))
        self.assertFalse(outcome.published)
        self.assertIs(outcome.refusal, Refusal.RECHECK)
        self.assertEqual(links, [])
        self.assertIn(FindingKind.LOCAL_NAME, [f.kind for f in outcome.unresolved])
        self.assert_nothing_published()

    def test_no_copy_while_unresolvable_findings_remain(self):
        self.source = self.write_report(dict(self.report, extra=1))
        self.original_bytes = self.source.read_bytes()
        outcome = self.sanitize()
        self.assertIs(outcome.refusal, Refusal.UNRESOLVED)
        self.assertEqual([f.kind for f in outcome.unresolved], [FindingKind.UNDECLARED_KEY])
        self.assert_nothing_published()
        self.source = self.write_report(dict(REPORT, label='zebulon'))
        self.original_bytes = self.source.read_bytes()
        self.assertIs(self.sanitize().refusal, Refusal.UNRESOLVED)  # a privacy finding with no action
        self.assert_nothing_published()

    def test_the_destination_is_never_replaced(self):
        self.destination.write_bytes(b'existing')
        self.assertIs(self.sanitize().refusal, Refusal.DESTINATION_EXISTS)
        self.assertEqual(self.destination.read_bytes(), b'existing')
        self.destination.unlink()
        with mock.patch('os.path.lexists', return_value=False):  # it appears after the early check
            self.destination.write_bytes(b'raced')
            outcome = self.sanitize()
        self.assertIs(outcome.refusal, Refusal.DESTINATION_EXISTS)
        self.assertEqual(self.destination.read_bytes(), b'raced')
        self.assertEqual(sorted(os.listdir(self.out)), ['report.sanitized.json'])

    def test_refusals_for_unknown_formats_and_missing_representations(self):
        self.source = self.write_report(dict(REPORT, kind='another report'))
        self.original_bytes = self.source.read_bytes()
        self.assertIs(self.sanitize().refusal, Refusal.NOT_CHECKED)
        self.assert_nothing_published()
        self.source = self.write_report(self.report)
        self.original_bytes = self.source.read_bytes()
        self.write_definition(definition(sanitized=None))
        self.assertIs(self.sanitize().refusal, Refusal.NO_REPRESENTATION)
        self.assert_nothing_published()

    def test_the_destination_name_must_carry_the_declared_suffix(self):
        outcome = self.sanitize(destination=self.out / 'report-copy.json')
        self.assertIs(outcome.refusal, Refusal.DESTINATION_NAME)
        self.assert_nothing_published()


class ReviewCorrectionTests(Workspace):
    """Regressions for the PR #46 review findings P-I1 to P-I5."""

    def test_p_i1_malformed_definitions_give_definition_invalid_without_an_exception(self):
        root = DEFINITION['root']
        cases = {
            'list reference': definition(root={**root, 'properties': {**root['properties'], 'x': {'ref': []}}}),
            'repetition too large for re': definition(categories={**DEFINITION['categories'], 'label': {
                'pattern': 'a{99999999999}', 'max_length': 8, 'free_text': False}}),
            'list marker value': definition(sanitized={**DEFINITION['sanitized'], 'marker_value': [MARKER]}),
            'list category name': definition(types={'note': {'type': 'string', 'category': ['free']}}),
            'object pattern': definition(categories={**DEFINITION['categories'], 'label': {
                'pattern': {}, 'max_length': 8, 'free_text': False}}),
        }
        for name, raw in cases.items():
            with self.subTest(name):
                self.write_definition(raw)
                result = self.check(REPORT)
                self.assertEqual(kinds(result), [FindingKind.DEFINITION_INVALID])
                code, out, err = self.run_cli(str(self.write_report(REPORT)))
                self.assertEqual(code, 1)
                self.assertNotIn('Traceback', out + err)
                self.assertIn('definition_invalid', out)

    def test_p_i1_unforeseen_errors_are_normalized_at_the_definition_boundary(self):
        with mock.patch.object(definition_module, 'build_definition', side_effect=KeyError(PLANTED[2])):
            with self.assertRaises(DefinitionError) as caught:
                load_definitions(self.trusted)
            result = self.check(REPORT)
        self.assertNotIn(PLANTED[2], str(caught.exception))
        self.assertEqual(kinds(result), [FindingKind.DEFINITION_INVALID])

    def test_p_i2_a_names_file_with_a_byte_order_mark_still_finds_the_first_name(self):
        names = self.root / 'names.txt'
        names.write_bytes('\ufeffZebulon\r\nSecond Name\r\n'.encode('utf-8'))  # PowerShell 5.1 Set-Content -Encoding UTF8
        report = str(self.write_report(dict(REPORT, note='by Zebulon')))
        code, out, _ = self.run_cli(report, '--names-file', str(names))
        self.assertEqual(code, 1)
        self.assertIn('$.note  local_name', out)
        self.assertIn('2 local names', out)
        self.assertNotIn(CLEAN_LINE, out)

    def test_p_i3_pattern_matched_map_keys_are_shown_by_ordinal(self):
        report = dict(REPORT, values={'alpha': 1, 'privatekey': '/x'})
        result = self.check(report)
        self.assertEqual([(f.kind, f.location) for f in result.findings],
                         [(FindingKind.PATH_LIKE_TEXT, '$.values.<key #2>')])
        self.assertNotIn('privatekey', render(result))

    def test_p_i3_enumerated_map_keys_stay_readable_unless_they_hold_a_local_name(self):
        report = dict(REPORT, counts={'alpha': 1, 'beta': 10})
        self.assertEqual([(f.kind, f.location) for f in self.check(report).findings],
                         [(FindingKind.OUT_OF_RANGE, '$.counts.beta')])
        withheld = self.check(report, ['bet'])
        self.assertEqual({(f.kind, f.location) for f in withheld.findings},
                         {(FindingKind.OUT_OF_RANGE, '$.counts.<key #2>'),
                          (FindingKind.LOCAL_NAME, '$.counts.<key #2>'),
                          (FindingKind.LOCAL_NAME, '$.values.<key #2>')})  # the pattern-matched key beta too

    def test_p_i3_a_declared_name_holding_a_local_name_is_shown_by_ordinal(self):
        result = self.check(dict(REPORT, ratio='/x'), ['ratio'])
        self.assertEqual({(f.kind, f.location) for f in result.findings},
                         {(FindingKind.OUT_OF_CATEGORY, '$.<key #3>'), (FindingKind.PATH_LIKE_TEXT, '$.<key #3>'),
                          (FindingKind.LOCAL_NAME, '$.<key #3>')})
        self.assertNotIn('ratio', render(result).lower())
        source = self.write_report(dict(REPORT, note='/home/zebulon'))
        outcome = sanitize_file(source, self.out / 'r.sanitized.json', self.trusted, LocalNames(['note']))
        self.assertIs(outcome.refusal, Refusal.UNRESOLVED)  # a key holding a name has no authorized action
        text = render(outcome.original) + render_sanitization(outcome)
        self.assertNotIn('note', text.lower())
        self.assertNotIn('zebulon', text.lower())

    def test_p_i3_a_missing_property_holding_a_local_name_is_shown_by_definition_order(self):
        """PR #46 re-review: a missing name has no place in the report, so its reference is its position among
        the object's declared properties (note is the 5th)."""
        report = dict(REPORT, comment='/home/zebulon')
        del report['note']
        result = self.check(report, ['note'])
        self.assertEqual({(f.kind, f.location) for f in result.findings},
                         {(FindingKind.MISSING_KEY, '$.<missing property #5>'),
                          (FindingKind.PATH_LIKE_TEXT, '$.comment')})
        self.assertIn((FindingKind.MISSING_KEY, '$.note'), {(f.kind, f.location) for f in self.check(report).findings})
        source = self.write_report(report)
        outcome = sanitize_file(source, self.out / 'r.sanitized.json', self.trusted, LocalNames(['note']))
        self.assertIs(outcome.refusal, Refusal.UNRESOLVED)
        self.assertEqual([(f.kind, f.location) for f in outcome.unresolved],
                         [(FindingKind.MISSING_KEY, '$.<missing property #5>')])
        for text in (render(result), render(outcome.original) + render_sanitization(outcome)):
            self.assertIn('<missing property #5>', text)
            self.assertNotIn('note', text.lower())
            self.assertNotIn('zebulon', text.lower())

    def test_p_i3_usage_errors_never_repeat_the_arguments(self):
        for argv in (['--bogus=/home/zebulon'], [], [str(self.root / 'r.json'), 'C:\\Users\\Zebulon']):
            with self.subTest(argv=argv):
                code, out, err = self.run_cli(*argv)
                self.assertEqual(code, 2)
                self.assertEqual(err, cli.USAGE_ERROR + '\n')
                self.assertNotIn('ebulon', out + err)

    def test_p_i4_sanitization_keeps_every_number_literal_exactly(self):
        literals = ['0.123456789012345678901', '1E5', '-0.0', '1.0']
        data = ('{"kind": "test report", "revision": 1, "ratio": "47296/3", "pair": "media/a", '
                '"note": "/home/zebulon", "label": "alpha", "count": -0, '
                '"values": {"alpha": 10, "beta": "1/1000", "gamma": "text"}, '
                '"items": [' + ', '.join(literals) + '], "flag": true, "nothing": null}').encode('ascii')
        source = self.write_report(data)
        destination = self.out / 'r.sanitized.json'
        outcome = sanitize_file(source, destination, self.trusted)
        self.assertTrue(outcome.published, outcome)
        self.assertEqual(outcome.changes, (('$.note', 'replaced'),))
        copied = destination.read_text(encoding='ascii')
        for literal in literals + ['"count": -0,', '"alpha": 10']:
            self.assertIn(literal, copied)
        self.assertEqual(json.loads(copied), dict(json.loads(data), note='<withheld>', sanitized=MARKER))
        self.assertEqual(copied, json.dumps(dict(json.loads(data), note='<withheld>', sanitized=MARKER), indent=2)
                         .replace('0.12345678901234568', literals[0]).replace('100000.0', '1E5')
                         .replace('"count": 0', '"count": -0') + '\n')

    def test_p_i5_the_file_itself_is_read_no_further_than_the_limit_plus_one_byte(self):
        path = self.write_report(b' ' * 100_000)
        offsets, streams = [], []
        real_open = builtins.open

        class Recording:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.stream.close()

            def read(self, size):
                chunk = self.stream.read(size)
                offsets.append(os.lseek(self.stream.fileno(), 0, os.SEEK_CUR))  # where the file really is
                return chunk

        def recording_open(*args, **kwargs):
            stream = real_open(*args, **kwargs)
            streams.append(stream)
            return Recording(stream)

        with mock.patch.object(safe_json, 'open', recording_open, create=True):
            with self.assertRaises(safe_json.ReadingStop):
                safe_json.read_bounded(path, 4096)
        self.assertIsInstance(streams[0], io.RawIOBase)
        self.assertEqual(max(offsets), 4097)


class FakeTerminal(io.StringIO):
    def isatty(self):
        return True


class CommandTests(Workspace):

    def test_exit_status_and_summary(self):
        code, out, _ = self.run_cli(str(self.write_report(REPORT)))
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith('Privacy check complete\n [ok] Recognized report and revision'))
        code, out, _ = self.run_cli(str(self.write_report(dict(REPORT, note='/x'))))
        self.assertEqual(code, 1)

    def test_names_file_and_errors_never_echo_names(self):
        names = self.root / 'names.txt'
        names.write_text('Zebulon\n\n', encoding='utf-8')
        code, out, _ = self.run_cli(str(self.write_report(dict(REPORT, note='Zebulon'))), '--names-file', str(names))
        self.assertEqual(code, 1)
        self.assertIn('local_name', out)
        self.assertNotIn('Zebulon', out)
        code, _, err = self.run_cli(str(self.write_report(REPORT)), '--name', 'Zb')
        self.assertEqual(code, 2)
        self.assertNotIn('Zb', err)
        names.write_bytes(b'\xff')
        self.assertEqual(self.run_cli(str(self.write_report(REPORT)), '--names-file', str(names))[0], 2)

    def test_reveal_needs_a_terminal_and_a_typed_confirmation(self):
        report = str(self.write_report(dict(REPORT, note='C:\\Users\\Zebulon')))
        code, out, _ = self.run_cli(report, '--reveal')
        self.assertIn('Reveal skipped', out)
        self.assertNotIn('Zebulon', out)
        terminal = FakeTerminal()
        code, out, _ = self.run_cli(report, '--reveal', stdin=FakeTerminal('no\n'), stdout=terminal)
        self.assertIn('Nothing revealed', out)
        self.assertNotIn('Zebulon', out)
        code, out, _ = self.run_cli(report, '--reveal', stdin=FakeTerminal('reveal\n'), stdout=FakeTerminal())
        self.assertIn('Terminal recording, scrollback and any external capture, report capture included', out)
        self.assertIn('NOT SHAREABLE', out)
        self.assertIn("'C:\\\\Users\\\\Zebulon'", out)  # escaped, never raw control or non-ASCII text
        self.assertEqual(code, 1)

    def test_sanitized_copy_from_the_command(self):
        report = str(self.write_report(dict(REPORT, note='/home/zebulon')))
        destination = self.out / 'r.sanitized.json'
        code, out, _ = self.run_cli(report, '--sanitized-copy', str(destination))
        self.assertEqual(code, 0)
        self.assertIn('Sanitized copy written', out)
        self.assertNotIn('zebulon', out)
        code, out, _ = self.run_cli(report, '--sanitized-copy', str(destination))
        self.assertEqual(code, 1)
        self.assertIn('No sanitized copy written', out)


class IsolationTests(unittest.TestCase):
    ALLOWED = {'argparse', 'copy', 'dataclasses', 'enum', 'hashlib', 'json', 'math', 'os', 'pathlib', 're',
               'secrets', 'sys', 'unicodedata'}

    def test_engine_imports_only_the_standard_library_and_itself(self):
        modules = sorted(ENGINE_DIR.glob('*.py'))
        self.assertGreater(len(modules), 5)
        for module in modules:
            tree = ast.parse(module.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level >= 1:
                        continue
                    names = [node.module]
                else:
                    continue
                for name in names:
                    with self.subTest(module=module.name, name=name):
                        self.assertIn(name.split('.')[0], self.ALLOWED)

    def test_no_network_is_used(self):
        def refuse(*args, **kwargs):
            raise AssertionError('network use')

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(socket, 'socket', refuse), \
                mock.patch.object(socket, 'create_connection', refuse), \
                mock.patch.object(socket, 'getaddrinfo', refuse):
            root = Path(tmp)
            (root / 'd').mkdir()
            (root / 'd' / 'test.json').write_text(json.dumps(DEFINITION), encoding='utf-8')
            report = root / 'r.json'
            report.write_bytes(encoded(dict(REPORT, note='https://example.invalid/x')))
            self.assertFalse(check_file(report, root / 'd').clean)
            self.assertTrue(sanitize_file(report, root / 'r.sanitized.json', root / 'd').published)


if __name__ == '__main__':
    unittest.main()
