"""Media Lab's privacy check: its slice A definition and its entry point (issue #40).

The positive fixture, tests/privacy_fixtures/slice_a_report_r1.json, is synthetic. It is the output of the
reviewed slice A report script (docs/MEDIA_TIMELINE_EVIDENCE.md, Appendix D) for a short synthetic recording
(60 fps video and three AAC tracks, generated with FFmpeg test sources), with forms that short recording did not
produce added by hand: grid examples (one with the residual 47296/3), side data examples, a continuity example
with the gap 21/1000, an unknown value with a coordinate and missing inputs, and a distribution-style tool
version. It holds no recording, path or personal data.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from calculogic_medialab import privacy_check
from calculogic_medialab.privacy_engine import FindingKind, LocalNames, check_file, load_definitions, \
    sanitize_file, validate_definition_file

REPOSITORY = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / 'privacy_fixtures' / 'slice_a_report_r1.json'
DEFINITION = privacy_check.DEFINITIONS_DIR / 'slice_a_report_r1.json'


def fixture():
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


class SliceADefinitionTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def check(self, report, names=()):
        path = self.root / 'report.json'
        path.write_text(json.dumps(report, indent=1), encoding='utf-8')
        return check_file(path, privacy_check.DEFINITIONS_DIR, LocalNames(names))

    def test_the_definition_validates_against_the_format(self):
        definition = validate_definition_file(DEFINITION)
        self.assertEqual(definition.name, 'media-lab-slice-a-report-r1')
        self.assertEqual(dict(definition.recognition), {
            'report': 'Media Lab slice A research report; not a Media Lab format', 'report_revision': 1})
        self.assertEqual([d.name for d in load_definitions(privacy_check.DEFINITIONS_DIR)], [definition.name])

    def test_the_representative_synthetic_report_is_clean(self):
        text = FIXTURE.read_text(encoding='utf-8')
        for value in ('"1/1000"', '"21/1000"', '"47296/3"'):
            self.assertIn(value, text)
        result = check_file(FIXTURE, privacy_check.DEFINITIONS_DIR)
        self.assertTrue(result.clean, result.findings)
        self.assertEqual(result.digest, hashlib.sha256(FIXTURE.read_bytes()).hexdigest())

    def test_free_text_paths_and_local_names_are_found(self):
        report = fixture()
        report['system'] = 'C:/Users/someone'
        report['streams'][0]['metadata']['codec_name']['value'] = 'take by Someone'
        result = self.check(report, ['someone'])
        found = {(f.kind, f.location) for f in result.findings}
        self.assertEqual(found, {
            (FindingKind.PATH_LIKE_TEXT, '$.system'), (FindingKind.LOCAL_NAME, '$.system'),
            (FindingKind.LOCAL_NAME, '$.streams[0].metadata.codec_name.value'),
        })

    def test_unexpected_structure_is_not_clean(self):
        report = fixture()
        report['streams'][1]['decoded']['frame_count']['note'] = 'x'
        report['format']['not_a_quantity'] = {'tier': 'reported', 'value': 1}
        del report['passes']['packets']
        found = {(f.kind, f.location) for f in self.check(report).findings}
        self.assertEqual(found, {
            (FindingKind.NO_PERMITTED_FORM, '$.streams[1].decoded.frame_count'),
            (FindingKind.OUT_OF_CATEGORY, '$.format.<key #5>'),
            (FindingKind.MISSING_KEY, '$.passes.packets'),
        })

    def test_free_text_can_be_withheld_in_a_marked_copy(self):
        report = fixture()
        report['provider'] = 'ffprobe at /opt/someone'
        source = self.root / 'report.json'
        source.write_text(json.dumps(report, indent=1), encoding='utf-8')
        destination = self.root / 'report.sanitized.json'
        outcome = sanitize_file(source, destination, privacy_check.DEFINITIONS_DIR, LocalNames(['someone']))
        self.assertTrue(outcome.published, outcome)
        copied = json.loads(destination.read_text(encoding='ascii'))
        self.assertEqual(copied['provider'], '<withheld>')
        self.assertEqual(copied['sanitized'],
                         'Sanitized copy made by the local privacy check; not unmodified evidence')
        del copied['sanitized']
        report['provider'] = '<withheld>'
        self.assertEqual(copied, report)


class EntryPointTests(unittest.TestCase):

    def run_module(self, *arguments):
        return subprocess.run([sys.executable, '-m', 'calculogic_medialab.privacy_check', *arguments],
                              cwd=REPOSITORY, capture_output=True, text=True, timeout=60)

    def test_python_m_entry_point(self):
        completed = self.run_module(str(FIXTURE))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.splitlines()[:5], [
            'Privacy check complete',
            ' [ok] Recognized report and revision (definition media-lab-slice-a-report-r1)',
            ' [ok] Structure and permitted values checked',
            ' [ok] No additional privacy findings (path-like text; 0 local names)',
            'No issues detected within the scope of this check.',
        ])
        self.assertIn('Report: sha256:' + hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), completed.stdout)

    def test_no_option_names_a_definition(self):
        completed = self.run_module(str(FIXTURE), '--definition', str(DEFINITION))
        self.assertEqual(completed.returncode, 2)


if __name__ == '__main__':
    unittest.main()
