"""Generic local privacy check for shared report files (issue #40).

Contract: docs/PRIVACY_RULE_DEFINITION_FORMAT.md. The engine knows no report format: a consumer passes the
directory of its trusted rule definitions. It imports only the standard library and its own modules (relative
imports), never the network, so it can be extracted with its history when a second consumer needs it.
"""
from .check import CheckResult, check_bytes, check_file
from .definition import Definition, DefinitionError, load_definitions, validate_definition_file
from .findings import Finding, FindingKind, Group
from .local_names import LocalNames
from .sanitize import Refusal, SanitizeOutcome, sanitize_file

__all__ = [
    'CheckResult', 'Definition', 'DefinitionError', 'Finding', 'FindingKind', 'Group', 'LocalNames', 'Refusal',
    'SanitizeOutcome', 'check_bytes', 'check_file', 'load_definitions', 'sanitize_file', 'validate_definition_file',
]
