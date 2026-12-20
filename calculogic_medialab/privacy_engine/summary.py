"""The short summary of a check and of a sanitization (format sections 10 and 11).

Only safe locations, finding kinds and fixed explanations appear; never a report value, key text, file name,
path, local name or exception message. Markers are ASCII so that every console can show them. The wording never
claims that a report is safe or private.
"""
from .findings import Group

MAX_PER_GROUP = 50
CLEAN_LINE = 'No issues detected within the scope of this check.'
_ORDER = (Group.READING, Group.DEFINITIONS, Group.RECOGNITION, Group.STRUCTURE, Group.PRIVACY, Group.ENGINE)


def _count(n, word='finding'):
    return f'{n} {word}' + ('' if n == 1 else 's')


def _privacy_scope(result):
    return f'path-like text; {_count(result.local_name_count, "local name")}'


def render(result):
    lines = ['Privacy check complete']
    if result.recognized:
        lines.append(f' [ok] Recognized report and revision (definition {result.definition})')
    elif result.in_group(Group.RECOGNITION):
        lines.append(' [!!] Recognized report and revision: no trusted definition matches')
    else:
        lines.append(' [!!] Recognized report and revision: not reached')
    structure = result.in_group(Group.STRUCTURE)
    if not result.structure_checked:
        lines.append(' [--] Structure and permitted values: not checked')
    elif structure:
        lines.append(f' [!!] Structure and permitted values: {_count(len(structure))}')
    else:
        lines.append(' [ok] Structure and permitted values checked')
    privacy = result.in_group(Group.PRIVACY)
    if not result.privacy_checked:
        lines.append(' [--] Additional privacy checks: not run')
    elif privacy:
        lines.append(f' [!!] Additional privacy findings: {_count(len(privacy))} ({_privacy_scope(result)})')
    else:
        lines.append(f' [ok] No additional privacy findings ({_privacy_scope(result)})')
    if result.clean:
        lines.append(CLEAN_LINE)
    else:
        lines.append(f'Not clean: {_count(len(result.findings))} need your decision.')
    lines.append(f'Report: sha256:{result.digest}' if result.digest else 'Report: not read in full')
    if result.digest:
        lines.append('This result applies only to the file with this digest. If the file changes, check it again.')
    if result.clean:
        lines.append('Review this summary and confirm this is the report you intend to share.')
    else:
        lines.extend(render_findings(result.findings))
    return '\n'.join(lines) + '\n'


def render_findings(findings):
    lines = ['Findings:'] if findings else []
    for group in _ORDER:
        members = [f for f in findings if f.group is group]
        if not members:
            continue
        lines.append(f' {group.value}')
        for finding in members[:MAX_PER_GROUP]:
            lines.append(f'  {finding.location}  {finding.kind.value}: {finding.explanation}')
        if len(members) > MAX_PER_GROUP:
            lines.append(f'  ... and {len(members) - MAX_PER_GROUP} more {group.value.lower()} findings')
    return lines


def render_sanitization(outcome):
    if outcome.published:
        lines = ['Sanitized copy written. It is marked as sanitized and is not unmodified evidence.',
                 f'Changed: {len(outcome.changes)}']
        lines.extend(f'  {location}  {action}' for location, action in outcome.changes)
        lines.append(f'Copy: sha256:{outcome.recheck.digest}')
        lines.append('The copy was rechecked from its exact bytes: ' + CLEAN_LINE)
        lines.append('Review this summary and confirm this is the copy you intend to share.')
    else:
        lines = [f'No sanitized copy written: {outcome.refusal.explanation}']
        if outcome.unresolved:
            lines.append('Unresolved:')
            lines.extend(render_findings(outcome.unresolved)[1:])
    return '\n'.join(lines) + '\n'
