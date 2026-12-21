"""The engine's fixed path-like text rules, revision 1 (format section 8).

Each rule is linear in the text's length: fixed-width regular expressions and plain token splitting, never a
pattern that rescans a long run. The rules are the same for every definition; which text they apply to is
decided by the definition's categories.
"""
import re

_BACKSLASH = '\\'
_DRIVE = re.compile(r'[A-Za-z]:[\\/]')
_ROOTED = re.compile(r'(?:^|[\s"\'=(,;:])(?:/|~/|\./|\.\./)')
_ENVIRONMENT = re.compile(r'%[A-Za-z_][A-Za-z0-9_]*%|\$\{?[A-Za-z_]')


def _slash_next_to_letter(text):
    """A slash beside a segment that holds a letter, such as media/a or N/A; 47296/3 has none."""
    for token in text.split():
        if '/' in token:
            parts = token.split('/')
            if any(any(c.isalpha() for c in part) for part in parts):
                return True
    return False


def path_like(text):
    lowered = text.lower()
    return (_BACKSLASH in text or '://' in text or 'file:' in lowered or _DRIVE.search(text) is not None
            or _ROOTED.search(text) is not None or _ENVIRONMENT.search(text) is not None
            or _slash_next_to_letter(text))
