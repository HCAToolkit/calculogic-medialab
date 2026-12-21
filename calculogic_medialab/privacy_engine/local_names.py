"""Names the owner supplies locally for one run (format section 8).

Names and text are both normalized with NFKC and case folding, then compared as substrings, so the match is
case-insensitive and Unicode-aware (composed and decomposed accents, full-width forms). Names are held only in
memory: nothing here, and nothing that uses them, writes a name to any output, file or finding.
"""
import unicodedata

MIN_LENGTH = 3
MAX_LENGTH = 256
MAX_NAMES = 256


def normalize(text):
    return unicodedata.normalize('NFKC', unicodedata.normalize('NFKC', text).casefold())


class LocalNames:
    __slots__ = ('_names',)

    def __init__(self, names=()):
        normalized = []
        for name in names:
            if type(name) is not str:
                raise ValueError('a local name must be text')
            folded = normalize(name.strip())
            if not MIN_LENGTH <= len(folded) <= MAX_LENGTH:
                raise ValueError(f'each local name must be {MIN_LENGTH} to {MAX_LENGTH} characters')
            if folded not in normalized:
                normalized.append(folded)
        if len(normalized) > MAX_NAMES:
            raise ValueError(f'at most {MAX_NAMES} local names')
        self._names = tuple(normalized)

    def __len__(self):
        return len(self._names)

    def __repr__(self):  # never the names themselves
        return f'LocalNames(<{len(self._names)} names>)'

    def found_in(self, text):
        if not self._names:
            return False
        folded = normalize(text)
        return any(name in folded for name in self._names)
