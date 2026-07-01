"""Simple word tokeniser for BM25 (lexical) retrieval."""

import re

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    """Lowercase, then extract alphanumeric tokens.

    >>> tokenise("ACE-inhibitors reduce mortality by 34%!")
    ['ace', 'inhibitors', 'reduce', 'mortality', 'by', '34']
    """
    return _TOKEN.findall(text.lower())
