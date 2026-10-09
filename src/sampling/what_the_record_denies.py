"""
Tells a finding a record reports from one it rules out.

A clinical note spends as many words on what it did not find as on what it did. "No peripheral
oedema" is the commonest sentence in a cardiovascular examination; "no melaena, no haematemesis, no
bleeding" is how every gastrointestinal history is taken. Searched for a word, a record answers yes
to almost everything, because the word is there either way.

Two of this corpus's sweeps looked for a mechanism that way and so found one everywhere. Every one
of the twenty-three weight swings over ten kilograms was licensed by a note saying the patient had
no oedema, and the haemoglobin sweep held nothing at all because a thousand visits recording no
bleeding counted as visits recording a bleed.

What makes the difference is the few words in front of the match. They are checked here, in one
place, because the two sweeps were wrong in the same way and a third would have been.

Usage:
    from sampling.what_the_record_denies import reports_it
"""

import re

# How a note rules a finding out. A hyphen joins two words into one qualifier and this corpus
# writes it with a non-breaking one, so "No lower-extremity oedema" has to read as a denial exactly
# as "No pedal oedema" does.
RULED_OUT = re.compile(
    r"(?:\bno\b|\bnot\b|\bnor\b|without|denies|denied|\bnil\b|free of|absent|resolved"
    r"|negative for|no sign of|no evidence of|no history of|ruled out)"
    r"(?:[\s‐-―-]+\w+){0,4}[\s‐-―-]*$", re.I)
# How many characters in front of a finding are read for a denial of it. Four words and the spaces
# between them, which is as far as "no evidence of ongoing" reaches.
THE_WORDS_BEFORE_IT = 52


def reports_it(written: str, at: int) -> bool:
    """Whether a record reports the finding at this position rather than ruling it out.

    Args:
        written: The passage the finding was found in.
        at: Where in the passage the finding starts.

    Returns:
        `True` where the record reports the finding, `False` where it rules it out.
    """
    return not RULED_OUT.search(written[max(0, at - THE_WORDS_BEFORE_IT):at])


def reported_in(written: str, finding: re.Pattern) -> bool:
    """Whether a record reports a finding anywhere, past every place it rules one out.

    Args:
        written: The passage to read.
        finding: What to look for.

    Returns:
        Whether the passage reports the finding at least once.
    """
    return any(reports_it(written, found.start()) for found in finding.finditer(written))
