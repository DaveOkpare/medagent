"""Folding clinical prose to what every way of writing it has in common.

This corpus writes clinical text the way a typeset document does -- non-breaking hyphens, narrow
spaces -- and in both British and American spelling, by design. Those are differences in orthography,
not in meaning: `Mean Cell Haemoglobin` and `Mean Cell Hemoglobin` are one measurement, and a check
that reads them as two reports a complete panel as missing half its parameters.

Nothing stored is folded. The fold exists only so a comparison turns on the words rather than on how
they were typed.
"""

import re

TYPOGRAPHY = str.maketrans({character: "-" for character in "‐‑‒–—−"}
                           | {character: " " for character in "    "})
# British clinical spelling to American, since both appear and the corpus asks notes for the British
# forms while the schema's own field names use the American ones.
SPELLINGS = (("haem", "hem"), ("oe", "e"), ("ae", "e"))
BRACKETED = re.compile(r"\(([^)]*)\)")


def folded(text: object) -> str:
    """The text reduced to what two spellings of it have in common.

    Punctuation is left alone, because a recorded value is text too and `9.1` is not `9 1`.

    Args:
        text: Clinical prose, a measurement's name, or a recorded value.

    Returns:
        Lower-cased, with typographic characters and British spellings folded and runs of whitespace
        collapsed.
    """
    settled = " ".join(str(text or "").translate(TYPOGRAPHY).lower().split())
    for british, american in SPELLINGS:
        settled = settled.replace(british, american)
    return settled


def as_name(text: object) -> str:
    """The text reduced to its words, for comparing one name against another.

    Args:
        text: A measurement's name, a panel's name, or a diagnosis.

    Returns:
        The folded form with everything but the letters and digits reduced to single spaces.
    """
    return re.sub(r"[^a-z0-9]+", " ", folded(text)).strip()


def spellings_of(name: object) -> frozenset:
    """Every folded form a written name could be meant as.

    A report writes a measurement as the analyser prints it: the full name, the full name with its
    abbreviation in brackets, or the abbreviation alone. All three mean the one measurement.

    Args:
        name: The measurement's name as recorded, e.g. `'Free Thyroxine (Free T4)'`.

    Returns:
        The folded forms to compare against.
    """
    written = str(name or "")
    inside = [as_name(match.group(1)) for match in BRACKETED.finditer(written)]
    return frozenset({as_name(written), as_name(BRACKETED.sub(" ", written)), *inside} - {""})
