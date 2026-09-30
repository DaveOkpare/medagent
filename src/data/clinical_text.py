"""Folding clinical prose to what every way of writing it has in common.

This corpus writes clinical text the way a typeset document does -- non-breaking hyphens, narrow
spaces -- and in both British and American spelling, by design. Those are differences in orthography,
not in meaning: `Mean Cell Haemoglobin` and `Mean Cell Hemoglobin` are one measurement, and a check
that reads them as two reports a complete panel as missing half its parameters.

Nothing stored is folded. The fold exists only so a comparison turns on the words rather than on how
they were typed.
"""

import re

# A report writes a gas as pCO₂ and a bicarbonate as HCO₃⁻, with the digits set as subscripts. Those
# are the same names as pCO2 and HCO3-, and a fold that drops them reads a complete blood gas as missing
# every parameter it reports.
SUBSCRIPT_DIGITS = "₀₁₂₃₄₅₆₇₈₉"
SUPERSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
HYPHENS = "‐‑‒–—−⁻₋"
THIN_SPACES = "    "
# A power of ten is written with an x, a multiplication sign or a dot, and sometimes with a caret in
# front of the exponent. They are one unit.
MULTIPLICATION = str.maketrans({"\u00d7": "x", "\u22c5": "x", "\u00b7": "x", "*": "x"})
TYPOGRAPHY = str.maketrans(
    {character: "-" for character in HYPHENS}
    | {character: " " for character in THIN_SPACES}
    | {character: str(digit) for digit, character in enumerate(SUBSCRIPT_DIGITS)}
    | {character: str(digit) for digit, character in enumerate(SUPERSCRIPT_DIGITS)})
# British clinical spelling to American, since both appear and the corpus asks notes for the British
# forms while the schema's own field names use the American ones.
SPELLINGS = (("haem", "hem"), ("oe", "e"), ("ae", "e"))
BRACKETED = re.compile(r"\(([^)]*)\)")
QUALIFIED = re.compile(r"\s[-\u2010-\u2015]\s|:")


def in_plain_characters(text: object) -> str:
    """The same text with its typographic characters written plainly, character for character.

    The corpus writes non-breaking hyphens, narrow spaces and subscript digits, so a sentence quoted
    anywhere else will not match it byte for byte. This folds only those characters, leaving the length
    of the text and every position in it exactly as they were, which is what lets a caller find a
    sentence here and splice into the original there.

    Args:
        text: Clinical prose.

    Returns:
        The text with each typographic character replaced by its plain equivalent.
    """
    return str(text or "").translate(TYPOGRAPHY)


def folded(text: object) -> str:
    """The text reduced to what two spellings of it have in common.

    Punctuation is left alone, because a recorded value is text too and `9.1` is not `9 1`.

    Args:
        text: Clinical prose, a measurement's name, or a recorded value.

    Returns:
        Lower-cased, with typographic characters and British spellings folded and runs of whitespace
        collapsed.
    """
    settled = " ".join(in_plain_characters(text).lower().split())
    for british, american in SPELLINGS:
        settled = settled.replace(british, american)
    return settled


def as_value(text: object) -> str:
    """The text reduced to what two writings of one measurement have in common.

    Whitespace goes entirely, because `32%` and `32 %` are one result and a comparison that reads them
    as two refuses a report for spacing. So does the way a power of ten is written: `x10^9/L`, `x10⁹/L`
    and `×10⁹/L` are one unit, and the superscript has already folded to a digit by this point.

    Args:
        text: A recorded value, as it is written.

    Returns:
        The folded form reduced to what two writings of one measurement share, for comparison only.
    """
    settled = folded(text).translate(MULTIPLICATION).replace("^", "")
    return "".join(settled.split())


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
    # A report can put a heading in front of the measurement -- `Electrolytes - Sodium` -- and the
    # measurement is what it names, so the part after the last separator counts as well. The raw text is
    # split, since folding turns the separator into a space first.
    tail = as_name(QUALIFIED.split(BRACKETED.sub(" ", written))[-1])
    return frozenset({as_name(written), as_name(BRACKETED.sub(" ", written)), tail, *inside} - {""})
