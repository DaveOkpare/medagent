"""Reading a laboratory result off the page, the way a clinician reads one.

A result is written as a human writes it -- `13.5 g/dL`, `4,800 cells/uL`, `<5`, `1:320`, `Positive` --
and beside it the range it is judged against. Reading the two together is how you know whether the
result is abnormal, so it belongs in one place rather than in each check that needs it.

Not every result compares as a number. A titre is a ratio and a viral load is an exponent; both are
returned as unreadable rather than guessed at, because guessing would flag a raised titre as normal.
"""

import re
from typing import Optional

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# The dash between a range's two limits, in every form this corpus writes it: a hyphen-minus, a
# non-breaking hyphen, a figure dash, an en dash or an em dash. They are one dash to read, and a
# range whose dash is not recognised is a range no result can be compared against at all.
A_DASH = r"[-\u2010\u2011\u2012\u2013\u2014]"
# A limit may be signed on either side of zero: a base excess is judged against `-2 to +2`, and a
# band whose upper limit carries a plus is a band no result can be compared against at all.
A_LIMIT = r"([-+]?\d[\d,]*(?:\.\d+)?)"
BAND = re.compile(r"^\s*" + A_LIMIT + r"\s*(?:" + A_DASH + r"|to)\s*" + A_LIMIT)
ONE_SIDED = re.compile(r"^\s*(<=|>=|[<>≤≥])\s*(-?\d[\d,]*(?:\.\d+)?)")
# An upper limit, as against a lower one: `< 5` means anything at or above five is abnormal.
UPPER_LIMITS = ("<", "<=", "≤")
# A titre is a ratio, and `1:320` is a higher one than `1:80` without reading that way digit by digit.
A_RATIO = re.compile(r":")
# An exponent is only a problem when the two sides carry different ones: `2.5 x10^5` is larger than
# `2,000` and does not read that way, but `5.8 x10^12/L` against `4.5-5.5 x10^12/L` is two numbers on
# the same scale and compares exactly as it looks. The multiplication sign is read as an `x`: a white
# count of `14 ×10⁹/L` against `4.0-11.0 x10⁹/L` has one scale and was read as having two.
AN_EXPONENT = re.compile(r"[x\u00d7]\s*10\s*\^?\s*([0-9\u2070-\u2079]+)", re.I)
SUPERSCRIPTS = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079",
                             "0123456789")


def the_scale_of(written: str) -> Optional[str]:
    """The exponent a result is written on, or `None` when it is written on none."""
    found = AN_EXPONENT.search(written)
    return found.group(1).translate(SUPERSCRIPTS) if found else None


def on_the_same_scale(value: str, limits: str) -> bool:
    """Whether a result and its range are two numbers that compare as they look."""
    if A_RATIO.search(value) or A_RATIO.search(limits):
        return False
    return the_scale_of(value) == the_scale_of(limits)


def reading(written: object) -> Optional[float]:
    """The number in a written result, or `None` when it holds none.

    Args:
        written: A result or a limit as it is recorded, e.g. `'4,800 cells/uL'`.

    Returns:
        The number, with any thousands separators removed.
    """
    found = NUMBER.search(str(written or ""))
    return float(found.group(0).replace(",", "")) if found else None


def outside_range(written_value: object, written_range: object) -> Optional[bool]:
    """Whether a result falls outside the range recorded beside it.

    The two are compared as numbers on one scale, so they must already be written in one unit. A
    result of `14 g/dL` against a range of `110-150 g/L` is a normal haemoglobin and reads as an
    abnormal one here, which is `let_a_range_be_written_in_the_unit_its_result_is`'s work and not
    this reading's.

    Args:
        written_value: The result as recorded.
        written_range: The reference range as recorded, either a band or a single limit.

    Returns:
        Whether the result is abnormal, or `None` when the two cannot be compared as numbers.
    """
    value, limits = str(written_value or ""), str(written_range or "")
    if not on_the_same_scale(value, limits):
        return None
    measured = reading(value)
    if measured is None:
        return None
    band = BAND.match(limits)
    if band:
        return not reading(band.group(1)) <= measured <= reading(band.group(2))
    sided = ONE_SIDED.match(limits)
    if sided is None:
        return None
    limit = reading(sided.group(2))
    return measured > limit if sided.group(1) in UPPER_LIMITS else measured < limit
