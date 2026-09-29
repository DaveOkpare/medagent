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
BAND = re.compile(r"^\s*(-?\d[\d,]*(?:\.\d+)?)\s*(?:[-–—]|to)\s*(-?\d[\d,]*(?:\.\d+)?)")
ONE_SIDED = re.compile(r"^\s*(<=|>=|[<>≤≥])\s*(-?\d[\d,]*(?:\.\d+)?)")
# An upper limit, as against a lower one: `< 5` means anything at or above five is abnormal.
UPPER_LIMITS = ("<", "<=", "≤")
# A ratio or an exponent does not compare as a plain number: `1:320` is a higher titre than `1:80`,
# and `2.5 x10^5` is larger than `2,000`, but neither reads that way digit by digit.
NOT_A_PLAIN_NUMBER = re.compile(r":|\^|x\s*10")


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

    Args:
        written_value: The result as recorded.
        written_range: The reference range as recorded, either a band or a single limit.

    Returns:
        Whether the result is abnormal, or `None` when the two cannot be compared as numbers.
    """
    value, limits = str(written_value or ""), str(written_range or "")
    if NOT_A_PLAIN_NUMBER.search(value) or NOT_A_PLAIN_NUMBER.search(limits):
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
