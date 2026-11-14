"""Keep each visit's lab panels in a file of their own, parallel to the visits they belong to.

A visit's `lab_results` is the list of panels that visit reported. Measured today they run to
25.2 MB over 7,394 visits -- 46% of `emr.json` and the single largest field in it -- against
GitHub's 50 MB recommendation, which `emr.json` passed some time ago. The panels therefore get a
file of their own, and the record keeps the visits.

The address is positional. A visit's `event_index` does not say where in the list it sits: 398
records number their visits from something other than one, so indexing by `event_index` would
file a panel under a visit that is not the one it was drawn at. What is always true is that a
record's visits are a list, so each record's panels are stored as a list of the same length, the
nth entry holding the nth visit's panels. Reassembly checks that length and refuses a file that
has drifted from the record it belongs to, which is the one way this split can go wrong.

`the_panels_unlinked` takes the panels out and `the_panels_relinked` puts them back. The pair
round-trips, so the panels can be stored apart and joined by whoever reads the record.
"""

from typing import Any, Dict, List

THE_PANELS_THEMSELVES = "lab_results"


def the_panels_unlinked(records: Dict[str, Any]) -> Dict[str, List[Any]]:
    """Take the panels out of one cohort's records, in place.

    Args:
        records: The cohort's records, keyed by record number, corrected in place.

    Returns:
        The panels that were taken out, one list per record, as long as that record's visits.
    """
    taken = {}
    for mrn, visits in records.items():
        if any(THE_PANELS_THEMSELVES in visit for visit in visits):
            taken[mrn] = [visit.pop(THE_PANELS_THEMSELVES, []) for visit in visits]
    return taken


def the_panels_relinked(records: Dict[str, Any], panels: Dict[str, List[Any]]) -> int:
    """Put the panels back into the visits they were drawn at, in place.

    Args:
        records: The cohort's records, corrected in place.
        panels: The panels, one list per record.

    Returns:
        How many visits were given their panels.

    Raises:
        ValueError: If the panels name a record these records do not hold, or hold a different
            number of visits than the record does.
    """
    unknown = sorted(set(panels) - set(records))
    if unknown:
        msg = (f"{len(unknown)} record(s) of stored panels name a record the cohort does not "
               f"hold, starting {unknown[:3]}")
        raise ValueError(msg)
    crossed = [mrn for mrn, held in panels.items() if len(held) != len(records[mrn])]
    if crossed:
        msg = (f"{len(crossed)} record(s) hold a different number of visits than their stored "
               f"panels do, starting {crossed[:3]}")
        raise ValueError(msg)
    given = 0
    for mrn, held in panels.items():
        for visit, drawn in zip(records[mrn], held):
            visit[THE_PANELS_THEMSELVES] = drawn
            given += 1
    return given
