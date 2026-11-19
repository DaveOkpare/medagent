"""File every segment under a category the patient it belongs to can be in.

A chat segment carries a `category`, and four of the corpus's categories claim an age or a sex by
their names alone: Child & Pediatric Health, Adolescent Health, Geriatric & Elderly Care, and
Maternal, Reproductive & Sexual Health. `audit_session_seeds` reads each segment's category
against its patient, and seventeen segments are filed under one their patient cannot be in (twenty-one
with the four the closing paragraphs reconcile).

Sixteen are Adolescent Health on an adult. Eight are an acne management plan for a patient of
twenty-one to thirty-four, and eight a body image or disordered-eating concern for one of
twenty-two to thirty; both are conditions of any age, and both have a plain adult home in this
corpus -- dermatology for the skin, mental and behavioural health for the eating. The seventeenth
is Child & Pediatric Health on a twenty-six-year-old presenting with diphtheria, and one more in
the eval cohort is the same shape with mumps at thirty-eight: both are childhood illnesses an
unimmunised adult still catches, and both belong where the corpus files mumps for adults
twenty-seven times over, under Communicable & Infectious Diseases.

Each of these is a `Collaborative Care/Lifestyle-Change Program Development` or a
`New Case Presentation` -- the patient's own care, or the patient presenting. A segment that only
asks about a condition is a different thing and is exempt; so is one grounded in a real earlier
visit, which can be about a younger patient than the one asking.

Six of the seventeen rows have since been superseded, and the pass raised on them rather than
reading that. Each was an acne management plan, and a later re-topick moved all six onto an
obesity, a chronic heart failure and four type 2 diabetes plans, where the filing a chronic
disease takes is right and the row's own correction no longer applies. Raising stopped every test
in the file, which is the cost of a roster that cannot tell a segment it was written about from
one that has become something else, so each row now names its topic and a row whose segment has
moved on reports nothing.

One more segment was left by the first reading because it cites a visit, and a visit can be about a
younger patient than the one now asking. PT000083's walkthrough of a diphtheria seen at twenty-six is
filed where the corpus files the same infection for an adult.

Four segments were the same shape and stayed until the two rules that file them were reconciled. The
corpus's profile for academic stress and burnout allowed only Adolescent Health, and the age gate refuses
that for a university student of twenty-three or twenty-five (PT000369 S-004, PT000498 S-001 and S-004);
the profile for congenital heart disease allowed only Child, which the gate refuses for PT000369 S-010, a
walkthrough of a visit at eighteen asked about at twenty-three. Each profile now names the adult home
that the corpus already gives its sibling: burnout joins the body image concern under Mental, Behavioural &
Substance Use Health, and congenital heart disease, which lasts a lifetime, joins the other lasting
heart diseases under Chronic Disease & Non-Communicable Disease (NCD) Management. Adolescent Health and
Child stay allowed, so no segment that was filed correctly moves.

Seven segments filed under Geriatric & Elderly Care for a patient of fifty-three or fifty-four are dementia
(PT000381 four, PT000409 three), each grounded in the patient's own dementia visits. The profile for the
condition starts at fifty-five and the category at fifty-five, so both rules put an early-onset dementia
outside the window; what the profile does allow is Chronic Disease & NCD Management, which has no age gate,
and that is where they are filed now. The patient has the condition and their chart is built on it; the age
window decided the category and not the illness.

One kind is left as it is, and it is the audit's heuristic meeting its own edge. PT000051 is sixty and carries
sickle cell disease, which that check caps at fifty-five; the patient has the condition, their chart is built
on it, and a cap is not a reason to take it away from them.

Usage:
    python src/sampling/let_a_segment_be_filed_where_its_patient_belongs.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}


class AsTheSegmentIsFiled(NamedTuple):
    """One segment filed under a category its patient cannot be in, and where it belongs.

    The topic is held so that a row can tell a segment it was written about from one that has
    since been re-topicked into something else. Without it this pass raised on the six rows a
    later re-topick moved, and raising stopped every one of its tests.
    """

    mrn: str
    session: str
    segment: str
    topic: str
    was: str
    instead: str
    because: str


AS_THE_SEGMENT_IS_FILED: Dict[str, Tuple[AsTheSegmentIsFiled, ...]] = {
    "train": (
        AsTheSegmentIsFiled("PT000013", "S-014", "SEG-02",
                            "Acne management", "Adolescent Health",
                            "Dermatology & Wound Care", "acne management at 23"),
        AsTheSegmentIsFiled("PT000061", "S-016", "SEG-01",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 23"),
        AsTheSegmentIsFiled("PT000083", "S-009", "SEG-01",
                            "Diphtheria",
                            "Child & Pediatric Health (incl. IMCI Danger Signs)",
                            "Communicable & Infectious Diseases", "a walkthrough of diphtheria at 27"),
        AsTheSegmentIsFiled("PT000094", "S-005", "SEG-02",
                            "Diphtheria",
                            "Child & Pediatric Health (incl. IMCI Danger Signs)",
                            "Communicable & Infectious Diseases", "diphtheria at 26"),
        AsTheSegmentIsFiled("PT000163", "S-006", "SEG-02",
                            "Acne management", "Adolescent Health",
                            "Dermatology & Wound Care", "acne management at 33"),
        AsTheSegmentIsFiled("PT000209", "S-006", "SEG-03",
                            "Acne management", "Adolescent Health",
                            "Dermatology & Wound Care", "acne management at 25"),
        AsTheSegmentIsFiled("PT000209", "S-012", "SEG-03",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 26"),
        AsTheSegmentIsFiled("PT000209", "S-019", "SEG-01",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 27"),
        AsTheSegmentIsFiled("PT000223", "S-007", "SEG-03",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 30"),
        AsTheSegmentIsFiled("PT000283", "S-003", "SEG-03",
                            "Acne management", "Adolescent Health",
                            "Dermatology & Wound Care", "acne management at 33"),
        AsTheSegmentIsFiled("PT000283", "S-013", "SEG-01",
                            "Acne management", "Adolescent Health",
                            "Dermatology & Wound Care", "acne management at 35"),
        AsTheSegmentIsFiled("PT000369", "S-006", "SEG-01",
                            "Acne management", "Adolescent Health",
                            "Dermatology & Wound Care", "acne management at 22"),
        AsTheSegmentIsFiled("PT000369", "S-017", "SEG-01",
                            "Acne management", "Adolescent Health",
                            "Dermatology & Wound Care", "acne management at 23"),
        AsTheSegmentIsFiled("PT000369", "S-004", "SEG-01",
                            "Academic stress and burnout", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "academic stress and burnout at 23"),
        AsTheSegmentIsFiled("PT000369", "S-010", "SEG-01",
                            "Congenital heart disease",
                            "Child & Pediatric Health (incl. IMCI Danger Signs)",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management",
                            "a walkthrough of congenital heart disease at 23"),
        AsTheSegmentIsFiled("PT000381", "S-008", "SEG-02",
                            "Dementia / cognitive decline", "Geriatric & Elderly Care",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management", "dementia at 53"),
        AsTheSegmentIsFiled("PT000381", "S-009", "SEG-02",
                            "Dementia / cognitive decline", "Geriatric & Elderly Care",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management", "dementia at 53"),
        AsTheSegmentIsFiled("PT000381", "S-010", "SEG-01",
                            "Dementia / cognitive decline", "Geriatric & Elderly Care",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management", "dementia at 53"),
        AsTheSegmentIsFiled("PT000381", "S-011", "SEG-01",
                            "Dementia / cognitive decline", "Geriatric & Elderly Care",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management", "dementia at 53"),
        AsTheSegmentIsFiled("PT000409", "S-004", "SEG-01",
                            "Dementia / cognitive decline", "Geriatric & Elderly Care",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management", "dementia at 53"),
        AsTheSegmentIsFiled("PT000409", "S-005", "SEG-01",
                            "Dementia / cognitive decline", "Geriatric & Elderly Care",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management", "dementia at 53"),
        AsTheSegmentIsFiled("PT000409", "S-011", "SEG-03",
                            "Dementia / cognitive decline", "Geriatric & Elderly Care",
                            "Chronic Disease & Non-Communicable Disease (NCD) Management", "dementia at 53"),
        AsTheSegmentIsFiled("PT000458", "S-008", "SEG-03",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 26"),
        AsTheSegmentIsFiled("PT000458", "S-015", "SEG-01",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 27"),
        AsTheSegmentIsFiled("PT000467", "S-011", "SEG-01",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 24"),
        AsTheSegmentIsFiled("PT000467", "S-015", "SEG-02",
                            "Body image or disordered-eating concern", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "a body image concern at 24"),
        AsTheSegmentIsFiled("PT000498", "S-001", "SEG-01",
                            "Academic stress and burnout", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "academic stress and burnout at 25"),
        AsTheSegmentIsFiled("PT000498", "S-004", "SEG-01",
                            "Academic stress and burnout", "Adolescent Health",
                            "Mental, Behavioural & Substance Use Health",
                            "academic stress and burnout at 25"),
    ),
    "eval": (
        AsTheSegmentIsFiled("EV000224", "S-002", "SEG-01",
                            "Mumps",
                            "Child & Pediatric Health (incl. IMCI Danger Signs)",
                            "Communicable & Infectious Diseases", "mumps at 39"),
    ),
}


def the_segment_at(record: Dict[str, Any], session: str,
                   segment: str) -> Optional[Dict[str, Any]]:
    """One segment of a record, found by the session and segment it names itself with.

    Args:
        record: One patient's session seeds.
        session: The session id.
        segment: The segment id.

    Returns:
        The segment, or `None` where the record holds no such one.
    """
    for sitting in record.get("sessions") or []:
        if sitting.get("session_id") != session:
            continue
        for one in sitting.get("segments") or []:
            if one.get("segment_id") == segment:
                return one
    return None


def it_still_discusses_what_the_row_was_written_about(segment: Dict[str, Any],
                                                     row: AsTheSegmentIsFiled) -> bool:
    """Whether a segment is still the conversation its row corrected.

    Args:
        segment: The segment.
        row: The reading by hand, which names the topic it was written about.

    Returns:
        Whether the topic still stands.
    """
    return str(segment.get("specific_condition_name") or "") == row.topic


def filed(segment: Dict[str, Any], row: AsTheSegmentIsFiled) -> bool:
    """File one segment under the category its patient belongs in, in place.

    Args:
        segment: The segment, rewritten in place.
        row: The segment, its topic and the two categories.

    Returns:
        Whether the category was written, which is `False` once it already reads the new one and
        `False` for a row whose segment has since been re-topicked into something else.

    Raises:
        ValueError: If a segment still discussing the row's topic is filed under neither category.
    """
    if not it_still_discusses_what_the_row_was_written_about(segment, row):
        return False
    written = str(segment.get("category") or "")
    if written == row.instead:
        return False
    if written != row.was:
        msg = (f"{row.mrn} {row.session}/{row.segment} discusses {row.topic!r} and is filed "
               f"under {written!r}, not {row.was!r} or {row.instead!r}")
        raise ValueError(msg)
    segment["category"] = row.instead
    return True


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """File one cohort's segments, counting what each one was about.

    Raises:
        ValueError: If a measured segment is no longer in the cohort.
    """
    seeds = read(path)
    counts: Dict[str, int] = {}
    for row in AS_THE_SEGMENT_IS_FILED[cohort]:
        segment = the_segment_at(seeds.get(row.mrn) or {}, row.session, row.segment)
        if segment is None:
            msg = f"No segment {row.session}/{row.segment} of {row.mrn}"
            raise ValueError(msg)
        if filed(segment, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if not dry_run:
        write(path, seeds)
    return counts


def main() -> None:
    """File every segment under a category the patient it belongs to can be in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
