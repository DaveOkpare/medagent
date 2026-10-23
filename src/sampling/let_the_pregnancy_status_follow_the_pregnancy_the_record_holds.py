"""Settle four records whose pregnancy field disagrees with the pregnancy their chart holds.

Three women are filed as having had no pregnancy, ever, in a record whose own visit is the end of
one. PT000912 and PT001248 each had a ruptured ectopic pregnancy operated on, eight and ten months
ago; EV000390 miscarried seventeen months ago. All three carry a conversation whose subject is that
very loss, which `schema.patients` forbids outright for a patient filed as never having been
pregnant: such a segment needs the status that grounds it. An ectopic pregnancy and a miscarriage
are pregnancies, so each of the three has a history of one.

One runs the other way. EV000041 is filed as currently pregnant thirteen days after a laparotomy
for a ruptured left tubal ectopic, a salpingectomy and three units of blood. That pregnancy was
taken out of her. A woman can conceive again within weeks of an early loss, but she cannot be
thirteen days past the operation and knowingly pregnant: ovulation returns in about a fortnight and
a test turns positive about a month after that, so six weeks is the soonest the field could say it.
Nothing in either cohort sits between her thirteen days and the next case at five months, so the
line is drawn where it is without deciding anything.

Nobody is moved the other way for want of evidence. A pregnancy that ended five, nine or fifteen
months ago leaves room for another, and the field speaks for today rather than for the last visit,
so the nine such records keep "Currently pregnant". The breastfeeding records all hold the
postpartum visit that earns it.

Usage:
    python src/sampling/let_the_pregnancy_status_follow_the_pregnancy_the_record_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from schema.base import PregnancyStatus

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# A visit whose own subject is a pregnancy that is over. The diagnosis is read rather than the whole
# note, because "ectopic pregnancy" in a list of differentials for abdominal pain is not a pregnancy
# anybody had: PT000786 is filed as never pregnant and is right, on exactly that sentence.
A_PREGNANCY_THAT_IS_OVER = re.compile(
    r"miscarriage|spontaneous abortion|stillbirth|ectopic pregnancy|puerperal|postpartum|"
    r"post-partum|intrauterine (?:fetal|foetal) death|termination of pregnancy|"
    r"retained products of conception", re.I)
# Soonest a woman could be carrying a pregnancy she knows about after losing the last one:
# a fortnight to the first ovulation, a month more to a positive test.
A_NEW_PREGNANCY_CAN_BE_KNOWN_AFTER_DAYS = 42.0
# The fields that already say a pregnancy happened, and so settle nothing by themselves.
IT_ALREADY_SAYS_SHE_WAS_PREGNANT = (PregnancyStatus.HISTORY_OF_PREGNANCY.value,
                                    PregnancyStatus.BREASTFEEDING.value)
SAYS_SHE_NEVER_WAS = PregnancyStatus.NONE.value
SAYS_SHE_IS_NOW = PregnancyStatus.CURRENTLY_PREGNANT.value


def when_a_pregnancy_last_ended(encounters: List[Dict[str, Any]]) -> Optional[float]:
    """How long ago the record's latest ended pregnancy was, in days, or `None` if it holds none.

    Args:
        encounters: One patient's visits.

    Returns:
        Days before today, or `None`.
    """
    ended = [days_ago(metadata.get("date_offset") or "")
             for metadata in (encounter["metadata"] for encounter in encounters)
             if A_PREGNANCY_THAT_IS_OVER.search(str(metadata.get("linked_condition") or ""))]
    known = [day for day in ended if day is not None]
    return min(known) if known else None


def what_the_field_should_say(status: str, ended_days_ago: Optional[float]) -> Optional[str]:
    """The pregnancy field this record's own chart asks for, or `None` where it already says it.

    Args:
        status: The field as the record holds it.
        ended_days_ago: How long ago a pregnancy ended here, from `when_a_pregnancy_last_ended`.

    Returns:
        The field to write, or `None`.
    """
    if ended_days_ago is None or status in IT_ALREADY_SAYS_SHE_WAS_PREGNANT:
        return None
    if status == SAYS_SHE_NEVER_WAS:
        return PregnancyStatus.HISTORY_OF_PREGNANCY.value
    if status == SAYS_SHE_IS_NOW and ended_days_ago < A_NEW_PREGNANCY_CAN_BE_KNOWN_AFTER_DAYS:
        return PregnancyStatus.HISTORY_OF_PREGNANCY.value
    return None


def the_statuses_settled(patients: List[Dict[str, Any]], emr: Dict[str, Any],
                         tally: Counter) -> int:
    """Bring each pregnancy field to what its own chart says about the pregnancy.

    Args:
        patients: One cohort's patients, corrected in place.
        emr: The same cohort's EMR, read for the visits.
        tally: Counter of what was settled, updated in place.

    Returns:
        How many fields changed.
    """
    settled = 0
    for patient in patients:
        status = patient.get("pregnancy_status") or ""
        wanted = what_the_field_should_say(
            status, when_a_pregnancy_last_ended(emr.get(patient["mrn_no"]) or []))
        if wanted is None:
            continue
        patient["pregnancy_status"] = wanted
        tally[_why(status)] += 1
        settled += 1
    return settled


def _why(status: str) -> str:
    """What was wrong with a field, named for the report.

    Args:
        status: The field as the record held it.

    Returns:
        A short description.
    """
    if status == SAYS_SHE_NEVER_WAS:
        return "a record of a pregnancy that ended, in a patient filed as never pregnant"
    return "a pregnancy still under way days after the operation that ended it"


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was settled.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patient_path = DATA_DIR / patient_file
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_statuses_settled(patients, emr, tally) and not dry_run:
        write(patient_path, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} pregnancy fields settled")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
