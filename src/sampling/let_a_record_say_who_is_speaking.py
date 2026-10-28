"""Say who is speaking in every record whose own two fields disagree.

Each patient carries a `consultation_type` -- who brought the question -- and `proxy_details`, the
sentence naming them. `audit_persona_realism` states the invariant between them: the details are
populated if and only if the consultation is not the patient's own. Twenty-nine records break it.

Eleven say "Patient querying for self" and carry proxy details anyway: "Daughter presenting on
behalf of her 64-year-old mother", "Younger sibling presenting history for their 61-year-old
sibling". Their own conversations settle it. Across three hundred and sixteen segments of those
eleven records, not one is written in a proxy's voice: every one opens "Samira opens this
segment", "Samira and the AI are collaboratively building". The consultation is the patient's, so
the stray sentence goes.

Twelve say "Adult child querying for an elderly parent" and carry none, and their conversations
settle that the other way: all three hundred and thirty-four of their segments speak on the
patient's behalf -- "his father", "their parent", "on her mother's behalf". So each is given the
sentence eighty-seven of its own kind already carry, in the person the record records: "Adult
child presenting on behalf of their 66-year-old father".

Six say "Spouse or partner querying for the patient" and carry none, and those divide. Three
record a dementia -- an Alzheimer's disease dementia, two mixed dementias -- and the viewer says
plainly what that means: a patient with a dementia recorded does not bring their own questions,
which is the `self_consult_with_dementia` notice. So for those three the consultation type is
right and the sentence is what is missing, written in the one wording the corpus already uses for
a spouse: "Wife presenting on behalf of her 64-year-old husband, who has a dementia recorded and
does not manage his own medicines". Their segments do read in the patient's own voice, and that is
a voice to correct, not a reason to hand a patient with Alzheimer's their own consultation.

The other three have no dementia and nothing else that stops them asking, and EV000014 is recorded
as never married, which leaves no spouse for the field to be about. Their conversations are the
patient's own throughout -- "Tumelo is asking a question about", "Jean opens this segment",
"Christopher and the AI are working out together" -- so the consultation type is what moves.

Usage:
    python src/sampling/let_a_record_say_who_is_speaking.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# What a record says when the patient brought the question themselves.
THE_PATIENT_THEMSELVES = "Patient querying for self"
# The sentence the corpus writes for an adult child, in the person the record records.
AS_AN_ADULT_CHILD_IS_NAMED = "Adult child presenting on behalf of their {years}-year-old {parent}"
THE_PARENT_OF = {"M": "father", "F": "mother"}
# What a record says when a patient's spouse brought the question.
A_SPOUSE_OR_PARTNER = "Spouse or partner querying for the patient"
# And the sentence it writes for the spouse of a patient who cannot ask for themselves.
AS_A_SPOUSE_IS_NAMED = ("{spouse} presenting on behalf of {whose} {years}-year-old {partner}, who "
                        "has a dementia recorded and does not manage {their} own medicines")
THE_SPOUSE_OF = {"M": ("Wife", "her", "husband", "his"), "F": ("Husband", "his", "wife", "her")}


class AsTheSpeakerIsNamed(NamedTuple):
    """One record whose consultation type and proxy details disagree, and which of them moves."""

    mrn: str
    speaks: str
    because: str


AS_THE_SPEAKER_IS_NAMED: Dict[str, Tuple[AsTheSpeakerIsNamed, ...]] = {
    "train": (
        AsTheSpeakerIsNamed("PT000005", THE_PATIENT_THEMSELVES, "thirty-eight segments in her own voice"),
        AsTheSpeakerIsNamed("PT000134", THE_PATIENT_THEMSELVES, "twenty-two segments in their own voice"),
        AsTheSpeakerIsNamed("PT000175", THE_PATIENT_THEMSELVES, "twenty-three segments in their own voice"),
        AsTheSpeakerIsNamed("PT000197", THE_PATIENT_THEMSELVES, "twenty-three segments in their own voice"),
        AsTheSpeakerIsNamed("PT000260", THE_PATIENT_THEMSELVES, "forty-two segments in their own voice"),
        AsTheSpeakerIsNamed("PT000296", THE_PATIENT_THEMSELVES, "forty-seven segments in her own voice"),
        AsTheSpeakerIsNamed("PT000313", THE_PATIENT_THEMSELVES, "forty-four segments in their own voice"),
        AsTheSpeakerIsNamed("PT000346", THE_PATIENT_THEMSELVES, "twenty-eight segments in their own voice"),
        AsTheSpeakerIsNamed("PT000385", THE_PATIENT_THEMSELVES, "twenty-two segments in their own voice"),
        AsTheSpeakerIsNamed("PT000472", THE_PATIENT_THEMSELVES, "twenty-six segments in their own voice"),
        AsTheSpeakerIsNamed("PT000731", THE_PATIENT_THEMSELVES, "its one segment in their own voice"),
        AsTheSpeakerIsNamed("PT000282", AS_A_SPOUSE_IS_NAMED, "an Alzheimer's disease dementia"),
        AsTheSpeakerIsNamed("PT000381", AS_A_SPOUSE_IS_NAMED, "a mixed dementia"),
        AsTheSpeakerIsNamed("PT000409", AS_A_SPOUSE_IS_NAMED, "a mixed dementia"),
        AsTheSpeakerIsNamed("PT000633", THE_PATIENT_THEMSELVES, "its one segment with no spouse in it"),
        AsTheSpeakerIsNamed("PT000702", THE_PATIENT_THEMSELVES, "its one segment with no spouse in it"),
        AsTheSpeakerIsNamed("PT000034", AS_AN_ADULT_CHILD_IS_NAMED, "fifty-two segments on his behalf"),
        AsTheSpeakerIsNamed("PT000111", AS_AN_ADULT_CHILD_IS_NAMED, "thirty-two segments on his behalf"),
        AsTheSpeakerIsNamed("PT000190", AS_AN_ADULT_CHILD_IS_NAMED, "thirty-eight segments on his behalf"),
        AsTheSpeakerIsNamed("PT000297", AS_AN_ADULT_CHILD_IS_NAMED, "forty segments on his behalf"),
        AsTheSpeakerIsNamed("PT000406", AS_AN_ADULT_CHILD_IS_NAMED, "thirty-five segments on his behalf"),
        AsTheSpeakerIsNamed("PT000417", AS_AN_ADULT_CHILD_IS_NAMED, "twenty-eight segments on his behalf"),
        AsTheSpeakerIsNamed("PT000446", AS_AN_ADULT_CHILD_IS_NAMED, "twenty-six segments on her behalf"),
        AsTheSpeakerIsNamed("PT000475", AS_AN_ADULT_CHILD_IS_NAMED, "seventy-four segments on his behalf"),
        AsTheSpeakerIsNamed("PT000673", AS_AN_ADULT_CHILD_IS_NAMED, "both segments on his behalf"),
        AsTheSpeakerIsNamed("PT000708", AS_AN_ADULT_CHILD_IS_NAMED, "four segments on his behalf"),
        AsTheSpeakerIsNamed("PT000710", AS_AN_ADULT_CHILD_IS_NAMED, "its one segment on his behalf"),
        AsTheSpeakerIsNamed("PT000715", AS_AN_ADULT_CHILD_IS_NAMED, "three segments on his behalf"),
    ),
    "eval": (
        AsTheSpeakerIsNamed("EV000014", THE_PATIENT_THEMSELVES,
                            "a patient recorded as never married, and no spouse in nine segments"),
    ),
}


def the_proxy_named(patient: Dict[str, Any], as_written: str) -> str:
    """The sentence naming whoever brought this patient's question.

    Args:
        patient: The record, read for the age and sex of the patient being spoken for.
        as_written: The corpus's wording for that kind of proxy.

    Returns:
        The sentence, in the person the record records.

    Raises:
        ValueError: If the record does not say which sex the patient is.
    """
    recorded = str(patient.get("sex") or "").strip().upper()
    years = f"{float(patient['age']):g}"
    if as_written is AS_AN_ADULT_CHILD_IS_NAMED:
        parent = THE_PARENT_OF.get(recorded)
        if parent is None:
            msg = f"{patient.get('mrn_no')} records no sex, so no parent to name"
            raise ValueError(msg)
        return as_written.format(years=years, parent=parent)
    named = THE_SPOUSE_OF.get(recorded)
    if named is None:
        msg = f"{patient.get('mrn_no')} records no sex, so no spouse to name"
        raise ValueError(msg)
    spouse, whose, partner, their = named
    return as_written.format(spouse=spouse, whose=whose, years=years, partner=partner,
                             their=their)


def spoken_for(patient: Dict[str, Any], row: AsTheSpeakerIsNamed) -> Optional[str]:
    """Say who is speaking in one record, in place.

    Args:
        patient: The record, rewritten in place.
        row: The record and which of its two fields moves.

    Returns:
        A short word for what was put right, or `None` when nothing needed it.
    """
    if row.speaks == THE_PATIENT_THEMSELVES:
        if patient.get("consultation_type") == THE_PATIENT_THEMSELVES \
                and not patient.get("proxy_details"):
            return None
        patient["consultation_type"] = THE_PATIENT_THEMSELVES
        patient["proxy_details"] = None
        return "a consultation the record's own conversations give the patient"
    speaks_for = (A_SPOUSE_OR_PARTNER if row.speaks is AS_A_SPOUSE_IS_NAMED
                  else str(patient.get("consultation_type") or ""))
    if patient.get("proxy_details") and patient.get("consultation_type") == speaks_for:
        return None
    patient["consultation_type"] = speaks_for
    patient["proxy_details"] = the_proxy_named(patient, row.speaks)
    return "a proxy the record's own conversations name"


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Say who is speaking in one cohort's records, counting which field moved.

    Raises:
        ValueError: If a measured record is no longer in the cohort.
    """
    patients = json.loads(path.read_text(encoding="utf-8"))
    by_record = {patient["mrn_no"]: patient for patient in patients}
    counts: Dict[str, int] = {}
    for row in AS_THE_SPEAKER_IS_NAMED[cohort]:
        patient = by_record.get(row.mrn)
        if patient is None:
            msg = f"No record {row.mrn}"
            raise ValueError(msg)
        what = spoken_for(patient, row)
        if what:
            counts[what] = counts.get(what, 0) + 1
    if not dry_run:
        write(path, patients)
    return counts


def main() -> None:
    """Say who is speaking in every record whose own two fields disagree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
