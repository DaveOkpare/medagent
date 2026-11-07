"""Let a note agree with the history its own record keeps.

Fourteen passages, two vitals and one limb, each a claim about the patient's past or body that the
rest of the record settles. Every one was measured as a class before it was touched.

**Six notes deny a history the record diagnoses.** A detector pairing "denies", "no history of",
"no known" and "no previous" with sixteen named illnesses, and requiring an *earlier* visit to
diagnose the illness denied, returns nine hits. Three are refuted and worth keeping as refutations:
PT000197 denies "breast cancer" and her cancer is of the cervix; PT000259's "no known chronic
illnesses besides hypertension" names the hypertension rather than denying it; and PT000421's
"denies any recent seizures" sits beside "his epilepsy remains well-controlled", which is a
statement about this month and not about his history. A fourth, EV000185's "No known diabetes
complications", denies the complications and not the diabetes.

The six that stand are decided by their own charts. PT000220's visit 14 **is a pulmonary
tuberculosis visit**, on rifampicin-isoniazid-pyrazinamide-ethambutol, and denies prior
tuberculosis treatment though visit 1 ran the same regimen three years earlier. PT000194's visit 14
denies "known peptic ulcer disease" and the next sentence of the same note reports "longstanding
peptic ulcer disease", with twelve earlier visits of chronic peptic ulcer disease behind it, so the
denial is the clause that goes. PT000311's visit 9 is a urinary tract infection reporting no
previous ones, nine months after a urinary tract infection treated with ceftriaxone. EV000063,
EV000127 and PT000135 each report "no known diabetes" years after their own type 2 diabetes was
diagnosed and treated, so each names the drug its record prescribes.

**Two notes recall an admission the chart lacks.** PT000176's visit 9 opens "2 months ago
Dieudonne was in intensive care with Severe traumatic brain injury (diffuse axonal injury with
contusions)" and his chart holds no intensive care and no head injury; PT000197's visit 15 opens
"7 months ago Bernadette was in intensive care with Severe falciparum malaria" and hers holds
neither. Both sentences are prepended, so removing one leaves the note complete. **Three more of
the same shape are correct and stay**: PT000176's visit 3 recalls the suicidal ideation its visit 2
records four weeks earlier, its visit 8 recalls the headache triage of visit 5 a month earlier,
and PT000197's visit 19 recalls the atrial fibrillation admission of visit 14 six months earlier.

**A leg that was removed cannot be examined.** PT000448's visit 3 records pain in his "right
transtibial residual limb" and the socket of his prosthesis. His visit 4, five months later,
describes "the right leg" with non-pitting oedema "extending to the knee" and an interdigital
fungal infection, and prescribes clotrimazole to the interdigital spaces. His lymphatic filariasis
is real -- it carries an assessment, albendazole and the WHO morbidity-control package -- so the
limb moves to the one he still has.

**Two clauses a child cannot carry.** PT000425 is twelve, and his tremor note records that "the
tremor improves after a small amount of alcohol"; the family history and the postural, kinetic
character carry the essential tremor without it. PT000176 is twelve, and his pancreatitis plan
offers "educational material on safe drinking practices"; the alcohol-related aetiology its own
assessment names stands, and the counselling becomes the one a child's household needs.

**An occupation the header gives.** EV000131 works as a "Tailor / seamstress" and his note blames
missed doses on "his work as a domestic worker".

**An upper respiratory infection its own figures deny.** EV000059's visit 5 is coded J06.9 and
reports a "low-grade fever, nasal discharge and sore throat that have persisted for the past
2-3 months" beside a temperature of 38.2 °C, a respiratory rate of 23 and an oxygen saturation of
90 %. His own five other visits run 36.3-37.2 °C, 12-16 breaths a minute and 97-99 %, and the
note's own red-flag advice warns about a fever over 38.5 °C and a rate over 30, which the visit
would already have met. The illness is the registered condition, so the premise moves to the one
an upper respiratory infection has.

**An operation the record never had.** PT000489's visit 2 states "The radical hysterectomy
arranged at that visit has since been carried out, and histology confirmed the tumour was removed
with clear margins." Visit 1's plan arranges a referral "for radical hysterectomy or
chemoradiation" -- an option, not a decision -- and her visit 7, six months after the claim,
admits her with "a bulky 5 cm cervical lesion extending to the left parametrium" and locally
advanced cervical carcinoma. The sentence becomes the referral the plan actually made.

Usage:
    python src/sampling/let_a_note_agree_with_the_history_its_record_keeps.py [--dry-run]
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
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class APassageSettled(NamedTuple):
    """One passage about the patient's past or body that the rest of the record settles."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


DENIES_A_HISTORY_THE_RECORD_HOLDS: Tuple[APassageSettled, ...] = (
    APassageSettled("PT000194", 14, "subjective",
                    "Denies recent NSAID use, aspirin, or known peptic ulcer disease.",
                    "Denies recent NSAID or aspirin use."),
    APassageSettled("PT000220", 14, "subjective",
                    "He denies any prior tuberculosis treatment and reports no new chest pain",
                    "He was treated for pulmonary tuberculosis over three years ago and reports "
                    "no new chest pain"),
    APassageSettled("PT000311", 9, "subjective",
                    "She reports no previous urinary tract infections.",
                    "She recalls one previous urinary tract infection, treated nine months ago."),
    APassageSettled("EV000063", 5, "subjective",
                    "She reports no known diabetes.",
                    "She reports that her type 2 diabetes is treated with insulin glargine."),
    APassageSettled("EV000127", 9, "subjective",
                    "No known diabetes.", "Type 2 diabetes, on insulin glargine."),
    APassageSettled("PT000135", 16, "subjective",
                    "he denies any recent trauma and reports no known diabetes",
                    "he denies any recent trauma and his type 2 diabetes is treated with "
                    "metformin"),
)

# Each sentence is prepended to its note, so taking it out leaves the note whole.
RECALLS_AN_ADMISSION_THE_CHART_LACKS: Tuple[APassageSettled, ...] = (
    APassageSettled("PT000176", 9, "subjective",
                    "2 months ago Dieudonne was in intensive care with Severe traumatic brain "
                    "injury (diffuse axonal injury with contusions), and that admission is the "
                    "background to this consultation.", ""),
    APassageSettled("PT000197", 15, "hospital_course_narrative",
                    "7 months ago Bernadette was in intensive care with Severe falciparum "
                    "malaria, and that admission is the background to this consultation.", ""),
)

DESCRIBES_A_LIMB_THE_RECORD_REMOVED: Tuple[APassageSettled, ...] = (
    APassageSettled("PT000448", 4, "subjective",
                    "progressive swelling of his right leg",
                    "progressive swelling of his left leg"),
    APassageSettled("PT000448", 4, "objective",
                    "The right leg shows non‑pitting oedema",
                    "The left leg shows non‑pitting oedema"),
)

A_CLAUSE_A_CHILD_CANNOT_CARRY: Tuple[APassageSettled, ...] = (
    APassageSettled("PT000425", 13, "subjective",
                    " The tremor improves after a small amount of alcohol.", ""),
    APassageSettled("PT000176", 12, "plan",
                    "Counsel family on complete abstinence from alcohol and provide educational "
                    "material on safe drinking practices.",
                    "Counsel the family that Dieudonne must have no further access to alcohol, "
                    "and provide educational material on keeping alcohol out of children's "
                    "reach."),
)

A_LIFE_THE_HEADER_GIVES: Tuple[APassageSettled, ...] = (
    APassageSettled("EV000131", 15, "subjective",
                    "his work as a domestic worker", "his work as a tailor"),
)

AN_ILLNESS_ITS_OWN_FIGURES_DENY: Tuple[APassageSettled, ...] = (
    APassageSettled("EV000059", 5, "subjective",
                    "that have persisted for the past 2–3 months",
                    "that have persisted for the past four days"),
    APassageSettled("EV000059", 5, "objective",
                    "temperature 38.2 \xb0C, respiratory rate 23 /min, "
                    "SpO₂ 90 % on room air",
                    "temperature 37.8 \xb0C, respiratory rate 16 /min, "
                    "SpO₂ 98 % on room air"),
)

# Visit 1, nine months ago, puts the delivery six weeks before itself, so the delivery is about
# ten and a half months back and this visit is eight months past it rather than two. Both of this
# note's claims count from the delivery rather than from a visit, so they have one owner here
# rather than being split with `let_an_interval_count_the_days_between_the_visits`, which
# re-derives a gap between two visits.
A_DURATION_THE_DELIVERY_DATE_REFUTES: Tuple[APassageSettled, ...] = (
    APassageSettled("EV000310", 2, "subjective",
                    "Day 0 (2 months post\u2011delivery)",
                    "Day 0 (8 months post\u2011delivery)"),
    APassageSettled("EV000310", 2, "subjective",
                    "anxiety that has persisted for about six weeks since delivery",
                    "anxiety that has persisted since delivery"),
)

AN_OPERATION_THE_RECORD_NEVER_HAD: Tuple[APassageSettled, ...] = (
    APassageSettled("PT000489", 2, "subjective",
                    "The radical hysterectomy arranged at that visit has since been carried out, "
                    "and histology confirmed the tumour was removed with clear margins.",
                    "The referral to gynaecological oncology arranged at that visit has been "
                    "made, and she is awaiting staging imaging before treatment begins."),
)

EVERY_PASSAGE_SETTLED: Tuple[APassageSettled, ...] = (
    DENIES_A_HISTORY_THE_RECORD_HOLDS + RECALLS_AN_ADMISSION_THE_CHART_LACKS
    + DESCRIBES_A_LIMB_THE_RECORD_REMOVED + A_CLAUSE_A_CHILD_CANNOT_CARRY
    + A_LIFE_THE_HEADER_GIVES + AN_ILLNESS_ITS_OWN_FIGURES_DENY
    + A_DURATION_THE_DELIVERY_DATE_REFUTES + AN_OPERATION_THE_RECORD_NEVER_HAD
)


class AVitalSettled(NamedTuple):
    """One recorded vital the visit's own illness and the patient's own range settle."""

    mrn: str
    at: int
    reading: str
    was: float
    instead: float


A_VITAL_SETTLED: Tuple[AVitalSettled, ...] = (
    AVitalSettled("EV000059", 5, "Temp_celsius", 38.2, 37.8),
    AVitalSettled("EV000059", 5, "RR", 23, 16),
    AVitalSettled("EV000059", 5, "oxygen_saturation_pct", 90, 98),
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: APassageSettled) -> bool:
    """Write one passage to what the record keeps, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The passage as written and as the record settles it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and (not row.instead or row.instead in written):
        # A row that removes a sentence has settled once its words are gone.
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead).strip()
    return True


def recorded(event: Dict[str, Any], row: AVitalSettled) -> bool:
    """Write one vital to the reading its own illness allows, in place.

    Args:
        event: The visit whose vitals are rewritten in place.
        row: The reading as recorded and as the record settles it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the vital reads neither value.
    """
    vitals = event.get("vitals") or {}
    if vitals.get(row.reading) == row.instead:
        return False
    if vitals.get(row.reading) != row.was:
        msg = f"{row.mrn} visit {row.at} {row.reading} reads {vitals.get(row.reading)!r}"
        raise ValueError(msg)
    vitals[row.reading] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's notes agree with the histories its records keep.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return event

    counted = {
        "a passage the record's own history settles":
            sum(settled(visit_of(row.mrn, row.at), row) for row in EVERY_PASSAGE_SETTLED
                if the_cohort_of(row.mrn) == cohort),
        "a vital the visit's own illness settles":
            sum(recorded(visit_of(row.mrn, row.at), row) for row in A_VITAL_SETTLED
                if the_cohort_of(row.mrn) == cohort),
    }
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
    return written


def main() -> None:
    """Let every note agree with the history its own record keeps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
