"""
Makes a note state the person its own header records.

Every patient's header carries their age, their sex, their occupation, whether they are pregnant
and whether they have a disability, and a note that contradicts one of those is describing somebody
else. Four kinds of contradiction are decidable from the header alone.

Seven notes in six records state an age above the patient's own, which no past visit can explain:
a visit in the past makes a patient younger, never older. Chantal Mballa is forty and her discharge
summary opens "Chantal Mballa, 79"; Fatimatou Mballa is thirty-four and hers opens "Fatimatou
Mballa, 79"; Sizwe Nkosi is twenty-eight and arrives by ambulance at sixty-one. Each is re-dated
to the age the patient was at that visit, which the visit's own offset gives: thirty-nine,
thirty-two and twenty-seven. Three hundred and eighty-three records state an age in prose that
differs from the header, and all but these seven are a past visit seen correctly -- a note six
years ago calling a sixty-year-old fifty-four is right, and so the age is read against the visit
and not against today.

Thirteen passages give a male patient a female body. Two prolactinoma summaries have a
sixty-one-year-old man and a seventy-one-year-old man presenting with "periods that have stopped",
while both notes record the loss of libido that is the male presentation of the same tumour. Two
heart failure summaries offer "peripartum-dilated cardiomyopathy" for a man of ninety-one and a
man of thirty-one, and both assessments then exclude a peripartum cause rather than a cause that
could apply. Two genital examinations find "erythema of the vulva" beside a normal testicular
examination, and two trichomoniasis differentials weigh bacterial vaginosis. A man's preventive
health plan asserts that "cervical screening status unknown" and arranges one "if indicated". And a forty-five-year-old man's malaria assessment
recites "metastatic carcinoma of the cervix" as his background, where his problem list says
"Advanced cancer, palliative phase" and names no primary at all.

Two more state an occupation and a body the header denies in one clause: a discharge summary has
Amani Maina as "a 23-year-old pregnant pharmacist" where the header records a fisherwoman whose
pregnancy status is "No current or prior pregnancy", and discharges her "able to transfer
independently in wheelchair" where the header records no disability and her only visit records no
mobility problem. Four briefs quote the summaries this pass settles, and follow them; one of the four quotes a
summary settled in two places, so there are five follow-throughs.

Read and left: the three hundred and seventy-six records whose prose age the visit's date explains,
and the partner's body in a man's plan -- "if his partner experiences abnormal uterine bleeding",
"options available to his partner", "abstain from vaginal intercourse" -- which is somebody else's
body named as somebody else's. One assessment weighs eclampsia and says so: "in women, eclampsia
were considered, although the latter is not applicable here." And three summaries of genital warts
in men offer "cervical screening where applicable", which is a service listed with its own
condition attached rather than a screening arranged for this patient -- the two sentences settled
here are the ones that assert it about him.

An age spelled in words is a third shape, and both of its instances are repaired by
`let_a_note_be_written_for_the_age_its_patient_is`: "Ama, a two-year-old Ghanaian girl" opens an
eighty-one-year-old woman's ward narrative, and "Theoneste, a two-year-old boy" opens a visit at
which he was three and a half. Neither was a one-word repair, because both sit inside a larger leak
-- Ama's discharge has her "feeding well" and "able to play comfortably" on 125 mg of
flucloxacillin, a child's dose. A word list for this must guard against the compound:
"eighty-six-year-old" holds "six", and the one patient it flagged is eighty-six.

A reverse case is left for its own pass: PT000792's header calls her a bricklayer while her whole
record is lead poisoning from battery recycling, down to the succimer and the order to remove her
from the battery-recycling environment. There the header is the side that moved, and an occupation
is drawn from pools that several other passes read.

Usage:
    python src/sampling/let_a_note_state_the_person_the_header_records.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import loosely, the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# What was measured, as the docstring sets it out. A re-run finds nothing.
NOTES_STATING_AN_AGE_ABOVE_THE_HEADER = 7
RECORDS_THEY_SIT_IN = 6
RECORDS_WHOSE_PROSE_AGE_THE_DATE_EXPLAINS = 376
# Ages spelled in words, left for a pass that can repair the leak they sit in.
NOTES_SPELLING_AN_AGE_IN_WORDS = 2
PASSAGES_GIVING_A_MAN_A_FEMALE_BODY = 13
PASSAGES_STATING_A_LIFE_THE_HEADER_DENIES = 2
# Four briefs quote them; one quotes a summary this pass settles in two places, so five follow.
BRIEFS_QUOTING_THEM = 4
BRIEF_FOLLOW_THROUGHS = 5
# Read and left, with the reasons in the docstring.
PLANS_NAMING_A_PARTNER_S_BODY = 9
AN_ASSESSMENT_THAT_EXCLUDES_IT_ITSELF = 1
SUMMARIES_OFFERING_A_SCREEN_WHERE_APPLICABLE = 3

DAYS_IN_A_YEAR = 365.25
# An age written bare after the patient's own name: "Chantal Mballa, 79, presented ...".
A_BARE_AGE = r"\s*,\s*(\d{1,3})\b"


class AsTheAgeShouldRead(NamedTuple):
    """One note opening on an age the header cannot allow."""

    cohort: str
    mrn: str
    index: int
    field: str
    was: int
    instead: int


class AsThePassageShouldRead(NamedTuple):
    """One passage describing a person the header does not record."""

    cohort: str
    mrn: str
    index: int
    field: str
    was: str
    instead: str


class AsTheSummaryShouldRead(NamedTuple):
    """One planned summary describing a person the header does not record."""

    cohort: str
    mrn: str
    index: int
    was: str
    instead: str


AS_THE_AGE_SHOULD_READ: Tuple[AsTheAgeShouldRead, ...] = (
    AsTheAgeShouldRead("train", "PT000051", 9, "subjective", 77, 58),
    AsTheAgeShouldRead("train", "PT000051", 18, "subjective", 77, 60),
    AsTheAgeShouldRead("train", "PT000635", 1, "subjective", 77, 72),
    AsTheAgeShouldRead("train", "PT000727", 4, "subjective", 81, 72),
    AsTheAgeShouldRead("train", "PT000775", 1, "hospital_course_narrative", 79, 32),
    AsTheAgeShouldRead("train", "PT000777", 1, "hospital_course_narrative", 79, 39),
    AsTheAgeShouldRead("train", "PT001184", 1, "subjective", 61, 27),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    AsThePassageShouldRead(
        "train", "PT000255", 1, "assessment",
        "no evidence of peripartum cardiomyopathy",
        "no evidence of a valvular or infiltrative cause"),
    AsThePassageShouldRead(
        "eval", "EV000055", 1, "assessment",
        "no evidence of peripartum or other aetiology",
        "no evidence of a valvular or other aetiology"),
    AsThePassageShouldRead(
        "train", "PT000032", 13, "objective",
        "erythema of the vulvar area, punctate haemorrhages at the urethral meatus, no testicular "
        "tenderness, no adnexal masses",
        "erythema of the glans and preputial skin, punctate haemorrhages at the urethral meatus, no "
        "testicular tenderness, no inguinal lymphadenopathy"),
    AsThePassageShouldRead(
        "train", "PT000058", 8, "objective",
        "erythema of the vulva",
        "erythema of the glans"),
    AsThePassageShouldRead(
        "train", "PT000032", 15, "assessment",
        "make bacterial vaginosis, candidiasis, gonorrhoea and chlamydia less likely",
        "make candidiasis, gonorrhoea and chlamydia less likely"),
    AsThePassageShouldRead(
        "train", "PT000360", 5, "assessment",
        "included bacterial vaginosis, urethritis secondary to chlamydia or gonorrhoea, and candidal "
        "infection",
        "included urethritis secondary to chlamydia or gonorrhoea, and candidal balanitis"),
    AsThePassageShouldRead(
        "train", "PT000175", 19, "assessment",
        "3. Preventive health - cervical screening status unknown; counselling on HPV vaccination "
        "for eligible relatives.",
        "3. Preventive health - counselling on HPV vaccination for eligible relatives."),
    AsThePassageShouldRead(
        "train", "PT000175", 19, "plan",
        "Routine review scheduled in four weeks to assess treatment response and to arrange "
        "cervical screening if indicated.",
        "Routine review scheduled in four weeks to assess treatment response."),
    AsThePassageShouldRead(
        "train", "PT001019", 1, "assessment",
        "type 2 diabetes mellitus, metastatic carcinoma of the cervix symptom management",
        "type 2 diabetes mellitus and advanced cancer in its palliative phase"),
)

AS_THE_SUMMARY_SHOULD_READ: Tuple[AsTheSummaryShouldRead, ...] = (
    AsTheSummaryShouldRead(
        "train", "PT000175", 5,
        "with bumping into things at the sides and periods that have stopped",
        "with bumping into things at the sides and a recent loss of libido"),
    AsTheSummaryShouldRead(
        "train", "PT000297", 25,
        "with bumping into things at the sides and periods that have stopped",
        "with bumping into things at the sides and a reduced libido"),
    AsTheSummaryShouldRead(
        "train", "PT000255", 1,
        "likely hypertensive or peripartum-dilated cardiomyopathy",
        "likely a hypertensive or other dilated cardiomyopathy"),
    AsTheSummaryShouldRead(
        "eval", "EV000055", 1,
        "likely hypertensive or peripartum-dilated cardiomyopathy",
        "likely a hypertensive or other dilated cardiomyopathy"),
    AsTheSummaryShouldRead(
        "train", "PT000940", 1,
        "a 23-year-old pregnant pharmacist with chronic kidney disease",
        "a 23-year-old fisherwoman with chronic kidney disease"),
    AsTheSummaryShouldRead(
        "train", "PT000940", 1,
        "able to transfer independently in wheelchair",
        "walking unaided"),
)


def the_visit_of(events: Any, mrn: str, index: int) -> Dict[str, Any]:
    """One visit of a chart.

    Args:
        events: The patient's visits.
        mrn: Their record number, for the message a missing visit raises.
        index: The event number.

    Returns:
        The visit.

    Raises:
        KeyError: If the chart holds no such visit.
    """
    for event in events if isinstance(events, list) else []:
        if (event.get("metadata") or {}).get("event_index") == index:
            return event
    msg = f"{mrn} has no visit {index}"
    raise KeyError(msg)


def the_summary_of(patient: Dict[str, Any], index: int) -> Dict[str, Any]:
    """One planned event of a timeline.

    Args:
        patient: The patient.
        index: The event number.

    Returns:
        The planned event.

    Raises:
        KeyError: If the timeline holds no such event.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return entry
    msg = f"{patient.get('mrn_no')} has no planned event {index}"
    raise KeyError(msg)


def the_age_at(patient: Dict[str, Any], visit: Dict[str, Any]) -> float:
    """How old the patient was at one visit, from the header's age and the visit's own offset.

    Args:
        patient: The patient, read for their age today.
        visit: The visit, read for how long ago it was.

    Returns:
        The age, in years.

    Raises:
        ValueError: If the header records no age, or the visit no readable offset.
    """
    age = patient.get("age")
    offset = str((visit.get("metadata") or {}).get("date_offset") or "")
    days = parse_date_offset_days_ago(offset)
    if age is None or days is None:
        msg = f"{patient.get('mrn_no')} has age {age!r} and offset {offset!r}"
        raise ValueError(msg)
    return float(age) - days / DAYS_IN_A_YEAR


def a_name_of(patient: Dict[str, Any]) -> str:
    """A pattern matching any of the patient's own names, for an age written just after one."""
    parts = [word for word in str(patient.get("name") or "").split() if len(word) > 2]
    if not parts:
        msg = f"{patient.get('mrn_no')} has no name to read an age against"
        raise ValueError(msg)
    return "(?:" + "|".join(re.escape(word) for word in parts) + ")"


def the_age_settled(patient: Dict[str, Any], events: Any, row: AsTheAgeShouldRead) -> bool:
    """Put one note's opening age onto the age the patient was at that visit, in place.

    Args:
        patient: The patient, read for the header's age and name.
        events: Their visits.
        row: The note, and the ages it holds and should hold.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: If the field does not state the age after the name exactly once, or the
            replacement is not the age the visit's own offset gives.
    """
    visit = the_visit_of(events, row.mrn, row.index)
    wanted = round(the_age_at(patient, visit))
    if wanted != row.instead:
        msg = f"{row.mrn} visit {row.index} makes them {wanted}, not {row.instead}"
        raise ValueError(msg)
    note = ((visit.get("note") or {}).get("note")) or {}
    written = str(note.get(row.field) or "")
    stated = re.compile(a_name_of(patient) + A_BARE_AGE)
    found = [match for match in stated.finditer(written) if int(match.group(1)) == row.was]
    if not found:
        if any(int(match.group(1)) == row.instead for match in stated.finditer(written)):
            return False
        msg = f"{row.mrn} visit {row.index} {row.field} no longer states {row.was}"
        raise ValueError(msg)
    if len(found) != 1:
        msg = f"{row.mrn} visit {row.index} {row.field} states {row.was} {len(found)} times"
        raise ValueError(msg)
    opens, closes = found[0].span(1)
    note[row.field] = written[:opens] + str(row.instead) + written[closes:]
    return True


def the_passage_settled(events: Any, row: AsThePassageShouldRead) -> bool:
    """Put one passage onto the person the header records, in place.

    Args:
        events: The patient's visits.
        row: The passage, and how it should read.

    Returns:
        Whether anything changed.
    """
    note = ((the_visit_of(events, row.mrn, row.index).get("note") or {}).get("note")) or {}
    written = str(note.get(row.field) or "")
    if row.instead in written and not loosely(row.was).search(written):
        return False
    opens, closes = the_one_span(written, row.was, f"{row.mrn} visit {row.index} {row.field}")
    note[row.field] = written[:opens] + row.instead + written[closes:]
    return True


def the_summary_settled(patient: Dict[str, Any], seeds: Dict[str, Any],
                        row: AsTheSummaryShouldRead) -> Tuple[bool, int]:
    """Put one summary onto the person the header records, and the briefs quoting it, in place.

    Args:
        patient: The patient, read for the planned timeline.
        seeds: Their conversations.
        row: The summary, and how it should read.

    Returns:
        Whether the summary changed, and how many briefs followed.
    """
    entry = the_summary_of(patient, row.index)
    written = str(entry.get("encounter_summary") or "")
    if row.instead in written and not loosely(row.was).search(written):
        return False, 0
    opens, closes = the_one_span(written, row.was, f"{row.mrn} planned event {row.index}")
    entry["encounter_summary"] = written[:opens] + row.instead + written[closes:]
    followed = 0
    for session in seeds.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = str(segment.get("details") or "")
            if written in details:
                segment["details"] = details.replace(written, entry["encounter_summary"])
                followed += 1
    return True, followed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's notes state the people their headers record."""
    patient_file, chart_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted = {"notes stating an age above the header": 0,
               "passages describing another person": 0,
               "summaries describing another person": 0,
               "briefs quoting them": 0}
    for age in AS_THE_AGE_SHOULD_READ:
        if age.cohort == cohort:
            counted["notes stating an age above the header"] += the_age_settled(
                by_mrn[age.mrn], charts[age.mrn], age)
    for passage in AS_THE_PASSAGE_SHOULD_READ:
        if passage.cohort == cohort:
            counted["passages describing another person"] += the_passage_settled(
                charts[passage.mrn], passage)
    for summary in AS_THE_SUMMARY_SHOULD_READ:
        if summary.cohort != cohort:
            continue
        moved, followed = the_summary_settled(by_mrn[summary.mrn], seeds[summary.mrn], summary)
        counted["summaries describing another person"] += moved
        counted["briefs quoting them"] += followed
    if not dry_run and any(counted.values()):
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let a note state the person the header records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
