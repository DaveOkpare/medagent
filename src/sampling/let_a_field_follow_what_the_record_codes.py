"""
Puts three fields to what a record codes rather than to a word that happens to appear in it.

Three classes, each one a field answering to the wrong evidence.

Fifteen conversations about an adult are filed under a category that names a childhood. Twelve are
a cerebral palsy in patients of twenty-two to forty-six, one a measles at thirty-five and two a
mumps at twenty-six and forty-six, all filed under child and paediatric health. The condition is
real and lifelong in every one of them -- eleven of the twelve cerebral palsies cite the visit that
records it -- so it is the filing and not the conversation that is wrong, and the corpus has
already said where each belongs: it files twenty-two of its thirty-six cerebral palsy segments
under neurological health, twenty-eight of forty-two measles and thirty-five of fifty-three mumps
under communicable and infectious disease. These fifteen are the minority filing, and an adult
takes the majority one.

Which conversations that rule reaches is decided by the corpus rather than by hand, and it is
narrow for three reasons. A category only names an age in two cases, and the age it names is the
corpus's own: a child is under eighteen and `YOUTH_TOPIC_MAX_AGE` makes adolescent health good to
twenty-four, which leaves the academic burnout and the sexual-health questions of twenty- to
twenty-five-year-olds where they are. A question is exempt, because an adult may ask about anyone,
which is the waiver the corpus already applies to five diphtheria questions and four about sexual
health and consent. And a condition the corpus files mostly under the child's category has nowhere
else to go: diphtheria sits there seventeen times out of eighteen and congenital heart disease nine
out of nine, so neither moves.

Refiling those fifteen left two children behind, and two of thirty-six is not a second home for a
condition -- it is an outlier against the corpus's own counts. A nine-year-old's cerebral palsy
question and a thirteen-year-old's grounded presentation were the last two filed under child
health, and `test_every_filing_the_majority_still_wants_moved_is_one_its_patient_cannot_be_in`
reads exactly that: of every outlier filing it asks whether the patient could be in the majority
one, because where they could, one of the two passes that write a filing will move it and the two
will take turns for ever. So the demographic gate scopes a second reading here -- a filing the
corpus's counts call an outlier takes the majority home where the gate admits the patient into it.
Those two move; the acne of a twenty-four-year-old and the diphtheria of a man of twenty-seven
stay, their majority homes being ones the gate refuses them.

Sixteen care plans assert a diagnosis their record codes nowhere, and each one is accounted for by
a word that means something else. `let_the_chat_name_a_condition_the_record_holds` reads a record as
one pooled text and asks whether any distinctive word of the topic appears in it, which is what a
plan for a peptic ulcer disease, a generalised anxiety disorder, a chronic kidney disease, a
rheumatic heart disease, a chronic heart failure and a systemic lupus erythematosus all passed. The
words that passed them are "no lower-extremity ulcer" in a foot examination, "mild anxiety about
privacy", "renal function" in the workup of a snake bite, "a steady heart rate", "rather than
cardiac failure, given the absence of pulmonary crackles" and "denies any systemic symptoms". Two
of the six are a negation, two are a vital sign, one is an anatomical word and one is a feeling
rather than a diagnosis, and the nine read after the first seven are the same shapes again: a
chronic liver disease and a folate-deficiency anaemia on a man whose thirteen visits look at
neither, two somatic symptom disorders on records with an empty problem list, a chronic migraine on
a man whose record codes one mild tension-type headache three years ago, a generalised anxiety
disorder and a chronic kidney disease, a rheumatic heart disease on a woman whose nineteen visits
look at no heart valve, and a cirrhosis in a man of twenty-three with no hepatitis and no alcohol
anywhere. Not one of the sixteen cites a visit.

So all sixteen are read against what the record codes -- its problem list, each visit's own
condition and each visit's diagnoses -- rather than against its prose. A chronic diagnosis is a
coded thing. Fourteen take a condition the record does code, which no other plan on the record is
already about and which the segment's own session does not already hold; two have none to take and
ask after their condition instead, which is the correction the owning pass makes in the same
position. One of the fourteen had to be chosen twice: a stable angina collided with the
heart-healthy diet plan beside it in the same session, on the word they share, so that record took
the bereavement its chart also codes.

Thirty-six plans name a lifelong condition their record codes nowhere. Twenty of them need no
diagnosis to stand -- an obesity, a visible wound, a refractive error, an inguinal hernia -- which
is the tolerance the owning pass states and keeps. The sixteen that name a diagnosis nobody holds
until somebody has looked for it are the sixteen here, and the class is closed.

One visit is filed where its own plan cannot happen. EV000223's seventeenth is a hypertensive
urgency at a blood pressure of 190 over 127, and its plan's first line is "Admit for controlled
blood pressure reduction" with electrolytes, renal function and urine output ordered every six
hours. It is recorded as an outpatient clinic visit. It is the only severe visit at an outpatient
clinic in one thousand seven hundred and seventeen, and the only plan in four hundred and sixty-
four that admits from anywhere but an emergency department; the corpus's other thirty-nine
hypertensive urgencies are all severe and all in a ward or an emergency department. The severity is
right and the setting is wrong.

The generator's own plan for that visit settles it, and settles it twice over. Its summary of the
visit opens "Chinwe was brought to the emergency department with a severe headache and blurred
vision for 3 days" and ends "admitted for gradual BP lowering with oral antihypertensives over
24-48 hours", while the `care_setting` written beside that sentence says outpatient clinic. The
plan contradicts itself and the note followed the field rather than the sentence, so the setting
moves in both places: the visit's and the plan's. The viewer reads the two against each other,
which is how the second one came to light. Nothing else follows: all four hundred and seventy-one
emergency attendances whose plan admits carry the same outpatient SOAP note this visit already
has, and the one conversation citing the visit names no setting at all.

Usage:
    python src/sampling/let_a_field_follow_what_the_record_codes.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

import semantic_checks as checks

from data.corpus_files import read, write
from sampling.conversation import derive_expected_outcome
from sampling.integrity_rules import YOUTH_TOPIC_MAX_AGE
from sampling.let_the_segment_be_filed_where_its_condition_belongs import (
    a_filing_the_patient_admits,
    the_patient_as_the_rule_reads,
)
from sampling.let_the_chat_name_a_condition_the_record_holds import (
    AN_EDUCATIONAL_INQUIRY,
    AsTheRecordStands,
    _filed_where_it_belongs,
    _how_the_corpus_files_each_condition,
    _renamed,
    _the_record_of,
    a_thread_with_nothing_left_to_act_on,
    as_an_educational_inquiry,
    it_ends_in_a_plan,
    the_destination_a_question_reaches,
    the_thread_dropped,
    themes_following_its_segments,
)
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    derive_complexity_tier,
    derive_triage_category,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# The two categories whose names claim an age, with the age each one claims. Both bounds are the
# corpus's own: `YOUTH_TOPIC_MAX_AGE` is what `_is_youth_topic` reads, and the child's category
# carries the IMCI danger signs, which are an under-five instrument inside a paediatric category.
A_CHILD_IS_UNDER = 18.0
A_CATEGORY_THAT_CLAIMS_AN_AGE = {
    "Child & Pediatric Health (incl. IMCI Danger Signs)": A_CHILD_IS_UNDER,
    "Adolescent Health": float(YOUTH_TOPIC_MAX_AGE),
}
# A conversation that asks rather than presents. An adult may ask about anybody, so the category
# a question is filed under says nothing about the asker.
A_QUESTION = ("Educational Inquiry", "Question Whose Safe Answer")
A_PLAN = "Collaborative Care"

# What was measured, as the docstring sets it out. A re-run finds nothing.
FILINGS_AN_ADULT_TAKES = 15
# And the two children the first fifteen left in a filing that had become an outlier.
FILINGS_THE_CORPUS_COUNTS_REFILE = 2
OF_THOSE_A_CEREBRAL_PALSY = 12
PLANS_READ_AGAINST_WHAT_THE_RECORD_CODES = 16
OF_THOSE_RE_TOPICKED = 14
OF_THOSE_ASKED_ABOUT_INSTEAD = 2
VISITS_FILED_WHERE_THEIR_PLAN_CANNOT_HAPPEN = 1
# The setting is written twice over: on the visit, and on the generator's plan for it.
FIELDS_THE_MOVED_VISIT_IS_WRITTEN_IN = 2
# Left for a reading of their own, with the reason in the docstring: a plan for an obesity or a
# visible wound needs no diagnosis, and nine of the investigated kind each need their own.
PLANS_LEFT_FOR_A_READING_OF_THEIR_OWN = 0


class AsThePlanShouldRead(NamedTuple):
    """One care plan, the diagnosis it asserts, and the condition the record codes instead."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: Optional[str]
    because: str


AS_THE_PLAN_SHOULD_READ: Dict[str, Tuple[AsThePlanShouldRead, ...]] = {
    "train": (
        AsThePlanShouldRead("PT000012", "S-020", "SEG-01", "Chronic Peptic Ulcer Disease",
                            "Chronic Liver Disease / Cirrhosis",
                            "a foot examination recording no lower-extremity ulcer is not a "
                            "peptic ulcer; his record codes the cirrhosis at nine visits"),
        # His problem list spells it "Chronic kidney disease, stage 5 (kidney failure)", which no
        # segment in this corpus has ever been about. The topic takes the name the corpus does use
        # for it, two hundred and more times over, and the stage stays where the record keeps it.
        AsThePlanShouldRead("PT000012", "S-022", "SEG-02", "Chronic Peptic Ulcer Disease",
                            "Chronic Kidney Disease",
                            "his second plan for the same unheld ulcer takes the stage 5 kidney "
                            "failure his problem list carries"),
        AsThePlanShouldRead("PT000013", "S-023", "SEG-02", "Generalized Anxiety Disorder", None,
                            "mild anxiety about privacy is not an anxiety disorder, and his HIV, "
                            "kidney disease and hypertension each already have a plan"),
        AsThePlanShouldRead("PT000369", "S-008", "SEG-02",
                            "Liver cirrhosis / chronic liver disease", "Hypertension",
                            "a cirrhosis at twenty-three with no hepatitis and no alcohol "
                            "anywhere in twenty-five visits, against a hypertension five of "
                            "them record"),
    ),
    "eval": (
        AsThePlanShouldRead("EV000020", "S-001", "SEG-02", "Chronic Liver Disease",
                            "Alcohol Use Disorder",
                            "no visit of his thirteen looks at a liver, and the alcohol use "
                            "disorder two of them record has no plan of its own"),
        AsThePlanShouldRead("EV000020", "S-008", "SEG-01",
                            "Folate (vitamin B9) deficiency anemia",
                            "Diabetic Peripheral Neuropathy",
                            "nothing in his record counts a blood cell, and the neuropathy on "
                            "his problem list is recorded at two visits"),
        AsThePlanShouldRead("EV000041", "S-002", "SEG-01", "Somatic symptom disorder",
                            "Eczema / Atopic Dermatitis",
                            "her problem list is empty and the eczema at her second visit is the "
                            "one lifelong thing her five visits record"),
        AsThePlanShouldRead("EV000059", "S-003", "SEG-02", "Somatic symptom disorder",
                            "Cannabis use disorder",
                            "his problem list is empty and the cannabis use disorder his third "
                            "visit records has no plan of its own"),
        AsThePlanShouldRead("EV000065", "S-002", "SEG-01", "Chronic Migraine", "Hypertension",
                            "his record codes a mild tension-type headache once, three years "
                            "ago, and a hypertension at seven visits with no plan on it"),
        AsThePlanShouldRead("EV000122", "S-003", "SEG-02", "Generalized Anxiety Disorder",
                            "Grief and Bereavement",
                            "his problem list is empty, and the bereavement his third visit "
                            "records is what a man with a polytrauma behind him is living with"),
        AsThePlanShouldRead("EV000190", "S-002", "SEG-02", "Chronic Kidney Disease",
                            "Grief and Bereavement",
                            "no visit of his looks at a kidney; the stable angina he does carry "
                            "is the subject of the diet plan beside this one, and the "
                            "bereavement three months ago is not"),
        AsThePlanShouldRead("EV000229", "S-005", "SEG-04", "Rheumatic Heart Disease",
                            "Epilepsy, on treatment",
                            "no visit of her nineteen looks at a heart valve, and the epilepsy "
                            "three of them record was reviewed three months ago"),
        AsThePlanShouldRead("EV000029", "S-004", "SEG-01", "Chronic Heart Failure",
                            "Chronic Kidney Disease",
                            "a sentence denying cardiac failure is not a record of it; her "
                            "record codes the kidney disease at three visits"),
        AsThePlanShouldRead("EV000080", "S-003", "SEG-04", "Chronic Kidney Disease", None,
                            "renal function in the workup of a snake bite is not a kidney "
                            "disease, and the eczema this seven-year-old does carry is already "
                            "the subject of the segment beside it"),
        AsThePlanShouldRead("EV000103", "S-005", "SEG-01", "Rheumatic Heart Disease",
                            "Chronic Hepatitis C",
                            "a steady heart rate is not a rheumatic heart disease; her record "
                            "codes the hepatitis C and the cirrhosis behind it"),
        AsThePlanShouldRead("EV000110", "S-005", "SEG-01", "Systemic Lupus Erythematosus",
                            "Peptic Ulcer Disease",
                            "denying systemic symptoms is not a lupus; his record codes the "
                            "peptic ulcer at four visits and his vitiligo already has a plan"),
    ),
}


class AsTheVisitIsSeen(NamedTuple):
    """One visit, the setting it is recorded in, and the setting its own plan puts it in."""

    mrn: str
    at: int
    was: str
    instead: str
    because: str


AS_THE_VISIT_IS_SEEN: Dict[str, Tuple[AsTheVisitIsSeen, ...]] = {
    "train": (),
    "eval": (
        AsTheVisitIsSeen("EV000223", 17, "Outpatient Clinic", "Emergency Department",
                         "its plan admits for controlled blood pressure reduction and orders "
                         "six-hourly bloods, which no outpatient clinic in this corpus does"),
    ),
}


def what_the_record_codes(patient: Dict[str, Any], encounters: Any) -> Tuple[str, ...]:
    """Every condition a record names as a diagnosis rather than in passing.

    A chronic diagnosis is a coded thing: it sits on the problem list, or it is what a visit was
    for, or it is one of that visit's diagnoses. Prose is not evidence of it, which is the whole
    of this pass's quarrel with the reading that passed these seven plans.

    Args:
        patient: The patient, read for their problem list.
        encounters: Their visits.

    Returns:
        The conditions the record codes, in no particular order.
    """
    coded = [str(condition) for condition in patient.get("medical_conditions") or []]
    for encounter in encounters or ():
        metadata = encounter.get("metadata") or {}
        coded.append(str(metadata.get("linked_condition") or ""))
        coded.extend(str(diagnosis.get("name") or "")
                     for diagnosis in metadata.get("diagnoses") or ())
    return tuple(condition for condition in coded if condition)


def it_codes(coded: Tuple[str, ...], named: str) -> bool:
    """Whether a record codes one condition under any of the names it gives its own.

    Args:
        coded: What the record codes.
        named: The condition to look for.

    Returns:
        Whether the record holds it as a diagnosis.
    """
    return any(checks.same_condition(named, condition) for condition in coded)


def the_filing_an_adult_takes(segment: Dict[str, Any], age: float) -> Optional[str]:
    """The category an adult's conversation takes, where the one it has claims a childhood.

    Args:
        segment: The conversation.
        age: The patient's age.

    Returns:
        The category to file it under, or `None` where this one stands.
    """
    written = str(segment.get("category") or "")
    claimed = A_CATEGORY_THAT_CLAIMS_AN_AGE.get(written)
    if claimed is None or age <= claimed:
        return None
    if str(segment.get("discussion_type") or "").startswith(A_QUESTION):
        return None
    majority, _ = _how_the_corpus_files_each_condition().get(
        str(segment.get("specific_condition_name") or ""), ("", frozenset()))
    if not majority or majority == written:
        return None
    return majority


def the_filing_the_corpus_counts_call_an_outlier(session: Dict[str, Any],
                                                segment: Dict[str, Any],
                                                patient: Dict[str, Any]) -> Optional[str]:
    """The majority home a filing takes once the corpus's own counts call this one an outlier.

    Refiling the twelve adult cerebral palsies left two children in the filing they had vacated,
    and two of thirty-six is no longer a second home for a condition -- it is an outlier against
    the corpus's own counts, which is a different fault from the one the age rule reads and the
    one `test_every_filing_the_majority_still_wants_moved_is_one_its_patient_cannot_be_in` exists
    to stop. That check asks of every outlier filing whether the patient could be in the majority
    one, because where they could, one of the two passes that write a filing will move it and the
    two will take turns. So the gate is what scopes this: a nine-year-old and a thirteen-year-old
    with a cerebral palsy can be filed under neurological health and are, while the acne of a
    twenty-four-year-old and the diphtheria of a man of twenty-seven stay where they are, their
    majority homes being ones the gate refuses them.

    Args:
        session: The session the segment sits in, which the gate reads the patient's age at.
        segment: The conversation.
        patient: The patient.

    Returns:
        The category to file it under, or `None` where this one stands.
    """
    belongs, outliers = _how_the_corpus_files_each_condition().get(
        str(segment.get("specific_condition_name") or ""), ("", frozenset()))
    if not belongs or str(segment.get("category") or "") not in outliers:
        return None
    reader = the_patient_as_the_rule_reads(patient, session)
    return belongs if a_filing_the_patient_admits(belongs, segment, reader) else None


def the_grading_settled(segment: Dict[str, Any], patient: Dict[str, Any]) -> None:
    """Re-derive the three fields a segment's topic and acuity decide, in place.

    Args:
        segment: The conversation, corrected in place.
        patient: The patient, whose comorbidity burden the complexity reads.
    """
    outcome = derive_expected_outcome(segment)
    segment["expected_outcome"] = outcome.value
    segment["triage_category"] = derive_triage_category(outcome).value
    segment["complexity"] = derive_complexity_tier(
        AcuityLevel(str(segment.get("acuity"))),
        ComorbidityBurden(str(patient.get("baseline_comorbidity_burden")))).value


def the_plan_settled(segment: Dict[str, Any], row: AsThePlanShouldRead,
                     against: AsTheRecordStands) -> bool:
    """Put one care plan to a condition the record codes, or to the question it should ask.

    Args:
        segment: The conversation, corrected in place.
        row: The reading by hand, naming the condition the record codes instead.
        against: The record it belongs to, whose session's tools follow its segments.

    Returns:
        Whether the plan changed.
    """
    if str(segment.get("specific_condition_name") or "") != row.was:
        return False
    # A recast leaves the topic as it was -- it is the kind of conversation that moves, not the
    # illness -- so the topic alone cannot say whether this row has already been settled. Without
    # the second reading the two recasts rewrote their own scene on every run.
    if row.instead is None and str(segment.get("discussion_type") or "") == AN_EDUCATIONAL_INQUIRY:
        return False
    if row.instead is not None:
        _renamed(segment, row.instead)
        _filed_where_it_belongs(segment)
        the_grading_settled(segment, against.patient)
        return True
    segment["details"] = as_an_educational_inquiry(str(segment.get("details") or ""), row.was,
                                                  str(segment.get("category") or ""))
    segment["discussion_type"] = AN_EDUCATIONAL_INQUIRY
    if it_ends_in_a_plan(segment):
        the_destination_a_question_reaches(segment, against)
    if a_thread_with_nothing_left_to_act_on(segment):
        the_thread_dropped(segment)
    themes_following_its_segments(against.session)
    return True


def the_setting_settled(encounters: Any, row: AsTheVisitIsSeen) -> bool:
    """Put one visit in the setting its own plan puts it in, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        row: The reading by hand, naming the setting.

    Returns:
        Whether the setting changed.

    Raises:
        ValueError: If the record holds no such visit.
    """
    for encounter in encounters or ():
        metadata = encounter.get("metadata") or {}
        if metadata.get("event_index") != row.at:
            continue
        if str(metadata.get("setting") or "") != row.was:
            return False
        metadata["setting"] = row.instead
        return True
    msg = f"No visit {row.at} of {row.mrn}"
    raise ValueError(msg)


def the_planned_setting_settled(patient: Dict[str, Any], row: AsTheVisitIsSeen) -> bool:
    """Put the generator's own plan for a moved visit into the setting it describes, in place.

    The setting is written in three places -- the visit, the profile's planned timeline and the
    viewer's reading of the two together -- and `check_setting_mismatch` reads the plan against
    the visit. The plan is the stronger evidence here rather than a third copy to carry along: its
    own summary of this visit opens "Chinwe was brought to the emergency department" and ends
    "admitted for gradual BP lowering", so the `care_setting` beside it contradicted the sentence
    under it, and the note followed the field.

    Args:
        patient: The patient, whose planned timeline is corrected in place.
        row: The reading by hand, naming the setting.

    Returns:
        Whether the plan changed.
    """
    for planned in patient.get("expected_event_timeline") or ():
        if planned.get("event_index") != row.at:
            continue
        if str(planned.get("care_setting") or "") != row.was:
            return False
        planned["care_setting"] = row.instead
        return True
    return False


class AsTheRecordIsHeld(NamedTuple):
    """One patient's record as this pass reads and corrects it."""

    cohort: str
    patient: Dict[str, Any]
    encounters: Any
    record: Dict[str, Any]


def the_record_settled(held: AsTheRecordIsHeld) -> Dict[str, int]:
    """Settle every field of one record that answers to a word rather than to what it codes.

    Args:
        held: The patient, their visits and their conversations, corrected in place.

    Returns:
        How many filings, plans, visit settings and planned settings were settled.

    Raises:
        ValueError: If a row names a session or a segment the record no longer holds.
    """
    counted = {"filings": 0, "outlying filings": 0, "plans": 0, "settings": 0,
               "planned settings": 0}
    age = held.patient.get("age")
    mrn = str(held.patient.get("mrn_no") or "")
    sessions = held.record.get("sessions") or []
    for session in sessions:
        for segment in session.get("segments") or []:
            if age is not None and (belongs := the_filing_an_adult_takes(segment, float(age))):
                segment["category"] = belongs
                counted["filings"] += 1
            if outlying := the_filing_the_corpus_counts_call_an_outlier(session, segment,
                                                                       held.patient):
                segment["category"] = outlying
                counted["outlying filings"] += 1
    for row in AS_THE_PLAN_SHOULD_READ[held.cohort]:
        if row.mrn != mrn:
            continue
        session = next((one for one in sessions if one.get("session_id") == row.session), None)
        segment = next((one for one in (session or {}).get("segments") or ()
                        if one.get("segment_id") == row.segment), None)
        if segment is None:
            msg = f"No segment {row.session}/{row.segment} of {row.mrn}"
            raise ValueError(msg)
        against = AsTheRecordStands(held.patient,
                                    _the_record_of(held.patient, held.encounters or []),
                                    session, session is sessions[0])
        counted["plans"] += the_plan_settled(segment, row, against)
    for row in AS_THE_VISIT_IS_SEEN[held.cohort]:
        if row.mrn != mrn:
            continue
        counted["settings"] += the_setting_settled(held.encounters, row)
        counted["planned settings"] += the_planned_setting_settled(held.patient, row)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's filings, plans and settings."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    # Kept as the list it is written back as, with an index over the same dictionaries, so that a
    # planned setting corrected through the index is corrected in the file.
    everyone = read(DATA_DIR / patients_file)
    people = {person["mrn_no"]: person for person in everyone}
    emr = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    settings_moved = "visits filed where their own plan can happen"
    plans_moved = "planned visits put in the setting their own summary describes"
    counted = {"conversations an adult's own age refiles": 0,
               "conversations the corpus's own counts refile": 0,
               "care plans naming a diagnosis the record codes": 0,
               settings_moved: 0,
               plans_moved: 0}
    keys = list(counted)
    for mrn, record in seeds.items():
        settled = the_record_settled(
            AsTheRecordIsHeld(cohort, people.get(mrn) or {}, emr.get(mrn), record))
        for key, value in zip(keys, settled.values()):
            counted[key] += value
    if dry_run:
        return counted
    write(DATA_DIR / seed_file, seeds)
    # The visits and the profiles are only rewritten where a setting moved, so a cohort whose
    # settings all stand leaves them, and the lab sidecar beside them, untouched.
    if counted[settings_moved]:
        write(DATA_DIR / emr_file, emr)
    if counted[plans_moved]:
        write(DATA_DIR / patients_file, everyone)
    return counted


def main() -> None:
    """Let three fields follow what their record codes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
