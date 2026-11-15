"""Let a visit have the reason its own record gives, not the one its template brought.

Two kinds of visit state a reason nothing else in the record supports.

**A screening for an illness the record already holds.** Two visits are coded "Screening for
diabetes mellitus" in patients whose problem list says Type 2 Diabetes Mellitus. Both run the same
template: the patient "requesting a diabetes screening because of a strong family history", a
fasting glucose of 6.2 and an HbA1c that "place her in the pre-diabetes range". In a diagnosed
diabetic on treatment an HbA1c of 5.8 or 6.0 per cent is not pre-diabetes, it is good control, and
the visit is a routine glycaemic review. Both become that.

One of the two carries two more faults from the same template. Its patient is eighty-four and
weighs 38.9 kg at 163.4 cm, a body mass index of 14.6, and the plan counsels him "on modest
weight-loss goals of 5-7 % of body weight". His recorded waist circumference is 101 cm, which is
the figure the other record states, and is not a waist a body of that mass has. The advice becomes
nutritional support and the waist is measured for the body beside it.

**A rehabilitation for an operation nothing records.** Seven of the eight visits coded
"Rehabilitation after orthopaedic surgery" sit in records with no operation coded in the year
before them, and all seven run one template: stiffness and quadriceps weakness four or six weeks
after "surgical fixation of a lower-limb fracture", crutches, partial weight-bearing, no wound
discharge. The fixation is named in every one of their notes and coded in none of their records.

Deleting the visits would cost seven records a rehabilitation theme and the conversations that
cite them, and inventing an admission would be worse. What the records are missing is the one line
a chart actually carries for an operation done before or elsewhere: a history code. Each of the
seven gains one, naming the fracture and its fixation, which is how this corpus already carries a
limb lost before the record opens.

Two of the seven have an injury the record does hold, and their notes now cite it: a fall four
months earlier, and a traumatic spinal cord injury ten weeks earlier. Two more have a sentence
that contradicts its own visit -- one credits a cutaneous anthrax admission as "the background to
this consultation" about a leg, the other refers to a "last visit 2 months ago" that was an
unrelated cancer review -- and those sentences are retyped.

What the measurement refuted. Four more visits looked like weight-loss advice to an underweight
patient and are not: in each, "modest weight loss" is a symptom the patient reported, in chronic
pancreatitis, iron-deficiency anaemia and relapsed tuberculosis. Only the screening visit above
actually advises it.

Usage:
    python src/sampling/let_a_visit_have_the_reason_its_record_gives.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}
SEED_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}

IT_SCREENS_FOR_SOMETHING = re.compile(r"^screening for (.+?)\.?$", re.IGNORECASE)
# Where a planned visit says what it was for, beside the chart's own fields.
THE_SUMMARY = "the planned summary"
THE_DIAGNOSIS_HIGHLIGHTS = "the planned diagnosis highlights"
THE_NOTE_HIGHLIGHTS = "the planned note highlights"
IT_REHABILITATES_AN_OPERATION = re.compile(r"rehabilitation after orthopaedic surgery",
                                           re.IGNORECASE)
IT_IS_A_HISTORY_OF_THE_OPERATION = re.compile(r"history of .*fracture", re.IGNORECASE)
# How far back a record is read for the operation a rehabilitation follows.
AN_OPERATION_STAYS_RELEVANT_FOR_DAYS = 400


class ADiagnosisTheRecordDenies(NamedTuple):
    """One coded reason the record does not support, and the reason it does."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str
    code: str
    linked: str


AS_THE_DIAGNOSIS_READS: Tuple[ADiagnosisTheRecordDenies, ...] = (
    ADiagnosisTheRecordDenies("main", "PT000031", 17, "Screening for diabetes mellitus",
                              "Type 2 diabetes mellitus, routine glycaemic review", "E11.9",
                              "Type 2 Diabetes Mellitus"),
    ADiagnosisTheRecordDenies("eval", "EV000060", 7, "Screening for diabetes mellitus",
                              "Type 2 diabetes mellitus, routine glycaemic review", "E11.9",
                              "Type 2 Diabetes Mellitus"),
    ADiagnosisTheRecordDenies("main", "PT000252", 11, "Meningococcal meningitis",
                              "Mumps with meningitis", "B26.1", "Mumps meningitis"),
)


class AHistoryTheRecordOwes(NamedTuple):
    """One operation a rehabilitation visit follows and its record never coded."""

    cohort: str
    mrn: str
    at: int
    name: str
    code: str


A_HEALED_FRACTURE = "Z87.81"
A_HISTORY_THE_RECORD_OWES: Tuple[AHistoryTheRecordOwes, ...] = (
    AHistoryTheRecordOwes("main", "PT000031", 23,
                          "Personal history of a lower-limb fracture, internally fixed",
                          A_HEALED_FRACTURE),
    AHistoryTheRecordOwes("main", "PT000072", 4,
                          "Personal history of a lower-limb fracture, internally fixed",
                          A_HEALED_FRACTURE),
    AHistoryTheRecordOwes("main", "PT000089", 8,
                          "Personal history of a lower-limb fracture, internally fixed",
                          A_HEALED_FRACTURE),
    AHistoryTheRecordOwes("main", "PT000195", 12,
                          "Personal history of a lower-limb fracture, internally fixed",
                          A_HEALED_FRACTURE),
    AHistoryTheRecordOwes("main", "PT000355", 10,
                          "Personal history of a lower-limb fracture, internally fixed",
                          A_HEALED_FRACTURE),
    AHistoryTheRecordOwes("main", "PT000428", 21,
                          "Personal history of a lower-limb fracture, internally fixed",
                          A_HEALED_FRACTURE),
    AHistoryTheRecordOwes("main", "PT000466", 6,
                          "Personal history of a femoral fracture, internally fixed",
                          A_HEALED_FRACTURE),
)


class AsThePassageReads(NamedTuple):
    """One passage stating a reason, a figure or an interval the record does not support."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    # The first screening visit, in a woman diagnosed six years earlier.
    AsThePassageReads(
        "main", "PT000031", 17, "subjective",
        "presented to the primary health centre requesting a diabetes screening because of a "
        "strong family history of the disease and recent weight gain.",
        "presented to the primary health centre for her routine diabetes review, reporting recent "
        "weight gain."),
    AsThePassageReads(
        "main", "PT000031", 17, "assessment",
        "The patient is being screened for diabetes mellitus; her fasting glucose of "
        "6.2 mmol/L and HbA1c of 5.8 % place her in the pre‑diabetes range.",
        "Her type 2 diabetes is well controlled: a fasting glucose of 6.2 mmol/L and an "
        "HbA1c of 5.8 % are both within target."),
    AsThePassageReads(
        "main", "PT000031", 17, "assessment",
        "Given her age, BMI and family history she remains at high risk for progression to overt "
        "diabetes.",
        "Given her age, BMI and family history she remains at high risk of the complications her "
        "weight and blood pressure add to."),
    AsThePassageReads(
        "main", "PT000031", 17, "plan",
        "I ordered repeat fasting blood glucose and HbA1c as part of the screening.",
        "I ordered repeat fasting blood glucose and HbA1c as part of her routine review."),
    AsThePassageReads(
        "main", "PT000031", 17, "plan",
        "we will repeat the HbA1c in twelve months to assess whether lifestyle changes have "
        "altered her glycaemic status.",
        "we will repeat the HbA1c in six months to see whether the lifestyle changes have held "
        "her control where it is."),
    # The second, in a man of eighty-four whose body mass index is 14.6.
    AsThePassageReads(
        "eval", "EV000060", 7, "subjective",
        "presented for diabetes screening. He reports that his sibling prompted the visit because "
        "of a known family history of diabetes and recent perceived weight gain; his last glucose "
        "assessment was over a year ago.",
        "presented for his routine diabetes review. He reports that his sibling prompted the "
        "visit because he has been losing weight; his last glucose assessment was over a year "
        "ago."),
    AsThePassageReads(
        "eval", "EV000060", 7, "objective",
        "giving a body mass index of 14.7 kg/m², and waist circumference measures "
        "101 cm.",
        "giving a body mass index of 14.6 kg/m², and waist circumference measures "
        "64 cm."),
    AsThePassageReads(
        "eval", "EV000060", 7, "assessment",
        "He is being screened for diabetes mellitus. In the context of longstanding hypertension, "
        "well‑controlled HIV infection on antiretroviral therapy and stable ischaemic heart "
        "disease, his fasting glucose of 6.2 mmol/L and HbA1c of 6.0 % place him in the "
        "pre‑diabetic range. Age over 80, low body weight and family history increase his "
        "risk, although his BMI is low.",
        "His type 2 diabetes is well controlled, with a fasting glucose of 6.2 mmol/L "
        "and an HbA1c of 6.0 %, alongside longstanding hypertension, well‑controlled "
        "HIV infection on antiretroviral therapy and stable ischaemic heart disease. The concern "
        "at this visit is not his glucose but his weight: a body mass index of 14.6 at "
        "eighty‑four is severe undernutrition."),
    AsThePassageReads(
        "eval", "EV000060", 7, "plan",
        "We obtained a fasting blood glucose and HbA1c as part of the screening. I counselled him "
        "on modest weight‑loss goals of 5–7 % of body weight, aiming for at least "
        "150 minutes of moderate activity each week and limiting sugary beverages.",
        "We obtained a fasting blood glucose and HbA1c as part of his routine review. I counselled "
        "him and his sibling on increasing his energy and protein intake with small frequent "
        "meals, referred him to the nutrition clinic, and asked that his weight be recorded at "
        "every visit."),
    AsThePassageReads(
        "main", "PT000031", 17, THE_SUMMARY,
        "with a request for diabetes screening because of a family history and weight gain, last "
        "tested never ago. BMI 33.5, waist 101 cm. Diagnosed with Screening for diabetes "
        "mellitus; lifestyle intervention to lose 5-7% body weight, 150 minutes of weekly "
        "exercise, reduce sugary drinks, repeat HbA1c in 12 months.",
        "for her routine diabetes review, reporting recent weight gain. BMI 33.5, waist 101 cm. "
        "Her type 2 diabetes is well controlled with an HbA1c of 5.8%; lifestyle intervention to "
        "lose 5-7% body weight, 150 minutes of weekly exercise, reduce sugary drinks, repeat "
        "HbA1c in 6 months."),
    AsThePassageReads(
        "main", "PT000031", 17, THE_DIAGNOSIS_HIGHLIGHTS,
        "Screening for diabetes mellitus", "Type 2 diabetes mellitus, routine glycaemic review"),
    AsThePassageReads(
        "eval", "EV000060", 7, THE_SUMMARY,
        "with a request for diabetes screening because of a family history and weight gain, last "
        "tested over a year ago. BMI 14.7, waist 101 cm. Diagnosed with Screening for diabetes "
        "mellitus; lifestyle intervention to lose 5-7% body weight, 150 minutes of weekly "
        "exercise, reduce sugary drinks, repeat HbA1c in 12 months.",
        "for his routine diabetes review, his sibling having noticed him losing weight; last "
        "tested over a year ago. BMI 14.6, waist 64 cm. His type 2 diabetes is well controlled "
        "with an HbA1c of 6.0%; referred to the nutrition clinic for severe undernutrition, with "
        "his weight recorded at every visit."),
    AsThePassageReads(
        "eval", "EV000060", 7, THE_DIAGNOSIS_HIGHLIGHTS,
        "Screening for diabetes mellitus", "Type 2 diabetes mellitus, routine glycaemic review"),
    AsThePassageReads(
        "eval", "EV000060", 7, THE_NOTE_HIGHLIGHTS,
        "BMI 14.7, waist 101 cm", "BMI 14.6, waist 64 cm"),
    # The two rehabilitation visits whose own sentence contradicts their visit.
    AsThePassageReads(
        "main", "PT000031", 23, "subjective",
        "4 weeks ago Mukamana was brought in as an emergency with Suspected Cutaneous Anthrax, "
        "and that admission is the background to this consultation.",
        "4 weeks ago Mukamana was brought in as an emergency with Suspected Cutaneous Anthrax; "
        "that lesion has healed and she attends today about her leg."),
    AsThePassageReads(
        "main", "PT000072", 4, "subjective",
        "Aisha reports that since her last visit 2 months ago she has noticed modest improvement "
        "in knee flexion",
        "Aisha reports that since the fixation of her lower‑limb fracture two months ago she "
        "has noticed modest improvement in knee flexion"),
    # The two whose record holds the injury their rehabilitation follows.
    AsThePassageReads(
        "main", "PT000428", 21, "subjective",
        "Junior reports persistent stiffness and generalised weakness six weeks after surgical "
        "fixation of his lower‑limb fracture.",
        "Junior reports persistent stiffness and generalised weakness six weeks after surgical "
        "fixation of the lower‑limb fracture he sustained in the fall he was seen for four "
        "months ago."),
    AsThePassageReads(
        "main", "PT000355", 10, "subjective",
        "Folake Aderibigbe presents four weeks after surgical fixation of a lower‑limb "
        "fracture with persistent stiffness",
        "Folake Aderibigbe presents four weeks after surgical fixation of the lower‑limb "
        "fracture she sustained in the injury that left her paraplegic, with persistent stiffness"),
# The admission whose own viral PCR names the illness its codes do not. Its planned summary and
    # its diagnosis highlight already say "Mumps meningitis"; the codes, the admission and
    # discharge diagnoses and one interval were left behind.
    AsThePassageReads(
        "main", "PT000252", 11, "admission_diagnosis",
        "Meningococcal meningitis (severe)", "Mumps with meningitis (severe)"),
    AsThePassageReads(
        "main", "PT000252", 11, "discharge_diagnosis",
        "Meningococcal meningitis", "Mumps with meningitis"),
    AsThePassageReads(
        "main", "PT000252", 11, "hospital_course_narrative",
        "three months after the meningococcal meningitis for which she had completed intravenous "
        "ceftriaxone",
        "six weeks after the meningococcal meningitis for which she had completed intravenous "
        "ceftriaxone"),
)


class AsTheHeaderReads(NamedTuple):
    """One header field naming a reason, or a speaker, the record does not hold."""

    cohort: str
    mrn: str
    field: str
    was: str
    instead: str


AS_THE_HEADER_READS: Tuple[AsTheHeaderReads, ...] = (
    # A ninety-one-year-old whose only condition is a breast cancer, and whose proxy line gives
    # her an untreated ear discharge no visit, code, plan or conversation holds.
    AsTheHeaderReads("main", "PT000687", "proxy_details",
                     "Daughter presenting on behalf of her 91-year-old mother, who has "
                     "long-standing untreated ear discharge",
                     "Daughter presenting on behalf of her 91-year-old mother, who is under "
                     "treatment for breast cancer"),
)


def the_header_settled(patient: Dict[str, Any], row: AsTheHeaderReads) -> Optional[bool]:
    """Put one header field on what the record holds, in place.

    Args:
        patient: The patient, corrected in place.
        row: The field, and how it should read.

    Returns:
        `True` where it was settled, `None` where it already reads that way, `False` where the
        header holds neither reading.
    """
    written = str(patient.get(row.field) or "")
    if written == row.instead:
        return None
    if written != row.was:
        return False
    patient[row.field] = row.instead
    return True


class AsTheSpeakerReads(NamedTuple):
    """One conversation whose brief gives a speaker the header does not."""

    cohort: str
    mrn: str
    session: str
    segment: str
    was: str
    instead: str


# Sixteen records have the header "Patient querying for self" while one conversation has a partner
# or relative speak for them. In fifteen that one segment sits among eighteen to fifty-one, which
# is what happens -- a partner makes one call -- and the header names the usual arrangement, so
# they stay. EV000025 holds three segments in all, so one is a third of the record, and there the
# brief is the odd one out.
AS_THE_SPEAKER_READS: Tuple[AsTheSpeakerReads, ...] = (
    AsTheSpeakerReads("eval", "EV000025", "S-001", "SEG-01",
                      "Immaculee's partner, speaking on Immaculee's behalf rather than Immaculee "
                      "directly, opens this segment",
                      "Immaculee opens this segment"),
)


def the_speaker_settled(record: Dict[str, Any], row: AsTheSpeakerReads) -> Optional[bool]:
    """Put one conversation's brief on the speaker its header gives, in place.

    Args:
        record: The patient's conversations, corrected in place.
        row: The conversation, and how its brief should read.

    Returns:
        `True` where it was settled, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    for session in record.get("sessions") or ():
        if str(session.get("session_id")) != row.session:
            continue
        for segment in session.get("segments") or ():
            if str(segment.get("segment_id")) != row.segment:
                continue
            written = str(segment.get("details") or "")
            if row.instead in written:
                return None
            if written.count(row.was) != 1:
                return False
            segment["details"] = written.replace(row.was, row.instead)
            return True
    return False


class AsTheTopicReads(NamedTuple):
    """One conversation named for the reason its visit no longer has.

    Renaming a conversation's topic is priced by what reads it: the segment's own filing category,
    and the sibling segments of its session, whose details name their neighbours by topic.
    """

    cohort: str
    mrn: str
    session: str
    segment: str
    was: str
    instead: str
    category: str
    siblings: Tuple[str, ...]


# Empty, and the one row it held is worth recording. PT000031's S-010/SEG-03 was a blood glucose
# screening on a man whose record already holds the diabetes, and this pass renamed it to the
# diabetes itself. `let_a_serial_catastrophe_go_to_its_own_patient` then renamed it again, to the
# hypertension -- which is the better reading twice over: the session's SEG-02 is already a
# diabetes walkthrough, so the first rename had given one sitting the same topic twice, and the
# visit SEG-03 cites is the emergency attendance that recorded a hypertensive emergency. The row
# is retired rather than reapplied.
AS_THE_TOPIC_READS: Tuple[AsTheTopicReads, ...] = ()


def the_topic_settled(record: Dict[str, Any], row: AsTheTopicReads) -> Optional[bool]:
    """Name one conversation for the reason its visit now has, in place.

    Args:
        record: The patient's conversations, corrected in place.
        row: The conversation, and how its topic should read.

    Returns:
        `True` where it was renamed, `None` where it already reads that way, `False` where the
        record holds no such conversation.
    """
    for session in record.get("sessions") or ():
        if str(session.get("session_id")) != row.session:
            continue
        for segment in session.get("segments") or ():
            if str(segment.get("segment_id")) != row.segment:
                continue
            named = str(segment.get("specific_condition_name"))
            if named == row.instead and segment.get("category") == row.category:
                return None
            if named not in (row.was, row.instead):
                return False
            segment["specific_condition_name"] = row.instead
            segment["category"] = row.category
            _the_siblings_renamed(session, row)
            return True
    return False


def _the_siblings_renamed(session: Dict[str, Any], row: AsTheTopicReads) -> None:
    """Rename the topic where a session's other segments name it in their details."""
    was, instead = f"{row.segment} ({row.was})", f"{row.segment} ({row.instead})"
    for segment in session.get("segments") or ():
        if str(segment.get("segment_id")) not in row.siblings:
            continue
        details = segment.get("details")
        if isinstance(details, str) and was in details:
            segment["details"] = details.replace(was, instead)


def the_diagnosis_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                          row: ADiagnosisTheRecordDenies) -> Optional[bool]:
    """Put one visit's coded reason on the one its record supports, in place.

    The planned timeline names the condition a visit is linked to as well as the chart does, and
    the viewer reads both, so the plan's copy moves with the chart's.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.
        row: The diagnosis, and how it should read.

    Returns:
        `True` where it was settled, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    metadata = (_the_visit_at(encounters, row.at) or {}).get("metadata")
    if metadata is None:
        return False
    named = [one for one in metadata.get("diagnoses") or () if str(one.get("name")) == row.was]
    if not named:
        return None if any(str(one.get("name")) == row.instead
                           for one in metadata.get("diagnoses") or ()) else False
    for diagnosis in named:
        diagnosis["name"] = row.instead
        diagnosis["icd10_code"] = row.code
    metadata["linked_condition"] = row.linked
    planned = _the_planned_visit(patient, row.at)
    if planned is not None:
        planned["linked_condition"] = row.linked
    return True


def _the_planned_visit(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One planned event of a timeline, or `None` where the timeline holds no such event."""
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") == at:
            return entry
    return None


def the_history_recorded(encounters: Sequence[Dict[str, Any]],
                         row: AHistoryTheRecordOwes) -> Optional[bool]:
    """Code the operation a rehabilitation visit follows, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        row: The history, and the visit that owes it.

    Returns:
        `True` where it was coded, `None` where it already is, `False` where there is no such
        visit.
    """
    metadata = (_the_visit_at(encounters, row.at) or {}).get("metadata")
    if metadata is None:
        return False
    coded = metadata.setdefault("diagnoses", [])
    if any(str(one.get("name")) == row.name for one in coded):
        return None
    coded.append({"name": row.name, "icd10_code": row.code})
    return True


def the_passage_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                        row: AsThePassageReads) -> Optional[bool]:
    """Retype one passage so it states what the record supports, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.
        row: The passage, and how it should read.

    Returns:
        `True` where it was retyped, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    if row.field in (THE_DIAGNOSIS_HIGHLIGHTS, THE_NOTE_HIGHLIGHTS):
        named = ("diagnosis_highlights" if row.field == THE_DIAGNOSIS_HIGHLIGHTS
                 else "note_highlights")
        listed = ((_the_planned_visit(patient, row.at) or {}).get("key_highlights")
                  or {}).get(named)
        if listed is None:
            return False
        if row.instead in listed:
            return None
        if row.was not in listed:
            return False
        listed[listed.index(row.was)] = row.instead
        return True
    if row.field == THE_SUMMARY:
        holder, field = _the_planned_visit(patient, row.at) or {}, "encounter_summary"
    else:
        holder = ((_the_visit_at(encounters, row.at) or {}).get("note") or {}).get("note") or {}
        field = row.field
    written = str(holder.get(field) or "")
    if row.instead in written:
        return None
    if written.count(row.was) != 1:
        return False
    holder[field] = written.replace(row.was, row.instead)
    return True


def _the_visit_at(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, or `None` where the chart holds no such visit."""
    for encounter in encounters:
        if (encounter.get("metadata") or {}).get("event_index") == at:
            return encounter
    return None


def the_screenings_for_an_illness_already_held(
        patients: Sequence[Dict[str, Any]], emr: Dict[str, Any]) -> List[Tuple[str, int, str]]:
    """Every visit screening for an illness the record already carries.

    Args:
        patients: The cohort.
        emr: Their visits, keyed by record number.

    Returns:
        One row per visit, as the record number, the event number and what it screens for.
    """
    found = []
    for patient in patients:
        listed = " ".join(str(one) for one in patient.get("medical_conditions") or ()).lower()
        for encounter in emr.get(str(patient["mrn_no"])) or []:
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                named = IT_SCREENS_FOR_SOMETHING.match(str(diagnosis.get("name") or "").strip())
                if named and named.group(1).strip().lower().split()[0] in listed:
                    found.append((str(patient["mrn_no"]),
                                  encounter["metadata"]["event_index"], named.group(1)))
    return found


def the_rehabilitations_with_no_operation_recorded(
        emr: Dict[str, Any]) -> List[Tuple[str, int]]:
    """Every rehabilitation visit whose record codes no operation and no history of one.

    Args:
        emr: The cohort's visits, keyed by record number.

    Returns:
        One row per visit, as the record number and the event number.
    """
    found = []
    for mrn, encounters in emr.items():
        for encounter in encounters:
            coded = (encounter.get("metadata") or {}).get("diagnoses") or ()
            if not any(IT_REHABILITATES_AN_OPERATION.search(str(one.get("name") or ""))
                       for one in coded):
                continue
            if any(IT_IS_A_HISTORY_OF_THE_OPERATION.search(str(one.get("name") or ""))
                   for one in coded):
                continue
            if not _an_operation_before(encounters, encounter):
                found.append((mrn, encounter["metadata"]["event_index"]))
    return found


AN_OPERATION = re.compile(
    r"fracture|arthroplasty|fixation|amputat|laparotomy|appendic|nailing|osteotomy|replacement"
    r"|surgical|repair of|debridement|graft|hernia|caesarean|splenectom|cholecystect", re.IGNORECASE)


def _an_operation_before(encounters: Sequence[Dict[str, Any]],
                         encounter: Dict[str, Any]) -> bool:
    """Whether the record codes an operation in the year before one visit."""
    when = _when(encounter)
    for other in encounters:
        gap = _when(other) - when
        if not 0 < gap <= AN_OPERATION_STAYS_RELEVANT_FOR_DAYS:
            continue
        coded = " ".join(str(one.get("name"))
                         for one in (other.get("metadata") or {}).get("diagnoses") or ())
        if AN_OPERATION.search(coded):
            return True
    return False


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")) or 0.0)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's stated reasons against the records that hold them."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = read(patients_path)
    emr = read(emr_path)
    seeds_path = DATA_DIR / SEED_FILES[cohort]
    seeds = read(seeds_path)
    held = {str(patient["mrn_no"]): patient for patient in patients}
    counted: Dict[str, int] = {}
    for reason, rows, apply in (
            ("an operation a rehabilitation follows, now coded", A_HISTORY_THE_RECORD_OWES,
             the_history_recorded),
            ("a passage stating what the record does not", AS_THE_PASSAGE_READS,
             the_passage_settled)):
        for row in rows:
            if row.cohort != cohort:
                continue
            settled = (apply(held[row.mrn], emr.get(row.mrn) or [], row)
                       if apply is the_passage_settled else apply(emr.get(row.mrn) or [], row))
            if settled is None:
                continue
            key = reason if settled else f"NOT FOUND: {reason}"
            counted[key] = counted.get(key, 0) + 1
    for diagnosis in AS_THE_DIAGNOSIS_READS:
        if diagnosis.cohort != cohort or diagnosis.mrn not in held:
            continue
        settled = the_diagnosis_settled(held[diagnosis.mrn], emr.get(diagnosis.mrn) or [],
                                        diagnosis)
        if settled is None:
            continue
        key = ("a coded reason its own record denies" if settled
               else "NOT FOUND: a coded reason its own record denies")
        counted[key] = counted.get(key, 0) + 1
    for header in AS_THE_HEADER_READS:
        if header.cohort != cohort or header.mrn not in held:
            continue
        settled = the_header_settled(held[header.mrn], header)
        if settled is None:
            continue
        key = ("a header naming what the record does not hold" if settled
               else "NOT FOUND: a header")
        counted[key] = counted.get(key, 0) + 1
    for speaker in AS_THE_SPEAKER_READS:
        if speaker.cohort != cohort:
            continue
        settled = the_speaker_settled(seeds.get(speaker.mrn) or {}, speaker)
        if settled is None:
            continue
        key = ("a brief giving a speaker the header does not" if settled
               else "NOT FOUND: a speaker")
        counted[key] = counted.get(key, 0) + 1
    for topic in AS_THE_TOPIC_READS:
        if topic.cohort != cohort:
            continue
        settled = the_topic_settled(seeds.get(topic.mrn) or {}, topic)
        if settled is None:
            continue
        key = ("a conversation named for the reason the visit no longer has" if settled
               else "NOT FOUND: a conversation's topic")
        counted[key] = counted.get(key, 0) + 1
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
        write(seeds_path, seeds)
    return counted


def main() -> None:
    """Let a visit have the reason its record gives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
