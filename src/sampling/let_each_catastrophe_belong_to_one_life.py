"""
Gives two patients' runs of unrelated catastrophe to the people they should have happened to.

A thirteen-year-old girl with early-onset schizophrenia has, inside twenty months, two cholera
admissions, a dysentery, a nephrotic syndrome, an obstructed infected kidney from a ureteric
calculus, a wrist fracture, two episodes of persistent vomiting needing drips, and two deliriums.
Her psychiatric course is the record: a first presentation as confusion, two admissions for
passive suicidal ideation, risperidone titrated from 0.5 mg to 1 mg over eight clinic visits. The
cholera, the dysentery, the nephrotic syndrome and the stone are not hers and not each other's.

A thirty-nine-year-old Ethiopian farmer with heart failure, atrial fibrillation and an
asthma-COPD overlap has a dense, coherent cardiorespiratory record across thirty visits -- and
inside eighteen months she also has cutaneous anthrax, a toxic mushroom poisoning, a corrosive
bleach ingestion and an acute psychotic episode presenting as a belief of spiritual attack. The
first three belong to three different lives.

Five people are written to carry them, each one a person rather than a row:

    A seven-year-old boy in the same cholera-affected settlement takes both cholera admissions and
    the dysentery, which is one life: a child in an outbreak who comes back twice.

    A nine-year-old girl takes the obstructed infected kidney from a ureteric stone and, two
    months later, the nephrotic syndrome that brought her back. Two kidney problems in one child
    is unusual but it is one child's kidneys, which is more than the schizophrenic girl's record
    could say for either of them.

    A cattle keeper in the Ethiopian highlands takes the cutaneous anthrax, which is where anthrax
    comes from.

    A man who forages in the same highlands takes the mushroom poisoning.

    A two-year-old takes the bleach, because an accidental corrosive ingestion is a toddler
    reaching a bottle under a sink and almost never anybody else.

What stays, and reads better for staying: the girl's wrist fracture and her two vomiting
admissions, which are an ordinary childhood and are no longer rated severe; and the farmer's
psychotic episode, which becomes the delirium her hypercapnia explains, because a first psychosis
at thirty-nine treated once with risperidone and never followed up was never a psychosis.

Usage:
    python src/sampling/let_each_catastrophe_belong_to_one_life.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from sampling.apply_conversation_length import normalised, raw_multiplier, rescale_session
from sampling.disperse_catastrophe_clusters import (
    LANGUAGE_BY_ETHNICITY,
    Recipient,
    address_in_the_same_town,
    biodata,
    moved_segments,
)
from data.clinical_reference import MEDIAN_WEIGHT_BY_AGE
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient
from sampling.patient_biodata_coherence import coherent_education, coherent_marital_status
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
PATIENT_FILE = "patients.json"
EMR_FILE = "emr.json"
SEED_FILE = "session_seeds.json"

NEW_SESSION_ID = "S-001"
SEGMENT_ID = "SEG-{position:02d}"

# Sex-averaged WHO median length and height in centimetres by age in years, to go with the median
# weight the corpus already holds. A new patient inherits their town and their country from the
# record the illness is leaving, but never that patient's body: a seven-year-old boy who inherited
# a thirteen-year-old girl's 171.5 cm would be the fault this pass exists to remove.
MEDIAN_HEIGHT_BY_AGE: Tuple[Tuple[float, float], ...] = (
    (0.0, 49.9), (0.25, 61.4), (0.5, 67.0), (1.0, 75.0), (1.5, 82.0), (2.0, 87.0), (3.0, 96.0),
    (4.0, 103.0), (5.0, 110.0), (6.0, 116.0), (7.0, 122.0), (8.0, 128.0), (9.0, 133.0),
    (10.0, 138.0), (11.0, 144.0), (12.0, 150.0), (13.0, 157.0), (14.0, 163.0), (15.0, 167.0),
    (16.0, 170.0), (17.0, 171.0), (18.0, 171.5),
)
A_CHILD_IS_UNDER = 18.0
# Where a grown-up's build is not on a curve, it is the middle of the adult range this corpus uses.
AN_ADULT_IS_ABOUT = {"M": (168.0, 64.0), "F": (160.0, 58.0)}


def _on_the_curve(age: float, table: Tuple[Tuple[float, float], ...]) -> float:
    """The median measurement for one age, interpolated between the table's points.

    Args:
        age: The age in years.
        table: Age and median pairs, in order.

    Returns:
        The median.
    """
    if age <= table[0][0]:
        return table[0][1]
    for (lower, at_lower), (upper, at_upper) in zip(table, table[1:]):
        if age <= upper:
            share = (age - lower) / (upper - lower)
            return at_lower + share * (at_upper - at_lower)
    return table[-1][1]


def the_build_for(age: float, sex: str) -> Tuple[float, float]:
    """The height and weight a new patient of this age and sex is given.

    Args:
        age: Their age in years.
        sex: `M` or `F`.

    Returns:
        (height in centimetres, weight in kilograms), each to one decimal.
    """
    if age < A_CHILD_IS_UNDER:
        return (round(_on_the_curve(age, MEDIAN_HEIGHT_BY_AGE), 1),
                round(_on_the_curve(age, MEDIAN_WEIGHT_BY_AGE), 1))
    height, weight = AN_ADULT_IS_ABOUT.get(str(sex).upper()[:1], AN_ADULT_IS_ABOUT["F"])
    return height, weight


@dataclass(frozen=True)
class ALifeOfItsOwn:
    """A patient written to carry one coherent group of illnesses that happened to somebody else."""

    from_mrn: str
    event_indices: Tuple[int, ...]
    recipient: Recipient
    # What the new patient carries on their own problem list, where the illnesses imply one.
    conditions: Tuple[str, ...] = ()
    proxy: Optional[str] = None


# Each group is one life. The town and the country stay with the illness -- an anthrax cluster
# belongs where the cattle are and a cholera outbreak where the outbreak was -- and the age, the
# sex and the work are the ones the illness actually fits.
WHOSE_LIFE_IT_IS: Tuple[ALifeOfItsOwn, ...] = (
    # Palesa Letsoalo, 13, Basotho, early-onset schizophrenia. She keeps the psychiatric course.
    ALifeOfItsOwn("PT000322", (12, 14, 17),
                  Recipient("PT000740", "Katleho Mofokeng", 7, "M", "Primary school pupil (Grade 2)",
                            "Basotho (South Africa)", "Lives with his mother and two sisters in a "
                                                      "single room with a shared standpipe"),
                  proxy="Mother presenting concerns for her 7-year-old son, who has been admitted "
                        "twice during the cholera outbreak in their settlement"),
    ALifeOfItsOwn("PT000322", (13, 9),
                  Recipient("PT000741", "Naledi Tshabalala", 9, "F", "Primary school pupil (Grade 4)",
                            "Basotho (South Africa)", "Lives with both parents and a younger brother"),
                  conditions=("Nephrotic syndrome",),
                  proxy="Mother presenting concerns for her 9-year-old daughter, who has been on "
                        "and off steroids for nephrotic syndrome since she was eight"),
    # Yeshi Alemu, 39, Amhara, heart failure and airways disease. She keeps the cardiorespiratory
    # record, which is thirty visits of it.
    ALifeOfItsOwn("PT000056", (15,),
                  Recipient("PT000742", "Getachew Tadesse", 46, "M", "Cattle keeper and hide trader",
                            "Amhara", "Lives with his wife, four children and his mother")),
    ALifeOfItsOwn("PT000056", (18,),
                  Recipient("PT000743", "Alemnesh Worku", 33, "F", "Subsistence farmer",
                            "Amhara", "Lives with her husband and three children")),
    ALifeOfItsOwn("PT000056", (23,),
                  Recipient("PT000744", "Bereket Haile", 2, "M", "Not yet at school",
                            "Amhara", "Lives with his parents and grandmother in a two-room house"),
                  proxy="Mother presenting concerns for her 2-year-old son, who drank from a "
                        "bleach bottle kept under the washing stand"),
)

# A wrist fracture and a drip for vomiting are an ordinary childhood, not a catastrophe, and the
# severity they carried is what made the run of them look like one.
AS_ORDINARY_AS_IT_WAS: Dict[Tuple[str, int], str] = {
    ("PT000322", 2): "Moderate",
    ("PT000322", 11): "Moderate",
    ("PT000322", 16): "Moderate",
}
# A first psychosis at thirty-nine, treated once and never followed up, in a woman whose own
# disease makes her hypercapnic: the delirium is the diagnosis her record already supports.
AS_HER_OWN_DISEASE_EXPLAINS: Dict[Tuple[str, int], Tuple[Tuple[str, str], ...]] = {
    ("PT000056", 14): (
        ("Acute psychotic episode presenting as a belief of spiritual attack",
         "Acute delirium presenting as a belief of spiritual attack"),
    ),
}
AS_THE_DELIRIUM_READS = (
    " This is a delirium and not a first psychosis: she is forty, has no psychiatric history, and "
    "her chronic airways disease leaves her carbon dioxide high enough to cloud the mind when a "
    "chest infection pushes it higher. The risperidone is for the agitation and stops when she "
    "clears, and the family's reading of it as a spiritual attack is met rather than contradicted."
)
# The one note in the corpus whose plan is blank.
WHERE_A_PLAN_IS_MISSING = {
    ("PT000735", 2): (
        "1. Immediate decompression: pass a 16 Fr urethral catheter now, record the residual "
        "volume drained, and watch for post-obstructive diuresis over the next six hours.\n"
        "2. Pharmacotherapy: continue tamsulosin 0.4 mg once daily and finasteride 5 mg once "
        "daily; paracetamol 1 g as needed for discomfort.\n"
        "3. Investigations: renal function and electrolytes now and at twenty-four hours, and a "
        "prostate-specific antigen once the retention has settled, not today, because retention "
        "raises it on its own.\n"
        "4. Herbal preparation: ask him to stop the prostate remedy while he is catheterised, and "
        "explain that it has not relieved the obstruction and may interact with the tamsulosin.\n"
        "5. Trial without catheter in seven days in the urology clinic; if it fails, discuss "
        "transurethral resection.\n"
        "6. His brother, who has the same symptoms, is offered an appointment of his own.\n"
        "7. Return immediately for fever, flank pain, inability to pass urine after the catheter "
        "is removed, or blood in the urine."),
}


def the_new_patient(life: ALifeOfItsOwn, source: Dict[str, Any],
                    events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The biodata of somebody written to carry one group of illnesses.

    Args:
        life: Whose life it is.
        source: The patient the illnesses are leaving.
        events: The encounters moving to them.

    Returns:
        The biodata entry.
    """
    patient = biodata(life.recipient, source)
    patient["medical_conditions"] = list(life.conditions)
    patient["expected_num_encounters"] = len(events)
    # A body, a burden and a schooling of their own: everything the inherited row would have got
    # wrong for a person of a different age.
    age, sex = float(life.recipient.age), str(life.recipient.sex)
    patient["height_cm"], patient["weight_kg"] = the_build_for(age, sex)
    patient["baseline_comorbidity_burden"] = the_burden_of(patient["medical_conditions"])
    patient["tier"] = the_tier_for(patient["baseline_comorbidity_burden"])
    patient["marital_status"] = coherent_marital_status(
        age, sex, str(source.get("marital_status") or "Single"), None)
    patient["pregnancy_status"] = ("Not applicable" if sex.upper().startswith("M") or age < 10
                                  else str(source.get("pregnancy_status") or "Not applicable"))
    culture = dict(patient.get("sociocultural") or {})
    culture["education_level"] = coherent_education(age, life.recipient.occupation,
                                                    str(culture.get("education_level") or ""))
    patient["sociocultural"] = culture
    if life.proxy:
        patient["consultation_type"] = ("Mother / Father querying for her child"
                                        if life.recipient.age < 13
                                        else "Patient querying for self")
        patient["proxy_details"] = life.proxy
    return patient


def the_events_moved(events: List[Dict[str, Any]], mrn: str) -> List[Dict[str, Any]]:
    """The same encounters, recorded against the patient they happened to and renumbered from one.

    Args:
        events: The encounters, oldest first.
        mrn: The new patient's number.

    Returns:
        The encounters as the new record holds them.
    """
    moved = json.loads(json.dumps(events))
    for position, event in enumerate(moved, start=1):
        event["metadata"]["mrn_no"] = mrn
        event["metadata"]["event_index"] = position
    return moved


# A new patient has one session, so it is their current one, and a current conversation is
# happening today. Everything it cites is in the past, which is what makes every segment in it a
# conversation about a record rather than a presentation of something new.
TODAY = "-0 days"
# A segment that presented an illness when it happened cannot present it from today, because the
# record already holds it: it becomes the walkthrough of that visit the corpus has a type for.
AS_IT_READS_FROM_TODAY = {
    "discussion_type": "Explanation/Walkthrough of a Past EMR Visit (what happened, what it meant, "
                       "what the plan was)",
    "expected_outcome": "EMR_DETAIL_CLARIFIED",
    "triage_category": "routine",
}
A_PRESENTATION = ("New Case Presentation", "New Presentation")


def the_sessions_handed_over(life: ALifeOfItsOwn, seed: Dict[str, Any],
                            renumbered: Dict[int, int], moving: List[Dict[str, Any]],
                            people: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    """Take the conversations about the illnesses out of one record and into the new one.

    Args:
        life: Whose life it is.
        seed: The old patient's conversations, corrected in place.
        renumbered: The old event index of each moved encounter, mapped to its new one.
        moving: The encounters moving, read for when the last of them happened.
        people: (the new patient, the patient the illnesses are leaving).

    Returns:
        The new patient's conversations.
    """
    patient, source = people
    profile = seed.get("linguistic_profile") or {}
    held = {"assistant_identity": seed.get("assistant_identity"),
            "linguistic_profile": profile, "sessions": []}
    taken: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for index in life.event_indices:
        taken += [pair for pair in moved_segments(seed, index) if pair[1] not in
                  [other for _session, other in taken]]
    if not taken:
        return held
    segments = []
    for session, segment in taken:
        session["segments"] = [other for other in session["segments"] if other is not segment]
        segment["linked_emr_event_indices"] = sorted(
            {renumbered[index] for index in segment.get("linked_emr_event_indices") or []
             if index in renumbered})
        segments.append(segment)
    for position, segment in enumerate(segments, start=1):
        segment["segment_id"] = SEGMENT_ID.format(position=position)
        if isinstance(segment.get("when"), dict):
            segment["when"]["segment_position"] = position
        if str(segment.get("discussion_type")).startswith(A_PRESENTATION):
            segment.update(AS_IT_READS_FROM_TODAY)
    for session, _segment in taken:
        if not session["segments"]:
            seed["sessions"] = [other for other in seed["sessions"] if other is not session]
        else:
            for position, other in enumerate(session["segments"], start=1):
                if isinstance(other.get("when"), dict):
                    other["when"]["segment_position"] = position
            rescale_session(session, normalised(raw_multiplier(source, profile), 1.0), profile,
                            Counter())
            session["tool_list"] = rebuild_session_tool_list(
                session, session is (seed.get("sessions") or [None])[0])
    session = {"session_id": NEW_SESSION_ID, "date_offset": TODAY,
               "is_current": True, "segments": segments, "tool_list": [], "is_eval": False,
               "themes": sorted({str(item.get("discussion_type")) for item in segments}),
               "supplementary_tools": []}
    rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile, Counter())
    session["tool_list"] = rebuild_session_tool_list(session, is_first_session=True)
    held["sessions"] = [session]
    return held


# What each moved encounter should measure, hand-set to the body it now belongs to. A seven-year-old
# in severe cholera is tachycardic and hypotensive for a seven-year-old, which is a pulse near 130
# and a systolic near 70, not the 90 and the 84 a thirteen-year-old was recorded with.
AS_THE_NEW_BODY_MEASURES: Dict[Tuple[str, int], Dict[str, Any]] = {
    ("PT000740", 1): {"BP": "72/44", "PR": 136, "RR": 32, "weight_kg": 20.1, "height_cm": 121.0,
                      "muac_cm": 14.2},
    ("PT000740", 2): {"BP": "88/54", "PR": 104, "RR": 24, "weight_kg": 21.4, "height_cm": 121.4,
                      "muac_cm": 14.8},
    ("PT000740", 3): {"BP": "92/58", "PR": 124, "RR": 28, "weight_kg": 22.0, "height_cm": 122.0,
                      "muac_cm": 15.1},
    ("PT000741", 1): {"BP": "82/48", "PR": 132, "RR": 28, "weight_kg": 26.8, "height_cm": 131.0},
    ("PT000741", 2): {"BP": "104/64", "PR": 96, "RR": 22, "weight_kg": 29.0, "height_cm": 131.0},
    ("PT000742", 1): {"BP": "118/74", "PR": 105, "RR": 20, "weight_kg": 64.0, "height_cm": 168.0},
    ("PT000743", 1): {"BP": "88/54", "PR": 118, "RR": 24, "weight_kg": 58.0, "height_cm": 160.0},
    ("PT000744", 1): {"BP": "94/58", "PR": 148, "RR": 34, "weight_kg": 12.0, "height_cm": 87.0,
                      "muac_cm": 14.0},
}

# The lines a moved encounter carries that belonged to the life it came out of: the old patient's
# age and sex, and the chronic diseases a new patient does not have.
AS_THE_NEW_LIFE_READS: Dict[Tuple[str, int], Tuple[Tuple[str, str], ...]] = {
    ("PT000740", 1): (
        (r"Katleho Mofokeng, 13[\u2010-\u2015-]year[\u2010-\u2015-]old female, was brought to "
         r"the district hospital by her parents",
         "Katleho Mofokeng, a 7-year-old boy, was carried into the district hospital by his mother"),
        (r"a blood pressure of 84/50\u202fmmHg", "a blood pressure of 72/44 mmHg"),),
    ("PT000740", 2): (
        (r"Katleho Mofokeng, a 13[\u2010-\u2015-]year[\u2010-\u2015-]old girl with "
         r"schizophrenia, is being managed",
         "Katleho Mofokeng, a 7-year-old boy with nothing else wrong with him, is being managed"),
        (r"Continue routine care for schizophrenia as per outpatient plan\.",
         "Trace the household's water source with the outbreak team before discharge."),),
    ("PT000741", 2): (
        (r"prednisolone 60\u202fmg PO once daily",
         "prednisolone 60 mg PO once daily (2 mg/kg)"),),
    ("PT000743", 1): (
        (r"Alemnesh Worku, a 38[\u2010-\u2015-]year[\u2010-\u2015-]old woman with known COPD, "
         r"chronic heart failure, atrial fibrillation, asthma and post[\u2010-\u2015-]polio "
         r"syndrome,",
         "Alemnesh Worku, a 33-year-old woman with nothing on her problem list,"),),
}

# One note is written for an adult throughout -- sternal burning, a patient who denies haematemesis,
# a psychiatric assessment for intent -- and belongs to a two-year-old who reached a bottle under
# the washing stand. It is written again.
AS_A_TODDLER_SWALLOWS_BLEACH = {
    ("PT000744", 1): {
        "subjective": "Bereket was carried in by his mother about three hours after she found him "
                      "beside an uncapped bleach bottle under the washing stand, coughing, with "
                      "the smell of it on his breath and a wet patch down his shirt. He cried "
                      "immediately, has drooled steadily since and refuses the breast and the cup. "
                      "His mother did not make him vomit and gave him nothing to drink. She says "
                      "he has had no fever, no vomiting of blood and no change in the sound of his "
                      "cry, and that he has been otherwise well, fully immunised and growing. She "
                      "does not know how much he swallowed; the bottle was about a third full and "
                      "is now a little lower.",
        "objective": "BP 94/58 mmHg, PR 148 bpm, Temp 36.8 °C, RR 34/min, SpO2 98 % on room air, "
                     "weight 12 kg, length 87 cm, MUAC 14.0 cm. Alert, crying on examination, "
                     "consolable by his mother. Drooling copiously and refusing to swallow. "
                     "Oropharynx: white, necrotic patches on the tongue, the inner lower lip and "
                     "the soft palate with surrounding oedema; no swelling of the uvula. Voice "
                     "and cry normal, no stridor, no drooling of blood. Chest clear, no recession "
                     "and no tracheal tug. Abdomen soft and non-tender with no guarding. No burns "
                     "to the lips, the chin or the hands.",
        "assessment": "1. Corrosive ingestion of household bleach in a 2-year-old, with oedematous "
                      "oropharyngeal burns and drooling. The airway is currently patent -- normal "
                      "cry, no stridor, no recession -- but oedema of this kind can progress over "
                      "the first twelve hours, which is what the admission is for.\n"
                      "2. Oesophageal injury cannot be excluded or graded on the mouth: the "
                      "absence of oral burns does not exclude it and their presence does not "
                      "prove it, so endoscopy decides.\n"
                      "3. Accidental, not intentional: he is two, the bottle was within reach "
                      "under the washing stand, and his mother found him within minutes. There is "
                      "nothing to suggest neglect -- he is well grown, fully immunised and clean "
                      "-- and the conversation needed is about where the household keeps its "
                      "bleach, not about intent.",
        "plan": "1. Nothing by mouth. No neutralising agent, no activated charcoal and no induced "
                "vomiting: all three make a corrosive injury worse.\n"
                "2. Airway: continuous observation in a bed visible from the nursing station, with "
                "paediatric intubation equipment at the bedside and anaesthetics informed. "
                "Reassess the cry, the drool and the work of breathing hourly for twelve hours.\n"
                "3. Fluids: Ringer's lactate 60 mL/hour intravenously (maintenance for 12 kg), "
                "reviewed against urine output rather than a daily weight.\n"
                "4. Analgesia: paracetamol 180 mg (15 mg/kg) six-hourly, and morphine 0.1 mg/kg "
                "intravenously if the pain stops him settling.\n"
                "5. Omeprazole 10 mg intravenously once daily until he is swallowing.\n"
                "6. Investigations: full blood count and electrolytes now; an erect chest and "
                "abdominal film to exclude free air; upper gastrointestinal endoscopy under "
                "general anaesthesia at twenty-four hours to grade the oesophagus. No barium "
                "study.\n"
                "7. Nutrition: if endoscopy shows a grade II injury or worse, a nasogastric tube "
                "is passed at the same anaesthetic so that feeding does not wait on swallowing.\n"
                "8. Prevention, before discharge: his mother is shown how to store bleach and "
                "paraffin out of reach and in their own containers, never in a drinks bottle, and "
                "the two younger children in the compound are asked after.\n"
                "9. Follow-up: review the endoscopy findings; if grade II or above, a repeat scope "
                "at three weeks for stricture. Return immediately for drooling that worsens, "
                "refusing all fluid, fever, a hoarse cry or difficulty breathing.",
    },
}

# Where a moved encounter belongs to a patient of the other sex, the pronouns follow.
AS_THE_PLANNED_SUMMARY_READS: Dict[Tuple[str, int], str] = {
    ("PT000744", 1): "Bereket was carried to the emergency department by his mother about 3 hours "
                     "after she found him beside an uncapped bleach bottle under the washing "
                     "stand, drooling, refusing the cup and crying. White mucosal burns on the "
                     "tongue, inner lip and soft palate with oedema, normal cry, no stridor, "
                     "chest clear, abdomen soft. Diagnosed with Corrosive ingestion (household "
                     "bleach); admitted nil by mouth for twelve hours of airway observation with "
                     "intubation equipment at the bedside, maintenance Ringer's lactate, "
                     "intravenous omeprazole and weight-based analgesia, endoscopy at 24 hours to "
                     "grade the oesophagus, and the household shown where to keep bleach before "
                     "discharge.",
}

AS_THE_PRONOUNS_FOLLOW = {
    ("F", "M"): ((r"\bShe\b", "He"), (r"\bshe\b", "he"), (r"\bHer\b", "His"),
                 (r"\bher\b", "his"), (r"\bhers\b", "his"), (r"\bherself\b", "himself")),
    ("M", "F"): ((r"\bHe\b", "She"), (r"\bhe\b", "she"), (r"\bHis\b", "Her"),
                 (r"\bhis\b", "her"), (r"\bhim\b", "her"), (r"\bhimself\b", "herself")),
}


def the_new_body_recorded(mrn: str, encounters: List[Dict[str, Any]]) -> int:
    """Put each moved encounter's vitals onto the body it now belongs to, in place.

    Args:
        mrn: The new patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        How many figures changed.
    """
    changed = 0
    for encounter in encounters:
        wanted = AS_THE_NEW_BODY_MEASURES.get((mrn, encounter["metadata"]["event_index"]))
        if not wanted:
            continue
        vitals = encounter.setdefault("vitals", {})
        said = []
        for field, instead in wanted.items():
            held = vitals.get(field)
            if held == instead:
                continue
            if held is not None:
                said.append((f"{held:g}" if isinstance(held, (int, float)) else str(held),
                             f"{instead:g}" if isinstance(instead, (int, float)) else str(instead)))
            vitals[field] = instead
            changed += 1
        said.sort(key=lambda pair: -len(pair[0]))
        for container, key, written in list(every_string_about_the_patient(encounter)):
            corrected = written
            for was, instead in said:
                corrected = re.sub(rf"(?<![\d.]){re.escape(was)}(?![\d])", instead, corrected)
            if corrected != written:
                container[key] = corrected
    return changed


def the_new_life_read(mrn: str, encounters: List[Dict[str, Any]], was_sex: str,
                      now_sex: str) -> int:
    """Put each moved encounter's prose onto the life it now belongs to, in place.

    Args:
        mrn: The new patient's number.
        encounters: Their visits, corrected in place.
        was_sex: The sex of the patient the illness left.
        now_sex: The new patient's sex.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for encounter in encounters:
        where = (mrn, encounter["metadata"]["event_index"])
        rewritten = AS_A_TODDLER_SWALLOWS_BLEACH.get(where)
        if rewritten:
            note = (encounter.get("note") or {}).get("note") or {}
            for field, said in rewritten.items():
                if note.get(field) != said:
                    note[field] = said
                    changed += 1
            continue
        readings = list(AS_THE_NEW_LIFE_READS.get(where, ()))
        readings += list(AS_THE_PRONOUNS_FOLLOW.get((was_sex, now_sex), ()))
        for container, key, written in list(every_string_about_the_patient(encounter)):
            corrected = written
            for pattern, instead in readings:
                corrected = re.sub(pattern, instead, corrected)
            if corrected != written:
                container[key] = corrected
                changed += 1
    return changed


def the_life_moved(life: ALifeOfItsOwn, patients: List[Dict[str, Any]], emr: Dict[str, Any],
                   seeds: Dict[str, Any]) -> bool:
    """Move one group of illnesses onto a patient of its own, in place.

    Args:
        life: Whose life it is.
        patients: Every patient, appended to in place.
        emr: Every patient's encounters, corrected in place.
        seeds: Every patient's conversations, corrected in place.

    Returns:
        Whether the move happened.
    """
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    source = by_mrn.get(life.from_mrn)
    if source is None or life.recipient.mrn in by_mrn:
        return False
    held = emr.get(life.from_mrn) or []
    moving = [event for event in held
              if event["metadata"]["event_index"] in life.event_indices]
    if len(moving) != len(life.event_indices):
        return False
    renumbered = {event["metadata"]["event_index"]: position
                  for position, event in enumerate(moving, start=1)}
    patient = the_new_patient(life, source, moving)
    planned = [entry for entry in source.get("expected_event_timeline") or []
               if entry.get("event_index") in life.event_indices]
    patient["expected_event_timeline"] = []
    for entry in planned:
        taken = json.loads(json.dumps(entry))
        taken["event_index"] = renumbered[entry["event_index"]]
        instead = AS_THE_PLANNED_SUMMARY_READS.get((life.recipient.mrn, taken["event_index"]))
        if instead:
            taken["encounter_summary"] = instead
        patient["expected_event_timeline"].append(taken)
    source["expected_event_timeline"] = [entry for entry in
                                         source.get("expected_event_timeline") or []
                                         if entry.get("event_index") not in life.event_indices]
    # The count the header promises follows the timeline it is counting.
    source["expected_num_encounters"] = len(source["expected_event_timeline"])
    seed = seeds.get(life.from_mrn) or {}
    handed = the_sessions_handed_over(life, seed, renumbered, moving, (patient, source))
    patients.append(patient)
    emr[life.recipient.mrn] = the_events_moved(moving, life.recipient.mrn)
    emr[life.from_mrn] = [event for event in held
                          if event["metadata"]["event_index"] not in life.event_indices]
    seeds[life.recipient.mrn] = handed
    _renamed(emr[life.recipient.mrn], seeds[life.recipient.mrn],
             str(source.get("name") or ""), life.recipient.name)
    _renamed(patient.get("expected_event_timeline") or [], None,
             str(source.get("name") or ""), life.recipient.name)
    the_new_body_recorded(life.recipient.mrn, emr[life.recipient.mrn])
    the_new_life_read(life.recipient.mrn, emr[life.recipient.mrn],
                      str(source.get("sex") or ""), str(life.recipient.sex))
    return True


def _renamed(encounters: Any, record: Any, was: str, instead: str) -> None:
    """Write the new patient's name over the old one's, in the record that moved to them."""
    names = [(was, instead)]
    first, theirs = was.split()[0] if was.split() else "", instead.split()[0]
    if first:
        names.append((first, theirs))
    for held in (held for held in (encounters, record) if held is not None):
        for container, key, written in list(every_string_about_the_patient(held)):
            corrected = written
            for old, new in names:
                corrected = re.sub(rf"(?<![\w-]){re.escape(old)}(?![\w-])", new, corrected)
            if corrected != written:
                container[key] = corrected


def the_severity_settled(mrn: str, encounters: List[Dict[str, Any]]) -> int:
    """Put an ordinary childhood illness back to the severity it had, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        How many severities changed.
    """
    changed = 0
    for encounter in encounters:
        instead = AS_ORDINARY_AS_IT_WAS.get((mrn, encounter["metadata"]["event_index"]))
        if instead and encounter["metadata"].get("severity") != instead:
            encounter["metadata"]["severity"] = instead
            changed += 1
    return changed


def the_diagnosis_settled(mrn: str, encounters: List[Dict[str, Any]]) -> int:
    """Put a first psychosis that was a delirium onto the delirium, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        How many visits changed.
    """
    changed = 0
    for encounter in encounters:
        readings = AS_HER_OWN_DISEASE_EXPLAINS.get((mrn, encounter["metadata"]["event_index"]))
        if not readings:
            continue
        for diagnosis in encounter["metadata"].get("diagnoses") or []:
            for was, instead in readings:
                if diagnosis.get("name") == was:
                    diagnosis["name"] = instead
                    changed += 1
        for container, key, written in list(every_string_about_the_patient(encounter)):
            corrected = written
            for was, instead in readings:
                corrected = corrected.replace(was, instead)
            if corrected != written:
                container[key] = corrected
        note = (encounter.get("note") or {}).get("note") or {}
        field = next((name for name in ("assessment", "reason") if note.get(name)), None)
        if field and AS_THE_DELIRIUM_READS.strip() not in str(note[field]):
            note[field] = str(note[field]).rstrip() + AS_THE_DELIRIUM_READS
            changed += 1
    return changed


def the_plan_written(mrn: str, encounters: List[Dict[str, Any]]) -> int:
    """Write the plan the one note in the corpus without one needs, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        1 if a plan was written, 0 otherwise.
    """
    for encounter in encounters:
        said = WHERE_A_PLAN_IS_MISSING.get((mrn, encounter["metadata"]["event_index"]))
        note = (encounter.get("note") or {}).get("note") or {}
        if said and "plan" in note and not str(note["plan"]).strip():
            note["plan"] = said
            return 1
    return 0


def _run(dry_run: bool) -> Dict[str, Any]:
    """Give each catastrophe a life of its own."""
    patients = json.loads((DATA_DIR / PATIENT_FILE).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    counted: Dict[str, Any] = {"a group of illnesses moved to a life of its own": 0,
                               "an ordinary childhood illness no longer rated severe": 0,
                               "a first psychosis that was a delirium": 0,
                               "a note given the plan it was missing": 0}
    for life in WHOSE_LIFE_IT_IS:
        if the_life_moved(life, patients, emr, seeds):
            counted["a group of illnesses moved to a life of its own"] += 1
    for patient in patients:
        mrn = patient["mrn_no"]
        encounters = emr.get(mrn) or []
        counted["an ordinary childhood illness no longer rated severe"] += the_severity_settled(
            mrn, encounters)
        counted["a first psychosis that was a delirium"] += the_diagnosis_settled(mrn, encounters)
        counted["a note given the plan it was missing"] += the_plan_written(mrn, encounters)
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        for path, held in ((PATIENT_FILE, patients), (EMR_FILE, emr), (SEED_FILE, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let each catastrophe belong to one life."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _run(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
