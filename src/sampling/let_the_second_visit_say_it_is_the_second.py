"""Say which of two visits for one illness is the second one.

Twenty-two visits record a first presentation of an illness the chart has already had a first
presentation of, inside the window the corpus itself gives that illness. Abebe is pulled from a
river and resuscitated, and a month later is pulled from a river and resuscitated again, both
visits written as the only one. Ahmed and Karim are each admitted twice for a sudden right facial
palsy of one day's standing, in notes that differ in nothing but the date. Mukamana's appendix is
removed for a perforation, and four months later her appendix perforates again.

`data.condition_profiles` says of each of these conditions that it does not recur, and
`sampling.integrity_rules` already catches the ones recorded more than an episode apart. What it
cannot catch is two first presentations inside one episode, because a visit inside an episode is
normally a follow-up -- and it reads the note for a word that says so. These twenty-two say no such
word in the note, in the timeline summary, or in the diagnosis.

Which half is wrong depends on the illness, and the answer is written into the record either way.

Most of them can happen twice. A pedestrian can be struck twice, a grinder can work without
goggles twice, Bell's palsy returns in about one patient in ten, Stevens-Johnson syndrome returns
on re-exposure to the drug that caused it, brucellosis relapses, and cholera reinfects during an
outbreak that is still running. What is missing is not the possibility but the sentence: the record
never says this is the second one. `integrity_rules.NAMED_AS_A_SECOND_EPISODE` lists the words the
corpus recognises for it -- relapse, recurrence, reinfection, a second attack, after previous, and
for an appendix that has already been taken out, stump appendicitis -- and each of these visits is
given the one that fits.

A few cannot happen twice at all, and there the second visit is the first illness still running or
its complication. Aya's hepatitis E does not reinfect her three weeks later, so her second visit
becomes the review at which the jaundice has not yet cleared. Margaret's becomes the readmission a
month on with deepening jaundice and a flapping tremor, which is what her own summary already
calls it: acute liver failure from hepatitis E. Refilwe's mpox does not recur either, and her
second admission's own discharge diagnosis names what it was for -- the secondary bacterial
infection of the healing lesions. Adaobi's second visit already reads as a treatment review in the
note and only its summary restated the presentation.

Nothing is deleted. Fifteen of the twenty-two are cited by a conversation built on them, and a
patient's planned number of visits is a number the chart is checked against, so a duplicate is
told apart rather than removed.

Usage:
    python src/sampling/let_the_second_visit_say_it_is_the_second.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from semantic_checks import same_condition

from data.condition_profiles import profile_for
from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.integrity_rules import names_itself_a_second_episode

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

IT_IS_A_FIRST_PRESENTATION = "Acute / New Presentation"
# Words that say a visit carries on from an earlier one rather than starting afresh. The timeline
# summary is read as well as the note, because for several of these the note already reads as a
# review and only the summary restated the arrival.
IT_CARRIES_ON = re.compile(
    r"follow[\s\u2011-]?up|\breview\b|returns?\b|re-?attend|reassess|refill|readmi|"
    r"since (?:the )?(?:last visit|earlier visit|admission|discharge)|post[\s\u2011-]?discharge|"
    r"completed (?:the|her|his) course|ha(?:s|ve) (?:largely )?(?:improved|settled)|on treatment|"
    r"first found|months ago|years ago|second such episode", re.I)

# The sentence in a note that told a second visit as a first one, as
# (record, visit, note field, written, instead).
A_PRESENTATION_TOLD_TWICE: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000031", 24, "reason",
     "Generalised peritonitis from perforated appendix, life\u2011threatening:",
     "Generalised peritonitis from a perforated appendiceal stump after the earlier appendicectomy, life\u2011threatening:"),
    ("PT000075", 15, "subjective",
     "Patient reports a burning pain in a band on the left side of his chest that began a few days ago,",
     "Patient reports a second attack of shingles, with burning pain in a band on the left side of his chest that began a few days ago,"),
    ("PT000082", 24, "subjective",
     "Chantal reports that she was struck by a car while crossing the road about six hours before arrival.",
     "Chantal reports that she was struck by a car while crossing the road about six hours before arrival, two months after a previous pedestrian injury."),
    ("PT000149", 9, "subjective",
     "Prossy reports sudden onset of profuse, painless rice\u2011water stools, vomiting and leg cramps for the past 6\u202fhours.",
     "Prossy reports a reinfection during the continuing outbreak, with sudden profuse, painless rice\u2011water stools, vomiting and leg cramps for the past 6\u202fhours."),
    ("PT000308", 7, "subjective",
     "Salma was brought in by her mother approximately 3 hours after an accidental contact with a fallen high\u2011voltage power line.",
     "Salma was brought in by her mother approximately 3 hours after a second accidental contact with a fallen high\u2011voltage power line, five weeks after the first."),
    ("PT000330", 18, "reason",
     "Severe Stevens\u2011Johnson syndrome/toxic epidermal necrolysis overlap, life\u2011threatening.",
     "Severe Stevens\u2011Johnson syndrome/toxic epidermal necrolysis overlap on re\u2011exposure to the culprit drug, life\u2011threatening."),
    ("PT000361", 9, "hospital_course_narrative",
     "Day 1 \u2013 Admission (06:00): Precious arrived with a 4\u2011week history of paroxysmal cough",
     "Day 1 \u2013 Readmission (06:00): Precious arrived with a continuing 4\u2011week history of paroxysmal cough"),
    ("PT000380", 10, "hospital_course_narrative",
     "on day\u202f1 with a 24\u2011hour history of acute right\u2011sided facial weakness",
     "on day\u202f1 with a recurrence of acute right\u2011sided facial weakness over 24 hours"),
    ("PT000155", 10, "hospital_course_narrative",
     "Ahmed, a 26\u2011year\u2011old IT technician, was admitted with acute right\u2011sided facial weakness",
     "Ahmed, a 26\u2011year\u2011old IT technician, was admitted with a recurrence of acute right\u2011sided facial weakness"),
    ("PT000493", 4, "subjective",
     "History: Aya reports five days of yellowing of the eyes, dark urine, nausea and poor appetite that began after recent flooding and use of contaminated water.",
     "History: Aya reports that the yellowing of the eyes, dark urine, nausea and poor appetite that began after recent flooding and use of contaminated water have persisted for three weeks."),
    ("PT000793", 2, "subjective",
     "Abebe Girma, a 83-year-old Ethiopian man, presents after being immersed in a river and rescued by\u2011standers approximately two hours before arrival.",
     "Abebe Girma, a 83-year-old Ethiopian man, presents after a second immersion in a river, from which bystanders rescued him approximately two hours before arrival."),
    ("PT000863", 2, "hospital_course_narrative",
     "was admitted after five days of progressive jaundice, dark urine, nausea and loss of appetite that began following exposure to flood\u2011contaminated water.",
     "was readmitted a month after her acute hepatitis E, now with deepening jaundice, drowsiness and bleeding gums."),
    ("PT000942", 2, "subjective",
     "Adebayo Oyelowo, a 55-year-old male, arrived by ambulance after being struck by a vehicle while crossing the road.",
     "Adebayo Oyelowo, a 55-year-old male, arrived by ambulance after being struck by a vehicle while crossing the road, four months after a previous pedestrian injury."),
    ("PT000945", 2, "subjective",
     "she experienced an abrupt choking episode while eating",
     "she experienced a second abrupt choking episode while eating"),
    ("PT000978", 2, "reason",
     "Closed distal radius fracture (ICD\u201110 S52.5) \u2013 severe dorsal angulation",
     "A second closed distal radius fracture (ICD\u201110 S52.5) after a further fall \u2013 severe dorsal angulation"),
    ("PT000996", 2, "hospital_course_narrative",
     "On arrival (Day\u202f1, 06:00) her vitals were",
     "Readmitted a month after her mpox for the secondary bacterial infection of the healing lesions. On the first day of this admission (06:00) her vitals were"),
    ("PT001064", 2, "subjective",
     "History: The patient reports that two days ago he experienced a sudden loss of consciousness with generalized shaking lasting approximately two minutes.",
     "History: The patient reports a further generalised seizure two days ago, a month after the first, with loss of consciousness and shaking lasting approximately two minutes."),
    ("PT001260", 2, "hospital_course_narrative",
     "Thabo Mahlangu was admitted on day\u202f1 with a high fever",
     "Thabo Mahlangu was readmitted on day\u202f1 with a relapse of brucellosis: a high fever"),
    ("EV000141", 10, "subjective",
     "Family reports that over the past 7 days Joseph has had progressively worsening confusion",
     "Family reports that over the past 7 days, a month after his head injury, Joseph has had progressively worsening confusion"),
    ("EV000157", 10, "subjective",
     "she was grinding metal without protective goggles and now experiences",
     "she was grinding metal without protective goggles a second time and now experiences"),
    ("EV000336", 2, "subjective",
     "Zanele reports that over the past two days she has been unable to bear weight on either leg,",
     "Zanele reports a second episode over the past two days in which she has been unable to bear weight on either leg,"),
    ("EV000417", 2, "subjective",
     "On the patient\u2019s younger sibling presented on his behalf.",
     "The patient\u2019s younger sibling presented on his behalf."),
)
# The same in a timeline summary, as (record, visit, written, instead).
A_SUMMARY_TOLD_TWICE: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000031", 24,
     "Diagnosed with Generalised peritonitis from perforated appendix;",
     "Diagnosed with Generalised peritonitis from a perforated appendiceal stump after the previous appendicectomy;"),
    ("PT000075", 15,
     "Anthony was seen in clinic with burning pain in a band",
     "Anthony was seen in clinic with a recurrence of shingles: burning pain in a band"),
    ("PT000082", 24,
     "Chantal was brought to the emergency department with injuries from being struck by a car while crossing the road about 6 hours before arrival,",
     "Chantal was brought to the emergency department after being struck by a car a second time while crossing the road about 6 hours before arrival,"),
    ("PT000149", 9,
     "Prossy was brought to the emergency department with sudden profuse painless rice-water stools",
     "Prossy was brought to the emergency department with a reinfection during the continuing outbreak: sudden profuse painless rice-water stools"),
    ("PT000251", 11,
     "Adaobi was seen in clinic with undulating evening fevers, drenching sweats, low back and knee pain and tiredness for 3 weeks; drinks unpasteurised milk from the family herd.",
     "Adaobi was seen in clinic for review of her brucellosis, with the high fevers largely settled but occasional low-grade spikes and a mild ache in the lower back."),
    ("PT000251", 11,
     "Diagnosed with Brucellosis;",
     "Continuing treatment for Brucellosis;"),
    ("PT000308", 7,
     "Salma was brought to the emergency department with an electric shock from a fallen power line a few hours before arrival,",
     "Salma was brought to the emergency department with a second electric shock from a fallen power line a few hours before arrival,"),
    ("PT000330", 18,
     "Diagnosed with Stevens-Johnson syndrome/toxic epidermal necrolysis overlap;",
     "Diagnosed with Stevens-Johnson syndrome/toxic epidermal necrolysis overlap on re-exposure to the culprit drug;"),
    ("PT000361", 9,
     "Precious was admitted to the ward with bouts of violent coughing",
     "Precious was readmitted to the ward with continuing bouts of violent coughing"),
    ("PT000380", 10,
     "Karim was admitted to the ward with sudden weakness of the right side of the face",
     "Karim was admitted to the ward with a recurrence of sudden weakness of the right side of the face"),
    ("PT000155", 10,
     "Ahmed was admitted to the ward with sudden weakness of the right side of the face",
     "Ahmed was admitted to the ward with a recurrence of sudden weakness of the right side of the face"),
    ("PT000493", 4,
     "Aya was seen in clinic with yellow eyes, dark urine, nausea and poor appetite for 5 days following",
     "Aya was seen in clinic for review of her hepatitis E, with yellow eyes, dark urine, nausea and poor appetite persisting three weeks after"),
    ("PT000493", 4,
     "Diagnosed with Acute hepatitis E;",
     "Continuing care for Acute hepatitis E;"),
    ("PT000793", 2,
     "Abebe was brought to the emergency department with submersion in a river pulled out by bystanders 2 hours before arrival,",
     "Abebe was brought to the emergency department after a second submersion in a river, pulled out by bystanders 2 hours before arrival,"),
    ("PT000863", 2,
     "Margaret was admitted to the ward with yellow eyes, dark urine, nausea and poor appetite for 5 days following a period of flooding and contaminated water supply.",
     "Margaret was readmitted a month after her acute hepatitis E, now deeply jaundiced and drowsy."),
    ("PT000942", 2,
     "Adebayo arrived by ambulance after being struck by a vehicle while crossing the road,",
     "Adebayo arrived by ambulance after being struck by a vehicle a second time while crossing the road,"),
    ("PT000945", 2,
     "Winnie was brought to the emergency department with sudden choking,",
     "Winnie was brought to the emergency department with a second episode of sudden choking,"),
    ("PT000978", 2,
     "Zaituni was admitted for surgery with wrist pain and swelling after a fall on an outstretched hand a few hours before arrival.",
     "Zaituni was admitted for surgery with a second wrist fracture, painful and swollen after a further fall on an outstretched hand a few hours before arrival."),
    ("PT000996", 2,
     "Refilwe was admitted to the ward with fever, headache and swollen neck glands followed by a painful rash of firm deep-seated pustules on the face, palms and soles over 3 days.",
     "Refilwe was readmitted a month after her mpox for the secondary bacterial infection of the healing lesions, with fever and spreading tenderness around the crusts."),
    ("PT000996", 2,
     "Diagnosed with Mpox with secondary bacterial skin infection;",
     "Diagnosed with Secondary bacterial skin infection complicating the earlier mpox;"),
    ("PT001064", 2,
     "Msafiri was brought to the emergency department with a first witnessed generalised seizure lasting 2 minutes 2 days ago,",
     "Msafiri was brought to the emergency department with a further generalised seizure lasting 2 minutes 2 days ago, a month after the first,"),
    ("PT001064", 2,
     "Diagnosed with First unprovoked seizure;",
     "Diagnosed with Recurrent unprovoked seizure;"),
    ("PT001260", 2,
     "Thabo was admitted to the ward with undulating evening fevers,",
     "Thabo was readmitted to the ward with a relapse of brucellosis, with undulating evening fevers,"),
    ("EV000141", 10,
     "Joseph was brought by ambulance to the emergency department after a household member noticed his worsening confusion",
     "Joseph was brought by ambulance to the emergency department a month after his head injury, after a household member noticed his worsening confusion"),
    ("EV000157", 10,
     "after metal grinding without eye protection a few hours ago.",
     "after a second episode of metal grinding without eye protection a few hours ago."),
    ("EV000336", 2,
     "Zanele came to the emergency department reporting two days in which she had become unable to bear weight on either leg,",
     "Zanele came to the emergency department reporting a second episode, over two days, in which she had become unable to bear weight on either leg,"),
)


def the_note_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def the_presenting_passage(encounter: Dict[str, Any]) -> str:
    """The field a visit tells its own story in, whichever of them it uses.

    Args:
        encounter: One EMR event.

    Returns:
        The passage, or an empty string.
    """
    note = the_note_of(encounter)
    for field in ("subjective", "reason", "daily_notes", "hospital_course_narrative"):
        written = note.get(field)
        if isinstance(written, str) and written.strip():
            return written.strip()
    return ""


def it_tells_itself_as_a_first_visit(encounter: Dict[str, Any], summary: str) -> bool:
    """Whether a visit presents itself as the first the chart has for its illness.

    Args:
        encounter: One EMR event.
        summary: The timeline summary for the same visit.

    Returns:
        `True` where nothing in the note, the summary or the diagnoses says it carries on.
    """
    if encounter["metadata"].get("acuity") != IT_IS_A_FIRST_PRESENTATION:
        return False
    if names_itself_a_second_episode(encounter):
        return False
    return not (IT_CARRIES_ON.search(the_presenting_passage(encounter)[:220])
                or IT_CARRIES_ON.search(summary))


def the_repeats_that_read_as_a_first_visit(patient: Dict[str, Any],
                                           encounters: List[Dict[str, Any]]) -> List[int]:
    """Every visit that tells a first presentation of an illness the chart already presented.

    Args:
        patient: The patient, read for the timeline summaries.
        encounters: Their whole record.

    Returns:
        Event indices, in the order they happened.
    """
    summaries = {entry.get("event_index"): str(entry.get("encounter_summary") or "")
                 for entry in patient.get("expected_event_timeline") or ()}
    ordered = sorted(encounters,
                     key=lambda encounter: -(days_ago(
                         encounter["metadata"].get("date_offset") or "") or 0.0))
    repeats = []
    for position, later in enumerate(ordered):
        metadata = later["metadata"]
        condition = str(metadata.get("linked_condition") or "")
        profile = profile_for(condition) if condition else None
        if profile is None or profile.recurs:
            continue
        if not it_tells_itself_as_a_first_visit(later, summaries.get(metadata["event_index"], "")):
            continue
        for earlier in ordered[:position]:
            before = earlier["metadata"]
            if not same_condition(str(before.get("linked_condition") or ""), condition):
                continue
            if before.get("acuity") != IT_IS_A_FIRST_PRESENTATION:
                continue
            apart = ((days_ago(before.get("date_offset") or "") or 0.0)
                     - (days_ago(metadata.get("date_offset") or "") or 0.0))
            if apart <= profile.episode_days:
                repeats.append(metadata["event_index"])
                break
    return repeats


def the_notes_told_apart(emr: Dict[str, Any], tally: Counter) -> int:
    """Rewrite each note sentence that told a second visit as a first one.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for mrn, event_index, field, written, instead in A_PRESENTATION_TOLD_TWICE:
        for encounter in emr.get(mrn) or ():
            if encounter["metadata"].get("event_index") != event_index:
                continue
            note = the_note_of(encounter)
            held = note.get(field)
            if not isinstance(held, str) or written not in held:
                continue
            note[field] = held.replace(written, instead)
            tally["a note telling a second visit as the first one"] += 1
            changed += 1
    return changed


def the_summaries_told_apart(patients: List[Dict[str, Any]], tally: Counter) -> int:
    """Rewrite each timeline summary that told a second visit as a first one.

    Args:
        patients: One cohort's patients, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many summaries changed.
    """
    held = {patient["mrn_no"]: patient for patient in patients}
    changed = 0
    for mrn, event_index, written, instead in A_SUMMARY_TOLD_TWICE:
        for entry in (held.get(mrn) or {}).get("expected_event_timeline") or ():
            if entry.get("event_index") != event_index:
                continue
            summary = str(entry.get("encounter_summary") or "")
            if written not in summary:
                continue
            entry["encounter_summary"] = summary.replace(written, instead)
            tally["a summary telling a second visit as the first one"] += 1
            changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patient_path, emr_path = DATA_DIR / patient_file, DATA_DIR / emr_file
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_notes_told_apart(emr, tally) and not dry_run:
        write(emr_path, emr)
    if the_summaries_told_apart(patients, tally) and not dry_run:
        write(patient_path, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
