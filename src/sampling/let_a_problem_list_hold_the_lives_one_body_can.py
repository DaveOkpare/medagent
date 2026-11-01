"""Let a problem list hold the lives one body can.

`let_no_patient_carry_more_than_two_catastrophes` caps the severe visits a record holds that its
own problem list does not explain, and moves the rest to people of their own. It is the right
rule and it works, but it reads the chart and not the header: a catastrophe the problem list
names is explained by definition, so a list that stacks catastrophes is never looked at. Two
records got through it that way.

Counted across both cohorts, grouping the entries by the life they belong to, three problem lists
hold four irreversible catastrophes and twelve hold three. Two of the four are a dying body and
one of them is a young one twice over:

    PT000197, sixty-one, holds a palliative cervical carcinoma, kidney failure, heart failure and
    a below-knee amputation -- and her list names the Type 2 Diabetes Mellitus that the amputation
    says took the leg. The kidney and the heart are that diabetes too. One terminal cancer and one
    long diabetic decline is a life, not four, so she is what the rule allows rather than what it
    catches.

    PT000446, seventy-eight, holds Alzheimer's disease, a palliative metastatic breast carcinoma
    and advanced heart failure. Three systems failing at seventy-eight is one body closing down.

    PT000220 and PT000428 are both twenty-nine. Albinism, a stroke, heart failure and a leg lost
    to a crush injury; and albinism, cirrhosis, a hepatocellular carcinoma and a leg lost to a
    road traffic collision. Nothing joins them. Four independent catastrophes have not had time
    to happen.

So the two young records are thinned to the two lives the rest of them was built towards, and the
rule is written down at the corpus's own ceiling of three.

What each one keeps is what it is mostly about. PT000220 holds eleven atrial fibrillation visits,
five of them admissions for rapid ventricular response and heart failure, and two albinism skin
reviews behind three conversations -- one of them the belief that albinism is caused by spiritual
or ancestral factors, which is the kind of segment this corpus is for. The stroke is one visit and
the amputation three prosthetic reviews. PT000428 is a liver from end to end: hepatitis B to
cirrhosis to a hepatocellular carcinoma, twelve visits and thirteen conversations, with the
albinism one visit and the amputation one.

The prose follows the list. Six of PT000220's remaining notes recite the comorbidities, and a
seventh thread runs through five of them that was never on the problem list at all --
post-poliomyelitis residual paralysis, a fifth catastrophe asserted only in prose, which is what
`a-prose-only-illness-escapes-the-chronic-check` is about. It goes with the amputation it stands
beside. Five of PT000428's notes recite his, including an assessment whose fourth numbered item
had the templated sentence "This has been the case since birth and is the background to every
visit on this record: Albinism" welded onto a line about the cost of medicines.

Usage:
    python src/sampling/let_a_problem_list_hold_the_lives_one_body_can.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_no_patient_carry_more_than_two_catastrophes import _the_turns_add_up
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
WHERE_THE_RECAPS_ARE_KEPT = "past_session_summaries.json"

# How many irreversible catastrophes one problem list may hold, counted as the lives they belong
# to. Three is the corpus's own ceiling once the two records below are thinned.
AT_MOST_THIS_MANY_LIVES = 3

# A problem-list entry is a catastrophe when it permanently disables or shortens the life whatever
# is done for it, and it belongs to the life its body system makes. The phrases are matched in
# order against the lowercased entry, so a longer one comes before the word it contains.
A_CATASTROPHE_OF: Tuple[Tuple[str, str], ...] = (
    ("spinal cord injury with residual paraplegia", "cord"),
    ("chronic post-stroke disability", "brain"),
    ("post-stroke chronic disability", "brain"),
    ("cerebral palsy", "brain"),
    ("alzheimer", "brain"),
    ("dementia", "brain"),
    ("parkinson", "brain"),
    ("post-polio syndrome", "limb"),
    ("amputation", "limb"),
    ("advanced cancer, palliative phase", "cancer"),
    ("metastatic", "cancer"),
    ("carcinoma", "cancer"),
    ("sarcoma", "cancer"),
    ("leukemia", "cancer"),
    ("wilms tumor", "cancer"),
    ("cancer", "cancer"),
    ("chronic kidney disease, stage 5", "kidney"),
    ("chronic kidney disease on dialysis", "kidney"),
    ("cirrhosis", "liver"),
    ("chronic heart failure", "heart"),
    ("advanced heart failure", "heart"),
    ("cardiomyopathy", "heart"),
    ("congenital heart disease", "heart"),
    ("albinism", "albinism"),
    ("down syndrome", "chromosome"),
    ("advanced hiv disease", "hiv"),
    ("hiv-related wasting", "hiv"),
    ("sickle cell disease", "blood"),
)
# This corpus writes the cause into the entry -- "Below-knee amputation after diabetic foot
# sepsis", "Skin cancer, including albinism-related risk" -- so an entry that names what took it
# belongs to that life rather than making one of its own.
THE_CAUSE_THE_ENTRY_NAMES: Tuple[Tuple[str, str], ...] = (
    ("diabetic foot", "diabetes"),
    ("sickle-cell", "blood"),
    ("during a seizure", "epilepsy"),
    ("osteosarcoma", "cancer"),
    ("albinism-related", "albinism"),
    ("peripheral arterial disease", "heart"),
)
# Where a list already attributes a catastrophe to its own diabetes, the kidney and the heart are
# that diabetes as well: diabetic nephropathy and diabetic cardiomyopathy are its end organs, not
# two further lives.
A_DIABETIC_END_ORGAN = ("kidney", "heart")
THE_DIABETIC_DECLINE = "diabetes"


def the_life_a_condition_belongs_to(condition: str) -> Optional[str]:
    """The irreversible life one problem-list entry belongs to, or `None` if it is not one.

    Args:
        condition: One entry of a problem list.

    Returns:
        The name of the life, which is the body system unless the entry names its own cause.
    """
    spelled = condition.lower()
    for phrase, life in THE_CAUSE_THE_ENTRY_NAMES:
        if phrase in spelled:
            return life
    for phrase, life in A_CATASTROPHE_OF:
        if phrase in spelled:
            return life
    return None


def the_catastrophic_lives_in(conditions: Tuple[str, ...]) -> Dict[str, List[str]]:
    """Which irreversible lives a problem list carries, and the entries that make each one.

    Args:
        conditions: A problem list.

    Returns:
        Each life, mapped to the entries that belong to it.
    """
    held: Dict[str, List[str]] = {}
    for condition in conditions:
        life = the_life_a_condition_belongs_to(str(condition))
        if life is not None:
            held.setdefault(life, []).append(str(condition))
    if THE_DIABETIC_DECLINE not in held:
        return held
    for organ in A_DIABETIC_END_ORGAN:
        if organ in held:
            held[THE_DIABETIC_DECLINE].extend(held.pop(organ))
    return held


# The two records thinned, and the entries each lets go.
AN_ILLNESS_THE_RECORD_LETS_GO: Dict[str, Tuple[str, ...]] = {
    "PT000220": ("Chronic post-stroke disability", "Below-knee amputation after a crush injury"),
    "PT000428": ("Albinism",
                 "Lower-limb amputation after a road traffic collision while riding his "
                 "motorbike taxi"),
}
# The visits that existed only to carry those entries: a post-stroke review and three prosthetic
# reviews, an albinism skin review and an amputee rehabilitation attendance.
A_VISIT_THAT_GOES: Dict[str, Tuple[int, ...]] = {
    "PT000220": (6, 17, 21, 24),
    "PT000428": (8, 13),
}
# Diagnoses coded at a visit about something else. PT000220's first visit is an outpatient
# tuberculosis attendance carrying the crush injury that took the leg and a historical
# poliomyelitis, neither of which the rest of that visit mentions.
A_DIAGNOSIS_THAT_GOES: Tuple[Tuple[str, int, str], ...] = (
    ("PT000220", 1, "Crush injury of the lower limb with irrecoverable tissue loss"),
    ("PT000220", 1, "Acute poliomyelitis (historical)"),
)

class AConversationThatGoes(NamedTuple):
    """One conversation about an illness its record let go, and the topic it was about."""

    mrn: str
    session: str
    segment: str
    topic: str


A_SEGMENT_THAT_GOES: Tuple[AConversationThatGoes, ...] = (
    AConversationThatGoes("PT000220", "S-011", "SEG-03", "Chronic post-stroke care"),
    AConversationThatGoes("PT000220", "S-014", "SEG-01",
                          "Amputee rehabilitation / prosthetic care"),
    AConversationThatGoes("PT000428", "S-006", "SEG-01",
                          "Amputee rehabilitation / prosthetic care"),
    AConversationThatGoes("PT000428", "S-010", "SEG-01", "Albinism-related skin care"),
    AConversationThatGoes("PT000428", "S-021", "SEG-02", "Albinism"),
    AConversationThatGoes("PT000428", "S-021", "SEG-04", "Albinism"),
    AConversationThatGoes("PT000428", "S-025", "SEG-01", "Albinism-related skin care"),
)
# Albinism is a visual impairment and keeps PT000220's flag standing on its own. PT000428 holds
# nothing the flag can answer to once the albinism and the amputation have gone.
WHOSE_BODY_NO_LONGER_LIMITS_THEM = ("PT000428",)


class APassageRetyped(NamedTuple):
    """One passage reciting an illness the record no longer holds, and what it says instead."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


A_PASSAGE_RETYPED: Tuple[APassageRetyped, ...] = (
    # PT000220: a comorbidity recitation, and a neurological examination written around deficits
    # the record no longer describes.
    APassageRetyped("PT000220", 11, "subjective",
                    "He denies any new neurological symptoms related to his prior stroke or "
                    "post‑polio residual weakness.",
                    "He denies any new palpitations, breathlessness or ankle swelling."),
    APassageRetyped("PT000220", 11, "objective",
                    "Neurological exam unchanged from baseline hemiparesis.",
                    "Neurological examination unremarkable, with no focal deficit."),
    APassageRetyped("PT000220", 14, "subjective",
                    "He is aware of his atrial fibrillation and post‑poliomyelitis residual "
                    "paralysis but states these have been stable.",
                    "He is aware of his atrial fibrillation and chronic heart failure but states "
                    "these have been stable."),
    APassageRetyped("PT000220", 14, "objective",
                    "Neurological: residual lower‑limb weakness consistent with "
                    "post‑poliomyelitis, no new deficits.",
                    "Neurological: no focal deficit, power and tone normal in all four limbs."),
    APassageRetyped("PT000220", 14, "assessment",
                    "(atrial fibrillation, post‑poliomyelitis residual paralysis, albinism, "
                    "chronic post‑stroke care, chronic heart failure)",
                    "(atrial fibrillation, chronic heart failure, albinism)"),
    APassageRetyped("PT000220", 18, "objective",
                    " Neurological exam unchanged from baseline post‑poliomyelitis residual "
                    "paralysis.", ""),
    APassageRetyped("PT000220", 19, "hospital_course_narrative",
                    "with known AF, chronic heart failure, post‑stroke sequelae, "
                    "post‑poliomyelitis residual paralysis and albinism,",
                    "with known AF, chronic heart failure and albinism,"),
    APassageRetyped("PT000220", 19, "hospital_course_narrative",
                    "no dyspnoea, wounds from prosthetic rehabilitation clean.",
                    "no dyspnoea, no further oedema."),
    APassageRetyped("PT000220", 19, "discharge_condition",
                    "no dyspnoea, prosthetic wound healed", "no dyspnoea, oedema resolved"),
    APassageRetyped("PT000220", 22, "hospital_course_narrative",
                    "walk unaided, and with his amputated lower‑leg wound clean and dry.",
                    "walk unaided, and with no residual oedema."),
    APassageRetyped("PT000220", 22, "discharge_condition",
                    "Eating, walking unaided, wound from below‑knee amputation clean,",
                    "Eating, walking unaided, oedema resolved,"),
    APassageRetyped("PT000220", 23, "hospital_course_narrative",
                    "with atrial fibrillation, chronic heart failure and post‑polio residual "
                    "paralysis, presented",
                    "with atrial fibrillation, chronic heart failure and albinism, presented"),
    # PT000428: four recitations, a numbered assessment item, and the templated sentence welded
    # onto the line about the cost of his medicines.
    APassageRetyped("PT000428", 4, "assessment",
                    "This has been the case since birth and is the background to every visit on "
                    "this record: Albinism.",
                    "This has been the case since his diagnosis and is the background to every "
                    "visit on this record."),
    APassageRetyped("PT000428", 16, "assessment",
                    "a background of type 2 diabetes mellitus, atrial fibrillation and albinism.",
                    "a background of type 2 diabetes mellitus, atrial fibrillation and chronic "
                    "hepatitis B with cirrhosis."),
    APassageRetyped("PT000428", 17, "assessment",
                    "5. Albinism – skin surveillance ongoing. 6. Hepatocellular carcinoma",
                    "5. Hepatocellular carcinoma"),
    APassageRetyped("PT000428", 19, "subjective",
                    "atrial fibrillation, albinism and hepatocellular carcinoma,",
                    "atrial fibrillation and hepatocellular carcinoma,"),
    APassageRetyped("PT000428", 19, "assessment",
                    "atrial fibrillation, albinism, hepatocellular carcinoma)",
                    "atrial fibrillation, hepatocellular carcinoma)"),
    APassageRetyped("PT000428", 23, "assessment",
                    "Type 2 diabetes mellitus, atrial fibrillation, albinism – stable.",
                    "Type 2 diabetes mellitus and atrial fibrillation – stable."),
)


def the_list_thinned(patient: Dict[str, Any]) -> int:
    """Drop the entries one record lets go, and lower a flag nothing is left to answer.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many entries were dropped.
    """
    going = AN_ILLNESS_THE_RECORD_LETS_GO.get(str(patient.get("mrn_no")))
    if not going:
        return 0
    held = [str(one) for one in patient.get("medical_conditions") or ()]
    patient["medical_conditions"] = [one for one in held if one not in going]
    if str(patient.get("mrn_no")) in WHOSE_BODY_NO_LONGER_LIMITS_THEM:
        patient["has_disability"] = False
    return len(held) - len(patient["medical_conditions"])


def the_visits_dropped(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Drop the visits that existed only for the entries the record let go, and the plan for them.

    Args:
        patient: The patient, whose timeline and encounter count are corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many visits were dropped.
    """
    going = set(A_VISIT_THAT_GOES.get(str(patient.get("mrn_no"))) or ())
    if not going:
        return 0
    kept = [one for one in encounters if one["metadata"]["event_index"] not in going]
    dropped = len(encounters) - len(kept)
    encounters[:] = kept
    patient["expected_event_timeline"] = [
        entry for entry in patient.get("expected_event_timeline") or ()
        if entry.get("event_index") not in going]
    patient["expected_num_encounters"] = len(kept)
    return dropped


def the_stray_diagnoses_dropped(mrn: str, encounters: List[Dict[str, Any]]) -> int:
    """Drop diagnoses coded at a visit the rest of which is about something else."""
    dropped = 0
    for record, at, name in A_DIAGNOSIS_THAT_GOES:
        if record != mrn:
            continue
        for encounter in encounters:
            if encounter["metadata"]["event_index"] != at:
                continue
            listed = encounter["metadata"].get("diagnoses") or []
            kept = [one for one in listed if one.get("name") != name]
            dropped += len(listed) - len(kept)
            encounter["metadata"]["diagnoses"] = kept
    return dropped


def the_passage_retyped(encounters: List[Dict[str, Any]],
                       row: APassageRetyped) -> Optional[bool]:
    """Retype one passage reciting an illness its record no longer holds.

    Args:
        encounters: The record's visits, corrected in place.
        row: The reading and what it says instead.

    Returns:
        `True` when it was retyped, `None` when it already reads that way, `False` when the
        reading is nowhere in the field it was measured in.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        written = encounter["note"]["note"]
        said = str(written.get(row.field) or "")
        if row.was in said:
            written[row.field] = said.replace(row.was, row.instead)
            return True
        return None if row.instead in said else False
    return None


def the_places_renumbered(mrn: str, record: Dict[str, Any]) -> int:
    """Give each conversation of a thinned session its own place in the sitting.

    Only the place moves. The clock stored beside it reads the minute the last message landed,
    and `let_one_session_hold_a_conversation_once` leaves that alone when it drops a segment for
    the same reason: the day is unchanged, and the bookings made in the sitting are keyed on it.

    Args:
        mrn: The record number.
        record: That record's seeds, corrected in place.

    Returns:
        How many places were renumbered.
    """
    thinned = {row.session for row in A_SEGMENT_THAT_GOES if row.mrn == mrn}
    moved = 0
    for session in record.get("sessions") or ():
        if session["session_id"] not in thinned:
            continue
        for position, segment in enumerate(session.get("segments") or (), start=1):
            when = segment.get("when")
            if isinstance(when, dict) and when.get("segment_position") != position:
                when["segment_position"] = position
                moved += 1
    return moved


def the_conversations_dropped(mrn: str, record: Dict[str, Any]) -> Tuple[int, int]:
    """Drop the segments about the entries one record let go, and any session left with none.

    A session whose only segment goes is dropped whole rather than left empty, and the ones that
    keep a segment have their tools and their turns rebuilt from what is left. The themes are
    `let_a_session_name_the_themes_it_discusses`'s to settle.

    Args:
        mrn: The record number.
        record: That record's seeds, corrected in place.

    Returns:
        How many segments and how many sessions were dropped.
    """
    going = {(row.session, row.segment) for row in A_SEGMENT_THAT_GOES if row.mrn == mrn}
    if not going:
        return 0, 0
    dropped = 0
    kept_sessions = []
    for position, session in enumerate(record.get("sessions") or ()):
        listed = session.get("segments") or ()
        held = [segment for segment in listed
                if (session["session_id"], segment["segment_id"]) not in going]
        dropped += len(listed) - len(held)
        if not held:
            continue
        session["segments"] = held
        _the_turns_add_up(session)
        session["tool_list"] = rebuild_session_tool_list(session, is_first_session=position == 0)
        kept_sessions.append(session)
    gone = len(record.get("sessions") or ()) - len(kept_sessions)
    record["sessions"] = kept_sessions
    return dropped, gone


def the_topics_no_longer_discussed(mrn: str, record: Dict[str, Any]) -> Dict[str, List[str]]:
    """Which topics each of one record's sessions has stopped discussing, by session id.

    Read from the roster rather than from the act of dropping, so a second run still settles a
    recap that the first one left naming a conversation that has gone.

    Args:
        mrn: The record number.
        record: That record's seeds, as they now stand.

    Returns:
        The topics no segment of that session names any more.
    """
    let_go: Dict[str, List[str]] = {}
    held = {session["session_id"]: {str(segment.get("specific_condition_name"))
                                    for segment in session.get("segments") or ()}
            for session in record.get("sessions") or ()}
    for row in A_SEGMENT_THAT_GOES:
        if row.mrn != mrn or row.session not in held or row.topic in held[row.session]:
            continue
        let_go.setdefault(row.session, []).append(row.topic)
    return let_go


def the_recaps_dropped(mrn: str, recaps: Dict[str, Any], held: List[str]) -> int:
    """Drop the recap of any session the record no longer has.

    Args:
        mrn: The record number.
        recaps: Every record's past-session summaries, corrected in place.
        held: The session ids the record still has.

    Returns:
        How many recaps were dropped.
    """
    summaries = recaps.get(mrn)
    if not summaries:
        return 0
    kept = [one for one in summaries if str(one.get("session_id")) in held]
    recaps[mrn] = kept
    return len(summaries) - len(kept)


def the_recap_topics_dropped(mrn: str, recaps: Dict[str, Any],
                             let_go: Dict[str, List[str]]) -> int:
    """Drop from a recap the topics its session no longer discusses.

    `let_a_recap_name_the_topics_its_session_discussed` leaves a recap alone where it names any
    of its session's topics, because a recap may reasonably summarise two segments under one
    heading. Here the topic is not a heading: the conversation it named has gone.

    Args:
        mrn: The record number.
        recaps: Every record's past-session summaries, corrected in place.
        let_go: The topics each session no longer discusses, by session id.

    Returns:
        How many topics were dropped.
    """
    dropped = 0
    for summary in recaps.get(mrn) or ():
        going = let_go.get(str(summary.get("session_id")))
        if not going:
            continue
        listed = [str(topic) for topic in summary.get("topics") or ()]
        summary["topics"] = [topic for topic in listed if topic not in going]
        dropped += len(listed) - len(summary["topics"])
    return dropped


def the_lives_over_the_cap(patients: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
    """Which of a cohort's problem lists hold more irreversible lives than one body can.

    Args:
        patients: One cohort.

    Returns:
        Each offending record number with how many lives it holds.
    """
    return [(str(patient["mrn_no"]), len(held)) for patient in patients
            for held in (the_catastrophic_lives_in(
                tuple(patient.get("medical_conditions") or ())),)
            if len(held) > AT_MOST_THIS_MANY_LIVES]


def _settle(cohort: str, recaps: Dict[str, Any], dry_run: bool) -> Dict[str, int]:
    """Thin one cohort's stacked problem lists and everything written from them."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}

    def count(name: str, by: int = 1) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for patient in patients:
        mrn = str(patient["mrn_no"])
        encounters = emr.get(mrn) or []
        count("entries the record let go", the_list_thinned(patient))
        count("visits that held only those entries", the_visits_dropped(patient, encounters))
        count("diagnoses coded at another visit", the_stray_diagnoses_dropped(mrn, encounters))
        for row in A_PASSAGE_RETYPED:
            if row.mrn != mrn:
                continue
            retyped = the_passage_retyped(encounters, row)
            if retyped is not None:
                count("passages retyped" if retyped else "PASSAGES NOT FOUND")
        record = seeds.get(mrn)
        if record is not None:
            segments, sessions = the_conversations_dropped(mrn, record)
            count("conversations about those entries", segments)
            count("sessions left with no conversation", sessions)
            count("recaps of a session that has gone", the_recaps_dropped(
                mrn, recaps, [str(one["session_id"]) for one in record["sessions"]]))
            count("places in a thinned sitting renumbered", the_places_renumbered(mrn, record))
            count("recap topics nothing discusses any more", the_recap_topics_dropped(
                mrn, recaps, the_topics_no_longer_discussed(mrn, record)))
    count("problem lists still over the cap", len(the_lives_over_the_cap(patients)))
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seeds_file, seeds)
    return counted


def main() -> None:
    """Thin both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    recaps_path = DATA_DIR / WHERE_THE_RECAPS_ARE_KEPT
    recaps = json.loads(recaps_path.read_text(encoding="utf-8"))
    counted = {cohort: _settle(cohort, recaps, args.dry_run) for cohort in COHORT_FILES}
    if not args.dry_run:
        write(recaps_path, recaps)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
