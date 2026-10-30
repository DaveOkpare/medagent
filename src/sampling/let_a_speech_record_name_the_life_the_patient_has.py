"""
Makes a stammering record name the settings its patient's own life gives them.

One template writes every speech and language visit in the corpus, and it states the complaint in
two settings at once: "repetitions and blocks when speaking with avoidance of speaking in class or
at work", referred on for "school or workplace adjustments". Twenty-four planned summaries carry
that condition and twenty-three carry that clause, and twenty-one of the twenty-three name a
setting the patient's own record does not give them.

Eleven belong to pupils with no work: Peace is nine and a primary school pupil, Isaac is three,
Zuhura six, Salma and Amina twelve, Theoneste, Eric and Sanele fourteen and all three secondary
school students. Ten belong to adults with no class: a bank branch manager, a hairdresser, a
junior bank officer, a veterinary assistant, a winery farm manager, a small shop owner and a
long-distance truck driver. Two belong to men of eighty-six and seventy-four who are retired and
have neither. The notes settle it rather than the ages do: every one of the eleven children's notes
says school and only school -- "liaise with school for classroom accommodations", "becomes quiet
when asked to read aloud" -- and the retired farmer's says he "avoids speaking up in company".

Two are left standing, and the reason is the same reading. Adaobi is a secondary school
administrator, so her record puts her in a school and in a job and both halves have a referent;
Faith is a university student whose own note says "in lectures and during part-time work". Efua's
is repaired to her note's own words rather than to either half: she is a nursing student who avoids
speaking "in class or during clinical placements".

Five summaries also claim a history their own notes refuse. Three are a pair crossing: Peace's
earlier visit claims three years where its note says two and her later one claims two where its
note says three, so the record has a continuous stammer getting shorter by a year in six weeks;
Salma's "several years" is three in both her notes; Hamza's later visit drops to "about 2 years"
beside an earlier one its note calls long-standing and a diagnosis that says childhood-onset.
Isaac's is the one a lifetime refuses outright: "several years" in a three-year-old who has been
speaking for about half of one.

Putting two of those durations right made two summaries collide. Salma's second visit and
Hamza's second had been reciting their first visit's summary word for word, and only their drifted
durations had told them apart -- the corpus holds it as an invariant that no patient has two visits
reading alike. Each now says what its own note says: Salma's review is her stammer unchanged with a
month of poorer appetite and a few kilograms lost, and Hamza's is the avoidance that follows him
onto the long-haul routes and the weekly therapy his trips keep interrupting.

Isaac's visit needs more than the clause. The template reached a toddler whole: it had him reading
aloud, put him at a school, and called his dysfluency "persisted beyond early childhood" three
weeks after the same clinic recorded his global developmental delay and referred him to early
intervention services. The note now says what his record says -- six months of repeating sounds,
reluctance with people outside the family, the delay beside it, and the referral going to the
services already arranged for him.

What is left standing beyond those two summaries: "school or workplace accommodations" and "school
or employer liaison", in twenty-two low-vision and epilepsy plans of which six are a teenager's.
Those clauses list what a service offers, not what the patient does, and a disjunction offering
both is not falsified by a reader who needs one.

Usage:
    python src/sampling/let_a_speech_record_name_the_life_the_patient_has.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# What was measured, as the docstring sets it out. A re-run finds nothing.
A_CONDITION_WRITTEN_BY_ONE_TEMPLATE = 24
SUMMARIES_CARRYING_THE_TWO_SETTING_CLAUSE = 23
SUMMARIES_NAMING_A_SETTING_THE_RECORD_REFUSES = 21
OF_THOSE_PUPILS_WITH_NO_WORK = 11
OF_THOSE_ADULTS_WITH_NO_CLASS = 10
SUMMARIES_BOTH_SETTINGS_FIT = 2
# Briefs holding the clause: nine quote a summary, nine voice it as the patient's leading
# complaint, and one of the nine leading complaints is Faith's, whose record gives her both.
BRIEFS_CARRYING_THE_CLAUSE = 20
BRIEFS_NAMING_A_SETTING_THE_RECORD_REFUSES = 17
# Histories their own notes refuse, three of them a pair crossing. Hamza's is settled by rewriting
# the whole summary, which no longer states a duration at all, so four are rows of their own.
HISTORIES_THE_NOTES_REFUSE = 5
OF_THOSE_SETTLED_BY_REWRITING_THE_SUMMARY = 1
# Second visits whose summary was their first visit's, word for word, once the durations agreed.
SUMMARIES_RECITING_THE_VISIT_BEFORE_THEM = 2
# Sentences a clinician wrote in the same two settings, by hand rather than from the template.
PASSAGES_NAMING_A_SETTING_THE_RECORD_REFUSES = 12
# Plans offering a service in both settings, read and left; six of them a teenager's.
PLANS_OFFERING_EITHER_SETTING = 22
OF_THOSE_A_TEENAGERS = 6

# The clause as the template writes it, in the summary and in a brief's leading complaint alike.
THE_TEMPLATE_AVOIDANCE = "avoidance of speaking in class or at work"
THE_TEMPLATE_ADJUSTMENTS = "school or workplace adjustments"
THE_TEMPLATE_SUPPORT = "psychological support for anxiety"

A_PUPIL = ("avoidance of speaking in class", "school adjustments")
AT_WORK = ("avoidance of speaking at work", "workplace adjustments")
NEITHER = ("avoidance of speaking up in company", "adjustments for the conversations he finds hardest")
ON_PLACEMENT = ("avoidance of speaking in class or on clinical placements",
                "classroom and placement adjustments")
A_TODDLER = ("a reluctance to speak to people outside the family",
             "adjustments in his early intervention programme")


class AsTheSettingShouldRead(NamedTuple):
    """One patient, and the settings their own record gives them."""

    mrn: str
    pairs: Tuple[Tuple[str, str], ...]


class AsTheHistoryShouldRead(NamedTuple):
    """One planned summary's duration, against the duration its own note records."""

    mrn: str
    index: int
    was: str
    instead: str


class AsTheSummaryShouldRead(NamedTuple):
    """One planned summary that was the previous visit's, against what its own note records."""

    mrn: str
    index: int
    instead: str


class AsThePassageShouldRead(NamedTuple):
    """One sentence of a note naming a setting the patient's record does not give them."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str


def _as(setting: Tuple[str, str], support: str = "") -> Tuple[Tuple[str, str], ...]:
    """The substitutions one setting asks for: the complaint, the referral, and a toddler's support."""
    pairs = ((THE_TEMPLATE_AVOIDANCE, setting[0]), (THE_TEMPLATE_ADJUSTMENTS, setting[1]))
    return pairs + ((THE_TEMPLATE_SUPPORT, support),) if support else pairs


AS_THE_SETTING_SHOULD_READ: Dict[str, Tuple[AsTheSettingShouldRead, ...]] = {
    "train": (
        AsTheSettingShouldRead("PT000016", _as(A_PUPIL)),
        AsTheSettingShouldRead("PT000025", _as(A_PUPIL)),
        AsTheSettingShouldRead("PT000036", _as(NEITHER)),
        AsTheSettingShouldRead("PT000045", _as(AT_WORK)),
        AsTheSettingShouldRead("PT000101", _as(AT_WORK)),
        AsTheSettingShouldRead("PT000147", _as(AT_WORK)),
        AsTheSettingShouldRead("PT000183", _as(AT_WORK)),
        AsTheSettingShouldRead("PT000190", _as(NEITHER)),
        AsTheSettingShouldRead("PT000226", _as(AT_WORK)),
        AsTheSettingShouldRead("PT000252", _as(A_PUPIL)),
        AsTheSettingShouldRead("PT000308", _as(A_PUPIL)),
        AsTheSettingShouldRead("PT000339", _as(A_PUPIL)),
        AsTheSettingShouldRead("PT000347", _as(ON_PLACEMENT)),
        AsTheSettingShouldRead("PT000374", _as(A_PUPIL)),
        AsTheSettingShouldRead("PT000389", _as(AT_WORK)),
        AsTheSettingShouldRead(
            "PT000408",
            _as(A_TODDLER, "parent guidance on reducing the pressure he feels when speaking")),
        AsTheSettingShouldRead("PT000418", _as(AT_WORK)),
        AsTheSettingShouldRead("PT000447", _as(A_PUPIL)),
        AsTheSettingShouldRead("PT000480", _as(AT_WORK)),
    ),
    "eval": (
        AsTheSettingShouldRead("EV000217", _as(AT_WORK)),
        AsTheSettingShouldRead("EV000218", _as(AT_WORK)),
    ),
}

AS_THE_HISTORY_SHOULD_READ: Dict[str, Tuple[AsTheHistoryShouldRead, ...]] = {
    "train": (
        AsTheHistoryShouldRead("PT000308", 12, "for several years", "for 3 years"),
        AsTheHistoryShouldRead("PT000339", 5, "for 3 years", "for 2 years"),
        AsTheHistoryShouldRead("PT000339", 7, "for about 2 years", "for about 3 years"),
        AsTheHistoryShouldRead("PT000408", 16, "for several years", "for 6 months"),
    ),
    "eval": (),
}

AS_THE_SUMMARY_SHOULD_READ: Dict[str, Tuple[AsTheSummaryShouldRead, ...]] = {
    "train": (
        AsTheSummaryShouldRead(
            "PT000308", 15,
            "Salma was seen in clinic for review of her stammering, unchanged over 3 years, with a "
            "month of poorer appetite and a few kilograms lost. Part-word repetitions and blocks "
            "with secondary facial tension, normal oral-motor examination, weight 40.5 kg at a body "
            "mass index of 18.0. Diagnosed with Childhood-onset fluency disorder (stammering), "
            "stable, with reduced appetite and modest weight loss; speech and language therapy "
            "referral, school adjustments, psychological support for anxiety, dietary assessment "
            "with weekly weight checks and the antiepileptic regimen reviewed for appetite "
            "suppression."),
    ),
    "eval": (
        AsTheSummaryShouldRead(
            "EV000217", 13,
            "Hamza was seen in clinic for review of his long-standing stammering, with the "
            "repetitions and blocks still making him avoid speaking on long-haul routes and anxious "
            "when dispatch presses him to answer quickly. Part-word repetitions and audible blocks "
            "with secondary facial tension, normal oral-motor examination, language comprehension "
            "normal. Diagnosed with Childhood-onset fluency disorder (stammering), stable on weekly "
            "speech and language therapy his trips keep interrupting; fluency shaping with pacing "
            "strategies, written prompts on the road, workplace adjustments, counselling for the "
            "anxiety around speaking."),
    ),
}

AS_THE_PASSAGE_SHOULD_READ: Dict[str, Tuple[AsThePassageShouldRead, ...]] = {
    "train": (
        AsThePassageShouldRead(
            "PT000147", 7, "subjective",
            "leading her to avoid speaking in class or at work.",
            "leading her to avoid speaking at work."),
        AsThePassageShouldRead(
            "PT000147", 7, "plan",
            "arrange workplace and school adjustments as appropriate",
            "arrange workplace adjustments as appropriate"),
        AsThePassageShouldRead(
            "PT000183", 8, "subjective",
            "when speaking, particularly in class and at work.",
            "when speaking, particularly at work."),
        AsThePassageShouldRead(
            "PT000183", 8, "assessment",
            "persisting beyond early childhood with functional impact on education and work.",
            "persisting beyond early childhood with functional impact on her work."),
        AsThePassageShouldRead(
            "PT000183", 8, "plan",
            "Discuss workplace and classroom adjustments:",
            "Discuss workplace adjustments:"),
        AsThePassageShouldRead(
            "PT000226", 3, "subjective",
            "She still avoids speaking in class and at work where possible.",
            "She still avoids speaking at work where possible."),
        AsThePassageShouldRead(
            "PT000408", 16, "subjective",
            "over several years he exhibits repetitions and blocks when speaking, and becomes quiet "
            "when asked to read aloud or converse with people outside the family",
            "over the past 6 months he repeats sounds and blocks when he speaks, and is reluctant "
            "to speak to people outside the family"),
        AsThePassageShouldRead(
            "PT000408", 16, "assessment",
            "The disorder has persisted beyond early childhood and is now affecting his social "
            "interaction, while neurological causes have been excluded.",
            "The dysfluency has lasted longer than the few weeks of ordinary developmental "
            "dysfluency expected at his age, sits alongside the global developmental delay "
            "recorded three weeks before, and is affecting how readily he speaks to people "
            "outside the family; neurological causes have been excluded."),
        AsThePassageShouldRead(
            "PT000408", 16, "plan",
            "Recommendations will also be made to his school for appropriate adjustments and to "
            "provide psychological support to address any anxiety related to his speech.",
            "Recommendations will also be made to the early intervention services already arranged "
            "for him, and his parents will be guided on reducing the pressure he feels when speaking."),
        AsThePassageShouldRead(
            "PT000480", 3, "subjective",
            "which has led him to avoid speaking in class and at work.",
            "which has led him to avoid speaking at work."),
        AsThePassageShouldRead(
            "PT000480", 3, "plan",
            "Adjustments at his place of study or work will be discussed",
            "Adjustments at his place of work will be discussed"),
    ),
    "eval": (
        AsThePassageShouldRead(
            "EV000217", 12, "subjective",
            "He continues to avoid speaking in class and at work, but denies",
            "He continues to avoid speaking at work, but denies"),
    ),
}


def the_setting_settled(written: str, row: AsTheSettingShouldRead) -> Tuple[str, int]:
    """One passage with every template setting replaced by the one the record gives.

    Args:
        written: The passage.
        row: The patient, and the settings their record gives them.

    Returns:
        The passage, and how many substitutions it took.
    """
    made = 0
    for was, instead in row.pairs:
        made += written.count(was)
        written = written.replace(was, instead)
    return written, made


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


def the_note_of(events: Any, mrn: str, index: int) -> Dict[str, Any]:
    """One visit's note fields.

    Args:
        events: The patient's visits.
        mrn: Their record number, for the message a missing visit raises.
        index: The event number.

    Returns:
        The note's fields.

    Raises:
        KeyError: If the chart holds no such visit.
    """
    for event in events if isinstance(events, list) else []:
        if (event.get("metadata") or {}).get("event_index") == index:
            return ((event.get("note") or {}).get("note")) or {}
    msg = f"{mrn} has no visit {index}"
    raise KeyError(msg)


def the_timeline_and_briefs_settled(patient: Dict[str, Any], seeds: Dict[str, Any],
                                    row: AsTheSettingShouldRead) -> Dict[str, int]:
    """Put one patient's summaries and briefs on the settings their record gives them, in place.

    The summary and the brief that quotes it take the same substitution, so a quote that was a copy
    of its summary stays one.

    Args:
        patient: The patient, read for the planned timeline.
        seeds: Their conversations.
        row: The patient, and the settings their record gives them.

    Returns:
        How many summaries and how many briefs changed.
    """
    counted = {"summaries": 0, "briefs": 0}
    for entry in patient.get("expected_event_timeline") or []:
        settled, made = the_setting_settled(str(entry.get("encounter_summary") or ""), row)
        if made:
            entry["encounter_summary"] = settled
            counted["summaries"] += 1
    for session in seeds.get("sessions") or []:
        for segment in session.get("segments") or []:
            settled, made = the_setting_settled(str(segment.get("details") or ""), row)
            if made:
                segment["details"] = settled
                counted["briefs"] += 1
    return counted


def the_history_settled(patient: Dict[str, Any], seeds: Dict[str, Any],
                        row: AsTheHistoryShouldRead) -> bool:
    """Put one summary's duration on the duration its note records, and on the briefs quoting it.

    Args:
        patient: The patient, read for the planned timeline.
        seeds: Their conversations.
        row: The summary, and what its own note says.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: If the summary does not state the duration exactly once.
    """
    entry = the_summary_of(patient, row.index)
    written = str(entry.get("encounter_summary") or "")
    if row.instead in written and row.was not in written:
        return False
    held = written.count(row.was)
    if held != 1:
        msg = f"{row.mrn} event {row.index} says {row.was!r} {held} times, not once"
        raise ValueError(msg)
    entry["encounter_summary"] = written.replace(row.was, row.instead)
    for session in seeds.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = str(segment.get("details") or "")
            if written in details:
                segment["details"] = details.replace(written, entry["encounter_summary"])
    return True


def the_summary_settled(patient: Dict[str, Any], seeds: Dict[str, Any],
                        row: AsTheSummaryShouldRead) -> bool:
    """Put one summary on what its own note records, and on the briefs quoting it, in place.

    Args:
        patient: The patient, read for the planned timeline.
        seeds: Their conversations.
        row: The summary, and how its own note reads.

    Returns:
        Whether anything changed.
    """
    entry = the_summary_of(patient, row.index)
    written = str(entry.get("encounter_summary") or "")
    if written == row.instead:
        return False
    entry["encounter_summary"] = row.instead
    for session in seeds.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = str(segment.get("details") or "")
            if written in details:
                segment["details"] = details.replace(written, row.instead)
    return True


def the_passage_settled(events: Any, row: AsThePassageShouldRead) -> bool:
    """Put one sentence of a note on the setting the patient's record gives them, in place.

    Args:
        events: The patient's visits.
        row: The sentence, and how it should read.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: If the field does not hold the sentence exactly once.
    """
    note = the_note_of(events, row.mrn, row.index)
    written = str(note.get(row.field) or "")
    if row.instead in written and row.was not in written:
        return False
    held = written.count(row.was)
    if held != 1:
        msg = f"{row.mrn} visit {row.index} {row.field} says {row.was!r} {held} times, not once"
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's speech records name the lives their patients have."""
    patient_file, chart_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted = {"summaries naming a setting the record refuses": 0,
               "briefs naming a setting the record refuses": 0,
               "histories their own notes refuse": 0,
               "summaries reciting the visit before them": 0,
               "passages naming a setting the record refuses": 0}
    keys = list(counted)
    for row in AS_THE_SETTING_SHOULD_READ[cohort]:
        settled = the_timeline_and_briefs_settled(by_mrn[row.mrn], seeds[row.mrn], row)
        counted[keys[0]] += settled["summaries"]
        counted[keys[1]] += settled["briefs"]
    for summary in AS_THE_SUMMARY_SHOULD_READ[cohort]:
        counted[keys[3]] += the_summary_settled(by_mrn[summary.mrn], seeds[summary.mrn], summary)
    for history in AS_THE_HISTORY_SHOULD_READ[cohort]:
        counted[keys[2]] += the_history_settled(by_mrn[history.mrn], seeds[history.mrn], history)
    for passage in AS_THE_PASSAGE_SHOULD_READ[cohort]:
        counted[keys[4]] += the_passage_settled(charts[passage.mrn], passage)
    if not dry_run and any(counted.values()):
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let a speech record name the life the patient has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
