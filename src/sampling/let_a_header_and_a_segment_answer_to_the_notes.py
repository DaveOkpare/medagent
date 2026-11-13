"""Let a header, a segment and a screening answer to the notes around them.

Six findings, five of which live outside the chart -- in a profile's header, in a segment's topic, in a
plan's summary and in the briefs built from it -- each confirmed against the notes.

**A household whose children are grown and at school.** PT000092's header reads "Lives with wife;
children grown". Three of his trachoma notes say otherwise: "several children in his household have
similar eye problems", "several of his children at home have similar eye symptoms", "several of his
children have similar conjunctival changes and have missed school". Three notes outvote one field,
and seventeen other records already use the phrase his does not.

**A hepatitis of the wrong letter.** The same record's S-005/SEG-02 is topic'd "Hepatitis A" and
linked to the visit its own brief describes as "a hepatitis B clinic review, first found HBsAg
positive about 2 years ago ... Diagnosed with Chronic hepatitis B with cirrhosis". The topic takes
the letter the visit and the brief agree on, in all three places that name it: the segment's own
field, the sibling segment's cross-reference, and the past-session summary's topic list.

**A screening in a patient already treated.** PT000051's twenty-first visit is an opportunistic
blood-pressure check whose assessment reads "Single measurement does not fulfil criteria for a
hypertension diagnosis". Her record codes essential hypertension at two earlier visits and orders
amlodipine and lisinopril, so there is no diagnosis left to make -- and the plan's "consider
initiating an ACE-inhibitor" would be starting the drug she is on. The summary the briefs quote adds
two claims of its own: "no BP check in over a year", in a record that measures her pressure at every
visit, and "hypertensive on two readings" where the note records one. The reviewer read this as a
template; it is one visit. No other record in either cohort carries the sentence.

**A brief that does not say who is speaking.** PT000543's S-001/SEG-01 opens "Abigail wants help
understanding an earlier visit", and Abigail is twelve: her header has her mother presenting the
concerns. The corpus opens such a brief by naming the proxy first, which is what this one now does.

**A pregnancy a month before it began.** EV000023's eleventh visit dates a nine-week gestation at
seven months back, so she conceived around nine months back. Her fifth visit, eleven months back,
says "She expresses desire to continue her pregnancy safely", assesses "Pregnancy is ongoing" and
refers her to antenatal clinic; her eighth, ten months back, advises that two drugs are "category B
and acceptable in pregnancy". Her first pregnancy ended with the delivery her fourth visit places
three weeks before it, fifteen months back. Both visits predate the conception, and both lose the
pregnancy rather than the record losing a gestation it dates twice.

**Three intervals counted from today.** Each names what its earlier visit was for, and the
chart holds no such visit at that distance. PT000231's twelfth dates its "last visit for
periodontal disease 5 months ago" where the periodontitis visit was four days earlier, the
figure being this visit's own offset. EV000129's sixth dates a migraine visit "one month ago"
where it was the day before. EV000023's eighth counts from a "severe asthma exacerbation
11 months ago" when no visit before it was an asthma exacerbation at all -- her only one falls
eight weeks before today -- so it takes the routine HIV review that was in fact her last visit.

The interval guard committed earlier cleared all three, because each had a visit of roughly the
right age that was for something else. Naming the reason is what decides them.

Usage:
    python src/sampling/let_a_header_and_a_segment_answer_to_the_notes.py [--dry-run]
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
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
PAST_SESSIONS = "past_session_summaries.json"
BETWEEN_A_FIGURE_AND_ITS_UNIT = " "
AT_LEAST = "≥"
# The corpus hyphenates "ACE-inhibitor" with a non-breaking hyphen.
A_NON_BREAKING_HYPHEN = "\u2011"


class AsAPassageIsSettled(NamedTuple):
    """One note passage the rest of its record contradicts."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_A_PASSAGE_IS_SETTLED: Dict[str, Tuple[AsAPassageIsSettled, ...]] = {
    "train": (
        AsAPassageIsSettled(
            "PT000051", 21, "assessment",
            "Elevated blood pressure reading in a patient with stage 5 chronic kidney disease. "
            "Single measurement does not fulfil criteria for a hypertension diagnosis; repeat "
            "measurements are required.",
            "Blood pressure above target in a patient with stage 5 chronic kidney disease "
            "already treated with amlodipine and lisinopril. A single reading does not establish "
            "loss of control; repeat measurements are required."),
        AsAPassageIsSettled(
            "PT000051", 21, "plan",
            f"if mean {AT_LEAST}140/90 mmHg consider initiating "
            f"an ACE{A_NON_BREAKING_HYPHEN}inhibitor, taking renal function into account.",
            f"if mean {AT_LEAST}140/90 mmHg consider increasing "
            f"her lisinopril or adding a third agent, taking renal function into account."),
        # His periodontal visit was four days before this one, not five months: the figure is
        # this visit's own offset from today. A bare interval is checked loosely, and a visit
        # does sit five months back -- it was for polydipsia, which is why naming the reason
        # decides it and the interval alone does not.
        AsAPassageIsSettled(
            "PT000231", 12, "subjective",
            f"his last visit for periodontal disease 5{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago.",
            f"his last visit for periodontal disease 4{BETWEEN_A_FIGURE_AND_ITS_UNIT}days ago."),
    ),
    "eval": (
        AsAPassageIsSettled(
            "EV000023", 5, "subjective",
            "She expresses desire to continue her pregnancy safely and asks about any additional "
            "precautions.",
            "She asks about any additional precautions she should be taking."),
        AsAPassageIsSettled("EV000023", 5, "assessment",
                            "Pregnancy is ongoing;", "Antiretroviral therapy is ongoing;"),
        AsAPassageIsSettled(
            "EV000023", 5, "plan",
            "Refer to antenatal clinic for ongoing obstetric review and integrate ART with "
            "pregnancy care.",
            "Refer to the HIV clinic for ongoing review and adherence support."),
        AsAPassageIsSettled(
            "EV000023", 8, "plan",
            f"Advise that both hydrocortisone 1{BETWEEN_A_FIGURE_AND_ITS_UNIT}% and cetirizine "
            f"are category B and acceptable in pregnancy.",
            f"Advise that both hydrocortisone 1{BETWEEN_A_FIGURE_AND_ITS_UNIT}% and cetirizine "
            f"are safe to use alongside her antiretroviral therapy."),
        # No visit of hers before this one was an asthma exacerbation -- her only asthma visit
        # is two months before today, long after this one. Her last visit was the routine HIV
        # review a month earlier, which is what the sentence can say.
        AsAPassageIsSettled(
            "EV000023", 8, "subjective",
            f"her last visit for severe asthma exacerbation "
            f"11{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago.",
            f"her last visit for routine HIV follow{A_NON_BREAKING_HYPHEN}up "
            f"1{BETWEEN_A_FIGURE_AND_ITS_UNIT}month ago."),
        # His migraine visit was the day before this one. A visit does sit a month back, but it
        # was for palpitations, as this one is.
        AsAPassageIsSettled(
            "EV000129", 6, "subjective",
            "his last clinic visit for migraine one month ago.",
            "his last clinic visit for migraine yesterday."),
    ),
}


class AsAHeaderIsSettled(NamedTuple):
    """One header field the notes of its own record contradict."""

    mrn: str
    field: str
    was: str
    instead: str


AS_A_HEADER_IS_SETTLED: Dict[str, Tuple[AsAHeaderIsSettled, ...]] = {
    "train": (AsAHeaderIsSettled("PT000092", "sociocultural.household_structure",
                                 "Lives with wife; children grown",
                                 "Lives with wife and children"),),
    "eval": (),
}


class AsASummaryIsSettled(NamedTuple):
    """One plan summary making a claim the visit it describes does not."""

    mrn: str
    at: int
    was: str
    instead: str


AS_A_SUMMARY_IS_SETTLED: Dict[str, Tuple[AsASummaryIsSettled, ...]] = {
    "train": (AsASummaryIsSettled(
        "PT000051", 21,
        "with an opportunistic blood pressure check during a clinic visit, with no BP check in "
        "over a year. Hypertensive on two readings",
        "with an opportunistic blood pressure check during a clinic visit. Above target on a "
        "single reading while on amlodipine and lisinopril"),),
    "eval": (),
}


class AsAHighlightIsSettled(NamedTuple):
    """One plan highlight still quoting a summary that has moved."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_A_HIGHLIGHT_IS_SETTLED: Dict[str, Tuple[AsAHighlightIsSettled, ...]] = {
    # Her note records one reading, so the highlight restating it says one, in the summary's
    # own words. A highlight is a derived field: moving the summary alone leaves it behind.
    "train": (AsAHighlightIsSettled(
        "PT000051", 21, "note_highlights",
        "Hypertensive on two readings",
        "Above target on a single reading while on amlodipine and lisinopril"),),
    "eval": (),
}


class AsABriefIsSettled(NamedTuple):
    """One segment brief whose own words the record contradicts."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str


AS_A_BRIEF_IS_SETTLED: Dict[str, Tuple[AsABriefIsSettled, ...]] = {
    "train": (AsABriefIsSettled(
        "PT000543", "S-001", "SEG-01",
        "Abigail wants help understanding an earlier visit.",
        "Abigail's mother, speaking on Abigail's behalf rather than Abigail directly, wants help "
        "understanding an earlier visit."),),
    "eval": (),
}


class AsATopicIsSettled(NamedTuple):
    """One segment topic naming a condition its own visit does not."""

    mrn: str
    was: str
    instead: str


AS_A_TOPIC_IS_SETTLED: Dict[str, Tuple[AsATopicIsSettled, ...]] = {
    "train": (AsATopicIsSettled("PT000092", "Hepatitis A", "Hepatitis B"),),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of a chart carrying one event index."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """The plan item of a record describing one event index."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def the_header_block_holding(record: Dict[str, Any], field: str) -> Tuple[Dict[str, Any], str]:
    """The mapping one dotted header field lives in, and its key inside it."""
    holder: Dict[str, Any] = record
    *blocks, key = field.split(".")
    for block in blocks:
        holder = holder.setdefault(block, {})
    return holder, key


def replaced(holder: Dict[str, Any], key: str, was: str, instead: str) -> bool:
    """Replace one string of a mapping, in place, reporting whether it moved.

    Raises:
        ValueError: If the value does not hold the old words exactly once.
    """
    said = holder.get(key) or ""
    if instead in said and was not in said:
        return False
    if said.count(was) != 1:
        msg = f"{key} says {was!r} {said.count(was)} times, not once"
        raise ValueError(msg)
    holder[key] = said.replace(was, instead)
    return True


def settled(event: Dict[str, Any], row: AsAPassageIsSettled) -> bool:
    """Write one note passage to what the rest of its record says, in place."""
    note = (event.get("note") or {}).get("note") or {}
    return replaced(note, row.field, row.was, row.instead)


def settled_in_the_header(record: Dict[str, Any], row: AsAHeaderIsSettled) -> bool:
    """Write one header field to what its record's notes say, in place."""
    holder, key = the_header_block_holding(record, row.field)
    return replaced(holder, key, row.was, row.instead)


def the_segments_of(seed: Dict[str, Any]) -> Tuple[Dict[str, Any], ...]:
    """Every segment of a record's sessions."""
    return tuple(segment for session in seed.get("sessions") or []
                 for segment in session.get("segments") or [])


def summarised(item: Dict[str, Any], seed: Dict[str, Any],
               row: AsASummaryIsSettled) -> int:
    """Write one plan summary and requote it in every brief that quotes it.

    Returns:
        How many places moved, counting the summary and each brief.
    """
    before = item.get("encounter_summary") or ""
    if not replaced(item, "encounter_summary", row.was, row.instead):
        return 0
    after = item.get("encounter_summary") or ""
    moved = 1
    for segment in the_segments_of(seed):
        for key, said in list(segment.items()):
            if isinstance(said, str) and before in said:
                segment[key] = said.replace(before, after)
                moved += 1
    return moved


def highlighted(item: Dict[str, Any], row: AsAHighlightIsSettled) -> bool:
    """Requote one plan highlight that its summary has moved away from, in place.

    Returns:
        `True` if the highlight moved, `False` if it was already settled.
    """
    highlights = (item.get("key_highlights") or {}).get(row.field)
    if not isinstance(highlights, list):
        return False
    for where, said in enumerate(highlights):
        if isinstance(said, str) and row.was in said:
            highlights[where] = said.replace(row.was, row.instead)
            return True
    return False


def briefed(seed: Dict[str, Any], row: AsABriefIsSettled) -> bool:
    """Write one segment's brief to the conversation its record describes, in place.

    Raises:
        ValueError: If the named segment is not in the record's sessions.
    """
    for session in seed.get("sessions") or []:
        if session.get("session_id") != row.session:
            continue
        for segment in session.get("segments") or []:
            if segment.get("segment_id") != row.segment:
                continue
            return replaced(segment, "details", row.was, row.instead)
    msg = f"No {row.session}/{row.segment} of {row.mrn}"
    raise ValueError(msg)


def topicked(seed: Dict[str, Any], past: Any, row: AsATopicIsSettled) -> int:
    """Rename one segment topic everywhere the seeds and the past summaries name it.

    Returns:
        How many places moved.
    """
    moved = 0
    for segment in the_segments_of(seed):
        for key, said in list(segment.items()):
            if isinstance(said, str) and row.was in said:
                segment[key] = said.replace(row.was, row.instead)
                moved += 1
    for session in past.get(row.mrn) or []:
        topics = session.get("topics") or []
        for position, one in enumerate(topics):
            if one == row.was:
                topics[position] = row.instead
                moved += 1
    return moved


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's headers, segments and screenings answer to its notes.

    Raises:
        ValueError: If a measured record, visit or plan item is no longer there.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    seed_path = DATA_DIR / SEED_FILES[cohort]
    past_path = DATA_DIR / PAST_SESSIONS
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    seeds = json.loads(seed_path.read_text(encoding="utf-8"))
    past = json.loads(past_path.read_text(encoding="utf-8")) if cohort == "train" else {}
    by_record = {one["mrn_no"]: one for one in records}

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return event

    def item_of(mrn: str, at: int) -> Dict[str, Any]:
        item = the_plan_item_at(by_record.get(mrn) or {}, at)
        if item is None:
            msg = f"No plan item {at} of {mrn}"
            raise ValueError(msg)
        return item

    counted = {
        "a passage the rest of the record denies":
            sum(settled(visit_of(row.mrn, row.at), row)
                for row in AS_A_PASSAGE_IS_SETTLED[cohort]),
        "a header its own notes contradict":
            sum(settled_in_the_header(by_record[row.mrn], row)
                for row in AS_A_HEADER_IS_SETTLED[cohort]),
        "a summary claiming what its visit does not":
            sum(summarised(item_of(row.mrn, row.at), seeds.get(row.mrn) or {}, row)
                for row in AS_A_SUMMARY_IS_SETTLED[cohort]),
        "a highlight quoting a summary that moved":
            sum(highlighted(item_of(row.mrn, row.at), row)
                for row in AS_A_HIGHLIGHT_IS_SETTLED[cohort]),
        "a brief that does not say who is speaking":
            sum(briefed(seeds.get(row.mrn) or {}, row)
                for row in AS_A_BRIEF_IS_SETTLED[cohort]),
        "a topic naming the wrong condition":
            sum(topicked(seeds.get(row.mrn) or {}, past, row)
                for row in AS_A_TOPIC_IS_SETTLED[cohort]),
    }
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
        write(seed_path, seeds)
        if cohort == "train":
            write(past_path, past)
    return written


def main() -> None:
    """Let every header, segment and screening answer to the notes around it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
