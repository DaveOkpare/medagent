"""Let a preterm infant's charted weight follow the birth weight their own note states.

Three notes in the corpus state a birth weight. Two are consistent with the weight charted beside
them; one is not:

    PT000388 visit 4    "born at 33 weeks gestation weighing 1.8 kg", seven weeks old, charted at
                        4.6 kg. That is 11 g/kg/day, which is a preterm's own growth rate.
    PT000064 visit 5    "birth weight 3.9 kg", charted at 6.6 kg at three months. Her first visit
                        records 4.2 kg at birth and 3.9 kg two days later, so the figure is her
                        first visit's weight rather than her birth weight; the arithmetic holds
                        either way and `let_a_stated_baseline_be_a_weight_the_record_holds` owns
                        that sentence.
    PT000454 visit 1    The same template sentence as PT000388 -- "born at 33 weeks gestation
                        weighing 1.8 kg, is now 6 days old" -- charted at 3.5 kg. No infant gains
                        1.7 kg in six days, and 3.5 kg is held across all three of her visits.

Her prematurity is what the record registers, not what the note merely says: both early visits are
coded P07.1 "Preterm low birth weight infant" under the condition "Low birth weight / prematurity
care", and the whole plan is prematurity's -- continuous kangaroo mother care, screening for
anaemia of prematurity, retinopathy screening at four weeks. So the weights are the side that
moves, and the generator's own specification says what to. Her profile's event timeline, which the
visits were built from, records "Weight 2.1 kg (gain 18 g/kg/day)" twice over and "slow weight
gain" with it.

Reading the record for the dates it gives, visit 1 is six days old and visit 2 seven; visit 3 calls
her "a 3-week-old infant" while its offset says eight days, and the offset is what moves, because
three visits on days six, seven and eight cannot hold a two-day history of coryza that visit 2
never saw. On days 6, 7 and 21 the series is 1.9, 1.9 and the specification's 2.1 kg, which is
9 g/kg/day from birth and then 7 g/kg/day -- below the 15 to 20 a preterm is grown at, so the
mother's report of slow weight gain, the assessment of suboptimal growth and visit 3's "below the
3rd centile for age" all become true of the chart, where every one of them was false against 3.5 kg.

The figures computed from the weight are recomputed, never carried: vitamin D reads 210 IU/kg/day
rather than 114, iron 2.6 mg/kg/day rather than 1.4 -- which is inside the 2 to 4 a preterm is
supplemented at, where 1.4 was below it -- and visit 3's paracetamol is 32 mg at the 15 mg/kg its
own plan states, in the order as well as the sentence.

The heights are left whole. One figure, 45.8 cm, is carried across all three visits, which is this
corpus's convention for visits close together, and it is the right length for a 33-week infant in
its first weeks.

Usage:
    python src/sampling/let_the_preterm_weight_follow_its_stated_birth_weight.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
WHOSE_WEIGHT_IT_IS = "PT000454"
CHART_FILE = "emr.json"
PROFILE_FILE = "patients.json"

# The day of life each visit is dated to, and the weight the specification and the birth weight
# together give it.
A_WEIGHT_CHARTED: Tuple[Tuple[int, float], ...] = ((1, 1.9), (2, 1.9), (3, 2.1))
AS_CHARTED = 3.5
WHAT_THE_PROFILE_WEIGHS_NOW = 2.2
AS_THE_PROFILE_WEIGHED = 3.8
# Visit 3's offset was written as the infant's age rather than as the visit's own date.
WAS_DATED = "-3 weeks"
DATED = "-8 days"
A_VISIT_MISDATED = 3


class APassageSettled(NamedTuple):
    """One sentence of the record, as written and as the weight series settles it."""

    at: int
    field: str
    was: str
    instead: str


A_PASSAGE_SETTLED: Tuple[APassageSettled, ...] = (
    APassageSettled(1, "objective", "Weight 3.5 kg (gain 18 g/kg/day).",
                    "Weight 1.9 kg (gain 9 g/kg/day since birth)."),
    APassageSettled(2, "subjective", "Weight has held at 3.5 kg since yesterday's review",
                    "Weight has held at 1.9 kg since yesterday's review"),
    APassageSettled(2, "objective", "Weight 3.5 kg, height 45.8 cm.",
                    "Weight 1.9 kg, height 45.8 cm."),
    APassageSettled(2, "plan", "(≈114 IU/kg/day for a 3.5 kg infant)",
                    "(≈210 IU/kg/day for a 1.9 kg infant)"),
    APassageSettled(2, "plan", "(≈1.4 mg/kg/day)", "(≈2.6 mg/kg/day)"),
    APassageSettled(3, "objective", "Weight 3.5 kg (below the 3rd centile for age)",
                    "Weight 2.1 kg (below the 3rd centile for age)"),
    APassageSettled(3, "plan", "Paracetamol 15 mg/kg (≈50 mg)",
                    "Paracetamol 15 mg/kg (≈32 mg)"),
)

class AnAntipyreticAtItsRule(NamedTuple):
    """The visit's antipyretic order, as written and at the rule its own plan states."""

    at: int
    drug: str
    instead: float


# 15 mg/kg of the 2.1 kg visit 3 now charts, in the order and in the highlight the timeline
# quotes it by.
AN_ANTIPYRETIC_AT_ITS_RULE = AnAntipyreticAtItsRule(at=3, drug="paracetamol", instead=32.0)
A_HIGHLIGHT_QUOTING_IT = ("paracetamol 60 mg four times daily", "paracetamol 32 mg four times daily")


# Visit 1 is her first, six days old, and its plan said "Continue" of two supplements nothing had
# started, while its own fourth item asked for them "from 2 weeks of age" -- a generic line that
# contradicted the two orders above it. The visit commences both, so the words say so and the
# generic line states what it is really asking for, which is that they run through the first year.
A_FIRST_VISIT_PLAN_SETTLED: Tuple[APassageSettled, ...] = (
    APassageSettled(1, "plan", "2. Continue cholecalciferol", "2. Commence cholecalciferol"),
    APassageSettled(1, "plan", "3. Continue ferrous sulfate", "3. Commence ferrous sulfate"),
    APassageSettled(1, "plan",
                    "ensure vitamin\u202fD and iron supplementation from 2\u202fweeks of age;",
                    "continue vitamin\u202fD and iron supplementation through the first year;"),
)


class ABriefSettled(NamedTuple):
    """One sentence of the profile's own event timeline, which the segment briefs read verbatim."""

    at: int
    was: str
    instead: str


# `extract_details_context` hands `encounter_summary` and the note highlights to the brief
# generator unaltered, so a figure left behind here is a figure written into every brief that
# cites the visit. Visits 1 and 2 share the summary's opening, and each states its own day.
AS_THE_BRIEFS_READ_IT = "with slow weight gain. Weight 2.1 kg (gain 18 g/kg/day)"
A_SUMMARY_SETTLED: Tuple[ABriefSettled, ...] = (
    ABriefSettled(1, f"now 3 weeks old, {AS_THE_BRIEFS_READ_IT}",
                  "now 6 days old, with slow weight gain. Weight 1.9 kg (gain 9 g/kg/day)"),
    ABriefSettled(2, f"now 3 weeks old, {AS_THE_BRIEFS_READ_IT}",
                  "now 7 days old, with slow weight gain. Weight 1.9 kg (gain 9 g/kg/day)"),
    # A second clause, leaked from another episode: its blood pressure is visit 2's, and its
    # weight and temperature are not. 36.7 degrees is what that visit's chart records.
    ABriefSettled(2, "weight 3.5 kg and temperature 38 \u00b0C.",
                  "weight 1.9 kg and temperature 36.7 \u00b0C."),
)
A_NOTE_HIGHLIGHT_SETTLED: Tuple[ABriefSettled, ...] = (
    ABriefSettled(1, "Weight 2.1 kg (gain 18 g/kg/day), warm, pink, active, no respiratory "
                     "distress, no hepatomegaly",
                  "Weight 1.9 kg (gain 9 g/kg/day), warm, pink, active, no respiratory "
                  "distress, no hepatomegaly"),
    ABriefSettled(2, "Weight 2.1 kg (gain 18 g/kg/day), warm, pink, active, no respiratory "
                     "distress, no hepatomegaly",
                  "Weight 1.9 kg (gain 9 g/kg/day), warm, pink, active, no respiratory "
                  "distress, no hepatomegaly"),
)


def the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_weight_settled(event: Dict[str, Any], weighs: float) -> bool:
    """Chart one visit's weight, in place.

    Args:
        event: The visit whose vitals are rewritten in place.
        weighs: The weight the birth weight and the specification give that day.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the visit charts neither the old weight nor the new one.
    """
    vitals = event.get("vitals") or {}
    if vitals.get("weight_kg") == weighs:
        return False
    if vitals.get("weight_kg") != AS_CHARTED:
        msg = f"{WHOSE_WEIGHT_IT_IS} charts {vitals.get('weight_kg')}, not {AS_CHARTED}"
        raise ValueError(msg)
    vitals["weight_kg"] = weighs
    return True


def the_passage_settled(event: Dict[str, Any], row: APassageSettled) -> bool:
    """Write one sentence to the weight series, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The sentence as written and as the series settles it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{WHOSE_WEIGHT_IT_IS} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def the_date_settled(event: Dict[str, Any]) -> bool:
    """Date the misdated visit by its own day rather than by the infant's age, in place.

    Args:
        event: The visit whose metadata is rewritten in place.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.
    """
    metadata = event.get("metadata") or {}
    if metadata.get("date_offset") == DATED:
        return False
    metadata["date_offset"] = DATED
    return True


def the_dose_settled(event: Dict[str, Any]) -> bool:
    """Hold the antipyretic order to the rule its own plan states, in place.

    Args:
        event: The visit whose orders are rewritten in place.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the visit no longer holds that order.
    """
    rule = AN_ANTIPYRETIC_AT_ITS_RULE
    for order in event.get("medications") or ():
        if str(order.get("drug_name", "")).lower() != rule.drug:
            continue
        if order.get("dosage") == rule.instead:
            return False
        order["dosage"] = rule.instead
        return True
    msg = f"No {rule.drug} order in visit {rule.at}"
    raise ValueError(msg)


def the_chart_settled(chart: Dict[str, Any]) -> Dict[str, int]:
    """Write every weight, sentence, date and dose of the chart the birth weight settles.

    Args:
        chart: The whole train cohort, rewritten in place.

    Returns:
        What was written, by the kind of thing it is.

    Raises:
        ValueError: If a visit the measurement named is no longer in the chart.
    """
    events = chart.get(WHOSE_WEIGHT_IT_IS) or []
    for at, _ in (*A_WEIGHT_CHARTED, (A_VISIT_MISDATED, 0.0)):
        if the_visit_at(events, at) is None:
            msg = f"No visit {at} of {WHOSE_WEIGHT_IT_IS}"
            raise ValueError(msg)
    counted = {
        "a weight the birth weight forbids":
            sum(the_weight_settled(the_visit_at(events, at), weighs)
                for at, weighs in A_WEIGHT_CHARTED),
        "a sentence quoting that weight":
            sum(the_passage_settled(the_visit_at(events, row.at), row)
                for row in A_PASSAGE_SETTLED),
        "a first visit continuing what it starts":
            sum(the_passage_settled(the_visit_at(events, row.at), row)
                for row in A_FIRST_VISIT_PLAN_SETTLED),
        "a visit dated by the infant's age":
            int(the_date_settled(the_visit_at(events, A_VISIT_MISDATED))),
        "a dose computed from that weight":
            int(the_dose_settled(the_visit_at(events, AN_ANTIPYRETIC_AT_ITS_RULE.at))),
    }
    return {name: count for name, count in counted.items() if count}


def the_planned_visit_at(profile: Dict[str, Any], at: int) -> Dict[str, Any]:
    """One entry of a profile's own event timeline, found by the visit it plans.

    Args:
        profile: The patient's profile.
        at: The event index the entry plans.

    Returns:
        That entry, which the briefs are generated from.

    Raises:
        ValueError: If the timeline no longer plans that visit.
    """
    planned = next((one for one in profile.get("expected_event_timeline") or ()
                    if one.get("event_index") == at), None)
    if planned is None:
        msg = f"No planned visit {at} of {WHOSE_WEIGHT_IT_IS}"
        raise ValueError(msg)
    return planned


def the_summary_settled(planned: Dict[str, Any], row: ABriefSettled) -> bool:
    """Write one sentence of a planned visit's summary to the charted weight, in place.

    Args:
        planned: The timeline entry whose summary is rewritten in place.
        row: The sentence as written and as the weight series settles it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the summary does not hold the old words exactly once.
    """
    written = planned.get("encounter_summary") or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{WHOSE_WEIGHT_IT_IS} planned visit {row.at} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    planned["encounter_summary"] = written.replace(row.was, row.instead)
    return True


def the_note_highlight_settled(planned: Dict[str, Any], row: ABriefSettled) -> bool:
    """Write one note highlight of a planned visit to the charted weight, in place.

    Args:
        planned: The timeline entry whose highlights are rewritten in place.
        row: The highlight as written and as the weight series settles it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.
    """
    highlights = (planned.get("key_highlights") or {}).get("note_highlights") or []
    if row.was not in highlights:
        return False
    planned["key_highlights"]["note_highlights"] = [
        row.instead if one == row.was else one for one in highlights]
    return True


def the_medication_highlight_settled(planned: Dict[str, Any]) -> bool:
    """Write the antipyretic highlight to the order it was built from, in place.

    Args:
        planned: The timeline entry whose highlights are rewritten in place.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.
    """
    highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
    was, instead = A_HIGHLIGHT_QUOTING_IT
    if was not in highlights:
        return False
    planned["key_highlights"]["medication_highlights"] = [
        instead if one == was else one for one in highlights]
    return True


def the_planned_date_settled(planned: Dict[str, Any]) -> bool:
    """Date the misdated planned visit by its own day, in place.

    Args:
        planned: The timeline entry whose planned date is rewritten in place.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.
    """
    if planned.get("planned_date_offset") == DATED:
        return False
    planned["planned_date_offset"] = DATED
    return True


def the_profile_settled(profiles: List[Dict[str, Any]]) -> Dict[str, int]:
    """Write the profile's weight, planned date and every brief that quotes them, in place.

    Args:
        profiles: The train cohort's profiles, rewritten in place.

    Returns:
        What was written, by the kind of thing it is.

    Raises:
        ValueError: If the profile is no longer in the cohort.
    """
    profile = next((one for one in profiles if one.get("mrn_no") == WHOSE_WEIGHT_IT_IS), None)
    if profile is None:
        msg = f"No profile for {WHOSE_WEIGHT_IT_IS}"
        raise ValueError(msg)
    weighed = profile.get("weight_kg") == AS_THE_PROFILE_WEIGHED
    profile["weight_kg"] = WHAT_THE_PROFILE_WEIGHS_NOW
    misdated = the_planned_visit_at(profile, A_VISIT_MISDATED)
    counted = {
        "a profile weight the chart undercuts": int(weighed),
        "a planned date read as an age": int(the_planned_date_settled(misdated)),
        "a highlight quoting the old dose": int(the_medication_highlight_settled(misdated)),
        "a brief summary quoting that weight":
            sum(the_summary_settled(the_planned_visit_at(profile, row.at), row)
                for row in A_SUMMARY_SETTLED),
        "a brief highlight quoting that weight":
            sum(the_note_highlight_settled(the_planned_visit_at(profile, row.at), row)
                for row in A_NOTE_HIGHLIGHT_SETTLED),
    }
    return {name: count for name, count in counted.items() if count}


def _settle(dry_run: bool) -> Dict[str, Dict[str, int]]:
    """Let the preterm chart and its profile follow the birth weight the note states."""
    chart_path, profile_path = DATA_DIR / CHART_FILE, DATA_DIR / PROFILE_FILE
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    profiles = json.loads(profile_path.read_text(encoding="utf-8"))
    charted, profiled = the_chart_settled(chart), the_profile_settled(profiles)
    if not dry_run:
        if charted:
            write(chart_path, chart)
        if profiled:
            write(profile_path, profiles)
    return {"chart": charted, "profile": profiled}


def main() -> None:
    """Let the preterm infant's weights follow the birth weight her note states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_settle(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
