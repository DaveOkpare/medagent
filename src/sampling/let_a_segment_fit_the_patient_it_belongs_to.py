"""Point a chat segment at a condition its own patient can actually have.

`integrity_rules.condition_fit_issues` checks four things about a segment's condition: the age it
applies at, the sex it applies to, the background it requires, and the region it occurs in. An
adult's `Educational Inquiry` is waived all four, because a curiosity question can be about
anybody. Sixteen segments across fourteen patients fail anyway -- ten on age, six on an unmet
requirement -- and each is a segment pointed at a condition the patient in front of it cannot have.

One is the patient record rather than the segment. PT001095's record carries "Severe hypoglycaemia
with coma (sulfonylurea-related)" and a background of chronic kidney disease alone. A sulfonylurea
is a diabetes drug, so the record asserts the diabetes its own background list omits, and
`HYPOGLYCEMIA_RISK` reads that list. Naming the diabetes fixes the segment without touching it.

Four describe an illness the patient really has under a name reserved for older people. "Chronic
leg ulcer care in an older adult" begins at sixty and sits on patients of twenty-two, forty-four
and fifty-two whose records all read "Infected venous leg ulcer with surrounding cellulitis", so
each becomes "Chronic non-healing wound", which is the same wound without the age in its name.

Two are a do-not-resuscitate care plan for a fifty-five-year-old whose record holds no
life-limiting illness: `SERIOUS_ILLNESS` wants a named serious diagnosis or seventy-five years, and
he has hypertension, diabetes, dyslipidaemia, obesity and asthma. The discussion type is a
collaborative lifestyle programme, which is what his record does support, so the two become a
weight-management plan and a weight-and-activity plan.

Two are a polypharmacy review on patients with one background condition each, where the check wants
two. Their visit is "Adverse drug effects from polypharmacy (fall and hyponatraemia)", so each
becomes "Medication side-effect reporting", which is that visit without the arithmetic.

Six are a child or an infant pointed at an adult's condition, or an infant pointed at a child's.
A one-week-old cannot have "Acute Severe Asthma in a Child", a two-month-old cannot be in
bereavement counselling, a fourteen-month-old is not the subject of a methanol poisoning protocol,
and a nine-year-old is not a breastfeeding mother. Each is re-pointed at something its own record
supports and its own discussion type asks for -- the corpus's own corrector offers "Exclusive
breastfeeding guidance" for every one of the infants, because it is the only topic an infant
satisfies, and four infants asking about breastfeeding is not what this corpus is for.

One is left alone and reported. PT000572's red-flag headache screen begins at eight and his
episode falls at 7.58 years, eight days under the five per cent slack the checker already allows.
The record is right and the boundary is round; nothing here is worth bending a date for.

A re-pointed segment carries its partners with it: the severity is clamped into what the new
condition presents with, the category is filed under the new condition's own, the acuity follows
the presentation, the outcome, triage category and complexity are re-derived from those, and the
details are rebuilt from the segment as it now stands.

Usage:
    python src/sampling/let_a_segment_fit_the_patient_it_belongs_to.py [--dry-run]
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

from data.condition_profiles import profile_for
from data.corpus_files import write
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome
from sampling.integrity_corrections import clamp_severity
from sampling.integrity_rules import (build_patient_context, canonical_category, expected_acuity,
                                      severity_bounds)
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier, derive_triage_category

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json", "emr.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}

NOT_APPLICABLE_SEVERITY = "N/A"
# How much of a segment's details a rebuild has to keep for the rebuild to be worth having.
# PT000741's details are two and a half thousand characters of the visit as it happened and of the
# persona's own guardrails, and they never name the condition at all: rebuilding them from a
# record whose encounter carries no summary replaced all of it with "that visit isn't tied to one
# single logged record here".
AS_MUCH_OF_THE_DETAILS_AS_A_REBUILD_MUST_KEEP = 0.6

# A background diagnosis the patient's own record asserts and their background list omits.
AS_THE_BACKGROUND_IS_RECORDED: Dict[str, Tuple[str, ...]] = {
    "PT001095": ("Type 2 Diabetes Mellitus",),
}

# The condition a segment should be pointed at, and the severity to read it at where the one it
# carries would turn a walkthrough of a resolved admission into an urgent referral. The patient,
# the session, the segment, the condition and that severity, or "" to keep the one it has.
AS_THE_SEGMENT_IS_POINTED: Dict[str, Tuple[Tuple[str, str, str, str], ...]] = {
    "PT000019": (("S-001", "SEG-03",
                  "Belief that antibiotics cure viral illnesses (colds/flu)", ""),),
    "PT000320": (("S-001", "SEG-01",
                  "Oral rehydration therapy (ORT) and zinc supplementation technique for "
                  "diarrhea", ""),),
    "PT000342": (("S-013", "SEG-03", "Obesity and weight management", ""),
                 ("S-018", "SEG-02",
                  "Weight management and activity plan (supporting vascular/leg health)", "")),
    "PT000741": (("S-001", "SEG-02", "Urinary tract infection", ""),),
    "PT000750": (("S-001", "SEG-01", "Medication side-effect reporting", "Moderate"),),
    "PT000756": (("S-001", "SEG-01", "Medication side-effect reporting", "Moderate"),),
    "PT000776": (("S-001", "SEG-01", "Chronic non-healing wound", ""),),
    "PT000824": (("S-001", "SEG-01", "Chronic non-healing wound", ""),
                 ("S-001", "SEG-02", "Chronic non-healing wound", "")),
    "PT001000": (("S-001", "SEG-01", "Chronic non-healing wound", ""),),
    "EV000032": (("S-005", "SEG-01", "Routine deworming schedule for children", ""),),
    "EV000096": (("S-001", "SEG-03", "Pediatric drug dosing query", ""),),
    "EV000289": (("S-001", "SEG-01",
                  "Assessing whether a symptom warrants a night-time emergency visit", ""),),
}


def the_condition_pointed_at(mrn: str, session_id: str, segment_id: str) -> Tuple[str, str]:
    """The condition this pass points one segment at, where it points one.

    Args:
        mrn: The patient's number.
        session_id: The session the segment belongs to.
        segment_id: The segment.

    Returns:
        The condition's name and the severity to read it at, or `("", "")` where this segment is
        not re-pointed.
    """
    for at_session, at_segment, name, severity in AS_THE_SEGMENT_IS_POINTED.get(mrn, ()):
        if (at_session, at_segment) == (session_id, segment_id):
            return name, severity
    return "", ""


def the_partners_settled(segment: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """One re-pointed segment with everything that follows from its condition brought with it.

    The severity is clamped into what the new condition presents with, the category is filed under
    the new condition's own, the acuity follows the presentation, and the outcome, the triage
    category and the complexity are derived from those rather than carried over.

    Args:
        segment: The segment, already carrying its new condition name, corrected in place.
        context: The patient's rules context.

    Returns:
        The segment.
    """
    name = segment["specific_condition_name"]
    profile = profile_for(name)
    segment["category"] = canonical_category(name, profile, segment["category"])
    if segment["severity"] != NOT_APPLICABLE_SEVERITY:
        low, high = severity_bounds(segment, profile)
        segment["severity"] = clamp_severity(segment["severity"], low, high)
    segment["acuity"] = expected_acuity(segment, profile, context)
    outcome = derive_expected_outcome(segment)
    segment["expected_outcome"] = outcome.value
    segment["triage_category"] = derive_triage_category(outcome).value
    segment["complexity"] = derive_complexity_tier(
        AcuityLevel(segment["acuity"]),
        ComorbidityBurden(context.patient["baseline_comorbidity_burden"])).value
    return segment


def _the_details_settled(segment: Dict[str, Any], was: str,
                         built_from: Tuple[Any, Any, Any, Any]) -> Counter:
    """A re-pointed segment's details rebuilt, where they named the condition that has gone.

    Details that never named the condition are grounded in the record rather than in the name, and
    a rebuild of those can only lose what it cannot see: an encounter with no stored summary comes
    back as "that visit isn't tied to one single logged record here".

    Args:
        segment: The segment, already carrying its new condition, corrected in place.
        was: The condition the segment used to name.
        built_from: The patient, the session, their encounters by index and sessions by id.

    Returns:
        What was corrected.
    """
    details = str(segment.get("details") or "")
    tally: Counter = Counter()
    if was.lower() not in details.lower():
        return tally
    patient, session, by_index, sessions_by_id = built_from
    rebuilt = build_segment_details(segment, patient, session, by_index, sessions_by_id)
    if len(rebuilt) >= len(details) * AS_MUCH_OF_THE_DETAILS_AS_A_REBUILD_MUST_KEEP:
        segment["details"] = rebuilt
        tally["details rebuilt around the condition they name"] += 1
        return tally
    # Rebuilding would cost more than it buys, and leaving them would leave the old condition
    # named in them, so the name alone is changed where it stands.
    segment["details"] = re.sub(re.escape(was), segment["specific_condition_name"], details,
                                flags=re.IGNORECASE)
    tally["the condition renamed where the details stand"] += 1
    return tally


def _the_conditions_pointed(record: Tuple[str, Dict[str, Any]], context: Any,
                            tally: Counter) -> List[Tuple[Dict[str, Any], Dict[str, Any], str]]:
    """Every segment of one record pointed at the condition written down for it, in place.

    The names are all changed before any details are written, because the details of one segment
    list the topics of its siblings: rebuilding as we go quotes a name that is about to change.

    Args:
        record: The patient's number and their session-seed record, corrected in place.
        context: Their rules context.
        tally: What was corrected.

    Returns:
        Each re-pointed segment, the session it belongs to, and the condition it used to name.
    """
    mrn, seeds = record
    repointed: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
    for session in seeds.get("sessions") or ():
        for segment in session.get("segments") or ():
            name, severity = the_condition_pointed_at(mrn, session["session_id"],
                                                      segment["segment_id"])
            if not name or segment["specific_condition_name"] == name:
                continue
            was = segment["specific_condition_name"]
            segment["specific_condition_name"] = name
            if severity:
                segment["severity"] = severity
            the_partners_settled(segment, context)
            tally["a segment pointed at a condition its patient cannot have"] += 1
            repointed.append((segment, session, was))
    return repointed


def the_record_settled(record: Tuple[str, Dict[str, Any]], people: Dict[str, Any],
                       emr: Dict[str, Any]) -> Counter:
    """One patient's background and segments pointed at what their record supports, in place.

    Args:
        record: The patient's number and their session-seed record, corrected in place.
        people: Every patient record in the cohort, corrected in place.
        emr: Every EMR record in the cohort.

    Returns:
        What was corrected.
    """
    mrn, seeds = record
    patient = people.get(mrn)
    tally: Counter = Counter()
    if patient is None:
        return tally
    for diagnosis in AS_THE_BACKGROUND_IS_RECORDED.get(mrn, ()):
        if diagnosis not in patient["medical_conditions"]:
            patient["medical_conditions"].append(diagnosis)
            tally["a background diagnosis the record asserts and the list omits"] += 1
    context = build_patient_context(patient, emr.get(mrn) or [])
    sessions_by_id = {session["session_id"]: session for session in seeds.get("sessions") or ()}
    by_index = {event["metadata"]["event_index"]: event for event in emr.get(mrn) or ()}
    repointed = _the_conditions_pointed(record, context, tally)
    for segment, session, was in repointed:
        tally.update(_the_details_settled(segment, was,
                                          (patient, session, by_index, sessions_by_id)))
    return tally


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, seed_file, emr_file = COHORT_FILES[cohort]
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    people = {patient["mrn_no"]: patient for patient in roster}
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for record in seeds.items():
        tally.update(the_record_settled(record, people, emr))
    if sum(tally.values()) and not dry_run:
        write(DATA_DIR / seed_file, seeds)
        write(DATA_DIR / patient_file, roster)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
