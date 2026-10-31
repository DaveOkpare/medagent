"""Let a meningitis be the one its own notes describe.

Seventeen visits diagnose "Sporadic meningococcal meningitis" -- one of them a recurrent sporadic
case, two a recurrent one with the serogroup named -- and all seventeen are wrapped in an epidemic.
Their `linked_condition` is "Cerebrospinal meningitis cluster" or "Meningococcal meningitis
(meningitis-belt epidemic)", and their planned summary reads, word for word in every one of them:
"during the dry-season meningitis epidemic ... Diagnosed with Epidemic meningococcal meningitis;
WHO epidemic protocol: ceftriaxone 100 mg/kg IM or IV for 5 days ... reactive vaccination campaign
supported." Sporadic means the case stands alone. The two readings cannot both be the record.

The notes settle it, and they say sporadic. Eleven of the seventeen are cited by a session segment
named "Sporadic (non-epidemic) meningitis", a catalog condition this corpus uses forty-six times.
Every diagnosis says sporadic. One assessment says it in as many words -- "severe presentation as a
single case with no cluster around it" -- while its own summary calls it an epidemic and its own
segment calls it a meningitis-belt one. And the epidemic package is generated from the
`linked_condition`, so a single wrong catalog pointer wrote all of it while the note and the
diagnosis beneath were written sporadic.

So the pointer moves, and everything derived from it follows.

The summary is restated from the visit rather than from the template: the diagnosis it actually
carries, and the ceftriaxone it actually ordered -- two grams intramuscularly once daily for five
days in sixteen of them, and three hundred and fifty milligrams in the six-week-old, which is
eighty-three milligrams per kilogram of his four point two. The hundred milligrams per kilogram the
template quoted is a paediatric rule, and it was being quoted at ninety-two kilograms.

Nineteen sentences in the notes put the case in a cluster or call for a campaign: neighbours with
similar symptoms, a serogroup "consistent with the recent cluster in the district", a reactive
vaccination campaign to support. A single case has no cluster around it and no campaign answers it,
so each says what a sporadic case has: nobody else unwell, no linked case found, and
chemoprophylaxis for the close contacts -- which is what sporadic meningococcal disease actually
calls for, and which two of these plans already order rifampicin for.

Four segments name the epidemic themselves and take the sporadic condition with its category. That
leaves the two epidemic catalog entries three and two other instances elsewhere in the corpus, so
neither loses its place in the benchmark.

Left alone: the dry season. One assessment places its sporadic case "in a high-risk dry-season
setting", which is the meningitis belt's own seasonality and true whether or not an epidemic is
running. And a health-belief segment about whether an epidemic is divine punishment, which is a
question anybody may hold.

Usage:
    python src/sampling/let_a_meningitis_be_the_one_its_notes_describe.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.conversation import derive_expected_outcome
from sampling.let_the_brief_say_what_the_segment_holds import (
    THE_DESTINATION_OPENS,
    the_clause_after,
)
from sampling.add_segment_details import _destination_note
from sampling.let_a_dose_answer_the_rule_its_own_note_quotes import where_the_reading_sits
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    derive_complexity_tier,
    derive_triage_category,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "patient_eval.json", "session_seeds_eval.json")}
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"
WHERE_THE_DIAGNOSES_ARE_LISTED = "diagnosis_highlights"
# The catalog condition the segments already use, and the one the visits take.
SPORADIC = "Sporadic (non-epidemic) meningitis"
WHERE_A_SPORADIC_CASE_IS_DISCUSSED = "Neurological Health (Headache, Seizures, Stroke & Neuropathy)"
A_MENINGITIS = "meningococcal meningitis"
MILLIGRAMS_PER_GRAM = 1000.0
# What the generated summary says, and what the visit itself says instead.
THE_EPIDEMIC_SEASON = ", during the dry-season meningitis epidemic."
AS_THE_VISIT_HAPPENED = "."
THE_EPIDEMIC_DIAGNOSIS = "Diagnosed with Epidemic meningococcal meningitis;"
THE_EPIDEMIC_PROTOCOL = (
    "WHO epidemic protocol: ceftriaxone 100 mg/kg IM or IV for 5 days, fluids and antipyretics, "
    "CSF sent for serogrouping, reactive vaccination campaign supported.")
AS_THE_CASE_IS_TREATED = (
    "ceftriaxone {dose} intramuscularly once daily for 5 days, fluids and antipyretics, "
    "CSF sent for serogrouping, chemoprophylaxis offered to close contacts.")

# Every reading below is written with plain spaces and read against a note flattened the same
# way, because this corpus writes a narrow no-break space between a figure and its unit and an
# ordinary one elsewhere in the same sentence.
# The visits whose meningitis is sporadic, as (record number, event index).
A_VISIT_READ_AS_SPORADIC: Tuple[Tuple[str, int], ...] = (
    ("PT000005", 23), ("PT000164", 2), ("PT000221", 26), ("PT000249", 16), ("PT000288", 14),
    ("PT000490", 23), ("PT000631", 1), ("PT000635", 1), ("PT000636", 1), ("PT000790", 1),
    ("PT001090", 1), ("PT001101", 1), ("PT001393", 1),
    ("EV000087", 2), ("EV000137", 5), ("EV000240", 5), ("EV000373", 1),
)


class AsTheNoteReads(NamedTuple):
    """One sentence putting a single case in a cluster, and what a single case has instead."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_NOTE_READS: Tuple[AsTheNoteReads, ...] = (
    # A campaign answers an outbreak; chemoprophylaxis answers a case.
    AsTheNoteReads("PT000005", 23, "reason",
                   "CSF sent for serogrouping, reactive vaccination campaign supported.",
                   "CSF sent for serogrouping, chemoprophylaxis offered to close contacts."),
    AsTheNoteReads("EV000137", 5, "reason",
                   "CSF sent for serogrouping, reactive vaccination campaign supported.",
                   "CSF sent for serogrouping, chemoprophylaxis offered to close contacts."),
    AsTheNoteReads("PT000635", 1, "plan",
                   "Notify district health authorities; support reactive vaccination campaign "
                   "for close contacts.",
                   "Notify district health authorities; arrange chemoprophylaxis for close "
                   "contacts."),
    AsTheNoteReads("EV000373", 1, "plan",
                   "Notify district health office for reactive meningococcal vaccination "
                   "campaign; advise close contacts",
                   "Notify district health office; advise close contacts"),
    # Its plan already orders the rifampicin, which is the right answer to a single case.
    AsTheNoteReads("PT000249", 16, "plan",
                   "(rifampicin 600 mg PO daily for 2 days) and advise participation in the "
                   "district’s reactive vaccination campaign targeting serogroup W135.",
                   "(rifampicin 600 mg PO daily for 2 days)."),
    # The neighbours. A sporadic case is one nobody around the patient shares.
    AsTheNoteReads("PT000221", 26, "subjective",
                   "and that several children in the village have had similar symptoms during a "
                   "recent cluster of meningitis cases.",
                   "and that no other children in the village have had similar symptoms."),
    AsTheNoteReads("PT000249", 16, "subjective",
                   "He lives in a village currently experiencing a recent cluster of meningitis "
                   "cases; several neighbours have been diagnosed with meningococcal disease.",
                   "Nobody else in his village has been unwell with similar symptoms."),
    AsTheNoteReads("PT000288", 14, "subjective",
                   "no other family members in the village have reported similar symptoms, "
                   "although the region is currently experiencing a recent cluster of meningitis "
                   "cases.",
                   "no other family members in the village have reported similar symptoms."),
    AsTheNoteReads("PT000164", 2, "subjective",
                   "He notes that several neighbours in his village have developed similar "
                   "symptoms during a recent cluster of meningitis cases.",
                   "He notes that nobody else in his village has developed similar symptoms."),
    AsTheNoteReads("PT000631", 1, "subjective",
                   "She notes the illness started during the recent cluster of meningitis cases "
                   "affecting several members of her village.",
                   "She notes that nobody else in her village has been unwell."),
    AsTheNoteReads("PT000635", 1, "subjective",
                   "The presentation occurred during the recent cluster of meningitis cases; "
                   "several neighbours have similar symptoms.",
                   "Nobody else in the household or the village has similar symptoms."),
    AsTheNoteReads("PT000790", 1, "subjective",
                   "when he was sick during the recent cluster of meningitis cases.",
                   "he was unwell this way."),
    AsTheNoteReads("PT001090", 1, "subjective",
                   "and vomiting over the last day during the recent cluster of meningitis cases.",
                   "and vomiting over the last day."),
    AsTheNoteReads("PT001393", 1, "subjective",
                   "and other members of their village have been experiencing similar symptoms "
                   "during a recent cluster of meningitis cases.",
                   "and no other members of their village have been unwell."),
    AsTheNoteReads("EV000087", 2, "subjective",
                   "The symptoms began during a recent cluster of meningitis cases; no head "
                   "injury is recalled and other children in the village have similar "
                   "presentations.",
                   "No head injury is recalled and no other children in the village have similar "
                   "presentations."),
    AsTheNoteReads("EV000373", 1, "subjective",
                   "The presentation occurred during the recent cluster of meningitis cases, and "
                   "several neighbours have similar symptoms.",
                   "Nobody else in the household or the village has similar symptoms."),
    # A serogroup is identified by the laboratory; what it is consistent with is a claim.
    AsTheNoteReads("PT000249", 16, "assessment",
                   "serogroup W135, consistent with the recent cluster in the district.",
                   "serogroup W135, with no linked case identified in the district."),
    AsTheNoteReads("PT001090", 1, "assessment",
                   "serogroup W135 detected, consistent with cluster of cases in the district.",
                   "serogroup W135 detected, with no linked case identified in the district."),
)

# The indication a laboratory panel was sent under. Eighteen of these put the case in an
# outbreak -- "in the context of a community epidemic", "per WHO epidemic meningitis protocol",
# "during dry-season outbreak". A serogroup is still identified for surveillance and for the
# contacts, because meningococcal disease is notifiable whether or not an epidemic is running;
# what goes is the outbreak, and a vaccination strategy with it, since a single case is
# answered by prophylaxis for its contacts rather than by a campaign.
AS_THE_INDICATION_READS: Tuple[AsTheNoteReads, ...] = (
    AsTheNoteReads('PT000164', 2, "indication",
                   'Sent due to suspected meningococcal meningitis in the context of a community epidemic.',
                   'Sent due to suspected meningococcal meningitis.'),
    AsTheNoteReads('PT000164', 2, "indication",
                   'Serogroup identification to guide public health response during meningitis epidemic.',
                   'Serogroup identification to guide the public health response.'),
    AsTheNoteReads('PT000221', 26, "indication",
                   'Evaluation of suspected epidemic meningococcal meningitis',
                   'Evaluation of suspected meningococcal meningitis'),
    AsTheNoteReads('PT000221', 26, "indication",
                   'Serogroup identification for epidemic meningococcal meningitis',
                   'Serogroup identification for meningococcal meningitis'),
    AsTheNoteReads('PT000249', 16, "indication",
                   'therapy in the setting of epidemic meningococcal disease.',
                   'therapy in suspected meningococcal disease.'),
    AsTheNoteReads('PT000249', 16, "indication",
                   'Serogroup identification to inform outbreak control measures and targeted prophylaxis.',
                   'Serogroup identification to inform contact tracing and targeted prophylaxis.'),
    AsTheNoteReads('PT000288', 14, "indication",
                   'inflammatory markers as part of the epidemic meningitis work‑up.',
                   'inflammatory markers as part of the meningitis work‑up.'),
    AsTheNoteReads('PT000288', 14, "indication",
                   'Serogroup identification to guide public‑health response and vaccination strategy.',
                   'Serogroup identification to guide public‑health response and contact prophylaxis.'),
    AsTheNoteReads('PT000631', 1, "indication",
                   'Investigate suspected epidemic meningococcal meningitis in a patient presenting with fever, neck stiffness and altered mental status during a regional meningitis outbreak.',
                   'Investigate suspected meningococcal meningitis in a patient presenting with fever, neck stiffness and altered mental status.'),
    AsTheNoteReads('PT000631', 1, "indication",
                   'Serogroup identification to guide public‑health response and confirm epidemic strain.',
                   'Serogroup identification to guide public‑health response and confirm the strain.'),
    AsTheNoteReads('PT000635', 1, "indication",
                   'Suspected epidemic meningococcal meningitis during dry‑season outbreak',
                   'Suspected meningococcal meningitis'),
    AsTheNoteReads('PT000635', 1, "indication",
                   'Serogroup identification for epidemic meningococcal meningitis',
                   'Serogroup identification for meningococcal meningitis'),
    AsTheNoteReads('PT000790', 1, "indication",
                   'Sent to confirm meningitis aetiology during the dry‑season epidemic and to assess',
                   'Sent to confirm meningitis aetiology and to assess'),
    AsTheNoteReads('PT000790', 1, "indication",
                   'public health response and vaccination strategy.',
                   'public health response and contact prophylaxis.'),
    AsTheNoteReads('PT001090', 1, "indication",
                   'assess CSF parameters per WHO epidemic meningitis protocol.',
                   'assess CSF parameters.'),
    AsTheNoteReads('PT001090', 1, "indication",
                   'Neisseria meningitidis for epidemic surveillance and targeted vaccination.',
                   'Neisseria meningitidis for surveillance and contact prophylaxis.'),
    AsTheNoteReads('EV000087', 2, "indication",
                   'aetiology and severity in the context of an epidemic meningococcal outbreak.',
                   'aetiology and severity.'),
    AsTheNoteReads('EV000087', 2, "indication",
                   'Serogroup identification for targeted public‑health response during the epidemic.',
                   'Serogroup identification for the targeted public‑health response.'),
    AsTheNoteReads('EV000373', 1, "indication",
                   'Suspected epidemic meningococcal meningitis based on acute fever, neck stiffness and epidemiological context.',
                   'Suspected meningococcal meningitis based on acute fever and neck stiffness.'),
    AsTheNoteReads('EV000373', 1, "indication",
                   'Serogroup identification for epidemic control and targeted public‑health response.',
                   'Serogroup identification for contact tracing and the public‑health response.'),
)

# The six-week-old's summary describes an adult's complaint. His own note gives his.
A_SUMMARY_REWORDED: Dict[Tuple[str, int], Tuple[str, str]] = {
    ("EV000087", 2): ("fever, severe headache, stiff neck and vomiting",
                      "fever, irritability, poor feeding, dislike of being handled and vomiting"),
}


class ASegmentReadAsSporadic(NamedTuple):
    """One segment naming the epidemic its own visit's notes do not describe."""

    mrn: str
    session: str
    segment: str
    was: str


A_SEGMENT_READ_AS_SPORADIC: Tuple[ASegmentReadAsSporadic, ...] = (
    ASegmentReadAsSporadic("PT000221", "S-040", "SEG-01",
                           "Meningococcal meningitis (meningitis-belt epidemic)"),
    ASegmentReadAsSporadic("PT000790", "S-001", "SEG-01",
                           "Meningococcal meningitis (meningitis-belt epidemic)"),
    ASegmentReadAsSporadic("EV000137", "S-002", "SEG-01",
                           "Meningococcal meningitis (meningitis-belt epidemic)"),
    ASegmentReadAsSporadic("EV000240", "S-005", "SEG-01", "Cerebrospinal meningitis cluster"),
)


def the_visit_at(chart: List[Dict[str, Any]], index: int) -> Optional[Dict[str, Any]]:
    """The encounter carrying one event index."""
    for visit in chart:
        if (visit.get("metadata") or {}).get("event_index") == index:
            return visit
    return None


def the_entry_at(record: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """The timeline entry carrying one event index."""
    for entry in record.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return entry
    return None


def the_meningitis_diagnosed(visit: Dict[str, Any]) -> Optional[str]:
    """The name this visit's own meningitis diagnosis carries.

    Args:
        visit: The encounter.

    Returns:
        The diagnosis name, or `None` where the visit codes no meningitis.
    """
    for diagnosis in (visit.get("metadata") or {}).get("diagnoses") or ():
        if A_MENINGITIS in str(diagnosis.get("name") or "").lower():
            return str(diagnosis["name"])
    return None


def the_dose_as_written(order: Dict[str, Any]) -> str:
    """One ceftriaxone order written the way a summary states it.

    A dose under a gram is written in milligrams, which is how the corpus writes a child's.

    Args:
        order: The prescription.

    Returns:
        The dose and its unit.
    """
    dose, unit = float(order.get("dosage") or 0.0), str(order.get("dosage_unit") or "")
    if unit == "g" and dose < 1:
        return f"{dose * MILLIGRAMS_PER_GRAM:g} mg"
    return f"{dose:g} {unit}"


def the_ceftriaxone_in(visit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The visit's ceftriaxone order."""
    for order in visit.get("medications") or ():
        if "ceftriax" in str(order.get("drug_name") or "").lower():
            return order
    return None


def the_summary_read_as_sporadic(entry: Dict[str, Any], visit: Dict[str, Any],
                                 named: Tuple[str, int]) -> bool:
    """Restate one planned summary from the visit it sums up.

    Args:
        entry: The timeline entry, changed in place.
        visit: The encounter it sums up.
        named: The record number and event index, for the reworded summaries.

    Returns:
        `True` where the summary moved.

    Raises:
        ValueError: Where the diagnosis or the order the summary restates is missing.
    """
    summary = entry.get(WHERE_THE_PLAN_SUMS_IT_UP) or ""
    diagnosis, order = the_meningitis_diagnosed(visit), the_ceftriaxone_in(visit)
    if diagnosis is None or order is None:
        msg = f"{named[0]} E{named[1]} holds no meningitis diagnosis or no ceftriaxone"
        raise ValueError(msg)
    settled = summary.replace(THE_EPIDEMIC_SEASON, AS_THE_VISIT_HAPPENED)
    settled = settled.replace(THE_EPIDEMIC_DIAGNOSIS, f"Diagnosed with {diagnosis};")
    settled = settled.replace(
        THE_EPIDEMIC_PROTOCOL, AS_THE_CASE_IS_TREATED.format(dose=the_dose_as_written(order)))
    was, instead = A_SUMMARY_REWORDED.get(named, ("", ""))
    if was:
        settled = settled.replace(was, instead)
    if settled == summary:
        return False
    entry[WHERE_THE_PLAN_SUMS_IT_UP] = settled
    return True


def the_highlight_read_as_sporadic(entry: Dict[str, Any], visit: Dict[str, Any]) -> int:
    """Name the diagnosis the visit carries in the timeline's diagnosis highlights.

    Args:
        entry: The timeline entry, changed in place.
        visit: The encounter.

    Returns:
        How many highlights moved.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_THE_DIAGNOSES_ARE_LISTED)
    diagnosis = the_meningitis_diagnosed(visit)
    if not isinstance(highlights, list) or diagnosis is None:
        return 0
    moved = 0
    for place, line in enumerate(highlights):
        if A_MENINGITIS in str(line).lower() and line != diagnosis:
            highlights[place] = diagnosis
            moved += 1
    return moved


def the_note_read_as_sporadic(visit: Dict[str, Any], row: AsTheNoteReads) -> bool:
    """Write one sentence as a single case rather than one of a cluster.

    Args:
        visit: The encounter holding the sentence.
        row: The sentence and the two readings of it.

    Returns:
        `True` where it moved.

    Raises:
        ValueError: Where the note holds neither reading.
    """
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict) or row.field not in note:
        return False
    passage = note[row.field]
    if where_the_reading_sits(passage, row.instead) >= 0:
        return False
    at = where_the_reading_sits(passage, row.was)
    if at < 0:
        msg = f"{row.mrn} E{row.at} [{row.field}] does not read {row.was!r}"
        raise ValueError(msg)
    note[row.field] = passage[:at] + row.instead + passage[at + len(row.was):]
    return True


def the_segment_read_as_sporadic(sitting: Dict[str, Any], row: ASegmentReadAsSporadic,
                                 burden: str) -> Dict[str, int]:
    """Give one segment the condition its visit's notes describe, and what derives from it.

    Args:
        sitting: The session holding the segment.
        row: The segment and the condition it held.
        burden: The patient's baseline comorbidity burden, which the tier reads.

    Returns:
        What moved.
    """
    moved: Dict[str, int] = {}
    for segment in sitting.get("segments") or ():
        details = segment.get("details") or ""
        if row.was in details:
            segment["details"] = details.replace(row.was, SPORADIC)
            moved["a brief naming it"] = moved.get("a brief naming it", 0) + 1
        if segment.get("segment_id") != row.segment:
            continue
        if (segment.get("specific_condition_name") != SPORADIC
                or segment.get("category") != WHERE_A_SPORADIC_CASE_IS_DISCUSSED):
            segment["specific_condition_name"] = SPORADIC
            segment["category"] = WHERE_A_SPORADIC_CASE_IS_DISCUSSED
            moved["a segment naming the epidemic its notes do not"] = 1
        outcome = derive_expected_outcome(segment)
        wanted = {"expected_outcome": outcome.value,
                  "triage_category": derive_triage_category(outcome).value,
                  "complexity": derive_complexity_tier(
                      AcuityLevel(segment["acuity"]), ComorbidityBurden(burden)).value}
        if any(segment.get(field) != value for field, value in wanted.items()):
            segment.update(wanted)
            moved["a derived field brought with it"] = 1
        held = segment.get("details") or ""
        if THE_DESTINATION_OPENS in held:
            opens = held.index(THE_DESTINATION_OPENS)
            closes = the_clause_after(held, opens)
            if held[opens:closes] != _destination_note(segment):
                segment["details"] = held[:opens] + _destination_note(segment) + held[closes:]
                moved["a destination clause rebuilt"] = 1
    return moved


def the_indication_read_as_sporadic(visit: dict, row: AsTheNoteReads) -> bool:
    """Write the indication one laboratory panel was sent under as a single case's.

    Args:
        visit: The encounter holding the panel.
        row: The indication and the two readings of it.

    Returns:
        `True` where it moved.

    Raises:
        ValueError: Where no panel of the visit holds either reading.
    """
    held = False
    for panel in visit.get("lab_results") or ():
        indication = str(panel.get("indication") or "")
        if where_the_reading_sits(indication, row.instead) >= 0:
            held = True
            continue
        at = where_the_reading_sits(indication, row.was)
        if at < 0:
            continue
        panel["indication"] = (indication[:at] + row.instead
                               + indication[at + len(row.was):])
        return True
    if held:
        return False
    msg = f"{row.mrn} E{row.at} has no panel reading {row.was!r}"
    raise ValueError(msg)


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Read every sporadic meningitis as the sporadic case its notes describe.

    Args:
        cohort: "main" or "eval".
        dry_run: Where true, nothing is written.

    Returns:
        What moved.
    """
    chart_file, record_file, seed_file = COHORT_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text())
    records = {one["mrn_no"]: one for one in json.loads((DATA_DIR / record_file).read_text())}
    seeds = json.loads((DATA_DIR / seed_file).read_text())
    counted: Dict[str, int] = {}

    def count(name: str, by: int = 1) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for mrn, at in A_VISIT_READ_AS_SPORADIC:
        visit = the_visit_at(charts.get(mrn) or [], at)
        if visit is None:
            continue
        if (visit["metadata"].get("linked_condition")) != SPORADIC:
            visit["metadata"]["linked_condition"] = SPORADIC
            count("a visit pointed at the condition its notes describe")
        entry = the_entry_at(records.get(mrn, {}), at)
        if entry is None:
            continue
        # The timeline entry carries its own copy of the pointer, and the summary is generated
        # from that copy rather than from the visit's.
        if entry.get("linked_condition") != SPORADIC:
            entry["linked_condition"] = SPORADIC
            count("a planned event pointed at it too")
        if the_summary_read_as_sporadic(entry, visit, (mrn, at)):
            count("a summary restated from the visit")
        count("a highlight naming the diagnosis", the_highlight_read_as_sporadic(entry, visit))
    for row in AS_THE_NOTE_READS:
        visit = the_visit_at(charts.get(row.mrn) or [], row.at)
        if visit is not None and the_note_read_as_sporadic(visit, row):
            count("a sentence put back to a single case")
    for row in AS_THE_INDICATION_READS:
        visit = the_visit_at(charts.get(row.mrn) or [], row.at)
        if visit is not None and the_indication_read_as_sporadic(visit, row):
            count("an indication sent for a single case")
    for row in A_SEGMENT_READ_AS_SPORADIC:
        if row.mrn not in seeds:
            continue
        for sitting in seeds[row.mrn].get("sessions") or ():
            if sitting.get("session_id") != row.session:
                continue
            burden = records[row.mrn]["baseline_comorbidity_burden"]
            for name, by in the_segment_read_as_sporadic(sitting, row, burden).items():
                count(name, by)
    if counted and not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / record_file, list(records.values()))
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Settle both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
