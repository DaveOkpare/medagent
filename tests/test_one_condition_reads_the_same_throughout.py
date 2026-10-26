"""One condition is recorded one way in one record.

Covers the faults `let_one_condition_read_the_same_throughout` corrects: a chronic kidney stage
named beside a filtration rate from another band, and a recurrent stroke whose note describes the
vessel its own imaging rules out.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_one_condition_read_the_same_throughout import (
    A_PRE_CIRRHOTIC_STAGE, AS_THE_HIGHLIGHTS_READ, AS_THE_LIVER_IS_STAGED, AS_THE_NOTE_READS,
    AS_THE_SUMMARY_READS, THE_BANDS, THE_FIELDS_THAT_NAME_THE_ADMISSION, correct, the_band_of,
    the_disagreements_in)

THE_CHARTS = {}
for _name in ("emr", "emr_eval"):
    THE_CHARTS.update(json.loads((DATA_DIR / f"{_name}.json").read_text(encoding="utf-8")))
THE_ROSTERS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("patients", "patient_eval")}


def test_the_bands_cover_every_rate_without_a_gap():
    """A rate falling between two bands would be read as no stage at all."""
    for (_, _, past), (_, lowest, _) in zip(THE_BANDS, THE_BANDS[1:]):
        assert past == lowest
    assert the_band_of(0) == "5" and the_band_of(14.9) == "5"
    assert the_band_of(15) == "4" and the_band_of(45) == "3a"
    assert the_band_of(89.9) == "2" and the_band_of(90) == "1"


def test_an_acute_injury_is_not_read_as_a_chronic_stage():
    """An acute injury is staged one to three on a scale of its own."""
    assert the_disagreements_in("Acute Kidney Injury, stage 3 with an eGFR of 19") == []


def test_a_stage_three_is_one_band_however_it_is_spelled():
    """The corpus writes stage 3, 3a and 3b, and a rate of 35 sits in all three readings."""
    for held in ("stage 3", "stage 3a", "stage 3b"):
        assert the_disagreements_in(f"CKD {held} with an eGFR of 35") == []


def test_a_disagreement_is_reported_with_both_readings():
    """The report names the stage held and the band the rate falls in."""
    assert the_disagreements_in("Chronic kidney disease stage 5 stable (eGFR ~70)") == [("5", "2")]


def test_no_note_names_a_chronic_stage_against_its_own_rate():
    """Nine sentences did, and two more disagreed across an encounter rather than in a sentence."""
    for mrn, encounters in THE_CHARTS.items():
        for encounter in encounters:
            for field, text in ((encounter.get("note") or {}).get("note") or {}).items():
                if not isinstance(text, str):
                    continue
                found = the_disagreements_in(text)
                assert not found, f"{mrn} E{encounter['metadata']['event_index']} {field}: {found}"


def test_the_recurrent_stroke_names_the_vessel_its_film_found():
    """The second visit's note was the first visit's, in the territory its own film excludes."""
    second = [e for e in THE_CHARTS["PT000962"] if e["metadata"]["event_index"] == 2][0]
    body = second["note"]["note"]
    assert "posterior cerebral artery" in body["assessment"]
    assert "MCA" not in body["assessment"]
    assert "homonymous hemianopia" in body["objective"]
    assert "global aphasia" not in body["objective"]


def test_the_recurrent_stroke_weighs_what_its_chart_weighs_it():
    """The timeline entry gave her 69.1 kg where both visits weigh her at 62.8."""
    patient = next(p for p in THE_ROSTERS["patients"] if p["mrn_no"] == "PT000962")
    entry = next(t for t in patient["expected_event_timeline"] if t["event_index"] == 2)
    weighed = {e["vitals"]["weight_kg"] for e in THE_CHARTS["PT000962"]}
    for figure in re.findall(r"weight (\d+\.\d) kg", entry["encounter_summary"]):
        assert float(figure) in weighed


def test_the_timeline_entry_names_its_own_visit_findings():
    """A highlight list copied from the first visit names a diagnosis the second one is not."""
    patient = next(p for p in THE_ROSTERS["patients"] if p["mrn_no"] == "PT000962")
    entry = next(t for t in patient["expected_event_timeline"] if t["event_index"] == 2)
    named = next(e for e in THE_CHARTS["PT000962"]
                 if e["metadata"]["event_index"] == 2)["metadata"]["diagnoses"]
    assert entry["key_highlights"]["diagnosis_highlights"] == [d["name"] for d in named]
    assert "posterior cerebral" in entry["key_highlights"]["imaging_highlights"][0]
    assert "posterior cerebral" in entry["encounter_summary"]


def test_the_pass_has_settled():
    """Every row's passage is written, so a re-run must find nothing to do."""
    for cohort in ("main", "eval"):
        assert sum(correct(cohort, dry_run=True).values()) == 0, cohort


def test_no_row_is_written_for_a_record_it_cannot_reach():
    """A row naming a visit the chart does not hold would never be applied and never be noticed."""
    for table in (AS_THE_NOTE_READS, AS_THE_SUMMARY_READS, AS_THE_HIGHLIGHTS_READ):
        for mrn, rows in table.items():
            held = {e["metadata"]["event_index"] for e in THE_CHARTS[mrn]}
            for row in rows:
                assert row[0] in held, f"{mrn} has no visit {row[0]}"


def test_no_admission_stages_a_cirrhotic_liver_as_pre_cirrhotic():
    """Cirrhosis is where fibrosis ends, so one admission cannot be filed as both."""
    for mrn, encounters in THE_CHARTS.items():
        for encounter in encounters:
            named = " ".join(d["name"] for d in encounter["metadata"].get("diagnoses") or ())
            if "cirrhosis" not in named.lower():
                continue
            assert A_PRE_CIRRHOTIC_STAGE not in named.lower(), \
                f"{mrn} E{encounter['metadata']['event_index']}: {named}"


def test_a_fibrosis_visit_before_the_cirrhosis_is_left_alone():
    """Fibrosis progressing to cirrhosis is the natural history of the disease, not a fault.

    Two of the restaged patients also hold an earlier fibrosis admission, from before the cirrhosis
    was first recorded, so the roster names visits rather than patients.
    """
    still_staged = {(mrn, e["metadata"]["event_index"])
                    for mrn, encounters in THE_CHARTS.items() for e in encounters
                    for d in e["metadata"].get("diagnoses") or ()
                    if A_PRE_CIRRHOTIC_STAGE in d["name"].lower()}
    assert still_staged, "the pass has renamed every advanced-fibrosis admission in the corpus"
    restaged = {(mrn, event) for mrn, events in AS_THE_LIVER_IS_STAGED.items() for event in events}
    assert not still_staged & restaged


def test_the_restaged_visits_carry_the_cirrhosis_in_every_field_that_names_it():
    """The ward note names its diagnosis in four places and the timeline in two more."""
    for mrn, events in AS_THE_LIVER_IS_STAGED.items():
        for encounter in THE_CHARTS[mrn]:
            if encounter["metadata"]["event_index"] not in events:
                continue
            body = (encounter.get("note") or {}).get("note") or {}
            for field in THE_FIELDS_THAT_NAME_THE_ADMISSION:
                held = body.get(field)
                if isinstance(held, str):
                    assert A_PRE_CIRRHOTIC_STAGE not in held.lower(), f"{mrn} {field}"


A_MONTH = 30
THE_WORDS_FOR_A_COUNT = {"two": 2, "four": 4, "six": 6, "eight": 8, "ten": 10, "twelve": 12}
# How far apart two statements of one date may read, given the corpus's coarse offsets.
AS_CLOSE_AS_COARSE_OFFSETS_GET_IT = 31


def _the_amputation_dated(said: str, visited: float) -> float:
    """How many days ago one statement puts the amputation.

    Args:
        said: The sentence, naming a count of months before or after the visit.
        visited: How many days ago the visit was.

    Returns:
        Days before today.
    """
    found = re.search(r"\b(two|four|six|eight|ten|twelve) months? (after|ago)\b", said, re.I)
    months = THE_WORDS_FOR_A_COUNT[found.group(1).lower()]
    return visited + months * A_MONTH


def test_every_visit_dates_the_amputation_to_the_same_day():
    """Two reviews 65 days apart both read "six months after", and a third said eight weeks."""
    from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

    dated = {}
    for encounter in THE_CHARTS["PT000220"]:
        said = ((encounter.get("note") or {}).get("note") or {}).get("subjective")
        if not isinstance(said, str) or "amputation" not in said:
            continue
        for sentence in said.split("."):
            if "amputation" not in sentence or not re.search(r"months? (after|ago)", sentence):
                continue
            visited = days_ago(str(encounter["metadata"]["date_offset"]))
            dated[encounter["metadata"]["event_index"]] = _the_amputation_dated(sentence, visited)
    assert len(dated) >= 3, dated
    assert max(dated.values()) - min(dated.values()) <= AS_CLOSE_AS_COARSE_OFFSETS_GET_IT, dated


def test_no_visit_after_the_switch_orders_the_regimen_before_it():
    """Two visits kept ordering lithium, one of them the day before a visit without it."""
    switched = False
    for encounter in sorted(THE_CHARTS["PT000248"],
                            key=lambda e: e["metadata"]["event_index"]):
        named = {str(o.get("drug_name")).lower() for o in encounter.get("medications") or ()}
        if "lamotrigine" in named:
            switched = True
        if switched:
            assert "lithium carbonate" not in named, encounter["metadata"]["event_index"]


def test_the_maintenance_lithium_keeps_one_schedule():
    """One visit dropped to twice daily between two that say three times, each saying continue."""
    kept = {str(o.get("frequency")) for e in THE_CHARTS["PT000248"]
            for o in e.get("medications") or ()
            if str(o.get("drug_name")) == "Lithium carbonate"
            and e["metadata"]["event_index"] > 1}
    assert kept == {"three times daily"}, kept


def test_the_two_visits_a_day_apart_order_the_same_regimen():
    """A regimen cannot change and change back between one day and the next."""
    held = {}
    for event in (15, 16):
        encounter = next(e for e in THE_CHARTS["PT000248"]
                         if e["metadata"]["event_index"] == event)
        held[event] = sorted((str(o.get("drug_name")).lower(), o.get("dosage"),
                              str(o.get("frequency"))) for o in encounter.get("medications") or ())
    assert held[15] == held[16], held
