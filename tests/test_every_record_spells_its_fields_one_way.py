"""Every object of a kind carries the keys that kind carries, or a documented option.

Covers `let_every_record_spell_its_fields_one_way`, and carries the sweep itself: it walks every
list of objects in both charts, counts the key sets each kind comes in, and asserts that the
variation is only the optional fields the schema allows. A misspelled key or a stray one shows up
as a key set nobody declared.

Four such sets were found when the sweep was first run: `intraneous_intake_ml` on five fluid
balance rows, `role` for `specialty` on four authors, a duplicate `unit` on forty-four metrics, and
`time_hour` for `time` on thirty-seven.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_every_record_spell_its_fields_one_way import (
    AS_THE_AUTHOR_IS_FILED, AS_THE_HOUR_BECOMES_A_CLOCK, AS_THE_INTAKE_IS_SPELLED,
    AS_THE_UNIT_IS_DROPPED, CHART_FILES, HOW_AN_HOUR_IS_WRITTEN,
    HOW_THE_AUTHOR_IS_MISFILED, HOW_THE_INTAKE_IS_MISSPELLED, the_clock_at, the_intake_spelled,
    the_units_dropped, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
# The keys each kind of object carries, as (required, optional).
WHAT_A_KIND_CARRIES = {
    "fluid_balance[]": (
        {"day", "oral_intake_ml", "intravenous_intake_ml", "urine_output_ml", "other_losses_ml",
         "balance_ml", "notes"}, set()),
    "note.author_role": ({"name", "sex", "specialty", "facility_tier"}, set()),
    "lab_results[]": ({"panel_name", "specimen", "metrics"}, {"indication", "day", "clock_time"}),
    "lab_results[].metrics[]": (
        {"name", "observed_value", "reference_range", "is_abnormal"}, {"time"}),
    "imaging_results[]": (
        {"modality", "anatomical_site", "view", "description", "clinical_impression"},
        {"indication", "day", "clock_time"}),
    "medications[]": (
        {"drug_name", "dosage", "dosage_unit", "route", "frequency", "duration",
         "adherence_status_verified"}, set()),
    "metadata.diagnoses[]": ({"name", "icd10_code"}, set()),
    "observation_chart[]": (
        {"day", "clock_time", "vitals", "pain_score", "consciousness", "early_warning_score",
         "nursing_note"}, set()),
}
# The one spelling a serial metric times itself with, narrow space and all.
A_CLOCK = re.compile(r"\d{2}:00( \(Day\u202f\d\))?")
A_RECORD_WORTH_TRUSTING = {"train": 1400, "eval": 400}


def the_objects_of(cohort):
    """Every object of every declared kind in one chart, with the kind it belongs to."""
    found = defaultdict(list)
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            for kind in WHAT_A_KIND_CARRIES:
                for carried in the_kind_in(event, kind):
                    found[kind].append((mrn, carried))
    return found


def the_kind_in(event, kind):
    """Every object of one kind inside one visit."""
    if kind == "note.author_role":
        author = (event.get("note") or {}).get("author_role")
        return [author] if isinstance(author, dict) else []
    if kind == "metadata.diagnoses[]":
        return event["metadata"].get("diagnoses") or []
    if kind == "lab_results[].metrics[]":
        return [metric for panel in event.get("lab_results") or []
                for metric in panel.get("metrics") or []]
    return event.get(kind.removesuffix("[]")) or []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_sweep_reads_the_records_rather_than_finding_none(cohort):
    assert len(THE_CHARTS[cohort]) >= A_RECORD_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_object_carries_the_keys_its_kind_carries(cohort):
    found = the_objects_of(cohort)
    undeclared = []
    for kind, (required, optional) in WHAT_A_KIND_CARRIES.items():
        for mrn, carried in found[kind]:
            keys = set(carried)
            if keys - required - optional or required - keys:
                undeclared.append((kind, mrn, sorted(keys - required - optional),
                                   sorted(required - keys)))
    assert undeclared == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_kind_is_found_at_all(cohort):
    """A kind nobody carries would make its key check vacuous."""
    found = the_objects_of(cohort)
    assert all(found[kind] for kind in WHAT_A_KIND_CARRIES)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_metric_times_itself_in_hours(cohort):
    found = the_objects_of(cohort)
    assert not [mrn for mrn, metric in found["lab_results[].metrics[]"]
                if HOW_AN_HOUR_IS_WRITTEN in metric]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_serial_metric_times_itself_on_a_clock(cohort):
    found = the_objects_of(cohort)
    assert all(A_CLOCK.fullmatch(str(metric["time"]))
               for _, metric in found["lab_results[].metrics[]"] if "time" in metric)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_metric_repeats_the_unit_its_value_carries(cohort):
    found = the_objects_of(cohort)
    assert not [mrn for mrn, metric in found["lab_results[].metrics[]"] if "unit" in metric]


@pytest.mark.parametrize("cohort", sorted(AS_THE_INTAKE_IS_SPELLED))
def test_every_measured_intake_already_spells_itself_the_corpus_way(cohort):
    chart = THE_CHARTS[cohort]
    assert all(the_intake_spelled(the_visit_at(chart.get(row.mrn) or [], row.at)) == 0
               for row in AS_THE_INTAKE_IS_SPELLED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_UNIT_IS_DROPPED))
def test_every_measured_visit_has_already_dropped_its_units(cohort):
    chart = THE_CHARTS[cohort]
    assert all(the_units_dropped(the_visit_at(chart.get(row.mrn) or [], row.at)) == 0
               for row in AS_THE_UNIT_IS_DROPPED[cohort])


def test_every_measured_author_is_filed_under_a_specialty():
    chart = THE_CHARTS["train"]
    for row in AS_THE_AUTHOR_IS_FILED["train"]:
        author = the_visit_at(chart[row.mrn], row.at)["note"]["author_role"]
        assert HOW_THE_AUTHOR_IS_MISFILED not in author
        assert author["specialty"]


def test_the_measured_hourly_series_reads_as_the_other_one_does():
    row = AS_THE_HOUR_BECOMES_A_CLOCK["eval"][0]
    event = the_visit_at(THE_CHARTS["eval"][row.mrn], row.at)
    timed = [metric["time"] for panel in event["lab_results"]
             for metric in panel.get("metrics") or [] if "time" in metric]
    assert timed
    assert timed[0] == "06:00"
    assert "16:00 (Day\u202f2)" in timed


@pytest.mark.parametrize("hour, clock", [
    (0, "06:00"), (1, "07:00"), (17, "23:00"), (18, "00:00 (Day\u202f2)"),
    (24, "06:00 (Day\u202f2)"), (34, "16:00 (Day\u202f2)"), (48, "06:00 (Day\u202f3)")])
def test_an_hour_from_admission_is_the_clock_it_falls_on(hour, clock):
    event = {"observation_chart": [{"day": 1, "clock_time": "06:00"}]}
    assert the_clock_at(event, hour) == clock


def test_an_hour_counted_from_a_chart_with_no_rounds_is_refused():
    with pytest.raises(ValueError, match="no rounds"):
        the_clock_at({"observation_chart": []}, 3)


def test_an_intake_is_respelled_once_and_then_left_alone():
    event = {"fluid_balance": [{"day": 1, HOW_THE_INTAKE_IS_MISSPELLED: 150, "notes": "ok"}]}
    assert the_intake_spelled(event) == 1
    assert event["fluid_balance"][0] == {"day": 1, "intravenous_intake_ml": 150, "notes": "ok"}
    assert the_intake_spelled(event) == 0


def test_a_unit_the_value_does_not_carry_is_refused():
    event = {"lab_results": [{"metrics": [{"name": "WBC", "observed_value": "24.1",
                                           "unit": "x10^9/L"}]}]}
    with pytest.raises(ValueError, match="does not carry"):
        the_units_dropped(event)


def test_the_key_sets_each_kind_comes_in_are_counted_not_assumed():
    """The sweep is only worth anything if it finds more than one object per kind."""
    counted = Counter()
    for cohort in THE_CHARTS:
        for kind, carried in the_objects_of(cohort).items():
            counted[kind] += len(carried)
    assert all(counted[kind] > 1 for kind in WHAT_A_KIND_CARRIES)
