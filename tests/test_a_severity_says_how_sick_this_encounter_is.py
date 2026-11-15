"""No severity grades an encounter by an event the encounter is not.

Covers `let_a_severity_say_how_sick_this_encounter_is`, and carries the audit itself: in neither
cohort does a visit pair a grave severity with a setting that cannot justify it, and no brief still
quotes a summary that has been rewritten.

One visit pairs them legitimately and is named here. EV000223's hypertensive urgency is assessed in
clinic and its plan begins "Admit for controlled blood pressure reduction", so Severe is the
encounter and the clinic is where it was read.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_severity_say_how_sick_this_encounter_is import (
    AS_THE_ENCOUNTER_IS_READ, AS_THE_SUMMARY_IS_REWRITTEN, CHART_FILES, RECORD_FILES, SEED_FILES,
    WHERE_THE_ACUITY_IS, WHERE_THE_BRIEF_IS, WHERE_THE_SEVERITY_IS, WHERE_THE_SUMMARY_IS,
    planned_as_the_encounter, quoted, read_as_the_encounter, rewritten, the_plan_item_at,
    the_visit_at)

THE_CHARTS = {cohort: read(DATA_DIR / filename)
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: read(DATA_DIR / filename)
               for cohort, filename in RECORD_FILES.items()}
THE_SEEDS = {cohort: read(DATA_DIR / filename)
             for cohort, filename in SEED_FILES.items()}
A_VISIT_WORTH_TRUSTING = {"train": 7000, "eval": 2000}
# Where a patient too sick for a clinic cannot be managed.
A_SETTING_THAT_CANNOT_HOLD_THE_GRAVELY_ILL = ("Outpatient Clinic", "Community / Home Visit",
                                              "Telemedicine")
A_GRAVE_SEVERITY = ("Severe", "Life Threatening")
# There used to be one exemption here, EV000223's seventeenth, read as an encounter rather than a
# misreading of one: a patient who came to clinic and turned out to be gravely ill. The
# generator's own plan for that visit settles it the other way, and settles it twice over -- its
# summary opens "Chinwe was brought to the emergency department" and ends "admitted for gradual BP
# lowering", while the `care_setting` written beside that sentence said outpatient clinic. The
# plan's first line admits, which no clinic in this corpus does: it was the only admitting plan
# outside an emergency department in four hundred and sixty-four, and the only severe visit at a
# clinic in one thousand seven hundred and seventeen, while the corpus's other thirty-nine
# hypertensive urgencies are every one of them in a ward or an emergency department.
# `let_a_field_follow_what_the_record_codes` moved the setting in both places, so the class is
# empty and the check below needs no exemption. Which is a stricter check than it was, said out
# loud here rather than left to be noticed.


def the_visits_of(cohort):
    """Every visit of one chart, with the patient it belongs to."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            yield mrn, (event.get("metadata") or {}).get("event_index"), event["metadata"]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_visits_rather_than_finding_none(cohort):
    assert len(list(the_visits_of(cohort))) >= A_VISIT_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_grave_severity_sits_where_it_cannot_be_managed(cohort):
    misread = [(mrn, at, metadata.get(WHERE_THE_SEVERITY_IS), metadata.get("setting"))
               for mrn, at, metadata in the_visits_of(cohort)
               if metadata.get(WHERE_THE_SEVERITY_IS) in A_GRAVE_SEVERITY
               and metadata.get("setting") in A_SETTING_THAT_CANNOT_HOLD_THE_GRAVELY_ILL]
    assert misread == []


def test_no_visit_needs_the_exemption_this_check_used_to_carry():
    """What the retired exemption named, asked of the data rather than pinned to one visit."""
    for cohort in THE_CHARTS:
        for mrn, at, metadata in the_visits_of(cohort):
            if metadata.get(WHERE_THE_SEVERITY_IS) not in A_GRAVE_SEVERITY:
                continue
            assert metadata.get("setting") not in A_SETTING_THAT_CANNOT_HOLD_THE_GRAVELY_ILL, (
                mrn, at)


@pytest.mark.parametrize("cohort", sorted(AS_THE_ENCOUNTER_IS_READ))
def test_every_measured_visit_already_reads_its_own_encounter(cohort):
    chart = THE_CHARTS[cohort]
    by_record = {one["mrn_no"]: one for one in THE_RECORDS[cohort]}
    for row in AS_THE_ENCOUNTER_IS_READ[cohort]:
        event = the_visit_at(chart[row.mrn], row.at)
        assert read_as_the_encounter(event["metadata"], row) == 0
        assert planned_as_the_encounter(the_plan_item_at(by_record[row.mrn], row.at), row) == 0


@pytest.mark.parametrize("cohort", sorted(AS_THE_SUMMARY_IS_REWRITTEN))
def test_every_measured_summary_already_describes_its_own_visit(cohort):
    by_record = {one["mrn_no"]: one for one in THE_RECORDS[cohort]}
    assert all(rewritten(the_plan_item_at(by_record[row.mrn], row.at), row) is False
               for row in AS_THE_SUMMARY_IS_REWRITTEN[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_SUMMARY_IS_REWRITTEN))
def test_no_brief_still_quotes_a_summary_that_was_rewritten(cohort):
    assert all(quoted(THE_SEEDS[cohort].get(row.mrn) or {}, row) == 0
               for row in AS_THE_SUMMARY_IS_REWRITTEN[cohort])


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_record_anywhere_still_holds_a_rewritten_summary(cohort):
    held = json.dumps([THE_RECORDS[cohort], THE_SEEDS[cohort]], ensure_ascii=False)
    for rows in AS_THE_SUMMARY_IS_REWRITTEN.values():
        for row in rows:
            assert row.was not in held


def test_every_other_holder_of_a_shared_summary_is_in_an_emergency_department():
    """The two rewritten visits were the only outpatient copies of an emergency template."""
    for row in AS_THE_SUMMARY_IS_REWRITTEN["train"]:
        opening = row.was[row.was.index("was brought"):row.was.index(". ")]
        settings = {item.get("care_setting")
                    for cohort in THE_RECORDS for patient in THE_RECORDS[cohort]
                    for item in patient.get("expected_event_timeline") or []
                    if opening in str(item.get(WHERE_THE_SUMMARY_IS) or "")}
        assert settings == {"Emergency Department"}


def test_the_two_rewritten_visits_read_as_reviews_in_both_places():
    by_record = {one["mrn_no"]: one for one in THE_RECORDS["train"]}
    for row in AS_THE_ENCOUNTER_IS_READ["train"]:
        event = the_visit_at(THE_CHARTS["train"][row.mrn], row.at)
        item = the_plan_item_at(by_record[row.mrn], row.at)
        assert event["metadata"][WHERE_THE_ACUITY_IS] == row.acuity
        assert item[WHERE_THE_ACUITY_IS] == row.acuity
        assert event["metadata"][WHERE_THE_SEVERITY_IS] == item[WHERE_THE_SEVERITY_IS]


def test_a_severity_is_written_once_and_then_left_alone():
    row = AS_THE_ENCOUNTER_IS_READ["eval"][0]
    metadata = {WHERE_THE_SEVERITY_IS: row.was_severity}
    assert read_as_the_encounter(metadata, row) == 1
    assert metadata[WHERE_THE_SEVERITY_IS] == row.severity
    assert read_as_the_encounter(metadata, row) == 0


def test_a_visit_whose_acuity_is_left_alone_keeps_it():
    row = AS_THE_ENCOUNTER_IS_READ["eval"][0]
    metadata = {WHERE_THE_SEVERITY_IS: row.was_severity, WHERE_THE_ACUITY_IS: "whatever it was"}
    read_as_the_encounter(metadata, row)
    assert metadata[WHERE_THE_ACUITY_IS] == "whatever it was"


def test_a_field_carrying_neither_reading_is_refused():
    row = AS_THE_ENCOUNTER_IS_READ["eval"][0]
    with pytest.raises(ValueError, match="not"):
        read_as_the_encounter({WHERE_THE_SEVERITY_IS: "Mild"}, row)


def test_a_summary_that_is_neither_is_refused():
    row = AS_THE_SUMMARY_IS_REWRITTEN["train"][0]
    with pytest.raises(ValueError, match="does not summarise"):
        rewritten({WHERE_THE_SUMMARY_IS: "Something else entirely."}, row)


def test_a_quotation_is_substituted_inside_the_brief_around_it():
    row = AS_THE_SUMMARY_IS_REWRITTEN["train"][0]
    seed = {"sessions": [{"segments": [
        {WHERE_THE_BRIEF_IS: f'Rahel is presenting again. Back then: "{row.was}" Since then.'}]}]}
    assert quoted(seed, row) == 1
    brief = seed["sessions"][0]["segments"][0][WHERE_THE_BRIEF_IS]
    assert brief.startswith("Rahel is presenting again.")
    assert brief.endswith("Since then.")
    assert row.instead in brief
    assert quoted(seed, row) == 0


def test_a_seed_with_no_sessions_quotes_nothing():
    row = AS_THE_SUMMARY_IS_REWRITTEN["train"][0]
    assert quoted({}, row) == 0
