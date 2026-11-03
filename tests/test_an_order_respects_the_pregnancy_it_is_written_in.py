"""An order respects the pregnancy it is written in.

Covers `let_the_order_respect_the_pregnancy_it_is_written_in`: the hundred and twenty-seven visits
coding an incidental pregnancy, the eleven orders across seven of those records that give what a
pregnancy forbids, and the one the dose form answers for.
"""

import json
import pathlib
import re

import pytest

from sampling.let_the_order_respect_the_pregnancy_it_is_written_in import (
    AS_THE_ANALGESIC_SHOULD_READ,
    AS_THE_ANTIHYPERTENSIVE_SHOULD_READ,
    AS_THE_HIGHLIGHT_SHOULD_READ,
    AS_THE_ORDER_IS_HELD,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_SUMMARY_SHOULD_READ,
    A_FETAL_KIDNEY_IS_AT_RISK_FROM,
    BRIEFS_QUOTING_A_SUMMARY,
    HIGHLIGHTS_FOLLOWING_AN_ORDER,
    OF_THOSE_AN_ALDOSTERONE_ANTAGONIST,
    OF_THOSE_AN_INHIBITOR,
    OF_THOSE_A_STATIN,
    OF_THOSE_A_NON_STEROIDAL,
    OF_THOSE_A_TERATOGEN,
    OF_THOSE_PAST_TWENTY_WEEKS,
    ORDERS_A_PREGNANCY_FORBIDS,
    ORDERS_THE_DOSE_FORM_ANSWERS,
    PASSAGES_FOLLOWING_AN_ORDER,
    PLANNED_SUMMARIES_FOLLOWING_AN_ORDER,
    RECORDS_THEY_SIT_IN,
    THE_ANALGESIC_A_PREGNANCY_ALLOWS,
    VISITS_CODING_A_PREGNANCY,
    the_planned_visit_of,
    the_visit_at,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))
A_GESTATION_NAMED = re.compile(r"\((\d{1,2}) ?weeks'? gestation\)")
# What a pregnancy forbids, by the name the corpus writes it under. The ear drops are excluded by
# their dose form, not by their name, so a systemic fluoroquinolone would still be caught.
FORBIDDEN = re.compile(
    r"ibuprofen|diclofenac|naproxen|indometh|celecoxib|mefenamic|ketorolac|piroxicam|meloxicam"
    r"|hydroxyurea|hydroxycarbamide|spironolactone|lisinopril|enalapril|losartan|warfarin"
    r"|methotrexate|isotretinoin|atorvastatin|simvastatin|doxycycline|valproate|ribavirin", re.I)
A_DOSE_FORM_THAT_STAYS_WHERE_IT_IS_PUT = re.compile(r"ear drops|eye drops|topical|ointment|cream",
                                                    re.I)
A_COHORT_WORTH_TRUSTING = 1900


def the_cohorts():
    """Every cohort as its patients and their charts."""
    for patient_file, chart_file in COHORT_FILES:
        yield (json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))


def the_visits_coding_a_pregnancy():
    """Each visit coding an incidental pregnancy, with the gestation it names."""
    for _, charts in the_cohorts():
        for mrn, events in charts.items():
            for visit in events:
                metadata = visit.get("metadata") or {}
                for coded in metadata.get("diagnoses") or []:
                    named = A_GESTATION_NAMED.search(str(coded.get("name") or ""))
                    if named:
                        yield mrn, visit, int(named.group(1))


def the_orders_a_pregnancy_forbids():
    """Each order at one of those visits that gives what a pregnancy forbids."""
    for mrn, visit, weeks in the_visits_coding_a_pregnancy():
        for order in visit.get("medications") or []:
            drug = str(order.get("drug_name") or "")
            if FORBIDDEN.search(drug) and not A_DOSE_FORM_THAT_STAYS_WHERE_IT_IS_PUT.search(drug):
                yield mrn, (visit["metadata"]["event_index"]), weeks, drug


def test_the_audit_reads_the_cohorts_rather_than_finding_none():
    assert sum(len(patients) for patients, _ in the_cohorts()) >= A_COHORT_WORTH_TRUSTING


def test_the_class_of_pregnancy_visits_is_the_size_the_docstring_states():
    assert len(list(the_visits_coding_a_pregnancy())) == VISITS_CODING_A_PREGNANCY - 1


def test_no_order_at_a_pregnancy_visit_gives_what_a_pregnancy_forbids():
    assert sorted(the_orders_a_pregnancy_forbids()) == []


def test_the_census_the_docstring_states_adds_up():
    assert (OF_THOSE_A_NON_STEROIDAL + OF_THOSE_A_TERATOGEN
            + OF_THOSE_AN_ALDOSTERONE_ANTAGONIST + OF_THOSE_AN_INHIBITOR + OF_THOSE_A_STATIN
            == ORDERS_A_PREGNANCY_FORBIDS)
    assert OF_THOSE_PAST_TWENTY_WEEKS < OF_THOSE_A_NON_STEROIDAL
    assert len(AS_THE_ANALGESIC_SHOULD_READ) == OF_THOSE_A_NON_STEROIDAL
    assert len(AS_THE_ORDER_IS_HELD) == (OF_THOSE_A_TERATOGEN
                                         + OF_THOSE_AN_ALDOSTERONE_ANTAGONIST
                                         + OF_THOSE_A_STATIN)
    assert len(AS_THE_ANTIHYPERTENSIVE_SHOULD_READ) == OF_THOSE_AN_INHIBITOR
    assert len({row.mrn for row in AS_THE_ANALGESIC_SHOULD_READ}
               | {row.mrn for row in AS_THE_ANTIHYPERTENSIVE_SHOULD_READ}
               | {row.mrn for row in AS_THE_ORDER_IS_HELD}) == RECORDS_THEY_SIT_IN
    assert ORDERS_THE_DOSE_FORM_ANSWERS == 1


def test_every_follow_through_roster_is_the_size_the_census_states():
    assert len(AS_THE_PASSAGE_SHOULD_READ) == PASSAGES_FOLLOWING_AN_ORDER
    assert len(AS_THE_HIGHLIGHT_SHOULD_READ) == HIGHLIGHTS_FOLLOWING_AN_ORDER
    assert len(AS_THE_SUMMARY_SHOULD_READ) == PLANNED_SUMMARIES_FOLLOWING_AN_ORDER


def test_the_three_past_twenty_weeks_are_the_ones_the_census_counts():
    past = [row for row in AS_THE_ANALGESIC_SHOULD_READ
            if row.weeks > A_FETAL_KIDNEY_IS_AT_RISK_FROM]
    assert len(past) == OF_THOSE_PAST_TWENTY_WEEKS


def test_every_anti_inflammatory_became_the_analgesic_a_pregnancy_allows():
    # Both cohorts: the roster held only training records until EV000132 joined it, and reading
    # emr.json alone made an eval row look like a record with no visits at all.
    charts = _every_chart()
    for row in AS_THE_ANALGESIC_SHOULD_READ:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        orders = {str(one.get("drug_name") or "").lower(): one
                  for one in visit.get("medications") or []}
        assert row.was.lower() not in orders
        held = orders[THE_ANALGESIC_A_PREGNANCY_ALLOWS]
        assert held["frequency"] == row.frequency
        assert held["duration"] == row.duration


def test_every_held_order_is_off_the_visit_that_wrote_it():
    charts = _every_chart()
    for row in AS_THE_ORDER_IS_HELD:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        drugs = [str(one.get("drug_name") or "").lower()
                 for one in visit.get("medications") or []]
        assert row.drug.lower() not in drugs
        assert drugs, "the visit still orders what it was there for"


def test_the_sickle_cell_record_keeps_its_hydroxyurea_outside_the_pregnancy():
    """The drug is held for the pregnancy, not taken out of the record."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    giving = [visit["metadata"]["event_index"] for visit in charts["PT000355"]
              if any("hydroxyurea" in str(one.get("drug_name") or "").lower()
                     for one in visit.get("medications") or [])]
    assert giving, "hydroxyurea is still her chronic therapy"
    held = {row.index for row in AS_THE_ORDER_IS_HELD if row.mrn == "PT000355"}
    assert not set(giving) & held


def test_the_heart_failure_record_keeps_the_rest_of_its_regimen():
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for row in (one for one in AS_THE_ORDER_IS_HELD if one.mrn == "PT000061"):
        visit = the_visit_of(row.mrn, charts[row.mrn], row.index)
        drugs = {str(one.get("drug_name") or "").lower()
                 for one in visit.get("medications") or []}
        assert "furosemide" in drugs
        assert "lisinopril" not in drugs, "the pregnancy already swapped the ACE inhibitor"


def _every_chart():
    """Both cohorts' charts merged, since a roster row may name either."""
    held = {}
    for _, chart_file in COHORT_FILES:
        held.update(json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))
    return held


def _every_patient():
    """Both cohorts' patients merged, by number."""
    held = {}
    for patient_file, _ in COHORT_FILES:
        held.update({one["mrn_no"]: one for one in
                     json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))})
    return held


def test_no_passage_the_roster_rewrote_still_reads_the_old_way():
    charts = _every_chart()
    for row in AS_THE_PASSAGE_SHOULD_READ:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        written = str(((visit.get("note") or {}).get("note") or {}).get(row.field) or "")
        assert row.was not in written, f"{row.mrn} {row.index} {row.field} still says it"
        assert row.instead in written, f"{row.mrn} {row.index} {row.field} does not say it"


def test_every_highlight_the_roster_names_now_reads_the_new_way():
    patients = _every_patient()
    for row in AS_THE_HIGHLIGHT_SHOULD_READ:
        planned = the_planned_visit_of(patients[row.mrn], row.index)
        highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
        assert row.was not in highlights
        if row.instead:
            assert row.instead in highlights


def test_the_briefs_that_quoted_a_summary_followed_it():
    """A third brief of hers already said it, quoting a visit whose analgesic never moved."""
    seeds = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    counted = {"says it": 0, "still says the old way": 0}
    for row in AS_THE_SUMMARY_SHOULD_READ:
        for session in seeds.get(row.mrn, {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                written = str(segment.get("details") or "")
                counted["says it"] += row.instead in written
                counted["still says the old way"] += row.was in written
    assert counted["still says the old way"] == 0
    assert counted["says it"] >= BRIEFS_QUOTING_A_SUMMARY


def test_a_row_naming_a_visit_the_chart_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="holds no visit"):
        the_visit_of("PT000355", [], 8)
