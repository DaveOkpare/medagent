"""An aldosterone antagonist answers to the kidney it is written for.

Covers `let_the_aldosterone_antagonist_answer_to_the_kidney`: fifty orders across thirteen records
giving spironolactone to a kidney the same chart measures as failed, the three courses written in
the prose alone, and the three orders the creatinine acquits.
"""

import json
import pathlib
import re

import pytest

from sampling.let_the_aldosterone_antagonist_answer_to_the_kidney import (
    AN_ALDOSTERONE_ANTAGONIST,
    AS_THE_HIGHLIGHT_SHOULD_READ,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_SUMMARY_SHOULD_READ,
    A_FAILING_CREATININE,
    A_FAILING_FILTRATION,
    COURSES_WRITTEN_ONLY_IN_THE_PROSE,
    HIGHLIGHTS_NAMING_ONLY_THE_CLASS,
    HIGHLIGHTS_NAMING_THE_DRUG,
    OF_THOSE_A_HEART_FAILURE_REGIMEN,
    OF_THOSE_BESIDE_A_RAAS_BLOCKER,
    OF_THOSE_JUDGED_BY_THEIR_OWN_CREATININE,
    OF_THOSE_JUDGED_BY_THEIR_OWN_RATE,
    OF_THOSE_JUDGED_BY_THE_RATE_THE_RECORD_LAST_MEASURED,
    OF_THOSE_THE_ASCITES_OF_A_CIRRHOSIS,
    ORDERS_A_FAILED_KIDNEY_FORBIDS,
    ORDERS_THE_CREATININE_ACQUITS,
    PASSAGES_FOLLOWING_AN_ORDER,
    PLANNED_SUMMARIES_FOLLOWING_AN_ORDER,
    RECORDS_THE_CREATININE_ACQUITS,
    RECORDS_THEY_SIT_IN,
    as_micromoles,
    the_kidney_has_failed_by,
    the_kidney_numbers_of,
    the_planned_visit_of,
    the_visit_at,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))
A_CLASS_WITH_A_CONDITIONAL = re.compile(r"mineralocorticoid|aldosterone", re.I)
# Each row of this pass is anchored on the clause it removes, never on the drug standing beside it,
# so a later pass may rewrite that drug without stranding the row.
# `let_the_order_respect_the_pregnancy_it_is_written_in` does exactly that at PT000061's visits 16
# and 18, swapping her lisinopril for methyldopa inside a pregnancy.
A_COHORT_WORTH_TRUSTING = 1900


def the_cohorts():
    """Every cohort as its patients and their charts."""
    for patient_file, chart_file in COHORT_FILES:
        yield (json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))


def the_orders_a_failed_kidney_forbids():
    """Each order still giving the drug at a visit whose own numbers forbid it."""
    for _, charts in the_cohorts():
        for mrn, events in charts.items():
            held = list(events)
            for visit in events:
                if not any(AN_ALDOSTERONE_ANTAGONIST.search(str(one.get("drug_name") or ""))
                           for one in visit.get("medications") or []):
                    continue
                if the_kidney_has_failed_by(visit, held):
                    yield mrn, visit["metadata"]["event_index"]


def test_the_audit_reads_the_cohorts_rather_than_finding_none():
    assert sum(len(patients) for patients, _ in the_cohorts()) >= A_COHORT_WORTH_TRUSTING


def test_no_order_gives_the_drug_to_a_kidney_its_own_chart_says_has_failed():
    assert sorted(the_orders_a_failed_kidney_forbids()) == []


def test_the_census_the_docstring_states_adds_up():
    assert (OF_THOSE_JUDGED_BY_THEIR_OWN_RATE + OF_THOSE_JUDGED_BY_THEIR_OWN_CREATININE
            + OF_THOSE_JUDGED_BY_THE_RATE_THE_RECORD_LAST_MEASURED
            == ORDERS_A_FAILED_KIDNEY_FORBIDS)
    assert (OF_THOSE_A_HEART_FAILURE_REGIMEN + OF_THOSE_THE_ASCITES_OF_A_CIRRHOSIS
            == ORDERS_A_FAILED_KIDNEY_FORBIDS)
    assert OF_THOSE_BESIDE_A_RAAS_BLOCKER < ORDERS_A_FAILED_KIDNEY_FORBIDS
    assert RECORDS_THEY_SIT_IN < ORDERS_A_FAILED_KIDNEY_FORBIDS
    assert ORDERS_THE_CREATININE_ACQUITS == 3
    assert RECORDS_THE_CREATININE_ACQUITS == 2


def test_every_follow_through_roster_is_the_size_the_census_states():
    assert len(AS_THE_PASSAGE_SHOULD_READ) == PASSAGES_FOLLOWING_AN_ORDER
    assert len(AS_THE_HIGHLIGHT_SHOULD_READ) == HIGHLIGHTS_NAMING_THE_DRUG
    assert len(AS_THE_SUMMARY_SHOULD_READ) == PLANNED_SUMMARIES_FOLLOWING_AN_ORDER
    assert len({row.mrn for row in AS_THE_PASSAGE_SHOULD_READ}) == RECORDS_THEY_SIT_IN


def test_the_line_is_the_one_the_corpus_already_draws_for_other_drugs():
    """`let_the_drug_be_one_the_patient_can_take` withdraws below thirty, by the chart's number."""
    assert A_FAILING_FILTRATION == 30.0
    assert A_FAILING_CREATININE == 300.0


def test_no_passage_the_roster_rewrote_still_reads_the_old_way():
    for _, charts in the_cohorts():
        for row in AS_THE_PASSAGE_SHOULD_READ:
            visit = the_visit_at(charts.get(row.mrn), row.index)
            if visit is None:
                continue
            written = str(((visit.get("note") or {}).get("note") or {}).get(row.field) or "")
            assert row.was not in written, f"{row.mrn} {row.index} {row.field} still says it"
            assert row.instead in written, f"{row.mrn} {row.index} {row.field} does not say it"


def test_every_highlight_naming_the_drug_is_off_a_visit_that_no_longer_orders_it():
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    for row in AS_THE_HIGHLIGHT_SHOULD_READ:
        planned = the_planned_visit_of(patients[row.mrn], row.index)
        highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
        assert row.was not in highlights


def test_no_planned_timeline_entry_still_names_the_drug_where_its_visit_has_none():
    adrift = []
    for patients, charts in the_cohorts():
        for patient in patients:
            for planned in patient.get("expected_event_timeline") or []:
                visit = the_visit_at(charts.get(patient["mrn_no"]), planned.get("event_index"))
                orders = " ".join(str(one.get("drug_name") or "")
                                  for one in (visit or {}).get("medications") or [])
                if AN_ALDOSTERONE_ANTAGONIST.search(orders):
                    continue
                said = ((planned.get("key_highlights") or {}).get("medication_highlights") or [])
                adrift += [(patient["mrn_no"], planned.get("event_index"), one) for one in said
                           if AN_ALDOSTERONE_ANTAGONIST.search(str(one))]
    assert adrift == []


def test_the_class_level_highlights_are_left_because_their_conditional_covers_it():
    """"mineralocorticoid antagonist as tolerated" is not falsified by not tolerating one."""
    counted = 0
    for patients, _ in the_cohorts():
        for patient in patients:
            for planned in patient.get("expected_event_timeline") or []:
                for one in (planned.get("key_highlights") or {}).get(
                        "medication_highlights") or []:
                    if (A_CLASS_WITH_A_CONDITIONAL.search(str(one))
                            and "as tolerated" in str(one)
                            and not AN_ALDOSTERONE_ANTAGONIST.search(str(one))):
                        counted += 1
    assert counted >= HIGHLIGHTS_NAMING_ONLY_THE_CLASS


def test_the_three_orders_the_creatinine_acquits_are_still_there():
    """Both records carry a stage 5 on their list, and both measure a working kidney at the visit that
    orders the drug -- a rate of 102 and 106 beside a creatinine of 89 and 69."""
    charts = json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))
    kept = 0
    for mrn, indices in (("EV000055", (1, 2)), ("EV000154", (1,))):
        for index in indices:
            visit = the_visit_of(mrn, charts[mrn], index)
            assert any(AN_ALDOSTERONE_ANTAGONIST.search(str(one.get("drug_name") or ""))
                       for one in visit.get("medications") or [])
            rate, creatinine = the_kidney_numbers_of(visit)
            assert rate is not None and rate >= A_FAILING_FILTRATION
            assert creatinine is not None and creatinine < A_FAILING_CREATININE
            kept += 1
    assert kept == ORDERS_THE_CREATININE_ACQUITS


def test_the_prose_only_courses_are_the_size_the_census_states():
    prose = [row for row in AS_THE_PASSAGE_SHOULD_READ if row.mrn == "PT000209" and row.index == 15]
    assert len(prose) == COURSES_WRITTEN_ONLY_IN_THE_PROSE


@pytest.mark.parametrize("written,micromoles", [
    ("604 umol/L", 604.0),
    (f"435{chr(0x202f)}µmol/L", 435.0),
    ("5.8 mg/dL", 5.8 * 88.4),
    ("6.4 mg/dL", 6.4 * 88.4),
    ("", None),
    (None, None),
])
def test_a_creatinine_is_read_in_whichever_unit_the_chart_wrote_it(written, micromoles):
    assert as_micromoles(written) == micromoles


def test_a_row_naming_a_visit_the_chart_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="holds no visit"):
        the_visit_of("PT000209", [], 15)
