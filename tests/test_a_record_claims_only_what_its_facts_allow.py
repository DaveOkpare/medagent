"""A record claims only what its own facts allow.

Covers `let_a_note_claim_only_what_its_record_holds`: the eighty-seven passages, one coded
diagnosis, one visit heading, nine orders, two doses and three panel indications it settles
across the thirty-three records successive reviews named, and the corpus-wide facts those
repairs establish.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_note_claim_only_what_its_record_holds import (
    AS_THE_CODE_SHOULD_READ,
    AS_THE_DOSE_SHOULD_READ,
    AS_THE_INDICATION_SHOULD_READ,
    AS_THE_ORDER_IS_WITHDRAWN,
    AS_THE_RECORD_HOLDS_IT,
    AS_THE_VISIT_IS_LINKED,
    CODES_A_RECORD_DENIES,
    COURSES_A_CURE_TAKES,
    COURSES_THE_CHART_STARTED,
    DOSES_WRITTEN_FOR_A_BIGGER_BODY,
    HEADINGS_A_RECORD_DENIES,
    INDICATIONS_WRITTEN_FOR_A_DRUG_NOT_GIVEN,
    MENTIONS_OF_THE_DEMENTIA_IN_THE_WHOLE_RECORD,
    ORDERS_THE_YEARS_OR_THE_COURSE_REFUSE,
    PASSAGES_A_RECORD_DENIES,
    RECORDS_THEY_SIT_IN,
    the_note_of,
    the_order_withdrawn,
    the_passage_of,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}
AN_ANTIHISTAMINE = re.compile(r"\b(cetirizine|loratadine|fexofenadine)\b", re.I)
AN_ANTIHISTAMINE_IS_GIVEN_FROM = 2.0
A_HEPATITIS_C_ANTIVIRAL = re.compile(
    r"sofosbuvir|velpatasvir|daclatasvir|ledipasvir|glecaprevir|pibrentasvir", re.I)
THE_COURSE_PT000298_WAS_GIVEN = (9, 11)


@functools.lru_cache(maxsize=None)
def _read(name):
    """Read one corpus file once: the charts are tens of megabytes each."""
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def the_charts():
    """Every chart in either cohort, keyed by patient."""
    for _, chart_file in COHORTS.values():
        yield _read(chart_file)


def the_people():
    """Every patient in either cohort, by medical record number."""
    people = {}
    for patient_file, _ in COHORTS.values():
        for patient in _read(patient_file):
            people[patient["mrn_no"]] = patient
    return people


def the_visit_of(mrn, index):
    """One visit of one chart, wherever the cohorts hold it."""
    for charts in the_charts():
        if mrn in charts:
            return the_visit_at(charts[mrn], index)
    return None


def test_every_passage_row_has_been_applied_and_its_old_reading_is_gone():
    for row in AS_THE_RECORD_HOLDS_IT:
        written = str(the_note_of(the_visit_of(row.mrn, row.index) or {}).get(row.field) or "")
        assert written, (row.mrn, row.index, row.field)
        assert row.instead in written, (row.mrn, row.index, row.field)
        assert row.was not in written, (row.mrn, row.index, row.field)
        assert row.reason


def test_every_coded_diagnosis_row_has_been_applied():
    for row in AS_THE_CODE_SHOULD_READ:
        coded = [found["name"]
                 for found in (the_visit_of(row.mrn, row.index) or {})["metadata"]["diagnoses"]]
        assert row.instead in coded and row.was not in coded, (row.mrn, coded)


def test_every_visit_heading_row_has_been_applied():
    for row in AS_THE_VISIT_IS_LINKED:
        said = (the_visit_of(row.mrn, row.index) or {})["metadata"]["linked_condition"]
        assert said == row.instead, (row.mrn, said)


def test_every_withdrawn_order_is_gone():
    for row in AS_THE_ORDER_IS_WITHDRAWN:
        orders = [str(order.get("drug_name") or "").lower()
                  for order in (the_visit_of(row.mrn, row.index) or {}).get("medications") or []]
        assert row.drug.lower() not in orders, (row.mrn, row.index, orders)


def test_every_corrected_dose_is_the_one_its_body_takes():
    for row in AS_THE_DOSE_SHOULD_READ:
        for order in (the_visit_of(row.mrn, row.index) or {}).get("medications") or []:
            if str(order.get("drug_name") or "").lower() == row.drug.lower():
                assert order["dosage"] == row.dosage, (row.mrn, order)
                assert order["dosage_unit"] == row.unit, (row.mrn, order)


def test_every_indication_row_has_been_applied():
    for row in AS_THE_INDICATION_SHOULD_READ:
        said = [str(panel.get("indication") or "")
                for panel in (the_visit_of(row.mrn, row.index) or {}).get("lab_results") or []]
        assert row.instead in said and row.was not in said, (row.mrn, said)


def test_no_child_under_two_is_ordered_an_oral_antihistamine():
    people = the_people()
    ordered = [(mrn, visit["metadata"]["event_index"], order.get("drug_name"))
               for charts in the_charts() for mrn, events in charts.items()
               if float(people.get(mrn, {}).get("age") or 99) < AN_ANTIHISTAMINE_IS_GIVEN_FROM
               for visit in events for order in visit.get("medications") or []
               if AN_ANTIHISTAMINE.search(str(order.get("drug_name") or ""))]
    assert ordered == []


def test_the_one_hepatitis_c_course_is_the_one_the_cirrhosis_was_given():
    """Her chart started five; a cure takes one, and it is the twenty-four weeks she needed."""
    charts = next(holder for holder in the_charts() if "PT000298" in holder)
    carried = tuple(visit["metadata"]["event_index"] for visit in charts["PT000298"]
                    if A_HEPATITIS_C_ANTIVIRAL.search(
                        json.dumps(visit.get("medications") or [], ensure_ascii=False)))
    assert carried == THE_COURSE_PT000298_WAS_GIVEN


def test_no_note_says_the_dementia_the_recital_invented():
    charts = next(holder for holder in the_charts() if "PT000093" in holder)
    said = json.dumps(charts["PT000093"], ensure_ascii=False).lower().count("dementia")
    assert said == 0


def test_no_note_puts_an_eighty_year_old_through_her_matric():
    charts = next(holder for holder in the_charts() if "PT001419" in holder)
    said = json.dumps(charts["PT001419"], ensure_ascii=False).lower()
    assert "matric" not in said
    assert "academic" not in said


def test_the_census_is_what_it_was_measured_to_be():
    assert PASSAGES_A_RECORD_DENIES == len(AS_THE_RECORD_HOLDS_IT)
    assert CODES_A_RECORD_DENIES == len(AS_THE_CODE_SHOULD_READ)
    assert HEADINGS_A_RECORD_DENIES == len(AS_THE_VISIT_IS_LINKED)
    assert ORDERS_THE_YEARS_OR_THE_COURSE_REFUSE == len(AS_THE_ORDER_IS_WITHDRAWN)
    assert DOSES_WRITTEN_FOR_A_BIGGER_BODY == len(AS_THE_DOSE_SHOULD_READ)
    assert INDICATIONS_WRITTEN_FOR_A_DRUG_NOT_GIVEN == len(AS_THE_INDICATION_SHOULD_READ)
    assert RECORDS_THEY_SIT_IN == len({row.mrn for row in AS_THE_RECORD_HOLDS_IT}
                                      | {row.mrn for row in AS_THE_CODE_SHOULD_READ}
                                      | {row.mrn for row in AS_THE_ORDER_IS_WITHDRAWN})
    assert COURSES_A_CURE_TAKES == 1
    assert COURSES_THE_CHART_STARTED == 5
    assert MENTIONS_OF_THE_DEMENTIA_IN_THE_WHOLE_RECORD == 2


_A_VISIT = {"metadata": {"event_index": 1}, "note": {"note": {"plan": "Give cetirizine daily."}},
            "medications": [{"drug_name": "cetirizine"}, {"drug_name": "hydrocortisone"}]}


def _row(**fields):
    class Row:  # noqa: D401 - a stand-in for one roster row
        """Just the fields one settler reads."""

    row = Row()
    for name, value in fields.items():
        setattr(row, name, value)
    return row


def test_a_passage_already_settled_is_left_alone():
    visit = json.loads(json.dumps(_A_VISIT))
    row = _row(field="plan", was="Give paracetamol daily.", instead="Give cetirizine daily.")
    assert not the_passage_of(visit, row)


def test_a_field_the_note_does_not_hold_is_refused():
    visit = json.loads(json.dumps(_A_VISIT))
    assert not the_passage_of(visit, _row(field="assessment", was="a", instead="b"))


def test_an_order_is_withdrawn_whatever_its_case():
    visit = json.loads(json.dumps(_A_VISIT))
    assert the_order_withdrawn(visit, _row(drug="Cetirizine"))
    assert [order["drug_name"] for order in visit["medications"]] == ["hydrocortisone"]


def test_an_order_already_withdrawn_is_left_alone():
    visit = json.loads(json.dumps(_A_VISIT))
    assert not the_order_withdrawn(visit, _row(drug="amoxicillin"))


@pytest.mark.parametrize("index", [2, 99])
def test_a_visit_the_chart_does_not_hold_is_not_found(index):
    assert the_visit_at([{"metadata": {"event_index": 1}}], index) is None
def _the_chart_of(mrn):
    """One patient's chart, as the corpus serves it."""
    return next(holder for holder in the_charts() if mrn in holder)[mrn]


def test_no_pregnancy_is_claimed_in_the_record_that_states_she_has_had_none():
    """Her persona denies it, nothing stages it, and her own note starts a statin."""
    said = json.dumps(_the_chart_of("PT000937"), ensure_ascii=False).lower()
    assert "pregnan" not in said
    assert "gestat" not in said


def test_the_statin_her_stroke_wants_is_still_ordered():
    ordered = [order["drug_name"] for visit in _the_chart_of("PT000937")
               for order in visit.get("medications") or []]
    assert "atorvastatin" in ordered


def test_the_diabetes_no_part_of_his_record_holds_is_claimed_nowhere():
    """A comorbidity asserted by a template leaves the prose, the plan and the order together."""
    said = json.dumps(_the_chart_of("PT000735"), ensure_ascii=False).lower()
    assert "diabet" not in said
    assert "metformin" not in said


def test_the_prostate_drug_his_record_does_hold_is_still_ordered():
    ordered = [order["drug_name"] for visit in _the_chart_of("PT000735")
               for order in visit.get("medications") or []]
    assert "tamsulosin" in ordered


def test_a_mans_denial_list_names_no_cervical_symptom():
    said = json.dumps(_the_chart_of("PT000441"), ensure_ascii=False).lower()
    assert "coital bleeding" not in said


def test_no_adult_is_the_child_his_own_template_brought_in():
    for mrn in ("PT000888", "PT001161"):
        said = json.dumps(_the_chart_of(mrn), ensure_ascii=False).lower()
        assert "by his mother" not in said, mrn
        assert "the child was brought in" not in said, mrn


def test_a_loading_dose_is_stated_as_the_order_gives_it():
    """Weight decides: 20 mg/kg of 56.7 kg is the 1,150 mg the order writes, not 1,550."""
    said = json.dumps(_the_chart_of("PT001079"), ensure_ascii=False)
    assert "1550" not in said
    assert said.count("1150") >= 3


def test_a_highlight_names_the_dose_its_own_order_now_runs_on():
    highlighted = [row for planned in the_people()["PT001346"]["expected_event_timeline"]
                   for rows in (planned.get("key_highlights") or {}).values()
                   for row in rows or [] if "cloxacillin" in str(row).lower()]
    assert highlighted == ["cloxacillin 2 g every 6 hours"]
