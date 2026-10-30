"""A planned summary names the person who actually reported the visit.

Covers `let_a_summary_name_the_person_who_reported_it`: 109 eval summaries stamped "Caregiver on
the patient's behalf" in records that consult for themselves and whose notes name no caregiver.
"""

import json
import pathlib

import pytest

from sampling.let_a_summary_name_the_person_who_reported_it import (
    AN_AGE_THAT_ATTENDS_ALONE,
    AS_THE_CORPUS_WRITES_IT,
    AS_THE_TEMPLATE_STAMPED_IT,
    COHORT_FILES,
    FOR_THEMSELVES,
    OF_THOSE_IN_A_RECORD_CONSULTING_FOR_ITSELF,
    OF_THOSE_THE_HEADER_PUTS_UNDER_SIXTEEN,
    OF_THOSE_THE_NOTE_SAYS_THEY_WERE_BROUGHT_IN,
    OF_THOSE_WHOSE_NOTE_NAMES_A_CARER,
    SUMMARIES_OPENING_WITH_A_CAREGIVER,
    SUMMARIES_THE_PATIENT_REPORTED,
    the_note_names_a_companion,
    the_patient_reported_it,
    the_quotes_carried,
    the_summaries_settled,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# The verbs the opener is followed by, each of which the corpus also writes after "Patient".
THE_VERBS_IT_TAKES = ("is seen today", "reports a history", "comes in reporting", "presents with")


def the_cohorts():
    """Every cohort's records, charts and seeds."""
    for cohort, (record_file, chart_file, seed_file) in COHORT_FILES.items():
        yield (cohort,
               json.loads((DATA_DIR / record_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8")))


def every_summary():
    """Every planned summary in the corpus, with the record and visit it belongs to."""
    for _, records, chart, _ in the_cohorts():
        for record in records:
            for item in record.get("expected_event_timeline") or []:
                yield record, item, chart.get(record["mrn_no"])


def test_the_splits_the_docstring_counted_sum_to_the_class():
    assert (OF_THOSE_WHOSE_NOTE_NAMES_A_CARER + OF_THOSE_THE_NOTE_SAYS_THEY_WERE_BROUGHT_IN
            + OF_THOSE_THE_HEADER_PUTS_UNDER_SIXTEEN + SUMMARIES_THE_PATIENT_REPORTED
            == OF_THOSE_IN_A_RECORD_CONSULTING_FOR_ITSELF)
    assert OF_THOSE_IN_A_RECORD_CONSULTING_FOR_ITSELF <= SUMMARIES_OPENING_WITH_A_CAREGIVER


def test_no_summary_credits_a_caregiver_the_record_does_not_have():
    left = [(record["mrn_no"], item["event_index"])
            for record, item, encounters in every_summary()
            if the_patient_reported_it(record, item, encounters)]
    assert left == []


def test_the_corrected_summaries_open_as_the_corpus_writes_it():
    opened = [item["encounter_summary"]
              for record, item, _ in every_summary()
              if record.get("consultation_type") == FOR_THEMSELVES
              and str(item.get("encounter_summary") or "").startswith(AS_THE_CORPUS_WRITES_IT)]
    assert len(opened) >= SUMMARIES_THE_PATIENT_REPORTED


def test_every_remaining_caregiver_opener_has_somebody_to_be():
    for record, item, encounters in every_summary():
        if not str(item.get("encounter_summary") or "").startswith(AS_THE_TEMPLATE_STAMPED_IT):
            continue
        if record.get("consultation_type") != FOR_THEMSELVES:
            continue
        young = float(record.get("age") or 0) < AN_AGE_THAT_ATTENDS_ALONE
        companion = the_note_names_a_companion(the_visit_at(encounters, item["event_index"]))
        assert young or companion, f"{record['mrn_no']} E{item['event_index']}"


def test_no_segment_still_quotes_a_caregiver_opener_the_record_denies():
    for _, records, chart, seeds in the_cohorts():
        for record in records:
            for item in record.get("expected_event_timeline") or []:
                if not the_patient_reported_it(record, item, chart.get(record["mrn_no"])):
                    continue
                pytest.fail(f"{record['mrn_no']} E{item['event_index']} still stamped")
        quoted = json.dumps(seeds, ensure_ascii=False)
        for verb in THE_VERBS_IT_TAKES:
            stamped = AS_THE_TEMPLATE_STAMPED_IT + verb
            if stamped not in quoted:
                continue
            # Any surviving quote must belong to a visit that earns its caregiver.
            earns = [record["mrn_no"] for record in records
                     for item in record.get("expected_event_timeline") or []
                     if str(item.get("encounter_summary") or "").startswith(stamped)]
            assert earns, stamped


@pytest.mark.parametrize("verb", THE_VERBS_IT_TAKES)
def test_the_corpus_writes_each_verb_after_the_patient_too(verb):
    written = [item["encounter_summary"] for _, item, _ in every_summary()
               if str(item.get("encounter_summary") or "").startswith(
                   AS_THE_CORPUS_WRITES_IT + verb)]
    assert written, verb


def test_a_record_consulting_through_a_proxy_keeps_its_caregiver():
    record = {"mrn_no": "EV000000", "age": 40, "consultation_type": "Friend, colleague or neighbor "
              "acting as a proxy",
              "expected_event_timeline": [{"event_index": 1,
                                           "encounter_summary": AS_THE_TEMPLATE_STAMPED_IT + "is seen today for a cough."}]}
    assert the_summaries_settled(record, []) == 0


def test_a_child_keeps_their_caregiver():
    record = {"mrn_no": "EV000000", "age": 13, "consultation_type": FOR_THEMSELVES,
              "expected_event_timeline": [{"event_index": 1,
                                           "encounter_summary": AS_THE_TEMPLATE_STAMPED_IT + "is seen today for a cough."}]}
    assert the_summaries_settled(record, []) == 0


def test_a_patient_whose_note_names_a_carer_keeps_their_caregiver():
    record = {"mrn_no": "EV000000", "age": 40, "consultation_type": FOR_THEMSELVES,
              "expected_event_timeline": [{"event_index": 1,
                                           "encounter_summary": AS_THE_TEMPLATE_STAMPED_IT + "is seen today for a cough."}]}
    encounters = [{"metadata": {"event_index": 1},
                   "note": {"note": {"subjective": "His caregiver reports a cough."}}}]
    assert the_summaries_settled(record, encounters) == 0


def test_a_patient_who_gave_their_own_history_is_named():
    record = {"mrn_no": "EV000000", "age": 40, "consultation_type": FOR_THEMSELVES,
              "expected_event_timeline": [{"event_index": 1,
                                           "encounter_summary": AS_THE_TEMPLATE_STAMPED_IT + "is seen today for a cough."}]}
    encounters = [{"metadata": {"event_index": 1},
                   "note": {"note": {"subjective": "He reports a cough."}}}]
    assert the_summaries_settled(record, encounters) == 1
    assert record["expected_event_timeline"][0]["encounter_summary"] == (
        "Patient is seen today for a cough.")


def test_a_visit_the_chart_does_not_hold_keeps_its_caregiver():
    assert the_note_names_a_companion(None) is True


def test_a_settled_summary_changes_nothing_on_a_second_run():
    record = {"mrn_no": "EV000000", "age": 40, "consultation_type": FOR_THEMSELVES,
              "expected_event_timeline": [{"event_index": 1,
                                           "encounter_summary": AS_THE_TEMPLATE_STAMPED_IT + "is seen today for a cough."}]}
    encounters = [{"metadata": {"event_index": 1},
                   "note": {"note": {"subjective": "He reports a cough."}}}]
    assert the_summaries_settled(record, encounters) == 1
    assert the_summaries_settled(record, encounters) == 0


def test_a_quote_is_carried_into_the_segment_that_holds_it():
    held = {"sessions": [{"segments": [
        {"details": 'Back then: "Caregiver on the patient\'s behalf is seen today for a cough."'},
        {"details": "nothing quoted here"}]}]}
    quoted = {AS_THE_TEMPLATE_STAMPED_IT + "is seen today for a cough.":
              "Patient is seen today for a cough."}
    assert the_quotes_carried(held, quoted) == 1
    assert "Caregiver" not in held["sessions"][0]["segments"][0]["details"]


def test_a_quote_already_carried_is_left_alone():
    held = {"sessions": [{"segments": [{"details": 'Back then: "Patient is seen today for a cough."'}]}]}
    quoted = {AS_THE_TEMPLATE_STAMPED_IT + "is seen today for a cough.":
              "Patient is seen today for a cough."}
    assert the_quotes_carried(held, quoted) == 0
