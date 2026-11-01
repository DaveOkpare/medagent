"""An order is one the visit that writes it can send home.

Nineteen intravenous orders repeated every six or eight hours at nine outpatient visits that send
the patient away before the second dose is due. Each is now the form that goes home: oral morphine
solution, oral ondansetron, rectal diazepam, and a single litre of Ringer's lactate run in clinic.
"""

import json
import pathlib

from sampling.let_an_order_be_one_the_visit_can_send_home import (
    AS_AN_ORDER_IS_SENT_HOME,
    AS_THE_PASSAGE_READS,
    AS_THE_WEIGHT_READS,
    A_DRIP,
    A_SINGLE_LITRE_IN_CLINIC,
    BY_MOUTH,
    ONCE_ONLY,
    ORDERS_NOBODY_IS_THERE_TO_GIVE,
    PER_RECTUM,
    RECORDS_THOSE_VISITS_SIT_IN,
    THE_VISITS_THEY_GO_HOME_FROM,
    VISITS_THEY_SIT_IN,
    the_orders_settled,
    the_reading_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
A_VISIT_THE_PATIENT_GOES_HOME_FROM = {"Outpatient Clinic", "Primary Health Centre",
                                      "Community / Home Visit", "Telemedicine"}
# A once-daily or weekly injection is given at a clinic the patient attends for it, which is
# ordinary outpatient parenteral therapy rather than a dose nobody is there to give.
A_SCHEDULE_A_CLINIC_ATTENDS_FOR = {"once daily", "once weekly", "once monthly", "once only",
                                   "on scheduled days", "every 24 hours"}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_visit(encounters, at):
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def test_no_repeating_drip_is_left_at_a_visit_the_patient_goes_home_from():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                metadata = encounter.get("metadata") or {}
                if metadata.get("setting") not in A_VISIT_THE_PATIENT_GOES_HOME_FROM:
                    continue
                for order in encounter.get("medications") or ():
                    if str(order.get("route") or "") != A_DRIP:
                        continue
                    assert str(order.get("frequency") or "").lower() in (
                        A_SCHEDULE_A_CLINIC_ATTENDS_FOR), (
                        f"{mrn} visit {metadata.get('event_index')} repeats "
                        f"{order.get('drug_name')} intravenously")


def test_the_class_the_docstring_counted_is_the_class_the_roster_names():
    assert len(THE_VISITS_THEY_GO_HOME_FROM) == VISITS_THEY_SIT_IN
    assert len({visit.mrn for visit in THE_VISITS_THEY_GO_HOME_FROM}) == (
        RECORDS_THOSE_VISITS_SIT_IN)


def test_every_named_visit_now_gives_each_drug_the_way_it_goes_home():
    moved = 0
    for visit in THE_VISITS_THEY_GO_HOME_FROM:
        _, emr = _cohort(visit.cohort)
        encounter = _the_visit(emr[visit.mrn], visit.at)
        assert encounter is not None, f"{visit.mrn} has no visit {visit.at}"
        for order in encounter.get("medications") or ():
            given = AS_AN_ORDER_IS_SENT_HOME.get(str(order.get("drug_name") or "").lower())
            if given is None:
                continue
            assert order["route"] == given.route
            if given.frequency is not None:
                assert order["frequency"] == given.frequency
            if given.duration is not None:
                assert order["duration"] == given.duration
            moved += 1
    assert moved == ORDERS_NOBODY_IS_THERE_TO_GIVE


def test_the_opioids_go_home_by_mouth():
    for visit in THE_VISITS_THEY_GO_HOME_FROM:
        _, emr = _cohort(visit.cohort)
        for order in _the_visit(emr[visit.mrn], visit.at).get("medications") or ():
            if "morphine" in str(order.get("drug_name") or "").lower():
                assert order["route"] == BY_MOUTH


def test_the_rescue_dose_goes_home_per_rectum():
    _, emr = _cohort("main")
    orders = _the_visit(emr["PT000421"], 8).get("medications") or ()
    diazepam = next(one for one in orders if one["drug_name"] == "diazepam")
    assert diazepam["route"] == PER_RECTUM


def test_the_fluid_stops_repeating():
    for visit in THE_VISITS_THEY_GO_HOME_FROM:
        _, emr = _cohort(visit.cohort)
        for order in _the_visit(emr[visit.mrn], visit.at).get("medications") or ():
            if str(order.get("drug_name") or "").lower() != "ringer's lactate":
                continue
            assert order["route"] == A_DRIP
            assert order["frequency"] == ONCE_ONLY
            assert order["duration"] == A_SINGLE_LITRE_IN_CLINIC


def test_no_passage_still_recites_what_the_visit_cannot_keep():
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        written = ((_the_visit(emr[row.mrn], row.at).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_the_weight_the_note_says_fell_has_fallen():
    for row in AS_THE_WEIGHT_READS:
        _, emr = _cohort(row.cohort)
        assert (_the_visit(emr[row.mrn], row.at).get("vitals") or {})["weight_kg"] == row.instead


def test_the_claimed_loss_is_the_difference_from_the_visit_before():
    _, emr = _cohort("main")
    before = (_the_visit(emr["PT000209"], 20).get("vitals") or {})["weight_kg"]
    after = (_the_visit(emr["PT000209"], 21).get("vitals") or {})["weight_kg"]
    assert before - after == 4.0


def test_a_visit_with_no_orders_is_left_alone():
    assert the_orders_settled({}) == 0
    assert the_orders_settled({"medications": []}) == 0


def test_a_drug_the_table_does_not_name_is_left_on_its_drip():
    encounter = {"medications": [{"drug_name": "ceftriaxone", "route": A_DRIP,
                                  "frequency": "once daily", "duration": "10-14 days"}]}
    assert the_orders_settled(encounter) == 0
    assert encounter["medications"][0]["route"] == A_DRIP


def test_an_order_already_by_mouth_is_left_alone():
    encounter = {"medications": [{"drug_name": "morphine", "route": BY_MOUTH,
                                  "frequency": "every 6 hours", "duration": "48 hours"}]}
    assert the_orders_settled(encounter) == 0


def test_an_order_moves_once():
    encounter = {"medications": [{"drug_name": "morphine", "route": A_DRIP,
                                  "frequency": "every 6 hours", "duration": "48 hours"}]}
    assert the_orders_settled(encounter) == 1
    assert the_orders_settled(encounter) == 0
    assert encounter["medications"][0]["frequency"] == "every 6 hours"


def test_a_reading_that_has_already_moved_is_left_alone():
    row = AS_THE_WEIGHT_READS[0]
    assert the_reading_settled([{"metadata": {"event_index": row.at},
                                 "vitals": {"weight_kg": row.instead}}], row) == 0


def test_a_record_without_the_visit_is_left_alone():
    assert the_reading_settled([], AS_THE_WEIGHT_READS[0]) == 0
