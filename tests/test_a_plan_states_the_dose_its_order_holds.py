"""A plan states the dose its own order holds, and an order the dose its body can take.

Covers `let_a_plan_state_the_dose_its_order_holds`.
"""

import re
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_plan_state_the_dose_its_order_holds import (
    A_CEFIXIME_PLAN, THE_ORDERS, THE_PLANS, OrderRow, correct, the_cefixime_order_settled, the_cefixime_plan_restated,
    the_order_moved)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _visit(mrn, event_index, plan="", *orders):
    return {"metadata": {"mrn_no": mrn, "event_index": event_index}, "medications": list(orders),
            "note": {"note": {"plan": plan}}}


def _order(drug, dosage, frequency="once daily", unit="mg"):
    return {"drug_name": drug, "dosage": dosage, "dosage_unit": unit, "frequency": frequency}


def test_a_cefixime_template_takes_the_orders_dose_and_keeps_the_spacing_the_note_used():
    assert the_cefixime_plan_restated("cefixime 100\u202fmg PO twice daily for 5\u202fdays") \
        == "cefixime 200\u202fmg PO twice daily for 5\u202fdays"
    assert the_cefixime_plan_restated("cefixime 100 milligrams taken orally twice daily for five days") \
        == "cefixime 200 milligrams taken orally twice daily for five days"


def test_a_plan_that_followed_the_old_order_follows_the_new_schedule():
    assert the_cefixime_plan_restated("Cefixime 200 mg PO daily x7 days") == "Cefixime 200 mg PO twice daily x5 days"
    assert the_cefixime_plan_restated("cefixime 200 mg PO once daily for 7 days") == "cefixime 200 mg PO twice daily for 5 days"
    assert the_cefixime_plan_restated("cefixime 200 mg orally once daily for seven days") == "cefixime 200 mg orally twice daily for five days"


def test_a_cefixime_plan_that_already_matches_its_order_is_left():
    assert the_cefixime_plan_restated("cefixime 200 mg orally twice daily for five days") \
        == "cefixime 200 mg orally twice daily for five days"


def test_the_cefixime_order_takes_the_schedule_the_plan_states_and_only_that_order():
    visit = _visit("X", 1, "cefixime 100 mg PO twice daily for 5 days", _order("cefixime", 200.0))
    other = _visit("X", 2, "cefixime 100 mg PO twice daily for 5 days", _order("cefixime", 400.0))
    visit["medications"][0]["duration"] = "7 days"
    assert the_cefixime_order_settled(visit) == 1
    assert (visit["medications"][0]["frequency"], visit["medications"][0]["duration"]) == ("twice daily", "5 days")
    assert the_cefixime_order_settled(other) == 0


def test_the_cefixime_rule_applies_only_beside_the_order_it_matches():
    matching = _visit("X", 1, "cefixime 100 mg PO twice daily for 5 days", _order("cefixime", 200.0))
    matching["medications"][0]["duration"] = "7 days"
    other = _visit("X", 2, "cefixime 100 mg PO twice daily for 5 days", _order("cefixime", 400.0))
    correct({"expected_event_timeline": []}, [matching, other])
    assert "200 mg PO twice daily for 5 days" in matching["note"]["note"]["plan"]
    assert "100 mg PO twice daily" in other["note"]["note"]["plan"]


def test_a_childs_order_moves_to_the_dose_the_plan_states():
    visit = _visit("PT000744", 1, "", _order("omeprazole", 40.0))
    assert the_order_moved(visit, THE_ORDERS[0]) == (40.0, "once daily")
    assert visit["medications"][0]["dosage"] == 10.0
    assert the_order_moved(visit, THE_ORDERS[0]) is None


def test_an_orders_frequency_moves_with_its_dose_where_the_row_says_so():
    visit = _visit("PT000275", 5, "", _order("ceftriaxone", 2.0, unit="g"))
    row = next(r for r in THE_ORDERS if r.mrn == "PT000275")
    the_order_moved(visit, row)
    assert (visit["medications"][0]["dosage"], visit["medications"][0]["frequency"]) == (1.0, "every 12 hours")


def test_a_row_for_another_visit_does_not_move_an_order():
    assert the_order_moved(_visit("PT000001", 1, "", _order("omeprazole", 40.0)), THE_ORDERS[0]) is None


def test_the_timeline_follows_a_moved_order_dose_and_frequency():
    entry = {"event_index": 5, "key_highlights": {"medication_highlights": ["ceftriaxone 2 g once daily", "diazepam 6 mg as needed"]}}
    visit = _visit("PT000275", 5, "", _order("ceftriaxone", 2.0, unit="g"))
    assert correct({"expected_event_timeline": [entry]}, [visit])["timeline passages following an order"] == 1
    assert entry["key_highlights"]["medication_highlights"] == ["ceftriaxone 1 g every 12 hours", "diazepam 6 mg as needed"]


def test_a_plan_phrase_is_restated_where_its_visit_holds_it_and_a_second_run_settles():
    visit = _visit("PT001022", 1, "gentamicin 480 mg once daily dosed at 5 mg/kg")
    assert correct({"expected_event_timeline": []}, [visit])["plan passages restated to the order"] == 1
    assert visit["note"]["note"]["plan"] == "gentamicin 300 mg once daily dosed at 5 mg/kg"
    assert correct({"expected_event_timeline": []}, [visit]) == {}


def test_every_row_states_a_plan_figure_different_from_its_replacement():
    for _, _, was, now in THE_PLANS:
        assert was != now
    assert all(isinstance(row, OrderRow) for row in THE_ORDERS)


def test_no_stored_visit_states_one_of_the_plan_figures_its_order_denies():
    stale = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for mrn, chart in read(DATA_DIR / charts_file).items():
            for visit in chart:
                text = str((visit.get("note") or {}).get("note"))
                orders_cefixime = any(str(o.get("drug_name")).lower() == "cefixime" and o.get("dosage") == 200.0
                                      for o in visit["medications"])
                if orders_cefixime and (A_CEFIXIME_PLAN.search(text) or the_cefixime_plan_restated(text) != text):
                    stale.append((mrn, visit["metadata"]["event_index"], "cefixime"))
                for plan_mrn, event_index, was, _ in THE_PLANS:
                    if (mrn, visit["metadata"]["event_index"]) == (plan_mrn, event_index) \
                            and re.search(re.escape(was).replace(r"\ ", "[   ]"), text):
                        stale.append((mrn, event_index, was))
    assert stale == []


def test_the_orders_the_pass_moved_hold_the_doses_its_plans_state():
    held = {}
    for mrn, chart in read(DATA_DIR / "emr.json").items():
        for visit in chart:
            for row in THE_ORDERS:
                if (mrn, visit["metadata"]["event_index"]) == (row.mrn, row.event_index):
                    held[(row.mrn, row.drug)] = [o["dosage"] for o in visit["medications"]
                                                 if str(o["drug_name"]).lower() == row.drug]
    assert all(held[(row.mrn, row.drug)] == [row.dosage] for row in THE_ORDERS)
