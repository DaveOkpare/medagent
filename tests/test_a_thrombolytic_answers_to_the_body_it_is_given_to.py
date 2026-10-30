"""A thrombolytic answers to the body it is given to.

Covers `let_a_thrombolytic_answer_to_the_body_it_is_given_to`: ten tenecteplase boluses charted at a
flat 40 mg regardless of weight, one alteplase at 1.4 mg/kg for a stroke, and four orders written
in the wrong size, unit or length.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_thrombolytic_answer_to_the_body_it_is_given_to import (
    ALTEPLASE_ORDERS_ABOVE_THE_PER_KG_DOSE,
    AND_NEVER_MORE_THAN,
    AN_ALTEPLASE_STROKE_DOSE_PER_KG,
    AS_THE_BOLUS_SHOULD_READ,
    AS_THE_ORDER_SHOULD_READ,
    AS_THE_PASSAGE_SHOULD_READ,
    ASPIRIN_LOADING_DOSES_THAT_ARE_CORRECT,
    A_TENECTEPLASE_BAND,
    OF_THOSE_GIVEN_TENECTEPLASE,
    ORDERS_IN_THE_WRONG_SIZE_OR_LENGTH,
    RECORDS_THROMBOLYSED,
    TENECTEPLASE_ORDERS_IGNORING_THE_BAND,
    THE_HEAVIEST_TENECTEPLASE_DOSE,
    the_alteplase_dose_for,
    the_tenecteplase_dose_for,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}
A_THROMBOLYTIC = re.compile(r"tenecteplase|alteplase|streptokinase", re.I)
A_STROKE = re.compile(r"stroke|cerebrovascular|cerebral infarct", re.I)
# Aspirin at a loading dose, which is correct and is left alone.
A_LOADING_DOSE = (300.0, 325.0)


def the_cohorts():
    """Every cohort as its patients by number and its charts."""
    for cohort, (patient_file, chart_file) in COHORT_FILES.items():
        patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        yield (cohort,
               {patient["mrn_no"]: patient for patient in patients},
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))


def the_thrombolysis_orders():
    """Each thrombolytic order, with the visit's weight and whether it was given for a stroke."""
    for _, patients, charts in the_cohorts():
        for mrn, events in charts.items():
            for visit in events if isinstance(events, list) else []:
                metadata = visit.get("metadata") or {}
                weight = ((visit.get("vitals") or {}).get("weight_kg")
                          or (patients.get(mrn) or {}).get("weight_kg"))
                named = (str(metadata.get("linked_condition") or "") + " " +
                         " ".join(str(item.get("name") or "")
                                  for item in metadata.get("diagnoses") or []))
                for order in visit.get("medications") or []:
                    if A_THROMBOLYTIC.search(str(order.get("drug_name") or "")):
                        yield (mrn, metadata.get("event_index"), order, weight,
                               bool(A_STROKE.search(named)))


def test_the_rosters_hold_what_was_measured():
    """The rosters are the counts the docstring reports."""
    assert (len(AS_THE_BOLUS_SHOULD_READ)
            == TENECTEPLASE_ORDERS_IGNORING_THE_BAND + ALTEPLASE_ORDERS_ABOVE_THE_PER_KG_DOSE)
    assert len(AS_THE_ORDER_SHOULD_READ) == ORDERS_IN_THE_WRONG_SIZE_OR_LENGTH


def test_the_corpus_thrombolyses_the_records_the_docstring_counted():
    """The population is still fifteen records, fourteen of them given tenecteplase."""
    held = list(the_thrombolysis_orders())
    assert len({mrn for mrn, _, _, _, _ in held}) == RECORDS_THROMBOLYSED
    tenecteplase = {mrn for mrn, _, order, _, _ in held
                    if "tenecteplase" in str(order.get("drug_name") or "").lower()}
    assert len(tenecteplase) == OF_THOSE_GIVEN_TENECTEPLASE


def test_every_tenecteplase_dose_is_the_band_its_weight_earns():
    """No bolus is a flat dose any more: each one is the step its own weight falls in."""
    astray = []
    for mrn, index, order, weight, _ in the_thrombolysis_orders():
        if "tenecteplase" not in str(order.get("drug_name") or "").lower() or not weight:
            continue
        wanted = the_tenecteplase_dose_for(float(weight))
        if abs(float(order.get("dosage") or 0) - wanted) > 0.01:
            astray.append((mrn, index, order.get("dosage"), weight, wanted))
    assert astray == []


def test_no_alteplase_for_a_stroke_exceeds_the_per_kg_dose():
    """Alteplase for an acute ischaemic stroke is 0.9 mg/kg, capped at 90 mg."""
    astray = []
    for mrn, index, order, weight, stroke in the_thrombolysis_orders():
        if "alteplase" not in str(order.get("drug_name") or "").lower() or not stroke or not weight:
            continue
        if float(order.get("dosage") or 0) > the_alteplase_dose_for(float(weight)) + 0.5:
            astray.append((mrn, index, order.get("dosage"), weight))
    assert astray == []


def test_the_band_is_a_step_function_of_weight():
    """Each band is the dose for a weight under its ceiling, and above the last one it is flat."""
    assert the_tenecteplase_dose_for(44.6) == 30.0
    assert the_tenecteplase_dose_for(59.9) == 30.0
    assert the_tenecteplase_dose_for(60.0) == 35.0
    assert the_tenecteplase_dose_for(69.9) == 35.0
    assert the_tenecteplase_dose_for(70.0) == 40.0
    assert the_tenecteplase_dose_for(83.1) == 45.0
    assert the_tenecteplase_dose_for(120.0) == THE_HEAVIEST_TENECTEPLASE_DOSE
    assert [dose for _, dose in A_TENECTEPLASE_BAND] == sorted(dose for _, dose in A_TENECTEPLASE_BAND)


def test_the_alteplase_rule_is_the_one_the_note_states():
    """0.9 mg/kg capped at 90 mg, which is what the patient's own plan says to prepare."""
    assert the_alteplase_dose_for(61.1) == 55
    assert the_alteplase_dose_for(200.0) == AND_NEVER_MORE_THAN
    assert AN_ALTEPLASE_STROKE_DOSE_PER_KG == 0.9
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    note = ((the_visit_of(charts["PT001227"], "PT001227", 1).get("note") or {}).get("note")) or {}
    assert "0.9" in str(note.get("plan") or "")


def test_no_note_recites_a_dose_its_order_no_longer_gives():
    """The daily notes and the discharge lists carry the repaired figure, not the old one."""
    for cohort, _, charts in the_cohorts():
        for row in AS_THE_BOLUS_SHOULD_READ:
            if row.cohort != cohort:
                continue
            note = ((the_visit_of(charts[row.mrn], row.mrn, row.index).get("note") or {}).get("note")) or {}
            written = " ".join(str(value) for value in note.values())
            stale = re.search(rf"{row.drug}[^.;]{{0,12}}{row.was:g}\s*mg", written, re.I)
            assert stale is None, f"{row.mrn} E{row.index}: {stale.group(0)}"


def test_no_highlight_recites_a_dose_its_order_no_longer_gives():
    """Nor does the medication highlight."""
    for cohort, patients, _ in the_cohorts():
        for row in AS_THE_BOLUS_SHOULD_READ:
            if row.cohort != cohort:
                continue
            for entry in patients[row.mrn].get("expected_event_timeline") or []:
                if entry.get("event_index") != row.index:
                    continue
                for highlight in (entry.get("key_highlights") or {}).get("medication_highlights") or []:
                    assert f"{row.drug} {row.was:g} mg" not in str(highlight), row.mrn


def test_the_aspirin_that_races_the_thrombolysis_now_waits_for_it():
    """Antiplatelet therapy is withheld for 24 hours after thrombolysis, and the plan says so."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    note = ((the_visit_of(charts["PT001227"], "PT001227", 1).get("note") or {}).get("note")) or {}
    plan = str(note.get("plan") or "")
    assert "Withhold aspirin for 24 hours" in plan
    assert "Give aspirin 325 mg PO loading dose now" not in plan


def test_no_aspirin_order_is_at_an_anti_inflammatory_dose():
    """2 g daily is four times the maximum analgesic dose and twenty times the cardiac one."""
    astray = []
    for _, _, charts in the_cohorts():
        for mrn, events in charts.items():
            for visit in events if isinstance(events, list) else []:
                for order in visit.get("medications") or []:
                    if not re.search(r"aspirin|acetylsalicylic", str(order.get("drug_name") or ""), re.I):
                        continue
                    milligrams = (float(order.get("dosage") or 0)
                                  * (1000 if str(order.get("dosage_unit")).lower() == "g" else 1))
                    if milligrams > max(A_LOADING_DOSE):
                        astray.append((mrn, (visit.get("metadata") or {}).get("event_index"), milligrams))
    assert astray == []


def test_no_aspirin_loading_dose_runs_indefinitely():
    """A 300 mg dose is a load: it runs for days, then steps down."""
    astray = []
    for _, _, charts in the_cohorts():
        for mrn, events in charts.items():
            for visit in events if isinstance(events, list) else []:
                for order in visit.get("medications") or []:
                    if not re.search(r"aspirin|acetylsalicylic", str(order.get("drug_name") or ""), re.I):
                        continue
                    if float(order.get("dosage") or 0) not in A_LOADING_DOSE:
                        continue
                    duration = str(order.get("duration") or "")
                    if re.search(r"indefinite|long-term|ongoing", duration, re.I) and "then" not in duration:
                        astray.append((mrn, (visit.get("metadata") or {}).get("event_index"), duration))
    assert astray == []


def test_the_aspirin_loading_doses_that_are_correct_are_left_alone():
    """Eighty-two orders at 300 or 325 mg are the loading dose and stay."""
    counted = 0
    for _, _, charts in the_cohorts():
        for events in charts.values():
            for visit in events if isinstance(events, list) else []:
                for order in visit.get("medications") or []:
                    if not re.search(r"aspirin|acetylsalicylic", str(order.get("drug_name") or ""), re.I):
                        continue
                    if float(order.get("dosage") or 0) in A_LOADING_DOSE:
                        counted += 1
    assert counted == ASPIRIN_LOADING_DOSES_THAT_ARE_CORRECT


def test_no_inhaled_bronchodilator_is_charted_in_a_nebuliser_overdose():
    """Nebulised salbutamol is 2.5 to 5 mg; an inhaler is counted in puffs, not milligrams."""
    astray = []
    for _, _, charts in the_cohorts():
        for mrn, events in charts.items():
            for visit in events if isinstance(events, list) else []:
                for order in visit.get("medications") or []:
                    name = str(order.get("drug_name") or "").lower()
                    if not re.search(r"albuterol|salbutamol", name):
                        continue
                    if str(order.get("dosage_unit")).lower() != "mg":
                        continue
                    if float(order.get("dosage") or 0) > 5.0:
                        astray.append((mrn, (visit.get("metadata") or {}).get("event_index"),
                                       order.get("dosage"), name))
    assert astray == []


def test_the_withdrawn_order_is_gone_and_the_rest_of_the_visit_is_not():
    """Her aspirin comes off the visit; the apixaban and the diuretic stay."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    orders = the_visit_of(charts["PT000278"], "PT000278", 18).get("medications") or []
    names = " ".join(str(order.get("drug_name") or "").lower() for order in orders)
    assert "acetylsalicylic" not in names
    assert "apixaban" in names
    assert "furosemide" in names


def test_a_weight_the_chart_no_longer_records_is_refused():
    """A row whose dose was read from a weight the chart has changed is refused, not applied."""
    from sampling.let_a_thrombolytic_answer_to_the_body_it_is_given_to import the_weight_agrees
    row = AS_THE_BOLUS_SHOULD_READ[0]
    with pytest.raises(ValueError, match="weighs"):
        the_weight_agrees({"vitals": {"weight_kg": 99.0}}, row)


def test_a_dose_the_band_does_not_give_is_refused():
    """And a row whose replacement the band does not produce."""
    from sampling.let_a_thrombolytic_answer_to_the_body_it_is_given_to import the_weight_agrees
    row = AS_THE_BOLUS_SHOULD_READ[0]._replace(instead=50.0)
    with pytest.raises(ValueError, match="earns"):
        the_weight_agrees({"vitals": {"weight_kg": row.weight}}, row)


def test_every_repaired_sentence_reads_the_new_way():
    """Each hand-written sentence on the roster holds its replacement."""
    for cohort, _, charts in the_cohorts():
        for row in AS_THE_PASSAGE_SHOULD_READ:
            if row.cohort != cohort:
                continue
            note = ((the_visit_of(charts[row.mrn], row.mrn, row.index).get("note") or {}).get("note")) or {}
            assert row.instead in str(note.get(row.field) or ""), f"{row.mrn} E{row.index}"
