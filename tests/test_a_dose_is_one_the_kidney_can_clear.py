"""A dose is one the kidney the record measures can clear.

A hundred and twelve orders across nineteen records asked more of the kidney than the filtration
rate on their own panel could give. The ladder that settles them is held down here, and so is the
figure the class was measured at, because a dose that drifts back up should fail rather than go
quiet.
"""

import json
import pathlib
import re

from sampling.let_a_dose_be_one_the_kidney_can_clear import (
    AS_AN_ORDER_IS_REPLACED,
    AS_A_COMBINATION_IS_SEPARATED,
    AS_A_SCHEDULE_IS_STRETCHED,
    A_DRUG_WITH_NO_REDUCED_DOSE_IS_REPLACED_UNDER,
    A_SCHEDULE_A_FAILING_KIDNEY_STRETCHES,
    A_SCHEDULE_IS_STRETCHED_UNDER,
    AS_THE_CLAIM_READS,
    AS_THE_HIGHLIGHTS_READ,
    AS_THE_UNRECHECKED_HIGHLIGHT_READS,
    AS_THE_UNRECHECKED_VISIT_READS,
    A_DRUG_AN_INJURED_KIDNEY_FORBIDS,
    A_READING_NOBODY_RECHECKED,
    THE_ANALOGUE_IN_A_COMBINATION,
    THE_ANALOGUE_THE_PROGRAMME_STOCKS,
    THE_ANTIHYPERTENSIVE_THE_PLAN_MAINTAINS,
    THE_LADDER_REACHES_UNDER,
    THE_VISIT_THAT_DID_NOT_LOOK,
    it_moves_the_backbone,
    the_combination_separated,
    the_dose_the_clearance_allows,
    the_doses_over_the_clearance,
    the_filtration_rate_at,
    the_passage_redosed,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# What the corpus held before the repair, which is the population the ladder was measured against:
# a hundred and twelve orders in nineteen records. What is held after it is the roster below, which
# fails if a row is dropped rather than going quiet.
PASSAGES_RETYPED_BY_HAND = 21
COMBINATION_HIGHLIGHTS_SEPARATED = 5
# Orders no dose of the drug would make safe, which are replaced rather than reduced: two
# nitrofurantoins for a cystitis at a clearance the drug cannot reach the urine at, and a
# colchicine for a gout flare at a clearance of five, in a visit whose own assessment called the
# kidney preserved.
ORDERS_REPLACED_RATHER_THAN_REDUCED = 3
# The dose each rung of the lamivudine ladder gives, read at the clearance that opens it and at the
# clearance just below the next one.
THE_LADDER_READ_AT_ITS_EDGES = ((0.0, 25.0), (4.9, 25.0), (5.0, 50.0), (14.9, 50.0),
                                (15.0, 100.0), (29.9, 100.0), (30.0, 150.0), (49.9, 150.0),
                                (50.0, 300.0), (120.0, 300.0))
A_NARROW_NO_BREAK_SPACE = " "


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _every_visit():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            encounters = emr.get(str(patient["mrn_no"])) or []
            for encounter in encounters:
                yield patient, encounters, encounter


def test_no_order_asks_more_of_the_kidney_than_its_own_panel_allows():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        assert the_doses_over_the_clearance(patients, emr) == []


def test_the_ladder_gives_one_dose_at_every_rung_and_at_both_its_edges():
    for rate, dose in THE_LADDER_READ_AT_ITS_EDGES:
        assert the_dose_the_clearance_allows(rate) == dose, rate


def test_no_combination_tablet_is_ordered_below_the_clearance_that_forbids_one():
    for _, encounters, encounter in _every_visit():
        rate = the_filtration_rate_at(encounters, encounter)
        if rate is None or rate >= THE_LADDER_REACHES_UNDER:
            continue
        for order in encounter.get("medications") or ():
            assert str(order.get("drug_name") or "").strip().lower() \
                not in AS_A_COMBINATION_IS_SEPARATED, (
                    encounter["metadata"]["mrn_no"], encounter["metadata"]["event_index"])


def test_separating_a_combination_leaves_every_component_ordered_in_milligrams():
    for named, components in AS_A_COMBINATION_IS_SEPARATED.items():
        visit = _a_visit("-1 days", [9])
        visit["medications"] = [{"drug_name": named, "dosage": 1.0, "dosage_unit": "tablet",
                                 "route": "oral", "frequency": "once daily"}]
        assert the_combination_separated(visit, 9.0) == 1, named
        assert len(visit["medications"]) == len(components), named
        for order, component in zip(visit["medications"], components):
            assert order["dosage_unit"] == "mg"
            if component.named == THE_ANALOGUE_IN_A_COMBINATION:
                assert order["drug_name"] == THE_ANALOGUE_THE_PROGRAMME_STOCKS
                assert order["dosage"] == the_dose_the_clearance_allows(9.0)
            else:
                assert order["drug_name"] == component.named
                assert order["dosage"] == component.dose
            assert order["frequency"] == "once daily"


def test_separating_a_combination_leaves_the_other_orders_where_they_were():
    visit = _a_visit("-1 days", [9])
    visit["medications"] = [{"drug_name": "furosemide", "dosage": 40.0, "dosage_unit": "mg",
                             "frequency": "once daily"},
                            {"drug_name": "abacavir/lamivudine/dolutegravir", "dosage": 1.0,
                             "dosage_unit": "tablet", "frequency": "once daily"},
                            {"drug_name": "omeprazole", "dosage": 40.0, "dosage_unit": "mg",
                             "frequency": "once daily"}]
    the_combination_separated(visit, 9.0)
    assert [one["drug_name"] for one in visit["medications"]] == [
        "furosemide", "abacavir", THE_ANALOGUE_THE_PROGRAMME_STOCKS, "dolutegravir", "omeprazole"]


def test_a_combination_above_the_ladder_is_left_whole():
    visit = _a_visit("-1 days", [90])
    visit["medications"] = [{"drug_name": "abacavir/lamivudine/dolutegravir", "dosage": 1.0,
                             "dosage_unit": "tablet", "frequency": "once daily"}]
    assert the_combination_separated(visit, 90.0) == 0
    assert len(visit["medications"]) == 1


def test_no_order_names_the_interchangeable_analogue_below_the_ladder():
    for _, encounters, encounter in _every_visit():
        rate = the_filtration_rate_at(encounters, encounter)
        if rate is None or rate >= THE_LADDER_REACHES_UNDER:
            continue
        for order in encounter.get("medications") or ():
            assert "emtricitabine" not in str(order.get("drug_name") or "").lower(), (
                encounter["metadata"]["mrn_no"], encounter["metadata"]["event_index"])


def test_every_retyped_claim_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_CLAIM_READS + AS_THE_UNRECHECKED_VISIT_READS:
        _, emr = _cohort(row.cohort)
        visit = next((one for one in emr.get(row.mrn) or []
                      if one["metadata"]["event_index"] == row.at), None)
        assert visit is not None, (row.mrn, row.at)
        written = str((visit["note"]["note"] or {}).get(row.field) or "")
        assert row.was not in written, (row.mrn, row.at, row.field)
        assert row.instead in written, (row.mrn, row.at, row.field)


def test_no_retyped_claim_overlaps_the_reading_that_replaces_it():
    for row in AS_THE_CLAIM_READS + AS_THE_UNRECHECKED_VISIT_READS:
        assert row.was not in row.instead, row.was


def test_no_highlight_names_a_combination_the_orders_beneath_it_took_apart():
    for row in AS_THE_HIGHLIGHTS_READ:
        patients, _ = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        entry = next(one for one in patient["expected_event_timeline"]
                     if one["event_index"] == row.at)
        listed = entry["key_highlights"]["medication_highlights"]
        assert row.was not in listed, (row.mrn, row.at)
        for one in row.instead:
            assert one in listed, (row.mrn, row.at, one)


A_DOSE_OF_THE_ANALOGUE = re.compile(
    rf"\b(?:lamivudine|3TC)[\s{A_NARROW_NO_BREAK_SPACE} ]+(\d{{2,3}})"
    rf"[\s{A_NARROW_NO_BREAK_SPACE} ]*mg\b", re.IGNORECASE)


def test_no_highlight_states_a_dose_of_the_backbone_its_clearance_forbids():
    for patient, encounters, encounter in _every_visit():
        rate = the_filtration_rate_at(encounters, encounter)
        if rate is None or rate >= THE_LADDER_REACHES_UNDER:
            continue
        at = encounter["metadata"]["event_index"]
        entry = next((one for one in patient.get("expected_event_timeline") or ()
                      if one.get("event_index") == at), None)
        for one in ((entry or {}).get("key_highlights") or {}).get("medication_highlights") or ():
            for found in A_DOSE_OF_THE_ANALOGUE.finditer(str(one)):
                assert float(found.group(1)) <= the_dose_the_clearance_allows(rate), (
                    patient["mrn_no"], at, one)


def test_the_drug_the_injured_kidney_forbids_is_no_longer_ordered():
    patients, emr = _cohort("eval")
    visit = next(one for one in emr[A_READING_NOBODY_RECHECKED]
                 if one["metadata"]["event_index"] == THE_VISIT_THAT_DID_NOT_LOOK)
    ordered = [str(one.get("drug_name") or "").lower() for one in visit["medications"]]
    assert A_DRUG_AN_INJURED_KIDNEY_FORBIDS not in ordered
    assert THE_ANTIHYPERTENSIVE_THE_PLAN_MAINTAINS in ordered
    patient = next(one for one in patients
                   if str(one["mrn_no"]) == A_READING_NOBODY_RECHECKED)
    entry = next(one for one in patient["expected_event_timeline"]
                 if one["event_index"] == THE_VISIT_THAT_DID_NOT_LOOK)
    was, instead = AS_THE_UNRECHECKED_HIGHLIGHT_READS
    listed = entry["key_highlights"]["medication_highlights"]
    assert was not in listed
    assert instead in listed


def test_the_hand_rosters_still_hold_every_row_they_were_written_with():
    assert len(AS_THE_CLAIM_READS) + len(AS_THE_UNRECHECKED_VISIT_READS) \
        == PASSAGES_RETYPED_BY_HAND
    assert len(AS_THE_HIGHLIGHTS_READ) == COMBINATION_HIGHLIGHTS_SEPARATED
    assert len(AS_AN_ORDER_IS_REPLACED) == ORDERS_REPLACED_RATHER_THAN_REDUCED


def test_no_drug_a_failing_kidney_forbids_outright_is_still_ordered():
    """Nitrofurantoin and colchicine have no reduced dose, only a replacement."""
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            encounters = emr.get(str(patient["mrn_no"])) or []
            for encounter in encounters:
                rate = the_filtration_rate_at(encounters, encounter)
                if rate is None or rate >= A_DRUG_WITH_NO_REDUCED_DOSE_IS_REPLACED_UNDER:
                    continue
                for order in encounter.get("medications") or ():
                    named = str(order.get("drug_name") or "").lower()
                    assert "nitrofurantoin" not in named, (patient["mrn_no"], named)
                    assert "colchicine" not in named, (patient["mrn_no"], named)


def test_no_schedule_a_failing_kidney_stretches_is_still_twice_daily():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            encounters = emr.get(str(patient["mrn_no"])) or []
            for encounter in encounters:
                rate = the_filtration_rate_at(encounters, encounter)
                if rate is None or rate >= A_SCHEDULE_IS_STRETCHED_UNDER:
                    continue
                for order in encounter.get("medications") or ():
                    if not A_SCHEDULE_A_FAILING_KIDNEY_STRETCHES.match(
                            str(order.get("drug_name") or "").strip()):
                        continue
                    assert str(order.get("frequency")) not in AS_A_SCHEDULE_IS_STRETCHED, (
                        patient["mrn_no"], encounter["metadata"]["event_index"],
                        order.get("frequency"))


def _a_visit(offset, rates):
    return {"metadata": {"date_offset": offset, "event_index": 1, "mrn_no": "PT000000"},
            "lab_results": [{"metrics": [
                {"name": "Estimated Glomerular Filtration Rate",
                 "observed_value": f"{rate} mL/min/1.73m2"} for rate in rates]}]}


def test_the_rate_at_a_visit_is_the_last_figure_of_the_nearest_visit_that_measured_one():
    """A visit that measures a falling series ends on the treated value, not on the worst one."""
    recovering = _a_visit("-60 days", [28, 34, 48, 63, 79])
    later = {"metadata": {"date_offset": "-10 days", "event_index": 2, "mrn_no": "PT000000"}}
    assert the_filtration_rate_at([recovering, later], later) == 79.0
    assert the_filtration_rate_at([recovering, later], recovering) == 79.0


def test_the_rate_at_a_visit_ignores_a_reading_taken_after_it():
    earlier = {"metadata": {"date_offset": "-90 days", "event_index": 1, "mrn_no": "PT000000"}}
    measured = _a_visit("-10 days", [9])
    assert the_filtration_rate_at([earlier, measured], earlier) is None
    assert the_filtration_rate_at([earlier, measured], measured) == 9.0


def test_a_record_that_measures_nothing_has_no_rate():
    alone = {"metadata": {"date_offset": "-1 days", "event_index": 1, "mrn_no": "PT000000"}}
    assert the_filtration_rate_at([alone], alone) is None


def test_a_record_with_no_analogue_does_not_move_its_backbone():
    assert not it_moves_the_backbone([_a_visit("-1 days", [9])])


def test_a_record_ordering_the_analogue_below_the_ladder_moves_its_backbone():
    visit = _a_visit("-1 days", [9])
    visit["medications"] = [{"drug_name": "Lamivudine", "dosage": 300.0, "dosage_unit": "mg",
                             "frequency": "once daily"}]
    assert it_moves_the_backbone([visit])


def test_a_passage_keeps_the_dose_of_a_drug_this_visit_did_not_move():
    said = "fluconazole 200 mg once daily and enoxaparin 40 mg subcutaneously"
    assert the_passage_redosed(said, 9.0, []) == said


def test_a_passage_redoses_only_the_episode_drug_whose_order_moved():
    said = "fluconazole 200 mg once daily and enoxaparin 40 mg subcutaneously"
    assert the_passage_redosed(said, 9.0, ["fluconazole"]) == (
        "fluconazole 100 mg once daily and enoxaparin 40 mg subcutaneously")


def test_a_redosed_passage_keeps_the_space_the_note_was_written_with():
    said = f"lamivudine 300{A_NARROW_NO_BREAK_SPACE}mg once daily"
    settled = the_passage_redosed(said, 9.0, [THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()])
    assert settled == f"lamivudine 50{A_NARROW_NO_BREAK_SPACE}mg once daily"


def test_a_renamed_backbone_is_redosed_in_the_same_reading():
    """The bug that left one plan reading "Lamivudine 300 mg" for a whole extra run."""
    said = "Emtricitabine 300 mg PO daily"
    settled = the_passage_redosed(said, 20.0, [THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()])
    assert settled == "Lamivudine 100 mg PO daily"


def test_a_renamed_backbone_keeps_the_case_the_name_it_replaces_had():
    moved = [THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()]
    assert the_passage_redosed("emtricitabine and efavirenz", 20.0, moved) \
        == "lamivudine and efavirenz"
    assert the_passage_redosed("TDF/FTC/EFV", 20.0, moved) == "TDF/3TC/EFV"


def test_an_empty_passage_is_left_alone():
    assert the_passage_redosed("", 9.0, ["fluconazole"]) == ""
