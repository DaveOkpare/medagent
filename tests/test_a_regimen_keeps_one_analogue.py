"""A regimen keeps one nucleoside analogue.

Six records ordered both lamivudine and emtricitabine across their visits. Lamivudine was the
majority in all six, so the ten emtricitabine visits take it, at the dose their filtration rate gives
rather than emtricitabine's flat 200 mg.
"""

import json
import pathlib
import re

from sampling.let_a_regimen_keep_one_analogue import (
    A_DOSE_OF_THE_OTHER_ANALOGUE,
    A_WORKING_KIDNEYS_DOSE,
    RECORDS_ORDERING_BOTH,
    THE_ANALOGUE_THE_PROGRAMME_STOCKS,
    THE_OTHER_ANALOGUE,
    THE_VISITS_ON_THE_OTHER_ANALOGUE,
    VISITS_THAT_MOVE,
    the_analogue_named,
    the_order_settled,
    the_passage_renamed,
    the_prose_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}


def _emr(cohort):
    return json.loads((DATA_DIR / COHORTS[cohort][1]).read_text(encoding="utf-8"))


def test_no_record_orders_the_other_analogue_anywhere():
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    assert str(order.get("drug_name") or "").lower() != (
                        THE_OTHER_ANALOGUE.lower()), mrn


def test_no_record_names_the_other_analogue_in_prose():
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for encounter in encounters:
                for field, written in (((encounter.get("note") or {}).get("note")) or {}).items():
                    if isinstance(written, str):
                        assert THE_OTHER_ANALOGUE.lower() not in written.lower(), (
                            f"{mrn} [{field}]")


def test_the_class_the_docstring_counted_is_what_the_roster_names():
    assert len(THE_VISITS_ON_THE_OTHER_ANALOGUE) == VISITS_THAT_MOVE
    assert len({visit.mrn for visit in THE_VISITS_ON_THE_OTHER_ANALOGUE}) == RECORDS_ORDERING_BOTH


def test_every_moved_visit_now_orders_the_stocked_analogue_at_the_working_dose():
    for visit in THE_VISITS_ON_THE_OTHER_ANALOGUE:
        encounters = _emr(visit.cohort)[visit.mrn]
        encounter = next(one for one in encounters
                         if one["metadata"]["event_index"] == visit.at)
        found = [one for one in encounter.get("medications") or ()
                 if str(one.get("drug_name") or "") == THE_ANALOGUE_THE_PROGRAMME_STOCKS]
        assert len(found) == 1, f"{visit.mrn} visit {visit.at}"
        assert found[0]["dosage"] == A_WORKING_KIDNEYS_DOSE


def test_the_flat_dose_does_not_survive_beside_the_stocked_analogue():
    for visit in THE_VISITS_ON_THE_OTHER_ANALOGUE:
        encounters = _emr(visit.cohort)[visit.mrn]
        encounter = next(one for one in encounters
                         if one["metadata"]["event_index"] == visit.at)
        for field, written in (((encounter.get("note") or {}).get("note")) or {}).items():
            if not isinstance(written, str):
                continue
            found = re.search(rf"lamivudine[^.;\n]{{0,12}}?{A_DOSE_OF_THE_OTHER_ANALOGUE:g}"
                              rf"\s*[  ]?mg", written, re.IGNORECASE)
            assert not found, f"{visit.mrn} [{field}] {found.group(0) if found else ''}"


def test_the_dose_moves_across_the_corpus_own_narrow_space():
    assert the_passage_renamed("Emtricitabine 200 mg PO once daily") == (
        f"{THE_ANALOGUE_THE_PROGRAMME_STOCKS} {A_WORKING_KIDNEYS_DOSE:g} mg PO once daily")
    assert the_passage_renamed("emtricitabine 200 mg daily") == (
        f"{THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()} {A_WORKING_KIDNEYS_DOSE:g} mg daily")


def test_the_bare_name_moves_and_keeps_its_case():
    assert the_passage_renamed("tenofovir, emtricitabine and efavirenz") == (
        "tenofovir, lamivudine and efavirenz")
    assert the_passage_renamed("+ Emtricitabine +") == "+ Lamivudine +"


def test_the_name_keeps_the_case_it_replaces():
    assert the_analogue_named("Emtricitabine") == THE_ANALOGUE_THE_PROGRAMME_STOCKS
    assert the_analogue_named("emtricitabine") == THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()


def test_a_visit_with_no_other_analogue_is_left_alone():
    assert the_order_settled({}) == 0
    assert the_order_settled({"medications": [{"drug_name": "Lamivudine", "dosage": 300.0}]}) == 0
    assert the_prose_settled({}) == 0


def test_an_order_moves_once():
    encounter = {"medications": [{"drug_name": THE_OTHER_ANALOGUE,
                                  "dosage": A_DOSE_OF_THE_OTHER_ANALOGUE}]}
    assert the_order_settled(encounter) == 1
    assert the_order_settled(encounter) == 0
    assert encounter["medications"][0]["drug_name"] == THE_ANALOGUE_THE_PROGRAMME_STOCKS
    assert encounter["medications"][0]["dosage"] == A_WORKING_KIDNEYS_DOSE
