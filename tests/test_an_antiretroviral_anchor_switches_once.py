"""An antiretroviral anchor switches once, the way a programme switches it.

Five records alternated their third drug between efavirenz and dolutegravir from visit to visit, and
two more held a single stray. Each now has one switch, and no visit orders both anchors at once.
"""

import json
import pathlib
import re

from sampling.let_an_antiretroviral_anchor_switch_once import (
    AS_AN_ANCHOR_IS_DOSED,
    AS_THE_ANCHOR_READS,
    AS_THE_PASSAGE_READS,
    DOLUTEGRAVIR,
    EFAVIRENZ,
    RECORDS_HOLDING_ONE_STRAY,
    RECORDS_WHOSE_ANCHOR_FLIPPED,
    THE_ANALOGUE_DOUBLED,
    VISITS_ORDERING_BOTH_ANCHORS,
    VISITS_THAT_MOVE,
    the_anchor_named,
    the_duplicate_analogue_settled,
    the_orders_settled,
    the_passage_renamed,
    the_prose_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
AN_ANCHOR = re.compile(r"^(dolutegravir|efavirenz|nevirapine|lopinavir|atazanavir|raltegravir)",
                       re.IGNORECASE)


def _emr(cohort):
    return json.loads((DATA_DIR / COHORTS[cohort][1]).read_text(encoding="utf-8"))


def _the_anchors(encounters):
    """The anchor each visit of one record orders, in visit order."""
    found = []
    for encounter in sorted(encounters, key=lambda one: one["metadata"]["event_index"]):
        anchors = sorted({AN_ANCHOR.match(str(one.get("drug_name") or "")).group(1).lower()
                          for one in encounter.get("medications") or ()
                          if AN_ANCHOR.match(str(one.get("drug_name") or ""))})
        if anchors:
            found.append((encounter["metadata"]["event_index"], anchors))
    return found


def test_no_visit_orders_two_anchors():
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for at, anchors in _the_anchors(encounters):
                assert len(anchors) == 1, f"{mrn} visit {at}: {anchors}"


def test_no_record_switches_its_anchor_more_than_once():
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            seen = [anchors[0] for _, anchors in _the_anchors(encounters)]
            switches = sum(1 for one, two in zip(seen, seen[1:]) if one != two)
            assert switches <= 1, f"{mrn}: {seen}"


def test_the_class_the_docstring_counted_is_what_the_roster_names():
    assert len(AS_THE_ANCHOR_READS) == VISITS_THAT_MOVE
    assert RECORDS_WHOSE_ANCHOR_FLIPPED == 5
    assert RECORDS_HOLDING_ONE_STRAY == 2
    assert VISITS_ORDERING_BOTH_ANCHORS == 3
    assert len({row.mrn for row in AS_THE_ANCHOR_READS}) == (
        RECORDS_WHOSE_ANCHOR_FLIPPED + RECORDS_HOLDING_ONE_STRAY)


def test_every_visit_the_roster_names_orders_the_anchor_it_gives():
    for row in AS_THE_ANCHOR_READS:
        encounters = _emr(row.cohort)[row.mrn]
        encounter = next(one for one in encounters
                         if one["metadata"]["event_index"] == row.at)
        anchors = sorted({AN_ANCHOR.match(str(one.get("drug_name") or "")).group(1).lower()
                          for one in encounter.get("medications") or ()
                          if AN_ANCHOR.match(str(one.get("drug_name") or ""))})
        assert anchors == [row.instead], f"{row.mrn} visit {row.at}"


def test_every_anchor_order_carries_its_own_dose():
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    named = str(order.get("drug_name") or "").lower()
                    if named in AS_AN_ANCHOR_IS_DOSED:
                        assert order.get("dosage") == AS_AN_ANCHOR_IS_DOSED[named], (
                            f"{mrn} {named} {order.get('dosage')}")


def test_no_passage_pairs_an_anchor_with_the_other_ones_dose():
    wrong = re.compile(r"efavirenz[^.;\n]{0,12}?50\s*[  ]?mg"
                       r"|dolutegravir[^.;\n]{0,12}?600\s*[  ]?mg", re.IGNORECASE)
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for encounter in encounters:
                for field, written in (((encounter.get("note") or {}).get("note")) or {}).items():
                    if isinstance(written, str):
                        found = wrong.search(written)
                        assert not found, f"{mrn} [{field}] {found.group(0) if found else ''}"


def test_the_dose_moves_across_the_corpus_own_narrow_space():
    assert the_passage_renamed("Dolutegravir 50 mg PO once daily", EFAVIRENZ) == (
        "Efavirenz 600 mg PO once daily")
    assert the_passage_renamed("efavirenz 600 mg nightly", DOLUTEGRAVIR) == (
        "dolutegravir 50 mg nightly")


def test_the_bare_name_moves_and_keeps_its_case():
    assert the_passage_renamed("on Dolutegravir-based ART", EFAVIRENZ) == "on Efavirenz-based ART"
    assert the_passage_renamed("suppressed on efavirenz", DOLUTEGRAVIR) == (
        "suppressed on dolutegravir")


def test_the_name_keeps_the_case_it_replaces():
    assert the_anchor_named("Dolutegravir", EFAVIRENZ) == "Efavirenz"
    assert the_anchor_named("dolutegravir", EFAVIRENZ) == "efavirenz"


def test_the_hand_written_clause_no_longer_names_the_drug_it_left():
    for row in AS_THE_PASSAGE_READS:
        encounters = _emr(row.cohort)[row.mrn]
        encounter = next(one for one in encounters if one["metadata"]["event_index"] == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_no_visit_orders_the_same_analogue_twice():
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for encounter in encounters:
                named = [str(one.get("drug_name") or "") for one in encounter.get("medications") or ()]
                assert named.count(THE_ANALOGUE_DOUBLED) <= 1, mrn


def test_a_visit_with_no_anchor_is_left_alone():
    assert the_orders_settled({}, EFAVIRENZ) == 0
    assert the_orders_settled({"medications": []}, EFAVIRENZ) == 0
    assert the_prose_settled({}, EFAVIRENZ) == 0


def test_an_anchor_already_right_is_left_alone():
    encounter = {"medications": [{"drug_name": EFAVIRENZ, "dosage": 600.0}]}
    assert the_orders_settled(encounter, EFAVIRENZ) == 0


def test_a_second_anchor_is_removed_once():
    encounter = {"medications": [{"drug_name": DOLUTEGRAVIR, "dosage": 50.0},
                                 {"drug_name": "Efavirenz", "dosage": 600.0}]}
    assert the_orders_settled(encounter, EFAVIRENZ) == 2
    assert len(encounter["medications"]) == 1
    assert the_orders_settled(encounter, EFAVIRENZ) == 0


def test_a_visit_with_one_analogue_is_left_alone():
    encounter = {"medications": [{"drug_name": THE_ANALOGUE_DOUBLED, "dosage": 300.0,
                                  "frequency": "once daily"}]}
    assert the_duplicate_analogue_settled(encounter) == 0
