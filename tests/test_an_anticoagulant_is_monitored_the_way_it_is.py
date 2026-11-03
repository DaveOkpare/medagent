"""An oral anticoagulant is monitored the way that anticoagulant is monitored.

Five records on apixaban and nothing else were written as though it were warfarin -- a therapeutic
INR, a target between 2.0 and 3.0, weekly checks until stable -- and three records on warfarin and
nothing else called the drug a direct oral anticoagulant.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_an_anticoagulant_be_monitored_the_way_it_is import (
    AS_THE_DOSE_READS,
    AS_THE_PANEL_IS_ORDERED,
    AS_THE_PASSAGE_READS,
    AN_INR_IS_NAMED,
    PANELS_ORDERED_TO_MONITOR_A_DOAC,
    RECORDS_ON_A_DIRECT_ORAL_ANTICOAGULANT,
    RECORDS_ON_A_VITAMIN_K_ANTAGONIST,
    THE_DOSE_HER_OTHER_FIFTEEN_VISITS_ORDER,
    WHOSE_ANTICOAGULANT_IS_A_DOAC,
    WHOSE_ANTICOAGULANT_IS_A_VITAMIN_K_ANTAGONIST,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
A_DOAC = re.compile(r"\b(apixaban|rivaroxaban|dabigatran|edoxaban)\b", re.I)
A_VITAMIN_K_ANTAGONIST = re.compile(r"\b(warfarin|acenocoumarol)\b", re.I)
AN_INR = re.compile(r"\bINR\b", re.I)
DOAC_WORDS = re.compile(r"direct oral anticoagulant|\bDOAC\b|\bNOAC\b", re.I)
# A band of 2.0-3.0 is warfarin's therapeutic range; 0.8-1.2 is an ordinary coagulation screen.
A_WARFARIN_BAND = re.compile(r"2\.0\s*[-‐-―]\s*3\.0")


@functools.lru_cache(maxsize=None)
def _charts():
    """Read the training charts once: the file is tens of megabytes."""
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))


def _fields(encounter):
    body = (encounter.get("note") or {}).get("note")
    if isinstance(body, dict):
        return [value for value in body.values() if isinstance(value, str)]
    return [body] if isinstance(body, str) else []


def _visit(mrn, at):
    return next(one for one in _charts()[mrn]
                if one["metadata"]["event_index"] == at)


def test_the_two_rosters_are_the_sizes_the_census_states():
    assert len(WHOSE_ANTICOAGULANT_IS_A_DOAC) == RECORDS_ON_A_DIRECT_ORAL_ANTICOAGULANT
    assert (len(WHOSE_ANTICOAGULANT_IS_A_VITAMIN_K_ANTAGONIST)
            == RECORDS_ON_A_VITAMIN_K_ANTAGONIST)
    assert len(AS_THE_PANEL_IS_ORDERED) == PANELS_ORDERED_TO_MONITOR_A_DOAC


@pytest.mark.parametrize("mrn", WHOSE_ANTICOAGULANT_IS_A_DOAC)
def test_each_doac_record_orders_no_vitamin_k_antagonist(mrn):
    """The repair is only right because the orders never name the other drug."""
    ordered = [order["drug_name"] for one in _charts()[mrn]
               for order in one.get("medications") or ()]
    assert any(A_DOAC.search(one) for one in ordered)
    assert not any(A_VITAMIN_K_ANTAGONIST.search(one) for one in ordered)


@pytest.mark.parametrize("mrn", WHOSE_ANTICOAGULANT_IS_A_VITAMIN_K_ANTAGONIST)
def test_each_warfarin_record_orders_no_doac(mrn):
    ordered = [order["drug_name"] for one in _charts()[mrn]
               for order in one.get("medications") or ()]
    assert any(A_VITAMIN_K_ANTAGONIST.search(one) for one in ordered)
    assert not any(A_DOAC.search(one) for one in ordered)


@pytest.mark.parametrize("mrn", WHOSE_ANTICOAGULANT_IS_A_DOAC)
def test_no_doac_record_targets_a_therapeutic_ratio(mrn):
    """The whole class: a sentence that gives the drug an INR to aim at."""
    offending = []
    for one in _charts()[mrn]:
        for written in _fields(one):
            for sentence in re.split(r"(?<=\.)\s+|\n", written):
                if not AN_INR.search(sentence):
                    continue
                # A sentence may name the ratio in order to say it is not what is watched.
                if re.search(r"no INR|has no INR|not? .{0,20}INR to (?:monitor|target)|"
                             r"rather than (?:to )?an INR|INR to (?:check|target|monitor)",
                             sentence, re.I):
                    continue
                if re.search(r"therapeutic|target|monitor|check|titrat|aiming", sentence, re.I):
                    offending.append((one["metadata"]["event_index"], sentence.strip()[:110]))
    assert offending == [], offending


@pytest.mark.parametrize("mrn", WHOSE_ANTICOAGULANT_IS_A_DOAC)
def test_no_doac_record_holds_a_ratio_banded_as_warfarins(mrn):
    """An INR can be measured on apixaban; it cannot carry warfarin's therapeutic range."""
    banded = [(one["metadata"]["event_index"], panel.get("panel_name"), metric.get("name"))
              for one in _charts()[mrn]
              for panel in one.get("lab_results") or ()
              for metric in panel.get("metrics") or ()
              if metric.get("name") in AN_INR_IS_NAMED
              and A_WARFARIN_BAND.search(str(metric.get("reference_range") or ""))]
    assert banded == [], banded


def test_the_ordinary_coagulation_screens_are_left_alone():
    """Four screens banded 0.8-1.2 stay, because a screen is not a monitoring panel."""
    kept = [(mrn, one["metadata"]["event_index"])
            for mrn in WHOSE_ANTICOAGULANT_IS_A_DOAC
            for one in _charts()[mrn]
            for panel in one.get("lab_results") or ()
            for metric in panel.get("metrics") or ()
            if metric.get("name") in AN_INR_IS_NAMED
            and "0.8" in str(metric.get("reference_range") or "")]
    assert len(kept) == 4, kept


@pytest.mark.parametrize("mrn", WHOSE_ANTICOAGULANT_IS_A_VITAMIN_K_ANTAGONIST)
def test_no_warfarin_record_calls_its_drug_a_direct_oral_anticoagulant(mrn):
    """Unless the sentence names both drugs as the choice it is weighing."""
    offending = []
    for one in _charts()[mrn]:
        for written in _fields(one):
            for sentence in re.split(r"(?<=\.)\s+|\n", written):
                if not DOAC_WORDS.search(sentence):
                    continue
                if A_VITAMIN_K_ANTAGONIST.search(sentence):
                    continue          # naming both is weighing the choice, not making the error
                offending.append((one["metadata"]["event_index"], sentence.strip()[:110]))
    assert offending == [], offending


def test_the_passages_naming_both_drugs_are_still_there():
    """The pass must not have swept the conditional sentences that name the alternatives."""
    written = " ".join(value for mrn in WHOSE_ANTICOAGULANT_IS_A_VITAMIN_K_ANTAGONIST
                       for one in _charts()[mrn] for value in _fields(one))
    assert "or a DOAC" in written or "DOAC if prescribed" in written


@pytest.mark.parametrize("row", AS_THE_PASSAGE_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_corrected_passage_reads_the_new_way_only(row):
    body = (_visit(row.mrn, row.at).get("note") or {}).get("note")
    assert row.was not in body[row.field]
    assert row.instead in body[row.field]


@pytest.mark.parametrize("row", AS_THE_PANEL_IS_ORDERED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_withdrawn_panel_is_off_its_visit(row):
    panels = _visit(row.mrn, row.at).get("lab_results") or []
    named = [one.get("panel_name") for one in panels]
    if row.keeping is None:
        assert row.panel not in named
    else:
        kept = next(one for one in panels if one.get("panel_name") == row.renamed)
        assert [metric["name"] for metric in kept["metrics"]] == [row.keeping]
    assert panels, "a visit should not be left with no laboratory work at all"


@pytest.mark.parametrize("row", AS_THE_DOSE_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_the_dose_is_the_one_the_rest_of_the_record_gives(row):
    orders = [one for one in _visit(row.mrn, row.at)["medications"]
              if row.drug in one["drug_name"].lower()]
    assert [one["dosage"] for one in orders] == [row.instead]


def test_every_apixaban_order_in_that_record_reads_one_dose():
    """Fifteen visits said 5 mg and one said 2.5; she qualifies for the reduction at none."""
    doses = {order["dosage"] for one in _charts()["PT000288"]
             for order in one.get("medications") or ()
             if "apixaban" in order["drug_name"].lower()}
    assert doses == {THE_DOSE_HER_OTHER_FIFTEEN_VISITS_ORDER}


def test_the_sentence_the_repair_was_derived_from_is_still_there():
    """PT000124's own twenty-first visit states the rule the rest of it now follows."""
    written = " ".join(_fields(_visit("PT000124", 21)))
    assert "has no INR to monitor" in written
    assert "adherence to the twice" in written
