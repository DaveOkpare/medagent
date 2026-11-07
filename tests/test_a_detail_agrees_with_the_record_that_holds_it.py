"""Every detail agrees with the record that holds it.

Covers `let_a_detail_agree_with_the_record_that_holds_it`. Each row was one fact a record stated
twice and once wrongly, so each invariant here is the agreement that was restored, checked against
the rest of the record rather than against a rule invented for it.

Four of them generalise to the whole corpus and are asserted that way: no woman described as a
mother is recorded as never having been pregnant, no patient's antiretroviral therapy is a single
drug, no record gives two hepatitis C subtypes, and eclampsia appears in no differential belonging
to a man or a woman past childbearing unless the sentence says "in women", which PT000490's does.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from schema.base import PregnancyStatus
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_a_detail_agree_with_the_record_that_holds_it import (
    AN_ORDER_IS_RECORDED, AS_A_HEADER_IS_SETTLED, AS_A_PASSAGE_IS_SETTLED,
    AS_A_PREGNANCY_IS_CARRIED_NOW, AS_A_PRIOR_PREGNANCY_IS_RECORDED, CHART_FILES, RECORD_FILES, WHERE_THE_PLAN_SUMS_IT_UP,
    recorded, settled, settled_in_the_header, the_header_block_holding,
    the_passage_holding, the_plan_item_at, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
A_MOTHER = re.compile(r"\b(?:single mother|mother of|widowed mother)\b", re.I)
NEVER_PREGNANT = re.compile(r"no current or prior pregnancy", re.I)
AN_ANTIRETROVIRAL = re.compile(
    r"\b(?:dolutegravir|tenofovir|lamivudine|efavirenz|abacavir|zidovudine|emtricitabine|"
    r"nevirapine|atazanavir|lopinavir|ritonavir|darunavir|raltegravir)\b", re.I)
A_COMBINED_TABLET = re.compile(r"[/‑-]", re.I)
IT_IS_HIV_ON_TREATMENT = re.compile(r"\bHIV\b[^,\]]{0,60}(?:antiretroviral|\bART\b)", re.I)
A_GENOTYPE = re.compile(r"genotype[\s  ]*([1-6][a-z]?)\b", re.I)
A_HEPATITIS_C_RECORD = re.compile(r"hepatitis c", re.I)
ECLAMPSIA = re.compile(r"\beclampsia\b", re.I)
IT_SAYS_IN_WOMEN = re.compile(r"in women", re.I)
WHEN_CHILDBEARING_ENDS = 55
A_RECORD_WORTH_TRUSTING = 1900
EVERY_HEADER = [(cohort, row) for cohort, rows in AS_A_HEADER_IS_SETTLED.items() for row in rows]
EVERY_ORDER = [(cohort, row) for cohort, rows in AN_ORDER_IS_RECORDED.items() for row in rows]
EVERY_PASSAGE = [(cohort, row) for cohort, rows in AS_A_PASSAGE_IS_SETTLED.items() for row in rows]


def everything_written_about(cohort, record):
    """Every word one patient's own record holds, header and notes together."""
    written = [json.dumps({field: value for field, value in record.items()
                           if field != "expected_event_timeline"}, ensure_ascii=False)]
    for event in THE_CHARTS[cohort].get(record["mrn_no"]) or []:
        written += [str(one) for one in
                    (((event.get("note") or {}).get("note") or {}).values())]
    return " ".join(written)


def test_the_audit_reads_the_records_rather_than_finding_none():
    assert sum(len(records) for records in THE_RECORDS.values()) >= A_RECORD_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_mother_is_recorded_as_never_having_been_pregnant(cohort):
    adrift = [one["mrn_no"] for one in THE_RECORDS[cohort]
              if str(one.get("sex") or "").lower().startswith("f")
              and NEVER_PREGNANT.search(str(one.get("pregnancy_status") or ""))
              and (A_MOTHER.search(str(one.get("marital_status") or ""))
                   or A_MOTHER.search(json.dumps(one.get("sociocultural") or {},
                                                 ensure_ascii=False)))]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_antiretroviral_therapy_is_a_single_drug(cohort):
    adrift = []
    for record in THE_RECORDS[cohort]:
        conditions = json.dumps(record.get("medical_conditions") or [], ensure_ascii=False)
        if not IT_IS_HIV_ON_TREATMENT.search(conditions):
            continue
        ordered = {str(order.get("drug_name"))
                   for event in THE_CHARTS[cohort].get(record["mrn_no"]) or []
                   for order in event.get("medications") or []
                   if AN_ANTIRETROVIRAL.search(str(order.get("drug_name")))}
        combined = any(A_COMBINED_TABLET.search(one) for one in ordered)
        if ordered and not combined and len(ordered) < 3:
            adrift.append((record["mrn_no"], sorted(ordered)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_record_gives_two_hepatitis_c_genotypes(cohort):
    adrift = []
    for record in THE_RECORDS[cohort]:
        written = everything_written_about(cohort, record)
        if not A_HEPATITIS_C_RECORD.search(written):
            continue
        named = {found.group(1).lower() for found in A_GENOTYPE.finditer(written)}
        # A bare "genotype 1" is 1b with the subtype left off, not a second genotype.
        subtyped = {one for one in named if len(one) > 1}
        if len(subtyped) > 1 or (subtyped and {one for one in named if len(one) == 1}
                                 - {one[0] for one in subtyped}):
            adrift.append((record["mrn_no"], sorted(named)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_differential_offers_eclampsia_to_someone_who_cannot_have_it(cohort):
    adrift = []
    for record in THE_RECORDS[cohort]:
        stated = A_FIGURE.search(str(record.get("age")))
        if stated is None:
            continue
        age_now = float(stated.group(0))
        male = str(record.get("sex") or "").lower().startswith("m")
        for event in THE_CHARTS[cohort].get(record["mrn_no"]) or []:
            age = age_now - (days_ago(event["metadata"].get("date_offset")) or 0) / 365.25
            if not male and age <= WHEN_CHILDBEARING_ENDS:
                continue
            for field, written in ((event.get("note") or {}).get("note") or {}).items():
                for found in ECLAMPSIA.finditer(str(written)):
                    near = str(written)[max(0, found.start() - 60):found.end() + 60]
                    if not IT_SAYS_IN_WOMEN.search(near):
                        adrift.append((record["mrn_no"],
                                       event["metadata"]["event_index"], field))
    assert adrift == []


def test_the_one_hedged_differential_is_still_in_the_record():
    """PT000490's phrasing is what makes the invariant above a rule about claims, not words."""
    event = the_visit_at(THE_CHARTS["train"]["PT000490"], 16)
    written = event["note"]["note"]["assessment"]
    assert "in women, eclampsia" in written
    assert "not applicable here" in written


@pytest.mark.parametrize("cohort, row", EVERY_HEADER, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_header_already_reads_the_new_way(cohort, row):
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    assert settled_in_the_header(record, row) is False
    holder, key = the_header_block_holding(record, row.field)
    assert holder[key] == row.instead


def test_every_pregnancy_row_moves_the_field_between_values_the_schema_allows():
    """The field is an enum, so a row may only move it to a reading the enum holds."""
    allowed = {status.value for status in PregnancyStatus}
    rows = [row for rows in AS_A_HEADER_IS_SETTLED.values() for row in rows
            if row.field == "pregnancy_status"]
    assert rows, "the pregnancy rows are what this pins"
    assert {row.instead for row in rows} <= allowed
    assert {row.was for row in rows} <= allowed
    assert AS_A_PREGNANCY_IS_CARRIED_NOW in allowed


def test_a_header_field_named_with_dots_reaches_inside_its_block():
    record = {"sociocultural": {"household_structure": "Lives alone"}}
    holder, key = the_header_block_holding(record, "sociocultural.household_structure")
    assert (holder, key) == (record["sociocultural"], "household_structure")


def test_a_nested_header_field_is_settled_where_it_lives():
    row = next(row for row in AS_A_HEADER_IS_SETTLED["eval"] if "." in row.field)
    record = {"sociocultural": {"household_structure": row.was}}
    assert settled_in_the_header(record, row) is True
    assert record["sociocultural"]["household_structure"] == row.instead
    assert settled_in_the_header(record, row) is False


@pytest.mark.parametrize("cohort, row", EVERY_ORDER, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_order_is_already_recorded(cohort, row):
    assert recorded(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_PASSAGE, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_passage_already_reads_the_new_way(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    assert settled(event, the_plan_item_at(record, row.at) or {}, row) is False


def test_the_sulfonylurea_coma_now_has_the_sulfonylurea_on_the_chart():
    """Three passages of PT000282's visit 14 argue from a drug the chart never ordered."""
    ordered = {str(order.get("drug_name"))
               for event in THE_CHARTS["train"]["PT000282"]
               for order in event.get("medications") or []}
    assert "glibenclamide" in ordered
    written = " ".join(str(one) for event in THE_CHARTS["train"]["PT000282"]
                       for one in (((event.get("note") or {}).get("note") or {}).values()))
    assert "glibenclamide accumulation" in written


def test_the_insulin_referral_adjusts_what_he_already_takes():
    """He has been on insulin glargine since visit 2, forty-four months before the coma."""
    started = [days_ago(event["metadata"].get("date_offset"))
               for event in THE_CHARTS["train"]["PT000282"]
               for order in event.get("medications") or []
               if "insulin" in str(order.get("drug_name")).lower()]
    coma = days_ago(the_visit_at(THE_CHARTS["train"]["PT000282"], 14)["metadata"]["date_offset"])
    assert started and max(started) > coma
    plan = the_visit_at(THE_CHARTS["train"]["PT000282"], 14)["note"]["note"]["plan"]
    assert "initiate an insulin" not in plan


def test_the_shingles_rash_is_in_the_dermatome_its_diagnosis_names():
    event = the_visit_at(THE_CHARTS["train"]["PT000132"], 14)
    written = " ".join(str(one) for one in event["note"]["note"].values())
    assert "ophthalmic" in written
    assert "chest" not in written


def test_a_header_reading_neither_value_is_refused():
    row = AS_A_HEADER_IS_SETTLED["train"][0]
    with pytest.raises(ValueError, match="reads"):
        settled_in_the_header({"pregnancy_status": "Currently pregnant"}, row)


def test_an_order_is_recorded_once_and_then_left_alone():
    row = AN_ORDER_IS_RECORDED["train"][0]
    event = {}
    assert recorded(event, row) is True
    assert event["medications"] == [row.order]
    assert recorded(event, row) is False
    assert len(event["medications"]) == 1


def test_a_passage_that_does_not_hold_the_old_words_is_refused():
    row = AS_A_PASSAGE_IS_SETTLED["train"][0]
    with pytest.raises(ValueError, match="times, not once"):
        settled({"note": {"note": {row.field: "nothing of the sort"}}}, {}, row)


def test_the_plan_summary_is_written_where_a_row_names_it():
    row = next(row for row in AS_A_PASSAGE_IS_SETTLED["train"]
               if row.field == WHERE_THE_PLAN_SUMS_IT_UP)
    item = {"encounter_summary": f"admitted with {row.was} a rash."}
    assert settled({}, item, row) is True
    assert row.instead in item["encounter_summary"]
    holder, key = the_passage_holding({}, item, WHERE_THE_PLAN_SUMS_IT_UP)
    assert holder is item and key == "encounter_summary"
