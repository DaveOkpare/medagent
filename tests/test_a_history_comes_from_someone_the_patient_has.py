"""A history comes from someone the patient could actually have.

Covers `let_a_history_come_from_someone_the_patient_has`: 33 visits whose history came from the
mother or father of a patient aged thirty-three to ninety-two, and the child's frame and child's
doses that came with her.
"""

import json
import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_history_come_from_someone_the_patient_has import (
    AS_A_DOSE_IS_WRITTEN,
    AS_THE_HISTORY_READS,
    A_NEIGHBOUR_BRINGS_THEM,
    AsADoseIsWritten,
    AsTheHistoryReads,
    read_as_the_household_allows,
    the_visit_at,
    written_for_the_patients_own_weight,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# A parent acting as the patient's historian, which is what this pass takes out.
A_PARENT_GIVES_THE_HISTORY = re.compile(
    r"(?:his|her|the)\s+(?:mother|father|parents)\s+"
    r"(?:brings?|brought|describ\w+|report\w+|states?|confirms?|is concerned|remains anxious|"
    r"expresses|later found|notes)"
    r"|(?:brought|accompanied|admitted)\s+(?:in\s+|to\s+\S+\s+)?by\s+(?:his|her|the)\s+"
    r"(?:mother|father|parents)"
    r"|\b(?:Mother|Father)\s+(?:brings|brought|reports|is|remains|expresses)\b"
    r"|\bEducate mother\b|\bAdvise mother\b|\bCounsel the mother\b|\badherence with mother\b"
    r"|\bParents?\s+reports?\b|\bMother \(collateral\)",
    re.I)
# A child's frame: the patient called a child, their schooling, or a dose worked out per kilogram.
# A per-kg figure is not on this list: morphine at 0.1 mg/kg is how an adult is dosed, and
# PT000999's plan works its own out correctly from the patient's 59.6 kg.
A_CHILDS_FRAME = re.compile(r"\bthe child\b|\bChild is\b|\bthe boy\b|Ghanaian girl"
                            r"|\bat school\b|attend\w* school|school reintegration|classroom"
                            r"|growth visit|\bgaining weight\b|playing near|grandmother's"
                            r"|30 mg/kg|30\u202fmg/kg", re.I)
THE_RECORDS = sorted({row.mrn for row in AS_THE_HISTORY_READS})


@pytest.fixture(scope="module")
def chart():
    return read(DATA_DIR / "emr.json")


@pytest.fixture(scope="module")
def records():
    return {one["mrn_no"]: one
            for one in read(DATA_DIR / "patients.json")}


def the_note_of(chart, mrn, at):
    """One visit's note body."""
    return (the_visit_at(chart[mrn], at).get("note") or {}).get("note") or {}


def test_every_row_reads_the_new_way(chart):
    for row in AS_THE_HISTORY_READS:
        written = str(the_note_of(chart, row.mrn, row.at).get(row.field) or "")
        assert row.instead in written, f"{row.mrn} E{row.at} {row.field}"
        assert row.was not in written, f"{row.mrn} E{row.at} {row.field}"


@pytest.mark.parametrize("mrn", THE_RECORDS)
def test_no_parent_gives_the_history_in_any_touched_visit(chart, mrn):
    touched = {row.at for row in AS_THE_HISTORY_READS if row.mrn == mrn}
    for at in touched:
        written = json.dumps(the_note_of(chart, mrn, at), ensure_ascii=False)
        assert not A_PARENT_GIVES_THE_HISTORY.search(written), f"{mrn} E{at}"


@pytest.mark.parametrize("mrn", THE_RECORDS)
def test_no_childs_frame_is_left_in_any_touched_visit(chart, mrn):
    touched = {row.at for row in AS_THE_HISTORY_READS if row.mrn == mrn}
    for at in touched:
        written = json.dumps(the_note_of(chart, mrn, at), ensure_ascii=False)
        assert not A_CHILDS_FRAME.search(written), f"{mrn} E{at}"


def test_no_touched_record_gained_a_child(records, chart):
    from sampling.let_the_header_say_what_the_record_treats import SHE_HAS_CHILDREN
    for mrn in THE_RECORDS:
        if records[mrn].get("sex") != "F":
            continue
        said = json.dumps(records[mrn].get("expected_event_timeline") or [], ensure_ascii=False) \
            + json.dumps(chart[mrn], ensure_ascii=False)
        assert not SHE_HAS_CHILDREN.search(said), mrn


def test_the_neighbour_records_are_the_ones_whose_header_says_so(records):
    for mrn in THE_RECORDS:
        says_neighbour = records[mrn].get("consultation_type") == A_NEIGHBOUR_BRINGS_THEM
        rows = [row for row in AS_THE_HISTORY_READS if row.mrn == mrn]
        written = " ".join(row.instead for row in rows)
        if "neighbour" in written:
            assert says_neighbour, mrn


# A companion a rewritten passage can name: the relative or family this pass writes where the
# record names nobody in particular, and the neighbour it writes where the record names one.
A_COMPANION_IS_NAMED = re.compile(r"\brelative\b|\bfamily\b|\bneighbour\b|\bneighbor\b", re.I)
# Where a record gives the patient somebody: the household they live in, or a consultation type
# that says who holds their consultations. Two of the thirty-four live alone, and the two divide
# on exactly this -- an adult child queries for the first, and the second asks for himself and is
# given no companion by any passage this pass writes for him.
A_HOUSEHOLD_WITH_SOMEBODY_IN_IT = re.compile(r"family|\bson\b|husband|wife|sister|brother", re.I)
SOMEBODY_HOLDS_THEIR_CONSULTATIONS = re.compile(r"proxy|adult child|spouse|partner|parent", re.I)


def test_no_rewritten_passage_names_a_companion_the_record_does_not_give(records):
    """A history comes from someone the patient has, which the household or the consultation type
    is what says they have."""
    for mrn in THE_RECORDS:
        written = " ".join(row.instead for row in AS_THE_HISTORY_READS if row.mrn == mrn)
        if not A_COMPANION_IS_NAMED.search(written):
            continue
        social = records[mrn].get("sociocultural") or {}
        household = str(social.get("household_structure") or "")
        holds = str(records[mrn].get("consultation_type") or "")
        assert (A_HOUSEHOLD_WITH_SOMEBODY_IN_IT.search(household)
                or SOMEBODY_HOLDS_THEIR_CONSULTATIONS.search(holds)), (
            f"{mrn}: household {household!r} and consultation type {holds!r} give nobody")


def test_a_record_living_alone_and_asking_for_itself_is_given_nobody(records):
    """The one shape that cannot borrow a companion from anywhere."""
    for mrn in THE_RECORDS:
        social = records[mrn].get("sociocultural") or {}
        household = str(social.get("household_structure") or "")
        holds = str(records[mrn].get("consultation_type") or "")
        if (A_HOUSEHOLD_WITH_SOMEBODY_IN_IT.search(household)
                or SOMEBODY_HOLDS_THEIR_CONSULTATIONS.search(holds)):
            continue
        written = " ".join(row.instead for row in AS_THE_HISTORY_READS if row.mrn == mrn)
        assert not A_COMPANION_IS_NAMED.search(written), mrn


@pytest.mark.parametrize("row", AS_A_DOSE_IS_WRITTEN, ids=lambda row: f"{row.mrn}-{row.drug}")
def test_every_order_holds_the_dose_the_weight_needs(chart, row):
    ordered = next(one for one in the_visit_at(chart[row.mrn], row.at)["medications"]
                   if one["drug_name"] == row.drug)
    assert ordered["dosage"] == row.instead


def test_the_cystitis_antibiotic_is_an_adult_dose(chart):
    ordered = next(one for one in the_visit_at(chart["PT001438"], 1)["medications"]
                   if one["drug_name"] == "nitrofurantoin")
    assert ordered["dosage"] == 100.0
    assert "nitrofurantoin 100" in the_note_of(chart, "PT001438", 1)["plan"].replace(" ", " ")


def test_the_scorpion_visit_no_longer_assesses_a_child(chart):
    assessed = the_note_of(chart, "PT000999", 1)["assessment"]
    assert "11" not in assessed.split("Paracetamol taken before arrival")[-1][:120]
    assert "59.6" in assessed


def test_a_passage_already_read_the_new_way_is_left_alone():
    row = AsTheHistoryReads("PT000000", 1, "subjective", "by his mother", "by a relative")
    assert read_as_the_household_allows({"subjective": "He came in by a relative."}, row) is False


def test_a_passage_holding_neither_reading_is_refused():
    row = AsTheHistoryReads("PT000000", 1, "subjective", "by his mother", "by a relative")
    with pytest.raises(ValueError, match="neither reading"):
        read_as_the_household_allows({"subjective": "He came in alone."}, row)


def test_a_dose_already_written_for_the_weight_is_left_alone():
    row = AsADoseIsWritten("PT000000", 1, "paracetamol", 180.0, 1000.0)
    visit = {"medications": [{"drug_name": "paracetamol", "dosage": 1000.0}]}
    assert written_for_the_patients_own_weight(visit, row) is False


def test_a_dose_at_neither_figure_is_refused():
    row = AsADoseIsWritten("PT000000", 1, "paracetamol", 180.0, 1000.0)
    with pytest.raises(ValueError, match="orders paracetamol at"):
        written_for_the_patients_own_weight(
            {"medications": [{"drug_name": "paracetamol", "dosage": 500.0}]}, row)


def test_a_visit_ordering_no_such_drug_is_refused():
    row = AsADoseIsWritten("PT000000", 1, "paracetamol", 180.0, 1000.0)
    with pytest.raises(ValueError, match="orders no paracetamol"):
        written_for_the_patients_own_weight({"medications": []}, row)


def test_no_row_is_listed_twice():
    seen = [(row.mrn, row.at, row.field, row.was) for row in AS_THE_HISTORY_READS]
    assert len(seen) == len(set(seen))


def test_the_pass_touches_the_records_the_docstring_counted():
    """Thirty-three records take the history from a parent, and one from a wife who is not there."""
    assert len(THE_RECORDS) == 34
