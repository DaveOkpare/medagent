"""A paracetamol in the prose reads at the strength its own order gives."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampling.let_a_paracetamol_read_at_its_own_strength import (
    AN_ADULT_FROM,
    AN_NSAID_TABLET_MG,
    AS_A_REWRITE_IS_REPORTED,
    AS_A_WITHDRAWN_COURSE_IS_UNCOUNTED,
    AS_THE_STRANDED_ITEM_IS_CUT,
    AS_THE_STRENGTH_IS_READ,
    A_STRENGTH_NO_TABLET_HOLDS,
    settled,
    the_passage_settled,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# Forty-three visits described a drug their orders no longer held.
A_VISIT_ADDRESSED = 43


def _read(filename: str) -> Any:
    """One corpus file."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


THE_RECORDS = {cohort: _read(patients) for cohort, (patients, _emr) in COHORT_FILES.items()}
THE_VISITS = {cohort: _read(emr) for cohort, (_patients, emr) in COHORT_FILES.items()}
EVERY_ROW = AS_THE_STRENGTH_IS_READ + AS_THE_STRANDED_ITEM_IS_CUT \
    + AS_A_WITHDRAWN_COURSE_IS_UNCOUNTED


def _as_a_visit(plan: str, index: int = 1) -> Dict[str, Any]:
    """One visit holding one plan."""
    return {"metadata": {"event_index": index}, "note": {"note": {"plan": plan}}}


def _the_visit(mrn: str, index: int) -> Dict[str, Any]:
    """One visit of the corpus, by record and event index."""
    cohort = "eval" if mrn.startswith("EV") else "main"
    return next(one for one in THE_VISITS[cohort][mrn]
                if one["metadata"]["event_index"] == index)


def _every_prose(encounter: Dict[str, Any]) -> str:
    """Every string in a visit's note, as one body of text."""
    return json.dumps((encounter.get("note") or {}).get("note") or {}, ensure_ascii=False)


@pytest.mark.parametrize("dose", AN_NSAID_TABLET_MG)
def test_each_strength_no_paracetamol_tablet_holds_is_detected(dose: int) -> None:
    """400 mg is ibuprofen's tablet; 75 and 50 mg are diclofenac's injection and its step-down."""
    assert A_STRENGTH_NO_TABLET_HOLDS.search(f"paracetamol {dose} mg")
    assert A_STRENGTH_NO_TABLET_HOLDS.search(f"Paracetamol {dose} mg")
    assert A_STRENGTH_NO_TABLET_HOLDS.search(f"acetaminophen {dose} mg")


@pytest.mark.parametrize("written", ["paracetamol 500 mg", "paracetamol 1000 mg",
                                     "paracetamol 125 mg", "paracetamol 250 mg",
                                     "ibuprofen 400 mg", "diclofenac 75 mg"])
def test_a_strength_a_paracetamol_tablet_does_hold_is_not_detected(written: str) -> None:
    """The house strengths, and the two drugs 400 and 75 mg genuinely belong to."""
    assert not A_STRENGTH_NO_TABLET_HOLDS.search(written)


def test_a_passage_is_rewritten_once_and_then_reads_settled() -> None:
    """The applier is idempotent, which is what lets the pass be re-run."""
    encounter = _as_a_visit("paracetamol 400 mg PO TID.")
    assert the_passage_settled(encounter, "plan", "paracetamol 400 mg PO TID",
                               "paracetamol 1000 mg PO TID") == 1
    assert encounter["note"]["note"]["plan"] == "paracetamol 1000 mg PO TID."
    assert the_passage_settled(encounter, "plan", "paracetamol 400 mg PO TID",
                               "paracetamol 1000 mg PO TID") == 0


def test_a_cut_row_reads_settled_once_the_stranded_strength_is_gone() -> None:
    """A row that deletes a clause has no replacement to look for, so it reads the field."""
    encounter = _as_a_visit("Analgesia: paracetamol 500 mg q6h PRN.")
    assert the_passage_settled(encounter, "plan", ", paracetamol 400 mg PO q8h PRN", "") == 0


def test_a_cut_row_whose_strength_still_stands_is_a_stale_row() -> None:
    """A mistyped deletion anchor must not pass for settled while the fault is still there."""
    encounter = _as_a_visit("Analgesia: paracetamol 500 mg q6h PRN, paracetamol 400 mg PO q8h.")
    with pytest.raises(ValueError, match="reads neither"):
        the_passage_settled(encounter, "plan", ", paracetamol 400 mg PO q6h PRN", "")


def test_a_stale_row_raises_rather_than_passing_silently() -> None:
    """A row whose passage has since been reworded is a question, not a no-op."""
    encounter = _as_a_visit("paracetamol 400 mg orally twice daily.")
    with pytest.raises(ValueError, match="reads neither"):
        the_passage_settled(encounter, "plan", "paracetamol 400 mg orally three times daily",
                            "paracetamol 1000 mg orally three times daily")


def test_a_row_for_a_field_the_visit_lacks_raises() -> None:
    """A row pointed at the wrong field is as stale as one pointed at the wrong words."""
    encounter = _as_a_visit("paracetamol 400 mg PO TID.")
    with pytest.raises(ValueError, match="reads neither"):
        the_passage_settled(encounter, "assessment", "paracetamol 400 mg PO TID", "")


def test_a_visit_off_the_roster_is_untouched() -> None:
    """The pass reads its roster, so a visit not on it is not rewritten."""
    encounter = _as_a_visit("paracetamol 400 mg PO TID for 7 days.")
    assert settled({"mrn_no": "PT999999"}, [encounter]) == {}
    assert "paracetamol 400 mg" in encounter["note"]["note"]["plan"]


def test_a_record_with_no_visits_reports_nothing() -> None:
    """The empty record, which every roster-driven pass has to survive."""
    assert settled({"mrn_no": "PT000175"}, []) == {}
    assert settled({}, []) == {}


def test_every_repair_name_is_distinct_and_gates_the_write() -> None:
    """A name outside the tuple would make its repair and throw it away."""
    assert len(AS_A_REWRITE_IS_REPORTED) == len(set(AS_A_REWRITE_IS_REPORTED)) == 3


def test_the_roster_addresses_forty_three_visits() -> None:
    """The measured class, pinned so a visit cannot quietly join or leave it."""
    addressed = {(mrn, index) for mrn, index, *_rest in EVERY_ROW}
    assert len(addressed) == A_VISIT_ADDRESSED


def test_no_row_asks_for_a_strength_no_tablet_holds() -> None:
    """A replacement that reintroduced the fault would make the pass unsettlable."""
    for mrn, index, _field, _written, instead in EVERY_ROW:
        assert not A_STRENGTH_NO_TABLET_HOLDS.search(instead), f"{mrn} e{index}"


def test_no_row_rewrites_a_passage_into_itself() -> None:
    """A row whose two sides agree would count a repair it never made."""
    for mrn, index, _field, written, instead in EVERY_ROW:
        assert written != instead, f"{mrn} e{index}"


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_adult_record_names_a_paracetamol_at_a_strength_it_has_none_of(cohort: str) -> None:
    """Corpus-wide: an adult's paracetamol comes as 500 mg or 1000 mg, never 400.

    A child's is dosed at about 15 mg per kilogram, so 50, 75, 200 and 400 mg are all ordinary
    below sixteen and are read as the weight-based doses they are.
    """
    whose = {record["mrn_no"]: record.get("age") for record in THE_RECORDS[cohort]}
    found = []
    for mrn, encounters in THE_VISITS[cohort].items():
        age = whose.get(mrn)
        if not isinstance(age, (int, float)) or age < AN_ADULT_FROM:
            continue
        for encounter in encounters:
            found += [(mrn, encounter["metadata"].get("event_index"), got.group(0))
                      for got in A_STRENGTH_NO_TABLET_HOLDS.finditer(_every_prose(encounter))]
    assert found == [], found


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_record_caps_a_paracetamol_at_an_nsaid_ceiling(cohort: str) -> None:
    """Paracetamol's own maximum is four grams a day; 1,200 mg is ibuprofen's.

    A ceiling belongs to the drug that is dosed in front of it, not to whatever name stands
    nearest. PT000286 e11 offers "ibuprofen 200 mg orally with food if paracetamol alone is
    insufficient, not exceeding 1.2 g": the 1.2 g is the ibuprofen's, and the paracetamol is
    only the condition written on it. PT000352 e6 then puts a correct paracetamol ceiling and
    a correct ibuprofen one in one sentence, so the span also stops at the next NSAID's name.
    """
    an_nsaid = "ibuprofen|diclofenac|naproxen|ketorolac|celecoxib|meloxicam"
    a_dose = r"[\s\u202f\u00a0]*\d+(?:\.\d+)?[\s\u202f\u00a0]*(?:mg|g)\b"
    capped = re.compile(
        r"(?:paracetamol|acetaminophen)" + a_dose + rf"(?:(?!{an_nsaid})[^.;\n])" + r"{0,80}?"
        + r"(?:max(?:imum)?|not to exceed|not exceeding)[^.;\n]{0,25}?"
        + r"(?:1,?200[\s  ]*mg|1\.2[\s  ]*g)", re.I)
    for mrn, encounters in THE_VISITS[cohort].items():
        for encounter in encounters:
            got = capped.search(_every_prose(encounter))
            assert got is None, (
                f"{mrn} E{encounter['metadata'].get('event_index')}: {got.group(0)}")


def test_no_rostered_visit_still_names_the_withdrawn_drug_as_given() -> None:
    """The five sentences that asserted or justified a course no longer in the record."""
    asserted = re.compile(r"NSAIDs are therefore appropriate"
                          r"|NSAID and muscle relaxant added"
                          r"|making NSAID use acceptable"
                          r"|before regular NSAID use"
                          r"|baseline before NSAID"
                          r"|suitability for NSAID therapy"
                          r"|initial 5‑day NSAID course")
    for mrn, index, *_rest in AS_A_WITHDRAWN_COURSE_IS_UNCOUNTED:
        got = asserted.search(_every_prose(_the_visit(mrn, index)))
        assert got is None, f"{mrn} e{index}: {got.group(0) if got else ''}"


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_corpus_leaves_this_pass_nothing_to_report(cohort: str) -> None:
    """The whole report, not only the repairs: a settled corpus answers with an empty dict."""
    reported: Dict[str, int] = {}
    for record in THE_RECORDS[cohort]:
        for name, how_many in settled(record,
                                      THE_VISITS[cohort].get(record["mrn_no"]) or []).items():
            reported[name] = reported.get(name, 0) + how_many
    assert reported == {}, reported
