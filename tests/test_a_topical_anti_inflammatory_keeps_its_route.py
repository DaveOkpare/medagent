"""A topical anti-inflammatory keeps the route that made it safe for a failing kidney."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampling.let_a_topical_anti_inflammatory_keep_its_route import (
    AS_A_REWRITE_IS_REPORTED,
    AS_THE_GEL_IS_RESTORED,
    A_GEL_NAMED_FIRST,
    A_GEL_NAMED_SECOND,
    THE_BAR_AS_IT_READS,
    THE_BAR_AS_IT_WAS,
    as_a_topical_order_reads,
    as_the_case_was,
    settled,
    the_bar_narrowed,
    the_gel_named,
    the_topical_order_restored,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# The drug this pass takes the gel away from, written the way the corpus writes it.
THE_DRUG_WITH_NO_GEL = r"[Pp]aracetamol|[Aa]cetaminophen"
# Thirty-two visits described a gel they no longer held, across seventeen records. Eleven of the
# thirty-two belong to four patients who were given the gel at visit after visit.
A_GEL_RESTORED = 32
A_RECORD_HOLDING_ONE = 17
# The two shapes the corpus writes a topical anti-inflammatory in.
AS_A_GEL_IS_DOSED = {"%", "g"}


def _read(filename: str) -> Any:
    """One corpus file."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


THE_RECORDS = {cohort: _read(patients) for cohort, (patients, _emr) in COHORT_FILES.items()}
THE_VISITS = {cohort: _read(emr) for cohort, (_patients, emr) in COHORT_FILES.items()}


def _as_a_visit(plan: str, orders: List[Dict[str, Any]] | None = None,
                index: int = 1) -> Dict[str, Any]:
    """One visit holding one plan and whatever orders it was given."""
    return {"metadata": {"event_index": index},
            "note": {"note": {"plan": plan}},
            "medications": list(orders or ())}


def _every_prose(encounter: Dict[str, Any]) -> str:
    """Every string in a visit's note, as one body of text."""
    return json.dumps((encounter.get("note") or {}).get("note") or {}, ensure_ascii=False)


@pytest.mark.parametrize("written,instead", [
    ("paracetamol gel", "diclofenac gel"),
    ("paracetamol 1 % gel", "diclofenac 1 % gel"),
    ("paracetamol 1% gel", "diclofenac 1% gel"),
    ("paracetamol gel 1 %", "diclofenac gel 1 %"),
    ("paracetamol 2 g topical gel", "diclofenac 2 g topical gel"),
    ("paracetamol cream", "diclofenac cream"),
    ("acetaminophen ointment", "diclofenac ointment"),
])
def test_every_shape_the_corpus_writes_a_gel_in_is_renamed(written: str, instead: str) -> None:
    """The six phrasings in the corpus, plus the two other formulation words it could use."""
    encounter = _as_a_visit(f"Apply {written} to the knee.")
    assert the_gel_named(encounter) == 1
    assert f"Apply {instead} to the knee." == encounter["note"]["note"]["plan"]


def test_a_formulation_named_before_the_drug_is_renamed_too() -> None:
    """PT000314 e20 writes "topical paracetamol" with no formulation word after it."""
    encounter = _as_a_visit("controlled with paracetamol as required and topical paracetamol")
    assert the_gel_named(encounter) == 1
    assert encounter["note"]["note"]["plan"].endswith("and topical diclofenac")


def test_an_oral_paracetamol_beside_a_gel_keeps_its_own_name() -> None:
    """The rename is the gel's, not the sentence's: the tablet in the same clause stays."""
    encounter = _as_a_visit("paracetamol 500 mg PO q6h PRN, and paracetamol gel 1 % topically")
    the_gel_named(encounter)
    assert encounter["note"]["note"]["plan"] == (
        "paracetamol 500 mg PO q6h PRN, and diclofenac gel 1 % topically")


def test_a_passage_with_no_gel_in_it_is_left_alone() -> None:
    """An oral course names no formulation, so nothing in it is a gel."""
    encounter = _as_a_visit("paracetamol 1000 mg orally three times daily for 3 days")
    assert the_gel_named(encounter) == 0


@pytest.mark.parametrize("written,instead", [("paracetamol", "diclofenac"),
                                             ("Paracetamol", "Diclofenac"),
                                             ("acetaminophen", "diclofenac"),
                                             ("Acetaminophen", "Diclofenac")])
def test_the_new_name_is_capitalized_the_way_the_old_one_was(written: str, instead: str) -> None:
    """A gel opening a sentence keeps its capital."""
    assert as_the_case_was(written) == instead


def test_a_sentence_opening_on_the_gel_keeps_its_capital() -> None:
    """Read through the rewrite, not only through the helper."""
    encounter = _as_a_visit("Paracetamol gel 1 % topically three times daily.")
    the_gel_named(encounter)
    assert encounter["note"]["note"]["plan"].startswith("Diclofenac gel 1 %")


def test_the_restored_order_is_one_of_the_two_shapes_the_corpus_writes() -> None:
    """A strength as a percentage and an amount in grams, both topical."""
    for dose, unit in ((1.0, "%"), (2.0, "g")):
        order = as_a_topical_order_reads(dose, unit, "three times daily", "4 weeks")
        assert order["drug_name"] == "diclofenac gel"
        assert order["route"] == "topical"
        assert (order["dosage"], order["dosage_unit"]) == (dose, unit)


def test_the_order_a_visit_describes_is_put_back() -> None:
    """A visit whose prose describes a gel is given the order for it."""
    encounter = _as_a_visit("diclofenac gel 1 % topically", orders=[{"drug_name": "paracetamol"}])
    assert the_topical_order_restored(encounter, 1.0, "%", "three times daily", "4 weeks") == 1
    assert [order["drug_name"] for order in encounter["medications"]] == [
        "paracetamol", "diclofenac gel"]


def test_a_visit_already_holding_the_gel_is_not_given_a_second_one() -> None:
    """The six visits that escaped the substitution must not gain a duplicate."""
    encounter = _as_a_visit("diclofenac gel 1 %",
                            orders=[{"drug_name": "diclofenac gel 1% (topical)"}])
    assert the_topical_order_restored(encounter, 1.0, "%", "three times daily", "4 weeks") == 0
    assert len(encounter["medications"]) == 1


def test_the_bar_is_narrowed_to_the_route_it_is_true_of() -> None:
    """The substitution's sentence is right about the tablet and wrong about the gel."""
    encounter = _as_a_visit("Knee pain reviewed." + THE_BAR_AS_IT_WAS)
    assert the_bar_narrowed(encounter) == 1
    assert THE_BAR_AS_IT_READS in encounter["note"]["note"]["plan"]
    assert THE_BAR_AS_IT_WAS not in encounter["note"]["note"]["plan"]


def test_the_narrowed_bar_still_rules_out_the_tablet() -> None:
    """Narrowing the sentence must not turn it into a licence for an oral course."""
    assert THE_BAR_AS_IT_READS.startswith("No oral anti-inflammatory is given")
    assert "topical anti-inflammatory" in THE_BAR_AS_IT_READS
    assert "the family is told which over-the-counter medicines to avoid" in THE_BAR_AS_IT_READS


def test_a_visit_without_the_bar_gains_nothing() -> None:
    """Thirteen of the thirty-two never carried the sentence, and must not be given one."""
    encounter = _as_a_visit("Apply diclofenac gel 1 % three times daily.")
    assert the_bar_narrowed(encounter) == 0
    assert encounter["note"]["note"]["plan"] == "Apply diclofenac gel 1 % three times daily."


def test_a_visit_off_the_roster_is_untouched() -> None:
    """The pass reads its roster, so a visit not on it is not rewritten."""
    encounter = _as_a_visit("paracetamol gel 1 % topically three times daily")
    assert settled({"mrn_no": "PT999999"}, [encounter]) == {}
    assert "paracetamol gel" in encounter["note"]["note"]["plan"]


def test_a_record_with_no_visits_reports_nothing() -> None:
    """The empty record, which every roster-driven pass has to survive."""
    assert settled({"mrn_no": "PT000134"}, []) == {}
    assert settled({}, []) == {}


def test_a_rostered_visit_is_rewritten_three_ways() -> None:
    """One visit, read end to end: the name, the order and the bar."""
    mrn, index, *_rest = AS_THE_GEL_IS_RESTORED[0]
    encounter = _as_a_visit(
        "paracetamol gel 1 % topically three times daily for 4 weeks." + THE_BAR_AS_IT_WAS,
        orders=[{"drug_name": "paracetamol", "dosage": 1000.0, "route": "oral"}], index=index)
    assert settled({"mrn_no": mrn}, [encounter]) == {
        AS_A_REWRITE_IS_REPORTED[0]: 1, AS_A_REWRITE_IS_REPORTED[1]: 1,
        AS_A_REWRITE_IS_REPORTED[2]: 1}
    plan = encounter["note"]["note"]["plan"]
    assert "diclofenac gel 1 %" in plan and "paracetamol gel" not in plan
    assert THE_BAR_AS_IT_READS in plan
    assert encounter["medications"][-1]["route"] == "topical"


def test_the_roster_names_each_visit_once() -> None:
    """A visit listed twice would be rewritten twice and counted twice."""
    addressed = [(mrn, index) for mrn, index, *_rest in AS_THE_GEL_IS_RESTORED]
    assert len(addressed) == len(set(addressed)) == A_GEL_RESTORED
    assert len({mrn for mrn, _index, *_rest in AS_THE_GEL_IS_RESTORED}) == A_RECORD_HOLDING_ONE


def test_every_roster_row_states_a_dose_the_corpus_can_write() -> None:
    """A gel is dosed as a strength or as an amount, and as nothing else."""
    for mrn, index, dose, unit, frequency, duration in AS_THE_GEL_IS_RESTORED:
        assert unit in AS_A_GEL_IS_DOSED, f"{mrn} e{index}"
        assert dose > 0, f"{mrn} e{index}"
        assert frequency and duration, f"{mrn} e{index}"


def test_every_repair_name_is_distinct_and_gates_the_write() -> None:
    """A name outside the tuple would make its repair and throw it away."""
    assert len(AS_A_REWRITE_IS_REPORTED) == len(set(AS_A_REWRITE_IS_REPORTED)) == 3


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_record_gives_paracetamol_a_formulation_it_has_none_of(cohort: str) -> None:
    """Corpus-wide: paracetamol is a tablet, a syrup and a suppository, and never a gel."""
    found = []
    for mrn, encounters in THE_VISITS[cohort].items():
        for encounter in encounters:
            prose = _every_prose(encounter)
            for pattern in (A_GEL_NAMED_FIRST, A_GEL_NAMED_SECOND):
                found += [(mrn, encounter["metadata"].get("event_index"), got.group(0))
                          for got in pattern.finditer(prose)]
    assert found == [], found


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_order_gives_paracetamol_a_topical_route(cohort: str) -> None:
    """The order side of the same fault."""
    for mrn, encounters in THE_VISITS[cohort].items():
        for encounter in encounters:
            for order in encounter.get("medications") or ():
                name = str(order.get("drug_name") or "")
                if not re.search(THE_DRUG_WITH_NO_GEL, name):
                    continue
                assert str(order.get("route") or "").lower() != "topical", (
                    f"{mrn} E{encounter['metadata'].get('event_index')}: {name}")


def test_every_rostered_visit_now_holds_the_order_it_describes() -> None:
    """The restored order is in the record, once, by the route that makes it safe."""
    for mrn, index, dose, unit, frequency, duration in AS_THE_GEL_IS_RESTORED:
        cohort = "eval" if mrn.startswith("EV") else "main"
        encounter = next(one for one in THE_VISITS[cohort][mrn]
                         if one["metadata"]["event_index"] == index)
        gels = [order for order in encounter.get("medications") or ()
                if "diclofenac" in str(order.get("drug_name") or "").lower()]
        assert len(gels) == 1, f"{mrn} e{index}"
        assert gels[0]["route"] == "topical", f"{mrn} e{index}"
        assert (gels[0]["dosage"], gels[0]["dosage_unit"]) == (dose, unit), f"{mrn} e{index}"
        assert (gels[0]["frequency"], gels[0]["duration"]) == (frequency, duration), (
            f"{mrn} e{index}")


def test_the_gel_each_visit_holds_is_the_gel_its_prose_describes() -> None:
    """The order and the sentence have to name the same drug."""
    for mrn, index, *_rest in AS_THE_GEL_IS_RESTORED:
        cohort = "eval" if mrn.startswith("EV") else "main"
        encounter = next(one for one in THE_VISITS[cohort][mrn]
                         if one["metadata"]["event_index"] == index)
        assert "diclofenac" in _every_prose(encounter).lower(), f"{mrn} e{index}"


def test_no_visit_holding_a_gel_still_bars_the_route_it_takes() -> None:
    """The narrowing is the gel's: a record with no gel keeps the sentence, which is true of it.

    The substitution's sentence says no anti-inflammatory is given, and in the records whose only
    NSAID was an oral course that is exactly what happened. It is wrong only where a topical agent
    stands beside it, so only those visits are narrowed.
    """
    for mrn, index, *_rest in AS_THE_GEL_IS_RESTORED:
        cohort = "eval" if mrn.startswith("EV") else "main"
        encounter = next(one for one in THE_VISITS[cohort][mrn]
                         if one["metadata"]["event_index"] == index)
        prose = _every_prose(encounter)
        assert THE_BAR_AS_IT_WAS not in prose, f"{mrn} e{index}"
        if "anti-inflammatory is given" in prose:
            assert THE_BAR_AS_IT_READS in prose, f"{mrn} e{index}"


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_corpus_leaves_this_pass_nothing_to_report(cohort: str) -> None:
    """The whole report, not only the repairs: a settled corpus answers with an empty dict."""
    reported: Dict[str, int] = {}
    for record in THE_RECORDS[cohort]:
        for name, how_many in settled(record,
                                      THE_VISITS[cohort].get(record["mrn_no"]) or []).items():
            reported[name] = reported.get(name, 0) + how_many
    assert reported == {}, reported
