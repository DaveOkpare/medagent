"""No replacement threshold runs against the treatment it gates.

Covers `let_a_threshold_run_the_way_its_treatment_does`, and carries the audit itself: in neither
cohort does a plan gate a potassium replacement on the serum potassium rising, where the
replacement is what raises it, or on it being above a ceiling the same sentence aims to come down
to.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_threshold_run_the_way_its_treatment_does import (
    AS_THE_DOSE_FOLLOWS, AS_THE_THRESHOLD_TURNS, COHORT_FILES, followed, the_visit_at, turned)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in COHORT_FILES.items()}
# A replacement gated on the analyte rising, inside one clause of one sentence.
A_REPLACEMENT_GATED_UPWARD = re.compile(
    r"\b(?:replac\w*|supplement\w*|repleti\w*)\b[^.;]{0,70}?\bonce\b[^.;,]{0,40}?"
    r"(?:rises? above|>)\s*(\d+(?:\.\d+)?)", re.I)
# The published protocol's own middle band, where potassium goes into the fluid above 3.3.
THE_PROTOCOL_BAND = re.compile(r"3\.3", re.I)
A_PLAN_WORTH_TRUSTING = {"train": 5000, "eval": 1500}


def the_plans_of(cohort):
    """Every plan and daily note in one chart, with the patient and visit it was written at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for field, written in ((event.get("note") or {}).get("note") or {}).items():
                if isinstance(written, str) and written:
                    yield mrn, at, field, written


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_plans_rather_than_finding_none(cohort):
    assert len(list(the_plans_of(cohort))) >= A_PLAN_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_replacement_waits_for_the_recovery_it_produces(cohort):
    backwards = [(mrn, at, field, found.group(0))
                 for mrn, at, field, written in the_plans_of(cohort)
                 for sentence in re.split(r"(?<=[.!?])\s+|\n", written)
                 for found in [A_REPLACEMENT_GATED_UPWARD.search(sentence)]
                 if found and not THE_PROTOCOL_BAND.fullmatch(found.group(1))]
    assert backwards == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_THRESHOLD_TURNS))
def test_every_measured_threshold_already_runs_its_own_way(cohort):
    chart = THE_CHARTS[cohort]
    assert all(turned(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_THRESHOLD_TURNS[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_DOSE_FOLLOWS))
def test_every_measured_dose_already_follows_its_sentence(cohort):
    chart = THE_CHARTS[cohort]
    assert all(followed(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_DOSE_FOLLOWS[cohort])


def test_a_note_saying_neither_reading_is_refused():
    row = AS_THE_THRESHOLD_TURNS["train"][0]
    event = {"note": {"note": {row.field: "Potassium as required."}}}
    with pytest.raises(ValueError, match="does not say"):
        turned(event, row)


def test_a_threshold_is_turned_and_the_sentence_otherwise_kept():
    row = AS_THE_THRESHOLD_TURNS["train"][0]
    event = {"note": {"note": {row.field: f"• Potassium replacement: add 20 mEq KCl {row.was}, "
                                          "monitor q2 h."}}}
    assert turned(event, row) is True
    written = event["note"]["note"][row.field]
    assert row.instead in written
    assert written.startswith("• Potassium replacement: add 20 mEq KCl")
    assert written.endswith("monitor q2 h.")


def test_an_order_the_visit_does_not_hold_is_refused():
    row = AS_THE_DOSE_FOLLOWS["train"][0]
    with pytest.raises(ValueError, match="holds no order"):
        followed({"medications": []}, row)


def test_an_order_is_put_where_its_sentence_names_it():
    row = AS_THE_DOSE_FOLLOWS["train"][0]
    event = {"medications": [{"drug_name": row.drug, "dosage": row.was, "dosage_unit": "mg"}]}
    assert followed(event, row) is True
    assert event["medications"][0]["dosage"] == row.instead
    assert event["medications"][0]["dosage_unit"] == "mg"


def test_the_protocols_own_band_is_not_a_backwards_threshold():
    """Insulin is held below 3.3 and potassium goes into the fluid above it."""
    band = ("\u2022 Potassium replacement: add 20\u202fmmol of KCl to each litre of IV fluid "
            "once serum K+ >3.3\u202fmmol/L; monitor q1h.")
    found = A_REPLACEMENT_GATED_UPWARD.search(band)
    assert found is not None and THE_PROTOCOL_BAND.fullmatch(found.group(1))


def test_a_comparator_on_another_figure_is_not_this_fault():
    """The rising comparator belongs to the glucose, and the potassium's is its own."""
    assert A_REPLACEMENT_GATED_UPWARD.search(
        "Add IV potassium chloride once glucose >200 mg/dL and serum K+ <5.0 mmol/L") is None
