"""A conversation reads a visit about what it discusses, or it reads none.

Covers `let_the_segment_cite_a_visit_about_its_own_topic`. The case needing most care is the care
plan for a condition the patient carries and the chart has never reviewed: renaming it after the
visit beside it would make a lifestyle programme out of a choking or a drowning, so it keeps its
subject and loses the citation instead.

What is deliberately left: a conversation citing its own topic's visit and a comorbidity visit
beside it. A hundred and thirty-five do, fifty-four of them a dyslipidaemia beside a hypertension
or a diabetes review, which is one consultation rather than two citations.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

from data.corpus_files import DATA_DIR
from sampling.add_segment_details import as_the_tools_read
from sampling.let_the_segment_cite_a_visit_about_its_own_topic import (
    A_CONVALESCENT_OPENING, THE_VISIT_TOOLS, WHAT_IS_LEFT_FOR_JUDGMENT, the_citation_dropped,
    the_patient_carries, the_segments_reading_the_wrong_visit)
import semantic_checks as checks

THE_COHORTS = (("patients", "emr", "session_seeds"),
               ("patient_eval", "emr_eval", "session_seeds_eval"))
# The care plans whose citation was dropped, and the subject each keeps.
WHOSE_PLAN_KEPT_ITS_SUBJECT = {
    "PT000395": "Chronic Kidney Disease", "PT000566": "Albinism",
    "PT000613": "Inflammatory Bowel Disease", "PT000798": "Chronic Liver Disease / Cirrhosis",
    "PT000870": "Hypertension", "PT001061": "Hypertension",
    "PT001383": "Chronic Heart Failure", "EV000111": "Asthma", "EV000456": "Epilepsy",
}
A_PLAIN_CARE_PLAN_OPENS = "collaboratively building an ongoing care/lifestyle plan for"


def _loaded(name):
    return json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def the_records():
    """Every patient, their chart and their conversations, read once for the module."""
    held = []
    for patient_file, emr_file, seed_file in THE_COHORTS:
        emr, seeds = _loaded(emr_file), _loaded(seed_file)
        for patient in _loaded(patient_file):
            mrn = patient["mrn_no"]
            held.append((patient, seeds.get(mrn) or {},
                         checks.build_record(patient, list(emr.get(mrn) or []),
                                             seeds.get(mrn) or {})))
    return tuple(held)


def test_the_pass_has_settled_but_for_the_eight_it_names():
    """Every conversation reading the wrong visit is one the pass pins and explains."""
    loose = {(patient["mrn_no"], segment.label.partition(" ")[0])
             for patient, _, record in the_records()
             for segment in the_segments_reading_the_wrong_visit(record)}
    assert loose == set(WHAT_IS_LEFT_FOR_JUDGMENT)


def test_a_care_plan_for_a_background_condition_cites_no_visit():
    """It keeps the subject the patient carries, and stops reading a visit about something else."""
    seen = {}
    for patient, record, _ in the_records():
        mrn = patient["mrn_no"]
        if mrn not in WHOSE_PLAN_KEPT_ITS_SUBJECT:
            continue
        for session in record.get("sessions") or []:
            for segment in session.get("segments") or []:
                if segment["specific_condition_name"] != WHOSE_PLAN_KEPT_ITS_SUBJECT[mrn]:
                    continue
                if "Collaborative Care" not in segment["discussion_type"]:
                    continue
                seen[mrn] = segment
                assert segment["linked_emr_event_indices"] == [], mrn
                assert A_PLAIN_CARE_PLAN_OPENS in segment["details"], mrn
                assert "now that the last" not in segment["details"], mrn
    assert set(seen) == set(WHOSE_PLAN_KEPT_ITS_SUBJECT)


def test_a_dropped_citation_takes_the_visit_tools_with_it():
    """A conversation that reads no visit does not have to pull one up."""
    held = ["fetch_emr_visit", "log_triage_outcome"]
    segment = {"linked_emr_event_indices": [3], "mandatory_tools": list(held),
               "details": ("Ama and the AI are working out together how to manage Hypertension now "
                           "that the last emergency visit is behind them. Along the way, expect "
                           f"the assistant to need to: {as_the_tools_read(held)}.")}
    session = {"session_id": "S-001", "segments": [segment]}
    the_citation_dropped(segment, session, [session])
    assert segment["linked_emr_event_indices"] == []
    assert segment["mandatory_tools"] == ["log_triage_outcome"]
    assert A_PLAIN_CARE_PLAN_OPENS in segment["details"]
    assert "pull up the record of one particular visit" not in segment["details"]
    assert session["tool_list"] == ["log_triage_outcome"]


def test_a_topic_the_background_does_not_hold_is_not_kept():
    """The rename branch is for a conversation about something the record never mentions."""
    patient = {"medical_conditions": ["Hypertension", "Type 2 Diabetes Mellitus"]}
    assert the_patient_carries(patient, "Hypertension")
    assert not the_patient_carries(patient, "Chronic non-healing wound")


def test_a_conversation_citing_its_topic_and_a_comorbidity_keeps_both():
    """One consultation reads the lipid review and the diabetes review beside it."""
    for patient, record, _ in the_records():
        if patient["mrn_no"] != "PT000199":
            continue
        for session in record.get("sessions") or []:
            for segment in session.get("segments") or []:
                if segment["segment_id"] == "SEG-02" and session["session_id"] == "S-014":
                    assert segment["specific_condition_name"] == "Dyslipidemia"
                    assert sorted(segment["linked_emr_event_indices"]) == [6, 25]
                    return
    raise AssertionError("PT000199 S-014/SEG-02 is no longer on file")


def test_the_convalescent_opening_is_recognised_however_the_visit_is_named():
    """The clause names whichever kind of visit the record says it was."""
    for came_out_of in ("emergency visit", "hospital stay", "intensive care stay"):
        written = f"Ama and the AI are working out together how to manage Asthma now that the last {came_out_of} is behind them."
        assert A_CONVALESCENT_OPENING.search(written), came_out_of
