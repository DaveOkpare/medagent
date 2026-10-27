"""A brief leads with something the patient would say they have.

Covers `let_a_lead_complaint_be_something_the_patient_complains_of`: a fragment of an authored
history opening with a bare "on" is a timing or a treatment, not a complaint, and ten briefs had
the patient leading with one -- "on lying down" for reflux, "on endocrine therapy" for a breast
cancer follow-up.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.presentation_axes import complaints_in, is_a_complaint
from sampling.let_a_lead_complaint_be_something_the_patient_complains_of import (
    the_brief_led_by, the_lead_the_brief_states)

THE_SEEDS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
             for name in ("session_seeds", "session_seeds_eval")}
AS_THE_REFLUX_HISTORY_READS = ("heartburn and sour regurgitation after meals and on lying down "
                               "for {duration}")
AS_A_FOLLOW_UP_READS = ("a breast cancer follow-up {duration} after diagnosis of a hormone "
                        "receptor-positive tumour, on endocrine therapy")


def _the_segments():
    """Every segment of either cohort, with the session and patient that hold it."""
    for seeds in THE_SEEDS.values():
        for mrn, record in seeds.items():
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    yield mrn, session, segment


def test_no_brief_leads_with_something_that_is_not_a_complaint():
    for mrn, session, segment in _the_segments():
        stated = the_lead_the_brief_states(segment)
        if stated is None:
            continue
        assert is_a_complaint(stated), (
            f"{mrn} {session['session_id']}/{segment['segment_id']} leads with {stated!r}")


def test_no_reflux_brief_leads_with_when_the_heartburn_comes():
    led = {the_lead_the_brief_states(segment)
           for _, _, segment in _the_segments()
           if segment["specific_condition_name"].startswith("Gastroesophageal")}
    assert "on lying down" not in led
    assert {"heartburn", "sour regurgitation after meals"} <= led


def test_a_breast_cancer_follow_up_offers_no_choice_of_complaint():
    assert complaints_in(AS_A_FOLLOW_UP_READS) == (
        "a breast cancer follow-up after diagnosis of a hormone receptor-positive tumour",)


def test_a_reflux_history_lists_the_two_complaints_it_holds():
    assert complaints_in(AS_THE_REFLUX_HISTORY_READS) == (
        "heartburn", "sour regurgitation after meals")


def test_a_bare_on_is_not_a_complaint():
    assert not is_a_complaint("on lying down")
    assert not is_a_complaint("on endocrine therapy")
    assert not is_a_complaint("on ART since diagnosis")
    assert not is_a_complaint("on and off")


def test_a_word_that_merely_starts_with_on_is_still_a_complaint():
    assert is_a_complaint("ongoing cough")
    assert is_a_complaint("one-sided weakness")


def test_a_brief_without_the_clause_states_no_lead():
    assert the_lead_the_brief_states({"details": "Nothing about a lead complaint here."}) is None


def test_a_lead_is_substituted_inside_its_own_clause():
    brief = ("Keep it their own: of everything this condition brings, they lead with on lying down "
             "and the rest only comes out when asked; it bites at night.")
    rewritten = the_brief_led_by({"details": brief}, "heartburn")
    assert "they lead with heartburn and the rest only comes out when asked" in rewritten
    assert rewritten.endswith("it bites at night.")


def test_a_lead_with_no_choice_behind_it_takes_its_clause_with_it():
    brief = ("Keep it their own: of everything this condition brings, they lead with on endocrine "
             "therapy and the rest only comes out when asked; it bites at night.")
    assert the_brief_led_by({"details": brief}, None) == "Keep it their own: it bites at night."
