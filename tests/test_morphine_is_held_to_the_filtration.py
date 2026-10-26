"""Keeping a standing morphine order inside what a failing kidney can clear.

Morphine is conjugated in the liver into morphine-6- and morphine-3-glucuronide, and the kidney
clears those. Under a filtration rate of 30 they accumulate, so a standing six-hourly dose arrives
while the one before it is still working. The drug stays -- it is the only strong opioid most of
these settings have -- at half the dose, eight-hourly; and where the note beside the order says the
morphine was given as needed, the order says so too.
"""

import json
import pathlib

import pytest

from sampling.let_the_drug_be_one_the_patient_can_take import (
    A_FAILING_FILTRATION,
    A_SCHEDULE_TOO_OFTEN_FOR_A_FAILING_KIDNEY,
    MORPHINE,
    _days_ago,
    the_dose_a_failing_kidney_allows,
    the_eight_hourly_spelling_of,
    the_filtration_rate_by,
    the_filtration_rates_in,
    the_note_says_it_was_given_as_needed,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")


@pytest.mark.parametrize("ordered,allowed", [(5.0, 2.5), (2.0, 1.0), (1.5, 1.0), (10.0, 5.0),
                                             (1.0, 1.0), (0.5, 1.0)])
def test_the_renal_dose_is_half_rounded_to_a_writable_figure(ordered, allowed):
    assert the_dose_a_failing_kidney_allows(ordered) == allowed


@pytest.mark.parametrize("six,eight", [("q6h", "q8h"), ("every 6 h", "every 8 h"),
                                       ("every 6 hours", "every 8 hours"),
                                       ("every six hours", "every eight hours"),
                                       ("Every Six Hours", "Every Eight Hours")])
def test_the_new_interval_keeps_the_spelling_the_note_used(six, eight):
    assert the_eight_hourly_spelling_of(six) == eight


@pytest.mark.parametrize("frequency", ["every 6 hours", "every 4 hours", "q6h", "q4h",
                                       "four times daily", "every hour", "every 20 minutes"])
def test_a_schedule_a_failing_kidney_cannot_keep_up_with(frequency):
    assert A_SCHEDULE_TOO_OFTEN_FOR_A_FAILING_KIDNEY.search(frequency)


@pytest.mark.parametrize("frequency", ["every 8 hours", "every 12 hours", "every 24 hours",
                                       "twice daily", "once daily", "as needed", "once only",
                                       "continuous infusion"])
def test_a_schedule_a_failing_kidney_can_clear(frequency):
    assert not A_SCHEDULE_TOO_OFTEN_FOR_A_FAILING_KIDNEY.search(frequency)


def _note(text):
    return {"note": {"note": {"plan": text}}}


def test_a_breakthrough_dose_does_not_make_the_standing_one_as_needed():
    standing = _note("Morphine oral solution 5 mg every six hours with breakthrough dosing "
                     "as needed.")
    assert not the_note_says_it_was_given_as_needed(standing, [5.0])


def test_a_dose_written_as_needed_beside_its_schedule_is_one():
    assert the_note_says_it_was_given_as_needed(_note("Oral morphine 5 mg q6h PRN was commenced."),
                                                [5.0])


def test_another_drugs_as_needed_order_in_the_same_sentence_is_not_the_morphines():
    together = _note("Initiated sodium chloride 3% 250 mL IV as needed for ICP, levetiracetam "
                     "500 mg IV BID, morphine 5 mg IV q6h.")
    assert not the_note_says_it_was_given_as_needed(together, [5.0])


def test_an_instruction_to_adjust_as_needed_is_not_an_as_needed_dose():
    adjust = _note("Morphine 5 mg IV every 6 h for 48 h, reassess pain score and adjust as needed.")
    assert not the_note_says_it_was_given_as_needed(adjust, [5.0])


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_standing_morphine_order_outruns_a_failing_kidney(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    outrunning = []
    for mrn, encounters in emr.items():
        measured = the_filtration_rates_in(encounters)
        if not measured:
            continue
        for encounter in encounters:
            rate = the_filtration_rate_by(_days_ago(encounter), measured)
            if rate is None or rate >= A_FAILING_FILTRATION:
                continue
            for order in encounter.get("medications") or []:
                if (MORPHINE.search(str(order.get("drug_name") or ""))
                        and A_SCHEDULE_TOO_OFTEN_FOR_A_FAILING_KIDNEY.search(
                            str(order.get("frequency") or ""))):
                    outrunning.append(f"{mrn} E{encounter['metadata']['event_index']} "
                                      f"{order['dosage']} {order['frequency']} at eGFR {rate}")
    assert not outrunning, outrunning[:5]
