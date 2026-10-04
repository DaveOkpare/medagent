"""Giving a kidney diagnosis the severity the record's own figures show."""

from sampling.settle_the_kidney_diagnosis import (
    AS_AN_INJURY,
    AS_STAGE_FOUR,
    CORRECTIONS,
    restate_throughout,
    restated,
)

NBSP_HYPHEN = "‑"


# ---- a filtration rate in the twenties is stage 4, not stage 5 ------------------------------------


def test_the_problem_lists_own_wording_becomes_the_stage_the_figures_show():
    assert (restated("End-stage renal disease palliative care", AS_STAGE_FOUR)
            == "Stage 4 chronic kidney disease under conservative care")


def test_the_conservative_framing_survives_because_that_is_what_she_is_having():
    """Managing advanced disease without dialysis is real practice; only the stage was wrong."""
    settled = restated(f"End{NBSP_HYPHEN}stage kidney disease managed conservatively without dialysis",
                       AS_STAGE_FOUR)
    assert settled == "Stage 4 chronic kidney disease managed conservatively without dialysis"


def test_the_non_breaking_hyphen_the_corpus_writes_is_recognised():
    assert (restated(f"a history of end{NBSP_HYPHEN}stage renal disease", AS_STAGE_FOUR)
            == "a history of stage 4 chronic kidney disease")


def test_the_bracketed_palliative_note_becomes_conservative_care():
    assert (restated(f"End{NBSP_HYPHEN}stage renal disease (palliative)", AS_STAGE_FOUR)
            == "Stage 4 chronic kidney disease (conservative care)")


def test_the_code_moves_from_stage_five_to_stage_four():
    assert restated("Chronic kidney disease (N18.6)", AS_STAGE_FOUR) == "Chronic kidney disease (N18.4)"


def test_the_abbreviation_is_rewritten_too():
    assert "stage 4 chronic kidney disease" in restated("a background of ESRD palliative care",
                                                        AS_STAGE_FOUR)


# ---- a rate that falls and comes back is an injury ------------------------------------------------


def test_a_resolved_injury_withdraws_the_palliative_framing():
    """Nobody is given end-of-life care for an injury that resolved."""
    settled = restated("End-stage renal disease palliative care", AS_AN_INJURY)
    assert settled == "Acute kidney injury, resolved"
    assert "palliative" not in settled


def test_the_conservative_wording_becomes_an_injury_that_resolved():
    assert (restated("End-stage kidney disease managed conservatively without dialysis", AS_AN_INJURY)
            == "Acute kidney injury managed conservatively, since resolved")


def test_the_code_moves_from_chronic_disease_to_acute_injury():
    assert restated("Diagnosis (N18.6)", AS_AN_INJURY) == "Diagnosis (N17.9)"


# ---- how the capital is decided ------------------------------------------------------------------


def test_a_phrase_opening_a_sentence_keeps_its_capital():
    assert restated("Reviewed. End-stage renal disease is stable.", AS_STAGE_FOUR).startswith(
        "Reviewed. Stage 4")


def test_a_phrase_continuing_a_sentence_stays_lower_case():
    """An acronym is upper case wherever it stands, so the case cannot be read off the phrase."""
    assert "of stage 4" in restated("a background of ESRD and diabetes", AS_STAGE_FOUR)


def test_a_phrase_inside_a_bracketed_list_stays_lower_case():
    settled = restated(f"Comorbidities (obesity, end{NBSP_HYPHEN}stage renal disease palliative care) "
                       "remain stable.", AS_STAGE_FOUR)
    assert "obesity, stage 4 chronic kidney disease" in settled


# ---- reaching every place the record states it ----------------------------------------------------


def test_every_passage_of_a_record_is_rewritten():
    record = {"medical_conditions": ["End-stage renal disease palliative care", "Asthma"],
              "expected_event_timeline": [{"linked_condition": "End-stage renal disease palliative care",
                                           "encounter_summary": "Reviewed for her ESRD."}],
              "note": {"assessment": f"End{NBSP_HYPHEN}stage renal disease (palliative) is stable."}}
    assert restate_throughout(record, AS_STAGE_FOUR) == 4
    assert record["medical_conditions"][0] == "Stage 4 chronic kidney disease under conservative care"
    assert record["medical_conditions"][1] == "Asthma"


def test_the_condition_is_named_identically_wherever_it_is_the_join_key():
    """The plan and the encounter join on the condition's name, so one rename must serve both."""
    plan = {"linked_condition": "End-stage renal disease palliative care"}
    encounter = {"metadata": {"linked_condition": "End-stage renal disease palliative care"}}
    restate_throughout(plan, AS_STAGE_FOUR)
    restate_throughout(encounter, AS_STAGE_FOUR)
    assert plan["linked_condition"] == encounter["metadata"]["linked_condition"]


def test_a_record_naming_no_kidney_disease_is_left_alone():
    record = {"medical_conditions": ["Asthma"], "note": {"assessment": "Well."}}
    assert restate_throughout(record, AS_STAGE_FOUR) == 0


def test_both_records_are_individually_reviewed_and_say_why():
    assert {correction.mrn for correction in CORRECTIONS} == {"PT000005", "PT000471"}
    assert all(correction.reason for correction in CORRECTIONS)
