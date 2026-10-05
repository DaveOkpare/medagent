"""Bringing a figure a note quotes back to the observation the record holds."""

from sampling.hold_the_note_to_its_observations import (
    agrees,
    contradicted,
    corroborated,
    held_to_its_observations,
)

A_WHOLE_LINE = ("BP {bp} mmHg, PR {pr} bpm, Temp {temp} °C, RR {rr}/min, SpO2 {spo2}% on room air, "
                "weight 17.1 kg.")
STORED = {"BP": "90/57", "PR": 110, "Temp_celsius": 37.2, "RR": 26, "oxygen_saturation_pct": 97}


def visit(objective: str, vitals: dict | None = None, **sections) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": 1, "date_offset": "-3 months"},
            "vitals": dict(STORED if vitals is None else vitals),
            "note": {"note": {"subjective": sections.get("subjective", "Brought in vomiting."),
                              "objective": objective,
                              "assessment": sections.get("assessment", "Dehydration."),
                              "plan": sections.get("plan", "Fluids.")}}}


def agreeing(**changed) -> str:
    written = {"bp": "90/57", "pr": "110", "temp": "37.2", "rr": "26", "spo2": "97"}
    written.update(changed)
    return A_WHOLE_LINE.format(**written)


def pulse_in(encounter: dict) -> str:
    return encounter["note"]["note"]["objective"].split("PR ")[1].split(" bpm")[0]


# ---- whether the note quotes the record's own figure ----------------------------------------------


def test_the_same_figure_agrees():
    assert agrees("PR", 110, ["110"])


def test_a_different_figure_does_not():
    assert agrees("PR", 110, ["35"]) is False


def test_one_of_several_figures_matching_is_enough():
    assert agrees("BP", "146/88", ["152/92", "146/88"])


def test_a_pressure_written_with_its_unit_still_agrees():
    assert agrees("BP", "90/57", ["90/57 mmHg"])


def test_a_temperature_a_tenth_apart_is_a_different_reading():
    assert agrees("Temp_celsius", 37.7, ["37.6"]) is False


def test_a_temperature_written_identically_agrees():
    assert agrees("Temp_celsius", 37.2, ["37.2"])


def test_a_figure_the_note_never_quotes_is_not_judged():
    assert agrees("PR", 110, []) is None


# ---- which figures the record contradicts -----------------------------------------------------------


def test_a_line_that_matches_throughout_contradicts_nothing():
    assert contradicted(visit(agreeing())) == []


def test_the_one_figure_that_drifted_is_named():
    assert contradicted(visit(agreeing(pr="35"))) == ["PR"]


def test_a_fetal_heart_rate_is_not_the_patient_s_pulse():
    objective = agreeing() + " Fundal height 28 cm, fetal heart rate 148 bpm."
    assert contradicted(visit(objective)) == []


def test_a_line_agreeing_elsewhere_is_corroborated():
    assert corroborated(visit(agreeing(pr="35")))


def test_a_line_agreeing_nowhere_is_not():
    assert not corroborated(visit(agreeing(bp="118/78", pr="68", temp="37.0", rr="16", spo2="98")))


# ---- what the sweep restates -------------------------------------------------------------------------


def test_the_drifted_figure_is_put_back():
    encounter = visit(agreeing(pr="35"))
    assert held_to_its_observations(encounter) == 1 and pulse_in(encounter) == "110"


def test_the_rest_of_the_line_is_left_exactly_as_written():
    encounter = visit(agreeing(pr="35"))
    held_to_its_observations(encounter)
    assert "BP 90/57 mmHg" in encounter["note"]["note"]["objective"]
    assert "SpO2 97% on room air" in encounter["note"]["note"]["objective"]


def test_a_note_agreeing_throughout_is_not_touched():
    encounter = visit(agreeing())
    before = dict(encounter["note"]["note"])
    assert held_to_its_observations(encounter) == 0 and encounter["note"]["note"] == before


def test_a_line_agreeing_nowhere_is_left_for_a_reader():
    encounter = visit(agreeing(bp="118/78", pr="68", temp="37.0", rr="16", spo2="98"))
    before = dict(encounter["note"]["note"])
    assert held_to_its_observations(encounter) == 0 and encounter["note"]["note"] == before


def test_a_temperature_is_restated_to_one_decimal():
    encounter = visit(agreeing(temp="37.6"))
    held_to_its_observations(encounter)
    assert "Temp 37.2 °C" in encounter["note"]["note"]["objective"]


def test_a_second_reading_elsewhere_in_the_note_is_left_alone():
    """The record holds one figure; a note may still report how it changed during the visit."""
    encounter = visit(agreeing(), assessment="Pulse 35 bpm after the vagal manoeuvre.")
    assert held_to_its_observations(encounter) == 0


def test_several_drifted_figures_are_all_put_back():
    encounter = visit(agreeing(pr="35", rr="12"))
    assert held_to_its_observations(encounter) == 2 and contradicted(encounter) == []


def test_an_observation_the_record_does_not_hold_is_not_invented():
    encounter = visit(agreeing(pr="35"), vitals={**STORED, "PR": None})
    held_to_its_observations(encounter)
    assert pulse_in(encounter) == "35"


# ---- a ward note, which charts a stay rather than a visit --------------------------------------------

ON_ARRIVAL = ("Admission vitals showed profound shock (BP 90/57 mmHg, PR {pr} bpm, RR 26/min, "
              "SpO2 97 %, Temp 37.2 °C).")
A_WARD_ROUND = " Day 3 ward round: PR 96 bpm, afebrile, mobilising."


def ward(observations: str, daily: str = "") -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": 1, "date_offset": "-3 months"},
            "vitals": dict(STORED),
            "note": {"note": {"reason": "Shock.", "daily_notes": daily,
                              "assessment": "Hypovolaemic shock.", "operative_log": "None",
                              "observations": observations}}}


def test_a_pulse_the_arrival_reading_gets_wrong_is_found():
    assert contradicted(ward(ON_ARRIVAL.format(pr=56))) == ["PR"]


def test_a_pulse_charted_later_in_the_stay_is_not_the_arrival_reading():
    assert contradicted(ward(ON_ARRIVAL.format(pr=110), A_WARD_ROUND)) == []


def test_a_ward_note_that_names_no_arrival_reading_is_not_judged():
    assert contradicted(ward("Hourly monitoring through the night.", A_WARD_ROUND)) == []


def test_a_range_across_the_stay_is_not_the_arrival_reading():
    """"ranged from a peak of 150/100 to a nadir of 113/63" gives the ends, not the arrival."""
    summary = "Admission vitals ranged from a peak PR of 150 bpm to a nadir of 58 bpm by day 4."
    assert contradicted(ward(summary)) == []


def test_the_arrival_reading_is_put_back_where_it_is_written():
    encounter = ward(ON_ARRIVAL.format(pr=56))
    assert held_to_its_observations(encounter) == 1
    assert "PR 110 bpm" in encounter["note"]["note"]["observations"]


def test_the_rest_of_a_ward_note_survives_the_restatement():
    encounter = ward(ON_ARRIVAL.format(pr=56), A_WARD_ROUND)
    held_to_its_observations(encounter)
    assert encounter["note"]["note"]["daily_notes"] == A_WARD_ROUND
    assert "SpO2 97 %" in encounter["note"]["note"]["observations"]


def test_a_typographic_space_beside_the_figure_is_left_as_written():
    encounter = ward("Admission vitals: PR 56 bpm, Temp 37.2 °C on arrival.")
    held_to_its_observations(encounter)
    assert " °C" in encounter["note"]["note"]["observations"]


def test_a_ward_note_s_assessment_is_not_read_whole():
    """A ward note has an `assessment` too, and it speaks of the day the patient left."""
    encounter = ward(ON_ARRIVAL.format(pr=110))
    encounter["note"]["note"]["assessment"] = "Vitals have stabilised (PR 78 bpm, BP 138/84 mmHg)."
    assert contradicted(encounter) == []


def test_an_outpatient_note_s_assessment_is_still_read_whole():
    """No ward sections, so the whole note states this visit's observations."""
    encounter = visit("Afebrile, chest clear.", assessment="Reviewed; pulse 35 bpm throughout.")
    assert contradicted(encounter) == ["PR"]
