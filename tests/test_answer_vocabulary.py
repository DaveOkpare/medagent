"""Folding a reply's words onto the vocabulary the schema declares."""

from jobs.common.answer_vocabulary import in_schema_vocabulary


def _reply(**order) -> dict:
    written = {"drug_name": "salbutamol", "dosage": 2.5, "dosage_unit": "mg", "route": "inhaled",
               "frequency": "once daily", "duration": "3 days"}
    written.update(order)
    return {"medications": [written]}


def _order(reply: dict) -> dict:
    return in_schema_vocabulary(reply)["medications"][0]


def test_once_means_once_only():
    assert _order(_reply(frequency="once"))["frequency"] == "once only"


def test_continuous_means_a_continuous_infusion():
    assert _order(_reply(frequency="continuous"))["frequency"] == "continuous infusion"


def test_a_micro_sign_means_micrograms():
    assert _order(_reply(dosage_unit="µg"))["dosage_unit"] == "mcg"


def test_an_interval_the_schema_carries_is_left_as_answered():
    assert _order(_reply(frequency="every 20 minutes"))["frequency"] == "every 20 minutes"


def test_as_needed_beside_an_interval_moves_to_the_duration():
    settled = _order(_reply(frequency="every 6 hours as needed", duration="5 days"))
    assert settled["frequency"] == "every 6 hours"
    assert settled["duration"] == "5 days, as needed"


def test_a_duration_that_already_says_as_needed_is_not_told_twice():
    settled = _order(_reply(frequency="every 8 hours as needed", duration="5 days as needed"))
    assert settled["duration"] == "5 days as needed"


def test_as_needed_alone_stays_the_schedule():
    assert _order(_reply(frequency="prn"))["frequency"] == "as needed"


def test_a_schedule_the_schema_does_not_carry_is_left_to_be_refused():
    assert _order(_reply(frequency="every third Tuesday"))["frequency"] == "every third Tuesday"


def test_orders_written_under_the_refinement_stage_field_are_folded_too():
    reply = {"medication_orders": [{"frequency": "once", "dosage_unit": "mg", "duration": "1 day"}]}
    assert in_schema_vocabulary(reply)["medication_orders"][0]["frequency"] == "once only"


def test_a_reply_with_no_orders_is_returned_unchanged():
    assert in_schema_vocabulary({"note": {}}) == {"note": {}}


# ---- a route written as a prescription chart writes it ---------------------------------------------


def folded_order(**order) -> dict:
    return in_schema_vocabulary({"medications": [order]})["medications"][0]


def test_iv_is_the_intravenous_route():
    assert folded_order(drug_name="ceftriaxone", route="IV")["route"] == "intravenous"


def test_a_route_written_with_stops_is_still_that_route():
    assert folded_order(drug_name="adrenaline", route="I.M.")["route"] == "intramuscular"


def test_by_mouth_is_the_oral_route():
    assert folded_order(drug_name="amoxicillin", route="by mouth")["route"] == "oral"


def test_a_nebulised_drug_is_inhaled():
    assert folded_order(drug_name="salbutamol", route="nebulised")["route"] == "inhalation"


def test_a_route_the_schema_already_writes_is_left_alone():
    assert folded_order(drug_name="insulin", route="subcutaneous")["route"] == "subcutaneous"


def test_a_route_that_is_not_a_known_abbreviation_is_left_as_answered():
    assert folded_order(drug_name="gentamicin", route="intraosseous")["route"] == "intraosseous"


# ---- a schedule that is only its own terms ----------------------------------------------------------


def test_as_needed_for_a_symptom_is_the_as_needed_schedule():
    folded = folded_order(drug_name="paracetamol", frequency="as needed for fever", duration="5 days")
    assert folded["frequency"] == "as needed"


def test_an_interval_with_terms_keeps_the_interval():
    folded = folded_order(drug_name="paracetamol", frequency="every 6 hours as needed for fever",
                          duration="5 days")
    assert folded["frequency"] == "every 6 hours" and "as needed" in folded["duration"]


def test_a_schedule_the_schema_does_not_carry_is_left_as_answered():
    """Not a synonym: refusing it is the point, so it must not be quietly bent into one."""
    folded = folded_order(drug_name="ORS", frequency="over 4 hours then after each stool")
    assert folded["frequency"] == "over 4 hours then after each stool"
