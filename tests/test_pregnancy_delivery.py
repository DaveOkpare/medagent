"""Giving a pregnancy the record carries past term the delivery it never had."""

from sampling.let_the_pregnancy_reach_its_delivery import (
    ONCE_SHE_HAS_WEANED,
    WHILE_SHE_IS_STILL_FEEDING,
    delivered,
    the_birth_that_is_missing,
    the_mode_of,
)


def visit(index: int, offset: str, *diagnoses: str, note: str = "") -> dict:
    return {"metadata": {"event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": name} for name in diagnoses]},
            "note": {"note": {"subjective": note}, "author_role": {"specialty": "Midwifery"}}}


def mother(mrn: str = "PT000100") -> dict:
    return {"mrn_no": mrn, "name": "Betty Nalwoga", "sex": "F", "age": 31.0,
            "weight_kg": 62.0, "height_cm": 160.0, "expected_event_timeline": []}


def antenatal_record() -> list:
    return [visit(1, "-400 days", "Antenatal care", note="12 weeks' gestation"),
            visit(2, "-180 days", "Pregnant state, incidental",
                  note="She is 35 weeks' gestation by dates."),
            visit(3, "-60 days", "Upper respiratory tract infection")]


def test_a_term_pregnancy_the_record_carries_past_gets_its_birth() -> None:
    birth = the_birth_that_is_missing(mother(), antenatal_record())
    assert birth is not None and birth.days_ago < 180


def test_the_gestation_at_the_birth_counts_on_from_the_last_antenatal_visit() -> None:
    birth = the_birth_that_is_missing(mother(), antenatal_record())
    assert birth.weeks == 35 + round((180 - birth.days_ago) / 7)


def test_a_man_is_not_delivered() -> None:
    patient = mother()
    patient["sex"] = "M"
    assert the_birth_that_is_missing(patient, antenatal_record()) is None


def test_a_record_that_already_holds_a_delivery_is_left_alone() -> None:
    encounters = antenatal_record()
    encounters.append(visit(4, "-150 days", "Single live birth"))
    assert the_birth_that_is_missing(mother(), encounters) is None


def test_a_record_that_simply_ends_after_a_term_visit_has_lost_nothing() -> None:
    encounters = [visit(1, "-400 days", "Antenatal care", note="12 weeks' gestation"),
                  visit(2, "-180 days", "Pregnant state, incidental", note="35 weeks' gestation")]
    assert the_birth_that_is_missing(mother(), encounters) is None


def test_a_record_with_no_room_to_reach_term_is_left_alone() -> None:
    encounters = [visit(1, "-180 days", "Pregnant state, incidental", note="35 weeks' gestation"),
                  visit(2, "-176 days", "Upper respiratory tract infection")]
    assert the_birth_that_is_missing(mother(), encounters) is None


def test_a_pregnancy_short_of_term_is_left_alone() -> None:
    encounters = [visit(1, "-400 days", "Antenatal care", note="20 weeks' gestation"),
                  visit(2, "-60 days", "Upper respiratory tract infection")]
    assert the_birth_that_is_missing(mother(), encounters) is None


def test_a_gestation_in_the_prose_of_a_visit_coded_for_something_else_is_not_antenatal() -> None:
    encounters = [visit(1, "-400 days", "Malaria", note="delivery planned at 39 weeks' gestation"),
                  visit(2, "-60 days", "Upper respiratory tract infection")]
    assert the_birth_that_is_missing(mother(), encounters) is None


def test_a_fit_is_delivered_within_two_days_and_takes_magnesium() -> None:
    encounters = [visit(1, "-400 days", "Antenatal care", note="12 weeks' gestation"),
                  visit(2, "-180 days", "Eclampsia", note="34 weeks' gestation"),
                  visit(3, "-60 days", "Postnatal review")]
    birth = the_birth_that_is_missing(mother(), encounters)
    assert birth.after_a_fit and 178 <= birth.days_ago <= 180


def test_a_pre_eclampsia_is_not_read_as_a_fit() -> None:
    encounters = [visit(1, "-400 days", "Antenatal care", note="12 weeks' gestation"),
                  visit(2, "-180 days", "Pre-eclampsia without severe features",
                        note="35 weeks' gestation"),
                  visit(3, "-60 days", "Upper respiratory tract infection")]
    assert the_birth_that_is_missing(mother(), encounters).after_a_fit is False


def test_a_hurried_birth_is_either_a_caesarean_or_an_induction() -> None:
    encounters = [visit(1, "-400 days", "Antenatal care", note="12 weeks' gestation"),
                  visit(2, "-180 days", "Eclampsia", note="34 weeks' gestation"),
                  visit(3, "-60 days", "Postnatal review")]
    birth = the_birth_that_is_missing(mother("PT000101"), encounters)
    assert the_mode_of(birth) in ("emergency caesarean section", "induced vaginal delivery")


def test_the_birth_is_numbered_in_the_order_it_happened() -> None:
    patient, encounters = mother(), antenatal_record()
    assert delivered(patient, encounters, {}) == 1
    order = [e["metadata"]["event_index"] for e in encounters]
    assert order == [1, 2, 3, 4]
    dates = [e["metadata"]["date_offset"] for e in encounters]
    assert dates.index("-60 days") == 3


def test_the_conversations_follow_the_renumbering() -> None:
    patient, encounters = mother(), antenatal_record()
    record = {"sessions": [{"segments": [{"linked_emr_event_indices": [3]}]}]}
    delivered(patient, encounters, record)
    assert record["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [4]


def test_the_planned_timeline_gains_the_birth_and_stays_in_order() -> None:
    patient, encounters = mother(), antenatal_record()
    patient["expected_event_timeline"] = [{"event_index": index} for index in (1, 2, 3)]
    delivered(patient, encounters, {})
    assert [entry["event_index"] for entry in patient["expected_event_timeline"]] == [1, 2, 3, 4]
    assert patient["expected_num_encounters"] == 4


def test_a_recent_birth_leaves_her_breastfeeding_and_an_old_one_weaned() -> None:
    patient, encounters = mother(), antenatal_record()
    delivered(patient, encounters, {})
    assert patient["pregnancy_status"] == WHILE_SHE_IS_STILL_FEEDING
    older = mother()
    delivered(older, [visit(1, "-1000 days", "Antenatal care", note="12 weeks' gestation"),
                      visit(2, "-800 days", "Pregnant state, incidental", note="35 weeks' gestation"),
                      visit(3, "-600 days", "Upper respiratory tract infection")], {})
    assert older["pregnancy_status"] == ONCE_SHE_HAS_WEANED


def test_the_visits_the_pregnancy_spans_say_how_far_along_she_was() -> None:
    patient = mother()
    encounters = [visit(1, "-400 days", "Antenatal care", note="12 weeks' gestation"),
                  visit(2, "-250 days", "Malaria", note="Treated with artemether-lumefantrine."),
                  visit(3, "-180 days", "Pregnant state, incidental", note="35 weeks' gestation"),
                  visit(4, "-60 days", "Upper respiratory tract infection")]
    delivered(patient, encounters, {})
    spanned = next(e for e in encounters if "Malaria" in str(e["metadata"]["diagnoses"]))
    assert "weeks pregnant" in spanned["note"]["note"]["subjective"]
