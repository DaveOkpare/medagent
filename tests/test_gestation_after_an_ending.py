"""Taking a gestation out of a visit that happened after the pregnancy ended."""

from sampling.fix_pregnancy_timeline import (_without_gestation_sentences,
                                             strip_gestation_after_an_ending)


def _event(index: int, when: str, diagnoses: list[str], note: str) -> dict:
    return {"metadata": {"event_index": index, "date_offset": when,
                         "diagnoses": [{"name": name, "icd10_code": ""} for name in diagnoses]},
            "note": {"note": {"subjective": note}}}


def _delivery(index: int, when: str) -> dict:
    return _event(index, when, ["Primary postpartum haemorrhage from uterine atony"],
                  "Delivered at term with heavy bleeding.")


def test_a_gestation_five_days_after_a_delivery_is_removed():
    events = [_delivery(1, "-305 days"),
              _event(2, "-300 days", ["Lymphatic filariasis with lymphoedema",
                                      "Pregnant state, incidental (41 weeks' gestation)"],
                     "She is 41 weeks' pregnant by dates and booked for antenatal care.")]
    assert strip_gestation_after_an_ending(events) == 1
    assert [entry["name"] for entry in events[1]["metadata"]["diagnoses"]] == \
        ["Lymphatic filariasis with lymphoedema"]
    assert "41 weeks" not in events[1]["note"]["note"]["subjective"]


def test_a_gestation_written_the_other_way_round_is_removed_too():
    events = [_delivery(1, "-305 days"),
              _event(2, "-300 days", ["Lymphatic filariasis with lymphoedema"],
                     "Pregnancy at 41 weeks - leg oedema worse. Compression advised.")]
    assert strip_gestation_after_an_ending(events) == 1
    assert "41 weeks" not in events[1]["note"]["note"]["subjective"]
    assert "Compression advised." in events[1]["note"]["note"]["subjective"]


def test_a_gestation_on_the_day_of_the_delivery_is_the_pregnancy_that_ended():
    """A woman is thirty-four weeks pregnant on the day she delivers at thirty-four weeks."""
    events = [_delivery(1, "-305 days"),
              _event(2, "-305 days", ["Pre-eclampsia", "Pregnant state, incidental (34 weeks' gestation)"],
                     "She is 34 weeks' pregnant by dates.")]
    assert strip_gestation_after_an_ending(events) == 0


def test_a_new_pregnancy_after_an_old_delivery_is_left_alone():
    events = [_delivery(1, "-3 years"),
              _event(2, "-2 months", ["Antenatal care", "Pregnant state, incidental (20 weeks' gestation)"],
                     "She is 20 weeks' pregnant by dates.")]
    assert strip_gestation_after_an_ending(events) == 0
    assert len(events[1]["metadata"]["diagnoses"]) == 2


def test_a_record_with_no_ending_is_left_alone():
    events = [_event(1, "-2 months", ["Antenatal care", "Pregnant state, incidental (20 weeks' gestation)"],
                     "She is 20 weeks' pregnant by dates.")]
    assert strip_gestation_after_an_ending(events) == 0


def test_only_the_sentence_that_states_a_gestation_is_dropped():
    kept = _without_gestation_sentences("Leg swelling is worse. She is 41 weeks pregnant. Compression advised.")
    assert kept == "Leg swelling is worse. Compression advised."
