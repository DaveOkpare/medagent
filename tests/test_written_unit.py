"""Writing the unit on a result that left it off, so it can be read against its own range."""

from sampling.settle_the_written_unit import settled, settled_notation


def metric(value: str, limits: str, abnormal: bool = False) -> dict:
    return {"name": "WBC", "observed_value": value, "reference_range": limits,
            "is_abnormal": abnormal}


# ---- a result missing the unit its range carries -------------------------------------------------


def test_a_bare_result_is_given_its_range_s_unit():
    held = metric("8.3", "4.0-11.0 x10^9/L")
    settled_notation(held)
    assert held["observed_value"] == "8.3 x10^9/L"


def test_the_unit_is_read_after_both_limits_not_the_first():
    """A range's unit follows both of its limits; reading it after the first gives `-11 x10^9/L`."""
    held = metric("210", "150-400 x10^9/L")
    settled_notation(held)
    assert held["observed_value"] == "210 x10^9/L"


# ---- a range missing the unit its result carries ---------------------------------------------------


def test_a_bare_range_is_given_its_result_s_unit():
    held = metric("8.3 x10^9/L", "4.0-11.0")
    settled_notation(held)
    assert held["reference_range"] == "4.0-11.0 x10^9/L"


# ---- a count printed per microlitre -----------------------------------------------------------------


def test_a_white_count_per_microlitre_is_restated_on_its_range_s_scale():
    """A litre holds a million microlitres, so 21,037 per microlitre is 21.0 x10^9/L."""
    held = metric("21037", "4-11 x10^9/L")
    settled_notation(held)
    assert held["observed_value"] == "21.037 x10^9/L"


def test_a_platelet_count_per_microlitre_is_restated_too():
    held = metric("250000", "150-400 x10^9/L")
    settled_notation(held)
    assert held["observed_value"] == "250 x10^9/L"


def test_a_red_cell_count_per_microlitre_uses_its_own_scale():
    held = metric("5000000", "4.5-5.9 x10^12/L")
    settled_notation(held)
    assert held["observed_value"] == "5 x10^12/L"


def test_a_result_just_outside_its_range_is_not_mistaken_for_a_count():
    held = metric("6.1", "4.5-5.9 x10^12/L")
    settled_notation(held)
    assert held["observed_value"] == "6.1 x10^12/L"


# ---- what is left alone -----------------------------------------------------------------------------


def test_a_result_already_on_its_range_s_scale_is_untouched():
    assert settled_notation(metric("8.3 x10^9/L", "4.0-11.0 x10^9/L")) is None


def test_a_result_with_no_unit_anywhere_is_untouched():
    assert settled_notation(metric("62", "40-75")) is None


def test_a_titre_is_never_touched():
    assert settled_notation(metric("1:320", "1:80")) is None


def test_a_range_that_is_not_a_band_is_untouched():
    assert settled_notation(metric("1860", "< 125 pg/mL")) is None


# ---- the flag that follows ----------------------------------------------------------------------------


def test_a_leucocytosis_the_record_could_not_read_is_flagged():
    held = metric("21037", "4-11 x10^9/L", abnormal=False)
    settled(held)
    assert held["is_abnormal"] is True


def test_a_normal_count_stays_normal():
    held = metric("250000", "150-400 x10^9/L", abnormal=True)
    settled(held)
    assert held["is_abnormal"] is False


def test_nothing_settled_leaves_the_flag_alone():
    held = metric("62", "40-75", abnormal=True)
    assert settled(held) is None and held["is_abnormal"] is True
