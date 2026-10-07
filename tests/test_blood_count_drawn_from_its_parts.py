"""Giving every blood count its own red cells, derived rather than drawn from stock."""

from typing import Any, Dict, List, Optional

from sampling.draw_the_blood_count_from_its_parts import (
    THE_RUNGS_OF_CELL_VOLUME,
    a_reproducible_fraction,
    redrawn,
    the_rung_of,
    within_the_same_rung,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "F", "weight_kg": 61.0, "height_cm": 160.0}


def count(hb: float, hct: float, rbc: float, mcv: Optional[float] = None,
          mch: Optional[float] = None, mchc: Optional[float] = None) -> Dict[str, Any]:
    metrics = [{"name": "Hemoglobin", "observed_value": f"{hb:g} g/dL"},
               {"name": "Haematocrit", "observed_value": f"{hct:g} %"},
               {"name": "Red Blood Cell Count", "observed_value": f"{rbc:g} x10^12/L"}]
    for name, figure, unit in (("Mean Cell Volume", mcv, "fL"),
                               ("Mean Cell Haemoglobin", mch, "pg"),
                               ("Mean Cell Haemoglobin Concentration", mchc, "g/dL")):
        if figure is not None:
            metrics.append({"name": name, "observed_value": f"{figure:g} {unit}"})
    return {"metadata": {"mrn_no": "PT1", "event_index": 1, "date_offset": "-1 month",
                         "diagnoses": [{"name": "Anaemia"}]},
            "note": {"note": {"objective": "Reviewed."}},
            "lab_results": [{"panel_name": "Full Blood Count", "metrics": metrics}]}


def figures(encounter: Dict[str, Any]) -> Dict[str, float]:
    return {str(m["name"]): float(str(m["observed_value"]).split()[0])
            for m in encounter["lab_results"][0]["metrics"]}


def test_a_microcytic_count_stays_microcytic() -> None:
    encounters = [count(11.0, 33.0, 4.5, mcv=74.0, mch=24.5, mchc=33.3)]
    redrawn(dict(PATIENT), encounters)
    assert figures(encounters[0])["Mean Cell Volume"] < 80.0


def test_a_macrocytic_count_stays_macrocytic() -> None:
    encounters = [count(11.0, 33.0, 2.9, mcv=112.0, mch=37.0, mchc=33.3)]
    redrawn(dict(PATIENT), encounters)
    assert figures(encounters[0])["Mean Cell Volume"] > 100.0


def test_a_normocytic_count_stays_normocytic() -> None:
    encounters = [count(11.0, 33.0, 3.7, mcv=89.0, mch=29.7, mchc=33.3)]
    redrawn(dict(PATIENT), encounters)
    assert 80.0 <= figures(encounters[0])["Mean Cell Volume"] <= 100.0


def test_the_haemoglobin_is_never_moved() -> None:
    """Other passes hold it to a believable course; this one takes it as given."""
    encounters = [count(11.0, 33.0, 3.7, mcv=89.0, mch=29.7, mchc=33.3)]
    redrawn(dict(PATIENT), encounters)
    assert figures(encounters[0])["Hemoglobin"] == 11.0


def test_the_count_still_satisfies_its_own_arithmetic() -> None:
    """To the precision the report writes: a haematocrit in whole per cents is exact to one."""
    encounters = [count(11.0, 33.0, 3.7, mcv=89.0, mch=29.7, mchc=33.3)]
    redrawn(dict(PATIENT), encounters)
    got = figures(encounters[0])
    assert abs(got["Haematocrit"] - got["Hemoglobin"] * 100
               / got["Mean Cell Haemoglobin Concentration"]) < 1.0
    assert abs(got["Red Blood Cell Count"] - got["Haematocrit"] * 10
               / got["Mean Cell Volume"]) < 0.15
    assert abs(got["Mean Cell Haemoglobin"] - got["Mean Cell Volume"]
               * got["Mean Cell Haemoglobin Concentration"] / 100) < 0.2


def test_a_count_written_to_one_decimal_is_exact_to_it() -> None:
    encounters = [count(11.0, 33.0, 3.7, mcv=89.0, mch=29.7, mchc=33.3)]
    encounters[0]["lab_results"][0]["metrics"][1]["observed_value"] = "33.0 %"
    redrawn(dict(PATIENT), encounters)
    got = figures(encounters[0])
    assert abs(got["Haematocrit"] - got["Hemoglobin"] * 100
               / got["Mean Cell Haemoglobin Concentration"]) < 0.1


def test_a_short_count_is_redrawn_from_what_it_implies() -> None:
    """Forty counts were shared because they report no size and no concentration to work from."""
    encounters = [count(11.4, 34.2, 3.7)]
    before = figures(encounters[0])
    assert redrawn(dict(PATIENT), encounters) == 1
    assert figures(encounters[0])["Haematocrit"] != before["Haematocrit"]


def test_two_patients_are_not_given_the_same_count() -> None:
    first, second = [count(11.4, 34.2, 3.7)], [count(11.4, 34.2, 3.7)]
    redrawn({**PATIENT, "mrn_no": "PT1"}, first)
    redrawn({**PATIENT, "mrn_no": "PT2"}, second)
    assert figures(first[0]) != figures(second[0])


def test_the_same_record_always_yields_the_same_count() -> None:
    first, second = [count(11.4, 34.2, 3.7)], [count(11.4, 34.2, 3.7)]
    redrawn(dict(PATIENT), first)
    redrawn(dict(PATIENT), second)
    assert figures(first[0]) == figures(second[0])


def test_running_the_pass_again_settles_rather_than_drifting() -> None:
    encounters = [count(11.0, 33.0, 3.7, mcv=89.0, mch=29.7, mchc=33.3)]
    redrawn(dict(PATIENT), encounters)
    once = figures(encounters[0])
    for _ in range(3):
        redrawn(dict(PATIENT), encounters)
    assert figures(encounters[0]) == once


def test_a_differential_is_left_exactly_as_it_stands() -> None:
    """Scaling five lines back to a hundred pushed a basophil count to forty-five per cent."""
    encounters = [count(11.0, 33.0, 3.7, mcv=89.0, mch=29.7, mchc=33.3)]
    encounters[0]["lab_results"][0]["metrics"] += [
        {"name": "Neutrophils", "observed_value": "81 %"},
        {"name": "Basophils", "observed_value": "1 %"}]
    redrawn(dict(PATIENT), encounters)
    got = figures(encounters[0])
    assert got["Neutrophils"] == 81.0
    assert got["Basophils"] == 1.0


def test_a_panel_that_is_not_a_blood_count_is_left_alone() -> None:
    encounters = [count(11.0, 33.0, 3.7, mcv=89.0)]
    encounters[0]["lab_results"][0]["panel_name"] = "Liver Function Tests"
    assert redrawn(dict(PATIENT), encounters) == 0


def test_a_figure_stands_on_the_rung_its_cut_points_put_it_on() -> None:
    assert the_rung_of(74.0, THE_RUNGS_OF_CELL_VOLUME) == (70.0, 80.0)
    assert the_rung_of(62.0, THE_RUNGS_OF_CELL_VOLUME) == (55.0, 70.0)
    assert the_rung_of(80.0, THE_RUNGS_OF_CELL_VOLUME) == (80.0, 100.0)
    assert the_rung_of(500.0, THE_RUNGS_OF_CELL_VOLUME) == (115.0, 130.0)
    assert the_rung_of(1.0, THE_RUNGS_OF_CELL_VOLUME) == (55.0, 70.0)


def test_a_redrawn_figure_never_sits_on_a_boundary() -> None:
    for share in (0.0, 0.5, 0.999):
        got = within_the_same_rung(74.0, THE_RUNGS_OF_CELL_VOLUME, share)
        assert 70.0 < got < 80.0


def test_the_same_key_always_gives_the_same_draw() -> None:
    assert a_reproducible_fraction("PT1", "volume") == a_reproducible_fraction("PT1", "volume")
    assert a_reproducible_fraction("PT1", "volume") != a_reproducible_fraction("PT2", "volume")


def test_an_empty_record_redraws_nothing() -> None:
    assert redrawn(dict(PATIENT), []) == 0
