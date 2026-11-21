"""A note quotes the results its panel holds, and calls them what the panel's flag calls them.

Covers `let_a_note_quote_the_results_its_panel_holds`.
"""

from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_note_quote_the_results_its_panel_holds import (
    ANALYTES, correct, the_direction_of, the_mentions_of, the_one_draw, the_readings_of, the_visit_settled)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
HAEMOGLOBIN, WHITE_COUNT, PLATELETS, CREATININE, UREA = ANALYTES


def _metric(name, value, band, flag):
    return {"name": name, "observed_value": value, "reference_range": band, "is_abnormal": flag}


def _visit(*metrics, **fields):
    note = {"subjective": "", "objective": "", "assessment": "", "plan": ""}
    note.update(fields)
    return {"metadata": {"event_index": 1, "mrn_no": "PT000001"}, "note": {"note": note},
            "lab_results": [{"panel_name": "Panel", "metrics": list(metrics)}]}


HB_LOW = ("Hemoglobin", "9.2 g/dL", "11.5-16.5 g/dL", True)
HB_NORMAL = ("Hemoglobin", "13.1 g/dL", "11.5-16.5 g/dL", False)


def _objective(visit):
    return visit["note"]["note"]["objective"]


def test_a_figure_no_draw_holds_is_written_as_the_panel_holds_it():
    visit = _visit(_metric(*HB_NORMAL), objective="Full blood count: Hb 16.0 g/dL, WCC 8.6 x10^9/L.")
    the_visit_settled(visit)
    assert _objective(visit) == "Full blood count: Hb 13.1 g/dL, WCC 8.6 x10^9/L."


def test_a_normal_word_beside_a_flagged_result_follows_the_flag():
    visit = _visit(_metric(*HB_LOW), objective="Full blood count: Hb 12.4 g/dL (normal), WCC 8.9 x10^9/L (normal).")
    the_visit_settled(visit)
    assert _objective(visit) == "Full blood count: Hb 9.2 g/dL (low), WCC 8.9 x10^9/L (normal)."


def test_a_low_word_beside_a_result_the_panel_does_not_flag_reads_normal():
    visit = _visit(_metric("Hb", "11.6 g/dL", "11.5-16.5 g/dL", False), objective="haemoglobin 8.8 g/dL (low),")
    the_visit_settled(visit)
    assert _objective(visit) == "haemoglobin 11.6 g/dL (low),".replace("(low)", "(normal)")


def test_a_creatinine_called_normal_over_a_panel_of_kidney_failure_reads_high():
    visit = _visit(_metric("Creatinine", "632 umol/L", "53-106 umol/L", True),
                   _metric("Urea", "16.3 mmol/L", "2.5-7.8 mmol/L", True),
                   objective="Creatinine 632 µmol/L (normal); Urea 4.4 mmol/L (normal)")
    the_visit_settled(visit)
    assert _objective(visit) == "Creatinine 632 µmol/L (high); Urea 16.3 mmol/L (high)"


def test_a_creatinine_in_milligrams_is_compared_in_the_unit_the_note_used():
    visit = _visit(_metric("Creatinine", "5.1 mg/dL", "0.6-1.2 mg/dL", True),
                   objective="investigations reveal a serum creatinine of 450 µmol/L, an eGFR of 16")
    assert the_visit_settled(visit)["passages restated against their panel"] == 0
    assert "450" in _objective(visit)


def test_a_within_normal_range_bracket_is_a_normal_word():
    visit = _visit(_metric("Creatinine", "8.1 mg/dL", "0.6-1.2 mg/dL", True),
                   objective="Serum Creatinine 8.1 mg/dL (within normal range).")
    the_visit_settled(visit)
    assert _objective(visit) == "Serum Creatinine 8.1 mg/dL (high)."


def test_a_baseline_a_trend_a_band_and_a_fluid_count_are_not_restated():
    visit = _visit(_metric("WBC", "19.7 x10^9/L", "4.0-11.0 x10^9/L", True),
                   objective="WBC from 7.4 to 9 x10^9/L; urine WBC 15-20/hpf; CSF WBC 5,800 cells/uL; WBC 86 000/µL")
    before = _objective(visit)
    the_visit_settled(visit)
    assert _objective(visit) == before


def test_a_series_quoted_at_two_figures_is_not_restated():
    visit = _visit(_metric(*HB_LOW), objective="Repeat haemoglobin 12.0 g/dL (down 0.4 g/dL). Haemoglobin 11.6 g/dL.")
    before = _objective(visit)
    the_visit_settled(visit)
    assert _objective(visit) == before


def test_a_visit_whose_draws_differ_is_not_restated():
    visit = _visit(_metric("Hb", "9.2 g/dL", "11.5-16.5 g/dL", True), _metric("Hb", "11.0 g/dL", "11.5-16.5 g/dL", True),
                   objective="Hb 16.0 g/dL")
    assert the_one_draw(the_readings_of(visit, HAEMOGLOBIN)) is None
    the_visit_settled(visit)
    assert _objective(visit) == "Hb 16.0 g/dL"


def test_a_sentence_that_argues_a_count_normal_is_left_not_moved():
    visit = _visit(_metric(*HB_LOW), objective="Full blood count within normal limits (Hb 16.0 g/dL, platelets 310 x10^9/L).")
    assert the_visit_settled(visit)["mentions left for a hand row"] == 1
    assert "16.0" in _objective(visit)


def test_a_sentence_that_names_an_anaemia_over_a_normal_panel_is_left_not_moved():
    visit = _visit(_metric(*HB_NORMAL), assessment="Mild anaemia (Hb 9.4 g/dL) likely malaria-related.")
    assert the_visit_settled(visit)["mentions left for a hand row"] == 1


def test_a_normal_word_that_belongs_to_another_result_does_not_stop_a_figure_moving():
    visit = _visit(_metric(*HB_LOW), objective="chloride 100 mmol/L (normal), haemoglobin 16.0 g/dL (normal).")
    the_visit_settled(visit)
    assert "haemoglobin 9.2 g/dL (low)" in _objective(visit)


def test_the_course_reports_are_not_the_soap_fields():
    visit = _visit(_metric(*HB_LOW))
    visit["note"]["note"]["hospital_course_narrative"] = "Hb 16.0 g/dL"
    the_visit_settled(visit)
    assert visit["note"]["note"]["hospital_course_narrative"] == "Hb 16.0 g/dL"


def test_a_note_with_no_fields_is_left_alone():
    assert the_visit_settled({"metadata": {}, "note": {"note": "free text"}, "lab_results": []}) == {}


def test_the_direction_of_a_draw_is_read_from_its_own_band():
    low = the_readings_of(_visit(_metric(*HB_LOW)), HAEMOGLOBIN)[0]
    normal = the_readings_of(_visit(_metric(*HB_NORMAL)), HAEMOGLOBIN)[0]
    assert (the_direction_of(low), the_direction_of(normal)) == ("low", "normal")


def test_the_mentions_of_a_passage_carry_their_unit():
    mention = the_mentions_of("serum creatinine 1.8 mg/dL with", CREATININE)[0]
    assert (mention.figure, mention.unit) == (1.8, "mg/dl")
    assert the_mentions_of("platelets 265 x10^9/L", WHITE_COUNT) == []
    assert the_mentions_of("platelets 265 x10^9/L", PLATELETS)[0].figure == 265.0
    assert the_mentions_of("urea 4.6 mmol/L", UREA)[0].unit == "mmol/l"


def test_a_second_run_changes_nothing():
    visit = _visit(_metric(*HB_LOW), objective="Hb 12.4 g/dL (normal)")
    assert correct({}, [visit])["passages restated against their panel"] == 1
    assert correct({}, [visit]) == {}


@lru_cache(maxsize=None)
def _every_visit():
    visits = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for chart in read(DATA_DIR / charts_file).values():
            visits += chart
    return tuple(visits)


def test_no_stored_soap_note_quotes_a_result_its_panel_denies():
    import copy

    stale = [(v["metadata"]["mrn_no"], v["metadata"]["event_index"]) for v in _every_visit()
             if isinstance((v.get("note") or {}).get("note"), dict)
             and the_visit_settled(copy.deepcopy(v)).get("passages restated against their panel")]
    assert stale == []


def test_the_timeline_summary_and_highlights_quote_the_panel_too():
    visit = _visit(_metric("Hemoglobin", "9 g/dL", "11.5-16.5 g/dL", True), objective="Hb 9.6 g/dL")
    entry = {"event_index": 1, "encounter_summary": "weight 60 kg and haemoglobin 13.1 g/dL.",
             "key_highlights": {"lab_highlights": ["Full Blood Count: Hemoglobin 9.6 g/dL"]}}
    result = correct({"expected_event_timeline": [entry]}, [visit])
    assert entry["encounter_summary"] == "weight 60 kg and haemoglobin 9 g/dL."
    assert entry["key_highlights"]["lab_highlights"] == ["Full Blood Count: Hemoglobin 9 g/dL"]
    assert result["passages restated against their panel"] == 3


def test_a_visit_another_pass_settled_is_left_alone():
    visit = _visit(_metric("Hb", "15.3 g/dL", "11.5-16.5 g/dL", False), objective="haemoglobin 12.4 g/dL")
    visit["metadata"].update({"mrn_no": "EV000148", "event_index": 9})
    assert the_visit_settled(visit) == {}
    assert _objective(visit) == "haemoglobin 12.4 g/dL"
