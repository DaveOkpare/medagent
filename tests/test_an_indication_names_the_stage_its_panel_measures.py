"""A lab panel's indication names the kidney stage its own figures measure.

Covers `let_an_indication_name_the_stage_its_panel_measures`: thirty-five indications naming a
stage their own filtration rate denies, one naming a stage its visit's coded diagnosis denies, and
the one coded diagnosis that read "Stage 1 Chronic Kidney Disease on Dialysis".

The seven indications whose panel reports no rate and whose visit codes no stage are recorded here
rather than asserted away, because there is nothing in the row to read them against.
"""

import json
import pathlib

from sampling.let_an_indication_name_the_stage_its_panel_measures import (
    AS_THE_DIALYSIS_SAYS,
    A_STAGE_WRITTEN,
    DIAGNOSES_THE_INDICATION_DENIES,
    INDICATIONS_NAMING_A_STAGE,
    INDICATIONS_SETTLED,
    INDICATIONS_THE_CODED_DIAGNOSIS_DENIES,
    INDICATIONS_THE_RATE_DENIES,
    INDICATIONS_WITH_NEITHER_A_RATE_NOR_A_CODED_STAGE,
    OF_THOSE_WITH_A_RATE_IN_THEIR_OWN_PANEL,
    PATIENTS_WHOSE_INDICATIONS_THE_RATE_DENIES,
    the_indication_settled,
    the_rate_a_panel_reports,
    the_stage_a_visit_codes,
    the_stage_the_row_gives,
    the_visit_at,
)
from sampling.let_the_kidneys_rate_govern_what_is_written_beside_it import the_stage_of

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = ("emr.json", "emr_eval.json")
A_PANEL_WORTH_TRUSTING = 1000


def the_panels():
    """Every lab panel in either chart, with the visit it belongs to."""
    for chart_file in CHART_FILES:
        for mrn, events in json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")).items():
            for visit in events:
                for panel in visit.get("lab_results") or []:
                    yield mrn, visit, panel


def the_panels_naming_a_stage():
    """Every lab panel whose indication names a kidney stage."""
    for mrn, visit, panel in the_panels():
        said = A_STAGE_WRITTEN.search(str(panel.get("indication") or ""))
        if said is not None:
            yield mrn, visit, panel, int(said.group(1))


def test_the_audit_reads_the_panels_rather_than_finding_none():
    assert sum(1 for _ in the_panels()) >= A_PANEL_WORTH_TRUSTING


def test_no_indication_names_a_stage_its_own_rate_denies():
    denied = [(mrn, visit["metadata"]["event_index"], said, rate)
              for mrn, visit, panel, said in the_panels_naming_a_stage()
              for rate in [the_rate_a_panel_reports(panel)]
              if rate is not None and the_stage_of(rate) != said]
    assert denied == []


def test_no_indication_names_a_stage_its_visits_own_diagnosis_denies():
    denied = [(mrn, visit["metadata"]["event_index"], said)
              for mrn, visit, panel, said in the_panels_naming_a_stage()
              if the_rate_a_panel_reports(panel) is None
              and the_stage_a_visit_codes(visit) not in (None, said)]
    assert denied == []


def test_the_indications_with_nothing_to_read_them_against_are_the_ones_recorded():
    unread = [mrn for mrn, visit, panel, _ in the_panels_naming_a_stage()
              if the_stage_the_row_gives(panel, visit) is None]
    assert len(unread) == INDICATIONS_WITH_NEITHER_A_RATE_NOR_A_CODED_STAGE


def test_the_corpus_still_holds_the_indications_that_name_a_stage():
    assert sum(1 for _ in the_panels_naming_a_stage()) == INDICATIONS_NAMING_A_STAGE


def test_the_coded_diagnosis_a_dialysis_denied_has_been_settled():
    charts = {chart_file: json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
              for chart_file in CHART_FILES}
    for row in AS_THE_DIALYSIS_SAYS:
        events = next((holder[row.mrn] for holder in charts.values() if row.mrn in holder), None)
        assert events is not None, row.mrn
        visit = the_visit_at(events, row.index)
        assert visit is not None, (row.mrn, row.index)
        coded = [found["name"] for found in visit["metadata"]["diagnoses"]]
        assert row.instead in coded, (row.mrn, coded)
        assert row.was not in coded, (row.mrn, coded)
        assert row.reason


def test_no_dialysis_anywhere_is_coded_as_an_early_stage():
    """Nobody on dialysis has a stage 1 or stage 2 kidney, whatever a code says."""
    coded = [(mrn, visit["metadata"]["event_index"], found["name"])
             for chart_file in CHART_FILES
             for events in [json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))]
             for mrn, holder in events.items() for visit in holder
             for found in (visit.get("metadata") or {}).get("diagnoses") or []
             if "dialysis" in str(found.get("name") or "").lower()
             and (said := A_STAGE_WRITTEN.search(str(found.get("name"))))
             and int(said.group(1)) <= 2]
    assert coded == []


def test_the_census_is_what_it_was_measured_to_be():
    assert INDICATIONS_SETTLED == (INDICATIONS_THE_RATE_DENIES
                                   + INDICATIONS_THE_CODED_DIAGNOSIS_DENIES)
    assert INDICATIONS_NAMING_A_STAGE > OF_THOSE_WITH_A_RATE_IN_THEIR_OWN_PANEL
    assert DIAGNOSES_THE_INDICATION_DENIES == len(AS_THE_DIALYSIS_SAYS)
    assert PATIENTS_WHOSE_INDICATIONS_THE_RATE_DENIES == 14


def _panel(indication, rate=None):
    metrics = [] if rate is None else [{"name": "Estimated GFR (eGFR)",
                                        "observed_value": f"{rate} mL/min/1.73 m2"}]
    return {"indication": indication, "metrics": metrics}


_A_VISIT = {"metadata": {"event_index": 1,
                         "diagnoses": [{"name": "Chronic kidney disease, stage 4"}]}}


def test_an_indication_its_rate_denies_is_settled():
    panel = _panel("Monitoring of CKD stage 3", rate=8)
    assert the_indication_settled(panel, _A_VISIT)
    assert panel["indication"] == "Monitoring of CKD stage 5"


def test_a_sub_band_letter_goes_with_the_stage_that_changes():
    panel = _panel("Surveillance of CKD stage 3b", rate=8)
    assert the_indication_settled(panel, _A_VISIT)
    assert panel["indication"] == "Surveillance of CKD stage 5"


def test_an_indication_its_rate_supports_is_left_alone():
    panel = _panel("Monitoring of CKD stage 5", rate=8)
    assert not the_indication_settled(panel, _A_VISIT)


def test_the_rate_is_preferred_to_the_code_beside_it():
    """The panel's own figure outranks the visit's coding, which is the row reading itself."""
    panel = _panel("Monitoring of CKD stage 4", rate=8)
    assert the_stage_the_row_gives(panel, _A_VISIT) == 5


def test_the_code_is_read_where_the_panel_measures_no_rate():
    assert the_stage_the_row_gives(_panel("Monitoring of CKD stage 3"), _A_VISIT) == 4


def test_an_indication_naming_no_stage_is_left_alone():
    panel = _panel("Routine renal function monitoring", rate=8)
    assert not the_indication_settled(panel, _A_VISIT)


def test_a_panel_with_nothing_to_read_it_against_is_left_alone():
    panel = _panel("Monitoring of CKD stage 3")
    assert not the_indication_settled(panel, {"metadata": {"event_index": 1, "diagnoses": []}})
