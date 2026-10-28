"""Every mean cell haemoglobin is what its own count makes it.

Covers `let_a_mean_cell_haemoglobin_follow_its_own_count`, and carries the audit itself: in neither
cohort does a blood count state a mean cell haemoglobin its own haemoglobin and red cell count
deny, and the volume and the concentration that the same identities tie together hold everywhere.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_mean_cell_haemoglobin_follow_its_own_count import (
    AS_THE_CELL_HAEMOGLOBIN_FOLLOWS, AS_THE_CELL_HAEMOGLOBIN_IS_NAMED,
    AS_THE_HAEMOGLOBIN_IS_NAMED, AS_THE_RED_CELLS_ARE_NAMED, CHART_FILES, TENTHS_OF_A_LITRE,
    WHERE_THE_VALUE_IS, followed, the_cell_haemoglobin_of, the_figure_in, the_metric_named,
    the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
AS_THE_VOLUME_IS_NAMED = re.compile(r"\bMCV\b|mean cell volume|mean corpuscular volume", re.I)
AS_THE_CONCENTRATION_IS_NAMED = re.compile(
    r"mean cell h(?:ae|e)moglobin concentration|\bMCHC\b", re.I)
AS_THE_HAEMATOCRIT_IS_NAMED = re.compile(r"haematocrit|hematocrit|\bHct\b", re.I)
A_COUNT_WORTH_TRUSTING = 6000
# A picogram, or a twelfth of the figure, whichever is the looser, so a rounded report passes.
CLOSE_ENOUGH = 2.0
CLOSE_ENOUGH_SHARE = 0.08
AS_A_PERCENTAGE = 100.0


def the_counts_of(cohort):
    """Every panel that reads as a blood count, with the patient and visit it was drawn at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                metrics = panel.get("metrics") or []
                if the_metric_named(metrics, AS_THE_CELL_HAEMOGLOBIN_IS_NAMED):
                    yield mrn, at, metrics


def is_close(made, written):
    """Whether a derived figure and a written one agree to the precision a report keeps."""
    return abs(made - written) <= max(CLOSE_ENOUGH, CLOSE_ENOUGH_SHARE * made)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_counts_rather_than_finding_none(cohort):
    assert len(list(the_counts_of(cohort))) >= (A_COUNT_WORTH_TRUSTING if cohort == "train" else 1)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_cell_haemoglobin_is_what_its_own_count_makes_it(cohort):
    adrift = []
    for mrn, at, metrics in the_counts_of(cohort):
        made = the_cell_haemoglobin_of(metrics)
        written = the_figure_in(
            the_metric_named(metrics, AS_THE_CELL_HAEMOGLOBIN_IS_NAMED).get(WHERE_THE_VALUE_IS))
        if made is None or written is None:
            continue
        if not is_close(made, written):
            adrift.append((mrn, at, written, round(made, 1)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_cell_volume_is_what_its_own_count_makes_it(cohort):
    adrift = []
    for mrn, at, metrics in the_counts_of(cohort):
        read = [the_figure_in((the_metric_named(metrics, named) or {}).get(WHERE_THE_VALUE_IS))
                for named in (AS_THE_HAEMATOCRIT_IS_NAMED, AS_THE_RED_CELLS_ARE_NAMED,
                              AS_THE_VOLUME_IS_NAMED)]
        if any(figure is None for figure in read) or not read[1]:
            continue
        haematocrit, red_cells, volume = read
        made = (haematocrit if haematocrit > 1 else haematocrit * AS_A_PERCENTAGE) * \
            TENTHS_OF_A_LITRE / red_cells
        if not is_close(made, volume):
            adrift.append((mrn, at, volume, round(made, 1)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_concentration_is_what_its_own_count_makes_it(cohort):
    adrift = []
    for mrn, at, metrics in the_counts_of(cohort):
        read = [the_figure_in((the_metric_named(metrics, named) or {}).get(WHERE_THE_VALUE_IS))
                for named in (AS_THE_HAEMOGLOBIN_IS_NAMED, AS_THE_HAEMATOCRIT_IS_NAMED,
                              AS_THE_CONCENTRATION_IS_NAMED)]
        if any(figure is None for figure in read) or not read[1]:
            continue
        haemoglobin, haematocrit, concentration = read
        packed = haematocrit if haematocrit > 1 else haematocrit * AS_A_PERCENTAGE
        if not is_close(haemoglobin * AS_A_PERCENTAGE / packed, concentration):
            adrift.append((mrn, at, concentration,
                           round(haemoglobin * AS_A_PERCENTAGE / packed, 1)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_CELL_HAEMOGLOBIN_FOLLOWS))
def test_every_measured_figure_already_follows_its_count(cohort):
    chart = THE_CHARTS[cohort]
    assert all(followed(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_CELL_HAEMOGLOBIN_FOLLOWS[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_CELL_HAEMOGLOBIN_FOLLOWS))
def test_every_measured_figure_keeps_the_precision_its_panel_writes(cohort):
    for row in AS_THE_CELL_HAEMOGLOBIN_FOLLOWS[cohort]:
        places = lambda written: len(written.split()[0].split(".")[1]) if "." in written.split()[0] else 0
        assert places(row.was) == places(row.instead)


def test_a_count_is_read_from_its_haemoglobin_and_its_red_cells():
    metrics = [{"name": "Haemoglobin", WHERE_THE_VALUE_IS: "12 g/dL"},
               {"name": "Red Blood Cell Count", WHERE_THE_VALUE_IS: "4.0 x10^12/L"}]
    assert the_cell_haemoglobin_of(metrics) == 30
    assert the_cell_haemoglobin_of(metrics[:1]) is None
    assert the_cell_haemoglobin_of([]) is None


def test_a_glycated_haemoglobin_is_not_the_haemoglobin():
    assert the_metric_named([{"name": "Hemoglobin A1c"}], AS_THE_HAEMOGLOBIN_IS_NAMED) is None


def test_a_figure_is_written_once_and_then_left_alone():
    row = AS_THE_CELL_HAEMOGLOBIN_FOLLOWS["train"][0]
    event = {"lab_results": [{} for _ in range(row.panel + 1)]}
    event["lab_results"][row.panel] = {
        "metrics": [{"name": "filler"} for _ in range(row.metric)]
        + [{"name": "Mean Cell Haemoglobin", WHERE_THE_VALUE_IS: row.was}]}
    assert followed(event, row) is True
    assert (event["lab_results"][row.panel]["metrics"][row.metric][WHERE_THE_VALUE_IS]
            == row.instead)
    assert followed(event, row) is False


def test_a_metric_that_is_gone_is_refused():
    row = AS_THE_CELL_HAEMOGLOBIN_FOLLOWS["train"][0]
    with pytest.raises(ValueError, match="no metric"):
        followed({"lab_results": []}, row)
