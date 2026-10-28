"""Every anion gap is the sodium less the chloride less the bicarbonate beside it.

Covers `let_an_anion_gap_be_its_own_arithmetic`, and carries the audit itself: in neither cohort
does a panel state an anion gap its own three electrolytes do not make, and no note still quotes a
gap that moved.

The five-part differential is now settled by `let_a_differential_sum_to_a_hundred`, which rewrites
each fraction as its share of their own sum; the count here is kept at nought as a second pair of
eyes on that.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_an_anion_gap_be_its_own_arithmetic import (
    AS_THE_GAP_IS_NAMED, AS_THE_GAP_IS_RECOMPUTED, AS_THE_QUOTE_FOLLOWS, CHART_FILES,
    WHERE_THE_VALUE_IS, recomputed, the_figure_in, the_gap_of, the_metric_named, the_visit_at,
    the_quotes_followed)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_GAP_WORTH_TRUSTING = 100
CLOSE_ENOUGH = 2.0
A_PERCENTAGE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
AS_THE_PARTS_ARE_NAMED = (r"\bneutrophil", r"\blymphocyte", r"\bmonocyte", r"\beosinophil",
                          r"\bbasophil")
# What the five fractions of a differential come to, and how far off the corpus still is.
A_WHOLE_DIFFERENTIAL = 100.0
DIFFERENTIALS_NOT_SUMMING_TO_A_WHOLE = 0


def the_panels_of(cohort):
    """Every panel of one chart, with the patient and visit it was drawn at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                yield mrn, at, panel.get("metrics") or []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_panels_rather_than_finding_none(cohort):
    assert len(list(the_panels_of(cohort))) >= A_GAP_WORTH_TRUSTING


def test_the_audit_reads_the_gaps_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _, _, metrics in the_panels_of(cohort)
                  if the_metric_named(metrics, AS_THE_GAP_IS_NAMED) and the_gap_of(metrics))
    assert counted >= A_GAP_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_anion_gap_is_the_arithmetic_of_its_own_electrolytes(cohort):
    adrift = []
    for mrn, at, metrics in the_panels_of(cohort):
        stated = the_metric_named(metrics, AS_THE_GAP_IS_NAMED)
        made = the_gap_of(metrics)
        if stated is None or made is None:
            continue
        written = the_figure_in(stated.get(WHERE_THE_VALUE_IS))
        if written is not None and abs(made - written) > CLOSE_ENOUGH:
            adrift.append((mrn, at, written, round(made, 1)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_GAP_IS_RECOMPUTED))
def test_every_measured_gap_already_reads_its_own_arithmetic(cohort):
    chart = THE_CHARTS[cohort]
    assert all(recomputed(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_GAP_IS_RECOMPUTED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_QUOTE_FOLLOWS))
def test_every_measured_quotation_already_says_the_new_figure(cohort):
    chart = THE_CHARTS[cohort]
    grouped = {}
    for quote in AS_THE_QUOTE_FOLLOWS[cohort]:
        grouped.setdefault((quote.mrn, quote.at, quote.field), []).append(quote)
    for (mrn, at, _), rows in grouped.items():
        assert the_quotes_followed(the_visit_at(chart[mrn], at), tuple(rows)) == 0


@pytest.mark.parametrize("cohort", sorted(AS_THE_QUOTE_FOLLOWS))
def test_every_measured_quotation_is_in_the_field_it_names(cohort):
    chart = THE_CHARTS[cohort]
    for quote in AS_THE_QUOTE_FOLLOWS[cohort]:
        written = ((the_visit_at(chart[quote.mrn], quote.at).get("note") or {})
                   .get("note") or {}).get(quote.field) or ""
        assert written.count(quote.instead) >= quote.times


def test_the_differential_is_settled_elsewhere():
    """`let_a_differential_sum_to_a_hundred` owns it now, and its own test asserts the invariant."""
    adrift = 0
    for cohort in THE_CHARTS:
        for _, _, metrics in the_panels_of(cohort):
            parts = []
            for named in AS_THE_PARTS_ARE_NAMED:
                metric = the_metric_named(metrics, re.compile(named, re.I))
                found = A_PERCENTAGE.search(str((metric or {}).get(WHERE_THE_VALUE_IS) or ""))
                if found:
                    parts.append(float(found.group(1)))
            if len(parts) == len(AS_THE_PARTS_ARE_NAMED):
                adrift += abs(sum(parts) - A_WHOLE_DIFFERENTIAL) > CLOSE_ENOUGH
    assert adrift == DIFFERENTIALS_NOT_SUMMING_TO_A_WHOLE


def test_a_gap_is_made_from_the_three_electrolytes():
    metrics = [{"name": "Sodium", WHERE_THE_VALUE_IS: "140 mmol/L"},
               {"name": "Chloride", WHERE_THE_VALUE_IS: "102 mmol/L"},
               {"name": "Bicarbonate", WHERE_THE_VALUE_IS: "16 mmol/L"}]
    assert the_gap_of(metrics) == 22
    assert the_gap_of(metrics[:2]) is None
    assert the_gap_of([]) is None


def test_a_gap_is_written_once_and_then_left_alone():
    row = AS_THE_GAP_IS_RECOMPUTED["train"][0]
    event = {"lab_results": [{} for _ in range(row.panel + 1)]}
    event["lab_results"][row.panel] = {
        "metrics": [{"name": "filler"} for _ in range(row.metric)]
        + [{"name": "Anion Gap", WHERE_THE_VALUE_IS: row.was}]}
    assert recomputed(event, row) is True
    assert (event["lab_results"][row.panel]["metrics"][row.metric][WHERE_THE_VALUE_IS]
            == row.instead)
    assert recomputed(event, row) is False


def test_a_gap_metric_that_is_gone_is_refused():
    row = AS_THE_GAP_IS_RECOMPUTED["train"][0]
    with pytest.raises(ValueError, match="no metric"):
        recomputed({"lab_results": []}, row)


def test_two_substitutions_cannot_read_each_other():
    """Moving twelve to sixteen must not feed the substitution that moves sixteen to twenty."""
    rows = tuple(AS_THE_QUOTE_FOLLOWS["train"][:3])
    assert {row.mrn for row in rows} == {"PT000005"}
    event = {"note": {"note": {rows[0].field:
                               "Day 1 anion gap 16, day 2 anion gap 14, day 3 anion gap 12, "
                               "day 4 anion gap 12."}}}
    assert the_quotes_followed(event, rows) == len(rows)
    written = event["note"]["note"][rows[0].field]
    assert written == ("Day 1 anion gap 20, day 2 anion gap 18, day 3 anion gap 16, "
                       "day 4 anion gap 16.")
    assert the_quotes_followed(event, rows) == 0


def test_a_field_quoting_a_figure_the_wrong_number_of_times_is_refused():
    rows = (AS_THE_QUOTE_FOLLOWS["train"][0],)
    event = {"note": {"note": {rows[0].field: f"{rows[0].was} and {rows[0].was} again."}}}
    with pytest.raises(ValueError, match="times, not"):
        the_quotes_followed(event, rows)


def test_a_field_that_quotes_nothing_is_refused():
    rows = (AS_THE_QUOTE_FOLLOWS["train"][0],)
    with pytest.raises(ValueError, match="times, not"):
        the_quotes_followed({"note": {"note": {rows[0].field: "nothing of the sort"}}}, rows)
