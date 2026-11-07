"""A stated baseline is a weight the record holds.

Covers `let_a_stated_baseline_be_a_weight_the_record_holds`: 45 weight comparisons that name the
record as their source and quote a figure it does not hold, and the 70 reported baselines that are
left whole.
"""

import functools
import json
import re
from pathlib import Path

import pytest

from sampling.let_a_stated_baseline_be_a_weight_the_record_holds import (
    ARGUES_FROM_THE_MOVED_FIGURE,
    CITES_A_VISIT_THE_CHART_LACKS,
    EVERY_BASELINE_SETTLED,
    MISQUOTES_THE_CITED_VISIT,
    NAMES_THE_WRONG_VISIT,
    NO_CHANGE_TO_REPORT,
    READS_THE_HEADER_FOR_THE_VISIT,
    AStatedBaseline,
    settled,
    the_cohort_of,
    the_visit_at,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": "emr.json", "eval": "emr_eval.json"}

VERB = r"(?:down|up|reduced|fallen|decreased|increased)"
# A full stop ends the clause only where it is not a decimal point, so `16.0 kg` is crossed.
A_COMPARISON = re.compile(rf"{VERB}\s+from\s+(?:[^;()\n.]|\.(?=\d))" r"{0,90}", re.I)
NAMES_THE_RECORD = re.compile(
    r"previous visit|last visit|initial visit|prior visit|previous documented|"
    r"recorded (?:weight|baseline)|at baseline|documented weight|last review|"
    r"previous recorded|previous encounter|last clinic visit|prior review", re.I)
A_FIGURE = re.compile(r"(\d{1,3}(?:\.\d)?)\s*kg(?!\s*/)")
FROM_THE_FIRST_VISIT = re.compile(r"baseline|initial visit", re.I)
A_FALL = re.compile(r"^(?:down|reduced|fallen|decreased)", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return the_visit_at(_cohort(the_cohort_of(row.mrn))[row.mrn], row.at)


def _the_passage(row):
    return ((_the_visit(row).get("note") or {}).get("note") or {}).get(row.field) or ""


def _the_passages(event):
    """Every prose field of one visit's note, with the list fields flattened."""
    note = (event.get("note") or {}).get("note") or {}
    for key, value in note.items():
        if isinstance(value, str):
            yield key, value
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, str):
                    yield f"{key}[{index}]", item


def _the_weights(events):
    return [(one.get("vitals") or {}).get("weight_kg") for one in events]


def the_comparisons_the_record_refutes():
    """Every comparison naming the record as its source and quoting a figure it does not hold."""
    refuted = []
    for cohort in COHORTS:
        for mrn, events in _cohort(cohort).items():
            weights = _the_weights(events)
            for position, event in enumerate(events):
                today = weights[position]
                by_now = [one for one in weights[:position + 1] if one is not None]
                earlier = [one for one in weights[:position] if one is not None]
                for field, passage in _the_passages(event):
                    for match in A_COMPARISON.finditer(passage):
                        clause = match.group(0).rstrip(" ,")
                        figure = A_FIGURE.search(clause)
                        if figure is None or not NAMES_THE_RECORD.search(clause):
                            continue
                        stated, falls = float(figure.group(1)), bool(A_FALL.match(clause))
                        right_way = today is None or (stated > today if falls else stated < today)
                        if stated in by_now and right_way:
                            continue
                        cited = (by_now[0] if FROM_THE_FIRST_VISIT.search(clause)
                                 else (earlier[-1] if earlier else None))
                        refuted.append((mrn, position + 1, field, clause, stated, today, cited))
    return refuted


def test_no_comparison_citing_the_record_quotes_a_figure_it_lacks():
    assert the_comparisons_the_record_refutes() == []


def test_the_roster_is_the_class_that_was_measured():
    assert len(EVERY_BASELINE_SETTLED) == 54
    assert len(MISQUOTES_THE_CITED_VISIT) == 7
    assert len(NAMES_THE_WRONG_VISIT) == 12
    assert len(NO_CHANGE_TO_REPORT) == 21
    assert len(READS_THE_HEADER_FOR_THE_VISIT) == 2
    assert len(CITES_A_VISIT_THE_CHART_LACKS) == 5
    assert len(ARGUES_FROM_THE_MOVED_FIGURE) == 7


def test_every_group_is_in_the_roster():
    grouped = (MISQUOTES_THE_CITED_VISIT + NAMES_THE_WRONG_VISIT + NO_CHANGE_TO_REPORT
               + READS_THE_HEADER_FOR_THE_VISIT + CITES_A_VISIT_THE_CHART_LACKS
               + ARGUES_FROM_THE_MOVED_FIGURE)
    assert grouped == EVERY_BASELINE_SETTLED


@pytest.mark.parametrize("row", EVERY_BASELINE_SETTLED, ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_row_reads_the_way_the_record_supports(row):
    passage = _the_passage(row)
    assert row.was not in passage
    assert row.instead in passage


# Two rows state how much weight was lost rather than what it fell from, so their figure is a
# difference between two of the chart's weights and not one of them.
STATES_A_DIFFERENCE = re.compile(r"lost about|weight loss of", re.I)
A_BASELINE_REWRITTEN = tuple(row for row in MISQUOTES_THE_CITED_VISIT + NAMES_THE_WRONG_VISIT
                             if not STATES_A_DIFFERENCE.search(row.instead))


@pytest.mark.parametrize("row", A_BASELINE_REWRITTEN, ids=lambda row: f"{row.mrn}-{row.at}")
def test_a_rewritten_baseline_is_a_weight_the_chart_holds(row):
    """Each substituted baseline must be a weight that record actually records."""
    figure = A_FIGURE.search(row.instead)
    assert figure is not None
    held = {one for one in _the_weights(_cohort(the_cohort_of(row.mrn))[row.mrn])
            if one is not None}
    assert float(figure.group(1)) in held


def test_a_rewritten_difference_is_the_arithmetic_of_two_held_weights():
    """PT000394 lost the gap between his heaviest reading and this visit's, and no more."""
    weights = [one for one in _the_weights(_cohort("train")["PT000394"]) if one is not None]
    event = _the_visit(AStatedBaseline("PT000394", 18, "objective", "", ""))
    today = (event.get("vitals") or {}).get("weight_kg")
    assert round(max(weights[:weights.index(today)]) - today) == 4
    for row in MISQUOTES_THE_CITED_VISIT + NAMES_THE_WRONG_VISIT:
        if STATES_A_DIFFERENCE.search(row.instead):
            assert "4\u202fkg" in row.instead


def test_a_reported_baseline_is_left_whole():
    """A prior weight the patient reports needs no chart entry: 70 clauses rest on that."""
    for mrn, words in (("PT000558", "down from her baseline 30.2 kg"),
                       ("PT000583", "down from baseline 52.6 kg"),
                       ("PT000452", "down from usual 55.5 kg")):
        charts = _cohort("train")[mrn]
        assert any(words in passage for event in charts for _, passage in _the_passages(event))


def test_a_birth_weight_is_the_one_the_first_visit_records():
    weights = _the_weights(_cohort("train")["PT000064"])
    assert "up from birth weight 3.9 kg" in _the_passage(
        AStatedBaseline("PT000064", 5, "objective", "", ""))
    assert weights[0] == 3.9


def test_the_anthropometry_parenthesis_closes():
    passage = _the_passage(AStatedBaseline("PT000247", 10, "objective", "", ""))
    assert passage.count("(") == passage.count(")")


def test_the_arithmetic_that_rested_on_a_moved_figure_moved_with_it():
    """PT000394's 12.5 kg loss was computed from its header weight, not from any visit."""
    event = _the_visit(AStatedBaseline("PT000394", 18, "objective", "", ""))
    whole = " ".join(passage for _, passage in _the_passages(event))
    assert "12.5" not in whole
    assert whole.count("4 kg") >= 2


def test_a_row_already_written_is_not_written_twice():
    row = EVERY_BASELINE_SETTLED[0]
    event = json.loads(json.dumps(_the_visit(row)))
    assert settled(event, row) is False


def test_a_row_whose_words_are_gone_is_refused():
    row = AStatedBaseline("PT000005", 12, "objective", "down from 61 kg at the previous visit",
                          "down from 62 kg at the previous visit")
    event = json.loads(json.dumps(_the_visit(row)))
    with pytest.raises(ValueError, match="not once"):
        settled(event, row)


def test_the_cohort_is_read_off_the_record_prefix():
    assert the_cohort_of("EV000034") == "eval"
    assert the_cohort_of("PT000034") == "train"
