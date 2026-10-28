"""Every five-part differential adds to a hundred.

Covers `let_a_differential_sum_to_a_hundred`, and carries the audit itself: in neither cohort do the
five named kinds of white cell fail to add to a hundred, and no sentence still quotes a share that
moved.

A differential names the five kinds as shares of the whole, so a panel reading 85, 13, 5, 1, 1 is
not one, and a panel reading 4.5, 3.5, 0.6, 0.3, 0.1 is a count rather than a share.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_differential_sum_to_a_hundred import (
    AS_THE_DIFFERENTIAL_SUMS_TO_A_HUNDRED, AS_THE_QUOTE_FOLLOWS, A_WHOLE_DIFFERENTIAL,
    CHART_FILES, WHERE_THE_VALUE_IS, summed, the_quotes_followed, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_SHARE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
AS_THE_KINDS_ARE_NAMED = (r"\bneutrophil", r"\blymphocyte", r"\bmonocyte", r"\beosinophil",
                          r"\bbasophil")
# A differential is written to whole numbers, so a rounded sum is exact.
CLOSE_ENOUGH = 2
A_DIFFERENTIAL_WORTH_TRUSTING = {"train": 5000, "eval": 1000}


def the_differentials_of(cohort):
    """Every panel naming all five kinds of white cell as a share, with where it sits."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for position, panel in enumerate(event.get("lab_results") or []):
                metrics = panel.get("metrics") or []
                shares = []
                for named in AS_THE_KINDS_ARE_NAMED:
                    for metric in metrics:
                        if re.search(named, str(metric.get("name") or ""), re.I):
                            found = A_SHARE.search(str(metric.get(WHERE_THE_VALUE_IS) or ""))
                            if found:
                                shares.append(float(found.group(1)))
                            break
                if len(shares) == len(AS_THE_KINDS_ARE_NAMED):
                    yield mrn, at, position, shares


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_differentials_rather_than_finding_none(cohort):
    assert len(list(the_differentials_of(cohort))) >= A_DIFFERENTIAL_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_five_part_differential_adds_to_a_hundred(cohort):
    adrift = [(mrn, at, position, round(sum(shares), 1))
              for mrn, at, position, shares in the_differentials_of(cohort)
              if abs(sum(shares) - A_WHOLE_DIFFERENTIAL) > CLOSE_ENOUGH]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_share_is_larger_than_the_whole(cohort):
    assert not [(mrn, at, share) for mrn, at, _, shares in the_differentials_of(cohort)
                for share in shares if share > A_WHOLE_DIFFERENTIAL]


@pytest.mark.parametrize("cohort", sorted(AS_THE_DIFFERENTIAL_SUMS_TO_A_HUNDRED))
def test_every_measured_differential_already_adds_up(cohort):
    chart = THE_CHARTS[cohort]
    assert all(summed(the_visit_at(chart.get(row.mrn) or [], row.at), row) == 0
               for row in AS_THE_DIFFERENTIAL_SUMS_TO_A_HUNDRED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_QUOTE_FOLLOWS))
def test_every_measured_quotation_already_says_the_new_share(cohort):
    chart = THE_CHARTS[cohort]
    grouped = {}
    for quote in AS_THE_QUOTE_FOLLOWS[cohort]:
        grouped.setdefault((quote.mrn, quote.at, quote.field), []).append(quote)
    for (mrn, at, _), rows in grouped.items():
        assert the_quotes_followed(the_visit_at(chart[mrn], at), tuple(rows)) == 0


def test_the_pertussis_keeps_its_lymphocytosis():
    """A share of 97 beside a neutrophil share of 11 was 113 per cent; 85 is still the diagnosis."""
    _, _, _, shares = next(one for one in the_differentials_of("train")
                           if one[0] == "PT000034" and one[1] == 25)
    assert shares[1] >= 80
    assert shares[1] > shares[0] * 5


def test_the_pleural_effusion_reads_as_shares_rather_than_counts():
    """Three draws of 4.5/3.5, 4.0/3.8 and 3.2/4.0 are a count of nine, not a differential."""
    drawn = [shares for mrn, at, _, shares in the_differentials_of("train")
             if mrn == "PT000040" and at == 6]
    assert len(drawn) >= 3
    assert all(abs(sum(shares) - A_WHOLE_DIFFERENTIAL) <= CLOSE_ENOUGH for shares in drawn)
    assert drawn[-1][1] > drawn[-1][0]


def test_a_differential_is_written_once_and_then_left_alone():
    row = AS_THE_DIFFERENTIAL_SUMS_TO_A_HUNDRED["train"][0]
    metrics = [{"name": "filler"} for _ in range(max(f.metric for f in row.fractions) + 1)]
    for fraction in row.fractions:
        metrics[fraction.metric] = {"name": "part", WHERE_THE_VALUE_IS: fraction.was}
    event = {"lab_results": [{} for _ in range(row.panel + 1)]}
    event["lab_results"][row.panel] = {"metrics": metrics}
    assert summed(event, row) == len(row.fractions)
    assert all(metrics[f.metric][WHERE_THE_VALUE_IS] == f.instead for f in row.fractions)
    assert summed(event, row) == 0


def test_a_panel_that_is_gone_is_refused():
    row = AS_THE_DIFFERENTIAL_SUMS_TO_A_HUNDRED["train"][0]
    with pytest.raises(ValueError, match="no panel"):
        summed({"lab_results": []}, row)
