"""An antiretroviral answers to an illness its own record holds.

Covers `let_an_antiretroviral_answer_to_the_illness_it_treats`, and carries the audit: no record
orders a drug that treats only HIV without naming HIV, while the drugs that also treat hepatitis B
are left wherever the record names that, and no screen left behind by a withdrawal still reports
an answer its record never acts on.
"""

import json
import re
import sys
from pathlib import Path
from typing import Iterator, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_an_antiretroviral_answer_to_the_illness_it_treats import (
    AS_A_SCREEN_WAS_REPORTED, AS_THE_CORPUS_ANSWERS_THE_SCREEN, AS_THE_HIGHLIGHT_IS_WITHDRAWN,
    AS_THE_ORDER_IS_WITHDRAWN, AS_THE_QUOTED_SCREEN_READS, AS_THE_SCREEN_IS_ANSWERED, CHART_FILES,
    RECORD_FILES, WHAT_ONLY_THE_VIRUS_TAKES, WHERE_THE_HIGHLIGHTS_ARE,
    WHERE_THE_RESULTS_ARE_QUOTED, names_the_virus, the_metric_of, the_visit_at)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
THE_RECORDS = {cohort: {one["mrn_no"]: one for one in read(DATA_DIR / name)}
               for cohort, name in RECORD_FILES.items()}
# Records carrying tenofovir against a hepatitis B list and no HIV: the convention, left alone.
RECORDS_TREATING_HEPATITIS_WITH_IT = 20


def every_order() -> Iterator[Tuple[str, str, int, str]]:
    """Every medication order of both cohorts, with the record and visit it sits in."""
    for cohort, charts in THE_CHARTS.items():
        for mrn, visits in charts.items():
            for visit in visits:
                at = (visit.get("metadata") or {}).get("event_index")
                for order in visit.get("medications") or []:
                    yield cohort, mrn, at, str(order.get("drug_name") or "")


def test_the_audit_reads_the_orders_rather_than_finding_none() -> None:
    assert sum(1 for _ in every_order()) > 10000


def test_no_record_orders_a_drug_only_the_virus_takes_without_naming_it() -> None:
    """The invariant. Abacavir and dolutegravir treat HIV and nothing else."""
    astray = []
    for cohort, mrn, at, drug in every_order():
        if not any(one in drug.lower() for one in WHAT_ONLY_THE_VIRUS_TAKES):
            continue
        if names_the_virus(THE_RECORDS[cohort].get(mrn) or {}, THE_CHARTS[cohort].get(mrn)):
            continue
        astray.append(f"{mrn} e{at} orders {drug!r} [{cohort}]")
    assert not astray, astray[:5]


def test_a_drug_that_also_treats_hepatitis_is_left_where_the_record_names_it() -> None:
    """Tenofovir against a hepatitis B list is the corpus's own convention, not a fault."""
    keeping = 0
    for cohort, charts in THE_CHARTS.items():
        for mrn, visits in charts.items():
            drugs = {str(order.get("drug_name") or "").lower()
                     for visit in visits for order in visit.get("medications") or []}
            if not any("tenofovir" in one for one in drugs):
                continue
            held = " ".join(str(one) for one in
                            (THE_RECORDS[cohort].get(mrn) or {}).get("medical_conditions") or ())
            if "epatitis B" in held and not names_the_virus(
                    THE_RECORDS[cohort].get(mrn) or {}, None):
                keeping += 1
    assert keeping >= RECORDS_TREATING_HEPATITIS_WITH_IT


def test_every_withdrawn_order_is_gone_and_its_lamivudine_stayed() -> None:
    for row in AS_THE_ORDER_IS_WITHDRAWN:
        visit = the_visit_at(THE_CHARTS[row.cohort].get(row.mrn), row.at)
        assert visit is not None, f"{row.mrn} has no visit {row.at}"
        drugs = [str(order.get("drug_name") or "").lower()
                 for order in visit.get("medications") or []]
        assert not any(row.drug in one for one in drugs), f"{row.mrn} e{row.at} keeps {row.drug}"
        assert any("lamivudine" in one for one in drugs), \
            f"{row.mrn} e{row.at} lost the lamivudine its hepatitis B needs"


def test_every_withdrawn_highlight_is_gone() -> None:
    for row in AS_THE_HIGHLIGHT_IS_WITHDRAWN:
        held = (THE_RECORDS[row.cohort].get(row.mrn) or {}).get("expected_event_timeline") or []
        said = [one for entry in held if entry.get("event_index") == row.at
                for one in (entry.get("key_highlights") or {}).get(WHERE_THE_HIGHLIGHTS_ARE) or []]
        assert row.said not in said, f"{row.mrn} e{row.at} still highlights {row.said!r}"


def test_the_acronyms_are_read_case_sensitively() -> None:
    """Lower-cased, "AIDS" matches "hearing aids" and "ART" matches "art"."""
    assert names_the_virus({"medical_conditions": ["Needs hearing aids"]}, None) is False
    assert names_the_virus({"medical_conditions": ["Teaches art"]}, None) is False
    assert names_the_virus({"medical_conditions": ["HIV/AIDS (on ART)"]}, None) is True
    assert names_the_virus({"medical_conditions": ["On antiretroviral therapy"]}, None) is True


@pytest.mark.parametrize("drug", WHAT_ONLY_THE_VIRUS_TAKES)
def test_the_pass_names_only_the_drugs_with_no_other_indication(drug: str) -> None:
    assert drug in ("abacavir", "dolutegravir")
    assert "tenofovir" not in WHAT_ONLY_THE_VIRUS_TAKES
    assert "lamivudine" not in WHAT_ONLY_THE_VIRUS_TAKES


@pytest.mark.parametrize("row", AS_THE_SCREEN_IS_ANSWERED,
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_screen_reads_the_answer_its_own_record_acts_on(row) -> None:
    """The value and the flag both moved, and the range they are read against is unchanged."""
    metric = the_metric_of(THE_CHARTS[row.cohort], row)
    assert metric["observed_value"] == AS_THE_CORPUS_ANSWERS_THE_SCREEN
    assert metric["is_abnormal"] is False
    assert metric["reference_range"] == AS_THE_CORPUS_ANSWERS_THE_SCREEN


@pytest.mark.parametrize("row", AS_THE_QUOTED_SCREEN_READS,
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_the_plan_quotes_the_screen_the_way_the_panel_now_reads_it(row) -> None:
    """A result has two homes: the panel and the lab highlight the plan quotes it back as."""
    quoted = [one
              for entry in THE_RECORDS[row.cohort][row.mrn]["expected_event_timeline"]
              if entry.get("event_index") == row.at
              for one in (entry.get("key_highlights") or {}).get(WHERE_THE_RESULTS_ARE_QUOTED)
              or ()]
    assert row.said not in quoted
    assert row.said.replace(AS_A_SCREEN_WAS_REPORTED, AS_THE_CORPUS_ANSWERS_THE_SCREEN) in quoted


def test_no_screen_of_either_record_is_still_reported_reactive() -> None:
    """The whole of both records, so a third mention would be caught rather than assumed absent."""
    for row in AS_THE_SCREEN_IS_ANSWERED:
        held = json.dumps([THE_RECORDS[row.cohort].get(row.mrn), THE_CHARTS[row.cohort][row.mrn]])
        assert not re.search(rf"(?<!Non-){AS_A_SCREEN_WAS_REPORTED}\b", held), row.mrn
