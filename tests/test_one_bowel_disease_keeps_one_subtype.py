"""One bowel disease keeps one subtype.

Covers `let_one_bowel_disease_keep_one_subtype`. The point of the pass is that a record names one
of the two illnesses, so the tests read the whole record rather than the roster's rows.
"""

import json
import pathlib
import re

import pytest

from sampling.let_one_bowel_disease_keep_one_subtype import (
    A_SUBTYPE_RECODED,
    A_SUBTYPE_RENAMED,
    COLITIS_CODE,
    CROHN_CODE,
    WHERE_THE_DIAGNOSES_ARE_LISTED,
    WHERE_THE_PLAN_SUMS_IT_UP,
    the_entry_at,
    the_subtype_recoded,
    the_subtype_renamed,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# Which subtype each record's own findings give it, and the code that goes with it.
WHAT_THE_RECORD_SHOWS = {"PT000432": "crohn", "PT000416": "crohn", "PT000173": "colitis"}
THE_CODE_FOR = {"crohn": CROHN_CODE, "colitis": COLITIS_CODE}
NAMES = {"crohn": re.compile(r"crohn", re.I),
         "colitis": re.compile(r"ulcerative colitis", re.I)}
A_BOWEL_DIAGNOSIS = re.compile(r"crohn|colitis|inflammatory bowel", re.I)


@pytest.fixture(scope="module")
def charts():
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records():
    return {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}


@pytest.mark.parametrize("mrn", sorted(WHAT_THE_RECORD_SHOWS))
def test_the_record_names_one_subtype_only(charts, mrn):
    """No diagnosis in the record names the subtype the record does not have."""
    other = "colitis" if WHAT_THE_RECORD_SHOWS[mrn] == "crohn" else "crohn"
    naming = [(visit["metadata"]["event_index"], one["name"])
              for visit in charts[mrn] for one in visit["metadata"]["diagnoses"]
              if NAMES[other].search(one["name"])]
    assert not naming, f"{mrn} still names {other}: {naming}"


@pytest.mark.parametrize("mrn", sorted(WHAT_THE_RECORD_SHOWS))
def test_every_bowel_diagnosis_carries_the_matching_code(charts, mrn):
    """A Crohn name coded K51.9 says both illnesses at once."""
    wanted = THE_CODE_FOR[WHAT_THE_RECORD_SHOWS[mrn]]
    for visit in charts[mrn]:
        for one in visit["metadata"]["diagnoses"]:
            if NAMES[WHAT_THE_RECORD_SHOWS[mrn]].search(one["name"]):
                assert one["icd10_code"] == wanted, \
                    f"{mrn} E{visit['metadata']['event_index']} {one['name']!r} is {one['icd10_code']}"


@pytest.mark.parametrize("mrn", sorted(WHAT_THE_RECORD_SHOWS))
def test_no_note_names_the_other_subtype(charts, mrn):
    """The prose follows the diagnoses, including the discharge and admission lines."""
    other = "colitis" if WHAT_THE_RECORD_SHOWS[mrn] == "crohn" else "crohn"
    for visit in charts[mrn]:
        note = (visit.get("note") or {}).get("note")
        text = note if isinstance(note, str) else json.dumps(note, ensure_ascii=False)
        assert not NAMES[other].search(text), \
            f"{mrn} E{visit['metadata']['event_index']} still names {other}"


@pytest.mark.parametrize("mrn", sorted(WHAT_THE_RECORD_SHOWS))
def test_no_summary_or_highlight_names_the_other_subtype(records, mrn):
    other = "colitis" if WHAT_THE_RECORD_SHOWS[mrn] == "crohn" else "crohn"
    for entry in records[mrn].get("expected_event_timeline") or []:
        assert not NAMES[other].search(entry.get(WHERE_THE_PLAN_SUMS_IT_UP) or "")
        for line in (entry.get("key_highlights") or {}).get(WHERE_THE_DIAGNOSES_ARE_LISTED) or []:
            assert not NAMES[other].search(str(line))


def test_the_two_crohn_records_are_the_ones_whose_findings_say_so(charts):
    """Each Crohn record holds the finding a colitis of the large bowel cannot produce."""
    whole = json.dumps(charts["PT000432"], ensure_ascii=False)
    assert "terminal ileum" in whole
    assert re.search(r"perianal skin erythema", whole)
    assert "segmental ulcerations" in json.dumps(charts["PT000416"], ensure_ascii=False)


def test_the_colitis_record_has_no_finding_either_way(charts):
    """PT000173 goes on its count, so nothing in it may positively find Crohn's."""
    whole = json.dumps(charts["PT000173"], ensure_ascii=False)
    assert "terminal ileum" not in whole
    for found in re.finditer(r".{0,30}perianal.{0,40}", whole, re.I):
        assert re.search(r"\bno\b|normal|intact", found.group(0), re.I), \
            f"a positive perianal finding: {found.group(0)!r}"


def test_the_pass_settles(charts, records):
    for row in A_SUBTYPE_RECODED:
        assert not the_subtype_recoded(the_visit_at(charts[row.mrn], row.at), row)
    for row in A_SUBTYPE_RENAMED:
        visit = the_visit_at(charts[row.mrn], row.at)
        assert not the_subtype_renamed(visit, the_entry_at(records[row.mrn], row.at), row)


def test_a_new_name_is_not_hidden_inside_the_old_one():
    for row in A_SUBTYPE_RENAMED:
        assert row.instead not in row.was
        assert row.was not in row.instead
