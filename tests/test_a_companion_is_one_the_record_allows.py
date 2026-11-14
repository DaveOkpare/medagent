"""The companion a note names is one the record allows the patient to have.

Covers `let_a_companion_be_one_the_record_allows`: five sentences putting a spouse beside a
patient whose profile says never married, in four records whose household structures say who
is there instead.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_companion_be_one_the_record_allows import AS_A_COMPANION_IS_NAMED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
NEVER_MARRIED = re.compile(r"(?i)single|never married")
# A spouse the note attributes to the patient. "Spouse present" carries no pronoun, so the bare
# word counts too; a spouse named for somebody else would read as "her daughter's husband".
A_SPOUSE = re.compile(r"(?i)\b(?:his|her|their|and)\s+(?:wife|husband|spouse)\b"
                      r"|^spouse\b|(?<=[.\n] )spouse\b")


def the_cohort(cohort: str):
    """Read one cohort's charts and the marital status its profiles carry."""
    charts, records = (read(DATA_DIR / name)
                       for name in COHORTS[cohort])
    return charts, {one["mrn_no"]: one.get("marital_status") or "" for one in records}


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_note_gives_a_spouse_to_a_patient_who_never_married(cohort):
    """The profile and the household both say who is there, so the prose has to agree."""
    charts, married = the_cohort(cohort)
    crossed = [f"{mrn} e{event['metadata']['event_index']} {field}: {found.group(0)!r}"
               for mrn, series in charts.items()
               if NEVER_MARRIED.search(married.get(mrn, ""))
               for event in series
               for field, said in (((event.get("note") or {}).get("note")) or {}).items()
               if isinstance(said, str)
               for found in [A_SPOUSE.search(said)] if found]
    assert not crossed, "\n".join(crossed)


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_a_married_patient_may_still_have_a_spouse(cohort):
    """The guard above is not a rule that no note names a spouse."""
    charts, _married = the_cohort(cohort)
    assert any(A_SPOUSE.search(said)
               for series in charts.values() for event in series
               for said in (((event.get("note") or {}).get("note")) or {}).values()
               if isinstance(said, str))


@pytest.mark.parametrize("row", [row for rows in AS_A_COMPANION_IS_NAMED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_settled_sentence_names_the_companion_the_record_allows(row):
    """The spouse is gone from that field and the companion the record allows is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    charts, _married = the_cohort(cohort)
    event = next(one for one in charts[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    assert row.read_as in said
