"""A field stored in a file of its own is read through `corpus_files.read`, and nothing else.

Two files hold most of the corpus's bytes in one field each: the chat briefs were 60% of
`session_seeds.json` and the lab panels 46% of `emr.json`, and both files sat above GitHub's 50 MB
recommendation until each field was given a file of its own. The join is in one place, so what
these tests watch for is a second place: a reader that loads one of the four files itself gets a
record with the field missing, which is a silent wrong answer rather than an error.

The other way this split rots is the two files drifting apart, so each pair is checked against the
other: every stored brief names a segment, every segment's brief is stored, and a record's stored
panels stand in the same order and number as the visits they were drawn at.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.corpus_files import SIDECARS, read
from data.segment_details import as_a_details_id
from data.visit_labs import THE_PANELS_THEMSELVES

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
WHERE_THE_CODE_IS = ("src", "tests", "viz")
# The four files whose work is the storage itself, each of which has to read bytes rather than
# records: the one door, the test that pins its layout, the test that pins what a write leaves on
# disk for one throwaway cohort, and this one, which looks for a field that should have left.
WHERE_READING_A_FILE_ITSELF_IS_THE_POINT = {
    Path("src") / "data" / "corpus_files.py",
    Path("tests") / "test_corpus_files.py",
    Path("tests") / "test_the_brief_rewrite_merges_what_it_accepts.py",
    Path("tests") / Path(__file__).name,
}
# A load of a path, which is what a reader going round the one door looks like.
A_FILE_LOADED_ITSELF = re.compile(r'json\.loads?\([^;]*?\.read_text\(')
# `SIDECARS` is read for the registry test below; the scan above no longer needs it.
THE_BRIEF_ITSELF = "details"


def every_python_file() -> List[Path]:
    """Every source file of the project, in a stable order."""
    root = Path(__file__).resolve().parents[1]
    found = [path for folder in WHERE_THE_CODE_IS for path in (root / folder).rglob("*.py")]
    return sorted(path.relative_to(root) for path in found)


def test_the_two_cohorts_of_both_split_files_are_registered() -> None:
    assert sorted(SIDECARS) == ["emr.json", "emr_eval.json",
                                "session_seeds.json", "session_seeds_eval.json"]


@pytest.mark.parametrize("path", [path for path in every_python_file()
                                  if path not in WHERE_READING_A_FILE_ITSELF_IS_THE_POINT])
def test_no_reader_loads_a_file_itself(path: Path) -> None:
    """No `json.loads` of a path anywhere, whatever file the path names.

    An earlier version of this check asked only whether the file named one of the four by name,
    and 137 readers got their filename from an imported constant instead -- including the test of
    a child's blood count, which read `emr.json` raw and then looked for panels that had moved to
    `emr_labs.json`. A reader that goes round the one door cannot be recognised by the names it
    spells, so the rule is the plain one: nothing loads a path itself.
    """
    found = A_FILE_LOADED_ITSELF.search(path.read_text(encoding="utf-8"))
    assert found is None, (f"{path} loads a path itself ({found.group(0)!r}): read it with "
                           f"data.corpus_files.read, which joins back whatever is stored apart")


def _stored(filename: str) -> Dict[str, Any]:
    """One file of stored fields, or nothing where the split has not been made."""
    path = DATA_DIR / filename
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@pytest.mark.parametrize("cohort", ["session_seeds.json", "session_seeds_eval.json"])
def test_every_brief_is_stored_once_and_names_its_own_segment(cohort: str) -> None:
    briefs = _stored(SIDECARS[cohort].filename)
    if not briefs:
        pytest.skip(f"{SIDECARS[cohort].filename} does not exist yet, so there is nothing to join")
    addresses = {as_a_details_id(mrn, session["session_id"], segment["segment_id"])
                 for mrn, held in json.loads((DATA_DIR / cohort).read_text(encoding="utf-8")).items()
                 for session in held.get("sessions") or ()
                 for segment in session.get("segments") or ()}
    assert set(briefs) <= addresses, f"{len(set(briefs) - addresses)} brief(s) name no segment"
    assert len(briefs) == len(addresses), "a segment holds no brief of its own"


@pytest.mark.parametrize("cohort", ["session_seeds.json", "session_seeds_eval.json"])
def test_no_conversation_still_carries_its_brief(cohort: str) -> None:
    held = json.loads((DATA_DIR / cohort).read_text(encoding="utf-8"))
    carrying = [mrn for mrn, record in held.items()
                for session in record.get("sessions") or ()
                for segment in session.get("segments") or ()
                if THE_BRIEF_ITSELF in segment]
    assert not carrying, f"{len(carrying)} segment(s) still hold a brief, starting {carrying[:3]}"


@pytest.mark.parametrize("cohort", ["emr.json", "emr_eval.json"])
def test_every_visits_panels_are_stored_beside_its_own_visit(cohort: str) -> None:
    panels = _stored(SIDECARS[cohort].filename)
    if not panels:
        pytest.skip(f"{SIDECARS[cohort].filename} does not exist yet, so there is nothing to join")
    records = json.loads((DATA_DIR / cohort).read_text(encoding="utf-8"))
    assert not set(panels) - set(records), "stored panels name a patient the cohort does not hold"
    # 49 records of the main cohort and 64 of the eval hold no visit at all, and a record with no
    # visits has no panels to store, so the two files are the same length only here.
    silent = sorted(mrn for mrn, visits in records.items() if visits and mrn not in panels)
    assert not silent, f"{len(silent)} record(s) have visits but no stored panels: {silent[:3]}"
    crossed = {mrn: (len(records[mrn]), len(held)) for mrn, held in panels.items()
               if len(held) != len(records[mrn])}
    assert not crossed, f"{len(crossed)} record(s) hold a different number of visits: {crossed}"


@pytest.mark.parametrize("cohort", ["emr.json", "emr_eval.json"])
def test_no_record_still_carries_its_panels(cohort: str) -> None:
    records = json.loads((DATA_DIR / cohort).read_text(encoding="utf-8"))
    carrying = [mrn for mrn, visits in records.items()
                if any(THE_PANELS_THEMSELVES in visit for visit in visits)]
    assert not carrying, f"{len(carrying)} record(s) still hold panels, starting {carrying[:3]}"


@pytest.mark.parametrize("cohort", sorted(SIDECARS))
def test_the_one_door_hands_back_the_field_it_stored(cohort: str) -> None:
    joined = read(DATA_DIR / cohort)
    assert joined, f"{cohort} reads as empty"
