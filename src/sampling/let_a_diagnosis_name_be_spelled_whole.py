"""Let a diagnosis name be spelled the way its own record spells the condition.

PT000367's visit 24 is coded "Stevens-John syndrome secondary to recent medication", and its
own metadata names the registered condition "Stevens-Johnson Syndrome" two fields away. The
name is a truncation, and the record settles it.

It is the only one. Taking every word of six letters or more that appears in at most two
diagnosis names, and asking which of them is a prefix of a word the corpus writes eight times
or more, reports twenty-one candidates and every one is a legitimate form of its own: cholerae
beside cholera, diplegia beside diplegic, scabiei beside scabies, externa beside external.
"Stevens-John" escapes that detector because the truncated word is four letters long, which is
why the roster is read rather than derived.

The name has two homes, the diagnosis and the assessment that restates it.

Usage:
    python src/sampling/let_a_diagnosis_name_be_spelled_whole.py
"""

from pathlib import Path
from typing import Dict, NamedTuple, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AsANameIsSpelled(NamedTuple):
    """One truncated name, with the spelling the record's own condition gives it."""

    mrn: str
    at: int
    said: str
    read_as: str


AS_A_NAME_IS_SPELLED: Dict[str, Tuple[AsANameIsSpelled, ...]] = {
    "train": (
        AsANameIsSpelled("PT000367", 24, "Stevens-John syndrome", "Stevens-Johnson syndrome"),
    ),
    "eval": (),
}


def spelled_whole(event: Dict, row: AsANameIsSpelled) -> int:
    """Spell the name whole wherever the visit writes it, in place.

    Returns:
        How many spellings moved, which is nought once the visit has settled.
    """
    moved = 0
    for diagnosis in event["metadata"]["diagnoses"]:
        if row.said in diagnosis["name"]:
            diagnosis["name"] = diagnosis["name"].replace(row.said, row.read_as)
            moved += 1
    body = (event.get("note") or {}).get("note") or {}
    for field, said in body.items():
        if isinstance(said, str) and row.said in said:
            body[field] = said.replace(row.said, row.read_as)
            moved += said.count(row.said)
    return moved


def _cohort(cohort: str) -> int:
    """Spell every name one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    moved = 0
    for row in AS_A_NAME_IS_SPELLED[cohort]:
        event = next((one for one in charts.get(row.mrn) or ()
                      if one["metadata"]["event_index"] == row.at), None)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        moved += spelled_whole(event, row)
    if moved:
        corpus_files.write(path, charts)
    return moved


def main() -> Dict[str, int]:
    """Spell every truncated name whole.

    Returns:
        How many spellings moved in each cohort, empty where none did.
    """
    return {cohort: moved for cohort in CHART_FILES if (moved := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
