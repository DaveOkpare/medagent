"""What generation leaves per segment: the staged briefs and the segment rubrics.

Both are keyed `mrn|session|segment`. A rubric holds an `ai_agent` and a `user_agent` list, whose
criterion ids repeat from segment to segment, so a session's criteria are renamed after their segment
(`SEG-02:SG-AI-A001`) to keep one verdict from being counted for another.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping

from data.corpus_files import DATA_DIR, read

Rubric = Dict[str, List[Dict[str, Any]]]
STORE_FILES = {"train": "segment_rubrics.json", "eval": "segment_rubrics_eval.json"}
STAGED_BRIEF_FILES = ("brief_rewrites.json", "brief_rewrites_eval.json")
EVAL_RECORD_PREFIX = "EV"


def cohort_of(mrn: str) -> str:
    """The cohort a patient belongs to.

    Args:
        mrn: The patient's record number.
    """
    return "eval" if mrn.startswith(EVAL_RECORD_PREFIX) else "train"


def store_file(cohort: str, tag: str) -> str:
    """The name of the file a cohort's rubrics are kept in, one of their own when the run is tagged.

    Args:
        cohort: `train` or `eval`.
        tag: The run's tag, or empty for the main store.
    """
    name = STORE_FILES[cohort]
    return name.replace(".json", f"_{tag}.json") if tag else name


def load_segment_rubrics(cohort: str, tag: str = "") -> Dict[str, Rubric]:
    """One cohort's rubrics by segment address.

    Args:
        cohort: `train` or `eval`.
        tag: The store's tag, or empty for the main store.

    Returns:
        The store, or nothing when the main store has not been written yet.

    Raises:
        FileNotFoundError: If a tag was asked for and the cohort has no store under it.
    """
    path = DATA_DIR / store_file(cohort, tag)
    if path.exists():
        return read(path)
    if tag:
        msg = f"No segment rubric store {path.name}"
        raise FileNotFoundError(msg)
    return {}


def read_staged_briefs(directory: Path) -> Dict[str, str]:
    """Every brief staged in a data directory, by segment address, for both cohorts.

    Args:
        directory: Where the staging files are.
    """
    held: Dict[str, str] = {}
    for name in STAGED_BRIEF_FILES:
        path = directory / name
        held.update(read(path) if path.exists() else {})
    return held


def rubric_of(store: Mapping[str, Rubric], session_address: str, segment_id: str) -> Rubric:
    """One segment's rubric with its ids made unique within the session.

    Args:
        store: A cohort's rubrics by segment address.
        session_address: `mrn|session`.
        segment_id: The segment's id.

    Returns:
        Both sides' criteria, or nothing for a segment the store does not hold.
    """
    held = store.get(f"{session_address}|{segment_id}") or {}
    return {side: [{**one, "id": f"{segment_id}:{one['id']}"} for one in criteria] for side, criteria in held.items()}
