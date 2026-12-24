"""Conversation records written by the generation pipeline, brought into the review corpus.

The pipeline writes one `<patient>_<session>.json` per session (see `docs/conversation_record.md`).
They are copied as they are: the review platform reads that contract directly, so nothing is rebuilt.
"""

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CopyResult:
    """What a copy of pipeline records did.

    Attributes:
        copied: How many records were copied.
        skipped: One note per file left out, saying why.
    """

    copied: int = 0
    skipped: list[str] = field(default_factory=list)


def refusal_reason(path: Path, patient_ids: set[str]) -> str | None:
    """Why a file is not a record for one of the exported patients, if it is not.

    Args:
        path: The candidate record file.
        patient_ids: The patients being exported.

    Returns:
        A short reason, or `None` when the file is a usable record.
    """
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "not valid JSON"
    if not isinstance(record, dict) or record.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        return f"schema_version {SUPPORTED_SCHEMA_VERSION} expected"
    if record.get("patient_id") not in patient_ids:
        return "its patient is not in this export"
    if path.stem != f"{record['patient_id']}_{record.get('session_id')}":
        return "its name does not match its patient and session"
    return None


def copy_pipeline_records(source_dir: Path, patient_ids: list[str], records_out: Path) -> CopyResult:
    """Copy the pipeline's records of the exported patients into the corpus.

    A copied record replaces any record of the same session already there, such as a sample one.

    Args:
        source_dir: A pipeline run's `records` folder.
        patient_ids: The patients being exported; records of other patients are left behind.
        records_out: The corpus' records folder.

    Returns:
        The count copied and a note for each file skipped.

    Raises:
        FileNotFoundError: If `source_dir` does not exist.
    """
    if not source_dir.is_dir():
        msg = f"No pipeline records folder at {source_dir}"
        raise FileNotFoundError(msg)
    wanted = set(patient_ids)
    skipped: list[str] = []
    copied = 0
    for path in sorted(source_dir.glob("*.json")):
        reason = refusal_reason(path, wanted)
        if reason is not None:
            skipped.append(f"{path.name}: {reason}")
            continue
        records_out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, records_out / path.name)
        copied += 1
    return CopyResult(copied=copied, skipped=skipped)
