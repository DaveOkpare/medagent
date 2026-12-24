"""Reads the corpus files and hands each patient's slice to the pure builders.

Every file is read through `data.corpus_files.read`, which joins back the fields the big files keep in
sidecar files (lab panels, chat briefs), so nothing here opens a corpus file with `json.load`.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from data.corpus_files import DATA_DIR, read
from review_export.bundle import PatientSource

RUBRICS_FILENAME = "segment_rubrics_deepseek-v4-flash-0731_sample_think-none_rounds.json"
EVAL_RUBRICS_FILENAME = "segment_rubrics_eval_deepseek-v4-flash-0731_sample_think-none_rounds.json"
EVAL_PILOT_FILENAME = "eval_pilot_40_sessions.json"
MEDIA_FINDINGS_FILENAME = "media_findings.json"


class Cohort(Enum):
    """A cohort of the corpus, and the files that hold it."""

    MAIN = ("main", "patients.json", "emr.json", "session_seeds.json", "brief_rewrites.json", RUBRICS_FILENAME)
    EVAL = ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json", "brief_rewrites_eval.json",
            EVAL_RUBRICS_FILENAME)

    def __init__(self, label: str, patients: str, emr: str, seeds: str, briefs: str, rubrics: str) -> None:
        self.label = label
        self.rubrics_file = rubrics
        self.patients_file = patients
        self.emr_file = emr
        self.seeds_file = seeds
        self.briefs_file = briefs

    @classmethod
    def from_label(cls, label: str) -> "Cohort":
        """The cohort a command-line label names.

        Args:
            label: `main` or `eval`.

        Returns:
            The cohort.

        Raises:
            ValueError: If no cohort has that label.
        """
        for cohort in cls:
            if cohort.label == label:
                return cohort
        msg = f"Unknown cohort: {label}"
        raise ValueError(msg)


@dataclass(frozen=True)
class Corpus:
    """One cohort's files, read whole.

    Attributes:
        cohort: The cohort the files belong to.
        patients: Patient entries, by record number.
        encounters: EMR encounters, by record number.
        seeds: Session seeds, by record number.
        media_findings: Photo analyses, by record number.
        brief_rewrites: Rewritten briefs, by segment key.
        rubrics: Segment rubrics, by segment key.
    """

    cohort: Cohort
    patients: dict[str, dict]
    encounters: dict[str, list[dict]]
    seeds: dict[str, dict]
    media_findings: dict[str, list[dict]]
    brief_rewrites: dict[str, str]
    rubrics: dict[str, dict]

    def patient_ids(self) -> list[str]:
        """Every patient of the cohort, in file order."""
        return list(self.patients)

    def source_for(self, patient_id: str) -> PatientSource:
        """What the corpus holds about one patient.

        Args:
            patient_id: The patient's record number.

        Returns:
            The patient's slice of every file.

        Raises:
            ValueError: If the cohort has no such patient.
        """
        if patient_id not in self.patients:
            msg = f"Unknown patient in the {self.cohort.label} cohort: {patient_id}"
            raise ValueError(msg)
        return PatientSource(
            patient=self.patients[patient_id],
            encounters=self.encounters.get(patient_id, []),
            seeds=self.seeds.get(patient_id),
            media_findings=self.media_findings.get(patient_id, []),
            brief_rewrites=self.brief_rewrites,
            rubrics=self.rubrics,
            cohort=self.cohort.label,
        )


def read_rubrics(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    """The pilot segment rubrics, by segment key.

    Args:
        data_dir: The corpus directory.

    Returns:
        The rubric file's content.
    """
    return read(data_dir / RUBRICS_FILENAME)


def eval_pilot_patient_ids(data_dir: Path = DATA_DIR) -> list[str]:
    """The evaluation patients the pilot sessions belong to, in rank order, each once.

    Args:
        data_dir: The corpus directory.

    Returns:
        Record numbers, e.g. `EV000064`.
    """
    sessions = read(data_dir / EVAL_PILOT_FILENAME)
    return list(dict.fromkeys(session["mrn_no"] for session in sessions))


def load_corpus(data_dir: Path, cohort: Cohort) -> Corpus:
    """Read one cohort's files.

    Args:
        data_dir: The corpus directory.
        cohort: The cohort to read.

    Returns:
        The cohort, its patient entries keyed by record number.
    """
    briefs_path = data_dir / cohort.briefs_file
    patients = read(data_dir / cohort.patients_file)
    return Corpus(
        cohort=cohort,
        patients={patient["mrn_no"]: patient for patient in patients},
        encounters=read(data_dir / cohort.emr_file),
        seeds=read(data_dir / cohort.seeds_file),
        media_findings=read(data_dir / MEDIA_FINDINGS_FILENAME),
        brief_rewrites=read(briefs_path) if briefs_path.exists() else {},
        rubrics=read(data_dir / cohort.rubrics_file),
    )
