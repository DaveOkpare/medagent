"""One cohort's patients, encounters, session seeds and photos, addressed segment by segment."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from sampling.media_coherence import MediaByMrn

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MEDIA_FINDINGS_JSON = DATA_DIR / "media_findings.json"


@dataclass(frozen=True)
class CohortFiles:
    """Where one cohort's four data files live."""

    patients: Path
    emr: Path
    seeds: Path


COHORT_FILES: Dict[str, CohortFiles] = {
    "train": CohortFiles(DATA_DIR / "patients.json", DATA_DIR / "emr.json", DATA_DIR / "session_seeds.json"),
    "eval": CohortFiles(DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", DATA_DIR / "session_seeds_eval.json"),
}


@dataclass(frozen=True)
class SegmentRef:
    """Where one segment sits: patient, session and position in that session."""

    mrn: str
    session_id: str
    segment_id: str


@dataclass
class Cohort:
    """A cohort loaded into memory, with every segment reachable by reference."""

    name: str
    files: CohortFiles
    patients: Dict[str, Dict[str, Any]]
    emr: Dict[str, List[Dict[str, Any]]]
    seeds: Dict[str, Dict[str, Any]]
    media: MediaByMrn = field(default_factory=dict)

    def sessions(self) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Every session with the MRN that owns it."""
        for mrn, record in self.seeds.items():
            for session in record["sessions"]:
                yield mrn, session

    def refs(self) -> Iterator[SegmentRef]:
        """A reference to every segment in the cohort, in file order."""
        for mrn, session in self.sessions():
            for segment in session["segments"]:
                yield SegmentRef(mrn, session["session_id"], segment["segment_id"])

    def session_of(self, ref: SegmentRef) -> Dict[str, Any]:
        """The session a reference points into."""
        return next(session for session in self.seeds[ref.mrn]["sessions"] if session["session_id"] == ref.session_id)

    def segment(self, ref: SegmentRef) -> Dict[str, Any]:
        """The segment a reference points at."""
        return next(segment for segment in self.session_of(ref)["segments"] if segment["segment_id"] == ref.segment_id)

    def replace(self, ref: SegmentRef, segment: Dict[str, Any]) -> None:
        """Put a corrected segment back in place of the one a reference points at."""
        segments = self.session_of(ref)["segments"]
        segments[next(i for i, item in enumerate(segments) if item["segment_id"] == ref.segment_id)] = segment


def load_cohort(name: str) -> Cohort:
    """Read one cohort's patients, encounters, session seeds and photos.

    Args:
        name: `train` or `eval`.

    Returns:
        The loaded cohort.
    """
    files = COHORT_FILES[name]
    patients = {patient["mrn_no"]: patient for patient in json.loads(files.patients.read_text(encoding="utf-8"))}
    return Cohort(name=name, files=files, patients=patients,
                  emr=json.loads(files.emr.read_text(encoding="utf-8")),
                  seeds=json.loads(files.seeds.read_text(encoding="utf-8")),
                  media=json.loads(MEDIA_FINDINGS_JSON.read_text(encoding="utf-8")))


def save_cohort(cohort: Cohort) -> None:
    """Write a cohort's patients, encounters, session seeds and photos back to disk.

    Args:
        cohort: The cohort to write.
    """
    _write(cohort.files.patients, list(cohort.patients.values()))
    _write(cohort.files.emr, cohort.emr)
    _write(cohort.files.seeds, cohort.seeds)
    stored = json.loads(MEDIA_FINDINGS_JSON.read_text(encoding="utf-8"))
    stored.update({mrn: photos for mrn, photos in cohort.media.items() if mrn in cohort.seeds})
    _write(MEDIA_FINDINGS_JSON, {mrn: photos for mrn, photos in stored.items() if photos})


def _write(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
