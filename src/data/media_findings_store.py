"""
JSON I/O for data/media_findings.json -- keyed by mrn_no, each value a list of
{"filename", "patient_facing_description", "image_analysis"} dicts, one per
photo a patient can offer mid-conversation. Mirrors emr_store.py's shape/
conventions deliberately. Assumes `src` is already on sys.path.

`patient_facing_description` is what the patient themselves would say about
the photo if asked (goes into the user-agent's own context) -- only
`image_analysis` (the clinical finding) is held back for clinical.tools.
analyze_image to return once actually called, so the assistant never sees it
ahead of asking. The same content is also exported to one flat text file per
photo under data/media_findings/<mrn_no>/<filename>.txt (see
sampling/backfill_media_findings.py), a mirror kept for reading. What
analyze_image answers comes from the sandbox's PatientMedia table, which is
seeded from this JSON, the authored source of truth; every filename a segment
offers (`available_media`) must be held here under the same record number.
"""

import pathlib
from typing import Any, Dict, List
from data.corpus_files import read, write

DATA_PATH = pathlib.Path(__file__).parent / "media_findings.json"


def load_media_findings() -> Dict[str, List[Dict[str, Any]]]:
    if not DATA_PATH.exists():
        return {}
    return read(DATA_PATH)


def save_media_findings(data: Dict[str, List[Dict[str, Any]]]) -> None:
    write(DATA_PATH, data)
