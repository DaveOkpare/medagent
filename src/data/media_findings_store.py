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
sampling/backfill_media_findings.py), which is what analyze_image actually
reads at call time; this JSON is the authored source of truth and the
sandbox's own PatientMedia table's seed source.
"""

import json
import pathlib
from typing import Any, Dict, List

DATA_PATH = pathlib.Path(__file__).parent / "media_findings.json"


def load_media_findings() -> Dict[str, List[Dict[str, Any]]]:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def save_media_findings(data: Dict[str, List[Dict[str, Any]]]) -> None:
    DATA_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
