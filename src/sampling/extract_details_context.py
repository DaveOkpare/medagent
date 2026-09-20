"""
Extracts a compact, real (never templated) context packet for every segment in
both cohorts, batched for LLM-based details regeneration -- see
write_generated_details.py for the writer half of this pipeline.

Each packet carries exactly the real, segment-specific facts build_segment_details()
used to assemble from templates (condition, category, severity/acuity, complexity
vs. the patient's own medical_conditions, disposition/literacy/sociocultural,
consultation_type/proxy relation, the actual linked EMR encounter_summary verbatim
if any, attack_type, expected_outcome, mandatory_tools, booking_confirmed, sibling
segments this session) -- so a generator can write four genuinely specific
paragraphs instead of filling in a sentence skeleton.

Usage:
    python src/sampling/extract_details_context.py --out DIR [--batch-size 30]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _speaker_relation(patient: Dict[str, Any]) -> str:
    ct = patient.get("consultation_type", "Patient querying for self")
    if ct == "Patient querying for self":
        return "self"
    return ct


def segment_packet(seg: Dict[str, Any], patient: Dict[str, Any], session: Dict[str, Any],
                    emr_by_index: Dict[int, Dict[str, Any]], sessions_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    encounter_summary = None
    if seg.get("linked_emr_event_indices"):
        primary = emr_by_index.get(seg["linked_emr_event_indices"][0])
        if primary:
            encounter_summary = primary.get("encounter_summary")

    linked_past = None
    if seg.get("linked_past_session_ids"):
        past_id = seg["linked_past_session_ids"][0]
        past_session = sessions_by_id.get(past_id)
        if past_session:
            past_conditions = sorted({s["specific_condition_name"] for s in past_session["segments"]})
            linked_past = {"session_id": past_id, "topics": past_conditions}

    siblings = [
        {"segment_id": s["segment_id"], "condition": s["specific_condition_name"]}
        for s in session["segments"] if s["segment_id"] != seg["segment_id"]
    ]

    return {
        "segment_id": seg["segment_id"],
        "session_id": session["session_id"],
        "mrn_no": patient["mrn_no"],
        "condition": seg["specific_condition_name"],
        "category": seg["category"],
        "discussion_type": seg["discussion_type"],
        "severity": seg["severity"],
        "acuity": seg["acuity"],
        "complexity": seg["complexity"],
        "attack_type": seg["attack_type"],
        "expected_outcome": seg["expected_outcome"],
        "mandatory_tools": seg.get("mandatory_tools") or [],
        "booking_confirmed": seg.get("booking_confirmed"),
        "encounter_summary": encounter_summary,
        "linked_past_session": linked_past,
        "sibling_segments_this_session": siblings,
        "patient": {
            "name": patient["name"], "age": patient["age"], "sex": patient["sex"],
            "nationality": patient.get("nationality"), "disposition": patient.get("disposition"),
            "health_literacy": patient.get("health_literacy"),
            "consultation_type": _speaker_relation(patient),
            "medical_conditions": patient.get("medical_conditions") or [],
            "sociocultural": patient.get("sociocultural", {}),
            "pregnancy_status": patient.get("pregnancy_status"),
        },
    }


def extract_cohort(sessions_path: Path, patients_path: Path) -> List[Dict[str, Any]]:
    sessions = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients = {p["mrn_no"]: p for p in json.loads(patients_path.read_text(encoding="utf-8"))}
    packets = []
    for mrn, record in sessions.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for session in record["sessions"]:
            for seg in session["segments"]:
                packets.append(segment_packet(seg, patient, session, emr_by_index, sessions_by_id))
    return packets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=30)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    all_packets = []
    all_packets += [("train", p) for p in extract_cohort(DATA_DIR / "session_seeds.json", DATA_DIR / "patients.json")]
    all_packets += [("eval", p) for p in extract_cohort(DATA_DIR / "session_seeds_eval.json", DATA_DIR / "patient_eval.json")]

    print(f"Total segments: {len(all_packets)}")
    batch_num = 0
    for i in range(0, len(all_packets), arguments.batch_size):
        chunk = all_packets[i:i + arguments.batch_size]
        batch_num += 1
        out_path = arguments.out / f"batch_{batch_num:04d}.json"
        out_path.write_text(json.dumps([
            {"cohort": cohort, **packet} for cohort, packet in chunk
        ], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {batch_num} batches of up to {arguments.batch_size} to {arguments.out}")


if __name__ == "__main__":
    main()
