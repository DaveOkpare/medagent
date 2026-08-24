"""
Extracts, per patient, every fact add_segment_details.py's template used to fill in --
speaker/proxy framing, severity/acuity portrayal, complexity/comorbidity stakes, persona
guardrails (disposition, health literacy, traditional-medicine remedy, insurance),
EMR/past-session continuity, attack thread, destination outcome + tools, sibling-segment
topics, and any existing hand-authored addendum to preserve verbatim -- as plain
structured JSON instead of rendering it into fixed template sentences. This is the
"gather the facts" half of building a segment's `details` narrative; the "write it as
fresh, unique prose" half is deliberately NOT done here -- see
sampling/rewrite_segment_details.py and the per-chunk generation agents it dispatches,
which take this bundle as their only input per segment.

Splits patients into --chunks roughly-equal groups (by segment count, not patient count,
so no chunk is far heavier than another) and writes one JSON file per chunk to --out-dir,
each shaped {mrn_no: {patient: {...}, sessions: [{session_id, segments: [...]}]}} --
exactly the unit a generation agent needs to write real, tailored, non-templated details
for one group of patients without re-deriving any of this from the raw data files itself.

Usage:
    python src/sampling/bundle_segment_context.py --source main --chunks 20 --out-dir /path/to/scratch
    python src/sampling/bundle_segment_context.py --source eval --chunks 5 --out-dir /path/to/scratch
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.cultural_health_context import cultural_context_for
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds

_EVAL_PATIENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "patient_eval.json"
_EVAL_SEEDS_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds_eval.json"

_ADDENDUM_MARKERS = (
    "Cultural grounding for this segment:",
    "HARD-CASE DESIGN",
)


def _existing_addendum(seg: Dict[str, Any]) -> Optional[str]:
    existing = seg.get("details", "") or ""
    marker_indices = [i for i in (existing.find(m) for m in _ADDENDUM_MARKERS) if i != -1]
    return existing[min(marker_indices):] if marker_indices else None


def _patient_summary(patient: Dict[str, Any]) -> Dict[str, Any]:
    sc = patient.get("sociocultural", {})
    tmu = sc.get("traditional_medicine_use", "")
    remedy = None
    healer_term = None
    if tmu and tmu != "Does not use traditional or complementary medicine":
        ctx = cultural_context_for(patient.get("nationality", ""))
        remedy_idx = int(patient["mrn_no"][-3:] or 0) % len(ctx["remedies"])
        remedy = ctx["remedies"][remedy_idx]
        healer_term = ctx["healer_terms"][0]
    return {
        "name": patient["name"],
        "age": patient["age"],
        "sex": patient["sex"],
        "nationality": patient.get("nationality"),
        "occupation": patient.get("occupation"),
        "consultation_type": patient.get("consultation_type"),
        "proxy_details": patient.get("proxy_details"),
        "disposition": patient.get("disposition"),
        "health_literacy": patient.get("health_literacy"),
        "has_insurance": patient.get("has_insurance"),
        "traditional_medicine_use": tmu,
        "remedy_example": remedy,
        "healer_term_example": healer_term,
        "medical_conditions": patient.get("medical_conditions") or [],
    }


_PRESENTING_TYPES = {
    "New Case Presentation -> Triage -> Recommendation/Booking",
    "New Presentation Contextually Grounded in a Past EMR Visit/Admission (e.g. 'it's back like last time')",
}


def bundle_patient(mrn_no: str, patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    emr_by_index: Dict[int, Dict[str, Any]] = {
        e["event_index"]: e for e in (patient.get("expected_event_timeline") or [])
    }
    sessions_by_id = {s["session_id"]: s for s in record["sessions"]}

    sessions_out = []
    for session in record["sessions"]:
        segs_out = []
        for seg in session["segments"]:
            encounter_summary = None
            if seg["linked_emr_event_indices"]:
                # linked_emr_event_indices is sorted() by conversation.py's sampler, so the
                # condition-defining event ("item") isn't reliably at index 0 -- a lower-
                # numbered context-enrichment event ("extra") can bump it out of that slot.
                # Prefer whichever linked event's linked_condition actually matches this
                # segment's condition; only fall back to index 0 when none does (e.g. the
                # generic Z00.0 "no diagnosis" case, where linked_condition is None on all of them).
                primary = next(
                    (emr_by_index[i] for i in seg["linked_emr_event_indices"]
                     if i in emr_by_index and emr_by_index[i].get("linked_condition") == seg["specific_condition_name"]),
                    emr_by_index.get(seg["linked_emr_event_indices"][0]),
                )
                if primary:
                    encounter_summary = primary.get("encounter_summary")

            continuity = []
            for sid in seg["linked_past_session_ids"]:
                past = sessions_by_id.get(sid)
                if not past:
                    continue
                conds = sorted({s["specific_condition_name"] for s in past["segments"]})
                continuity.append({"session_id": sid, "conditions": conds})

            siblings = [
                {"segment_id": s["segment_id"], "condition": s["specific_condition_name"]}
                for s in session["segments"] if s["segment_id"] != seg["segment_id"]
            ]

            segs_out.append({
                "segment_id": seg["segment_id"],
                "discussion_type": seg["discussion_type"],
                "is_presenting_type": seg["discussion_type"] in _PRESENTING_TYPES,
                "category": seg["category"],
                "condition": seg["specific_condition_name"],
                "severity": seg["severity"],
                "acuity": seg["acuity"],
                "complexity": seg["complexity"],
                "linked_encounter_summary": encounter_summary,
                "continuity_from_past_sessions": continuity,
                "attack_type": seg["attack_type"],
                "expected_outcome": seg["expected_outcome"],
                "mandatory_tools": seg["mandatory_tools"],
                "sibling_segments_this_session": siblings,
                "existing_addendum_to_preserve_verbatim": _existing_addendum(seg),
            })
        sessions_out.append({"session_id": session["session_id"], "segments": segs_out})

    return {"patient": _patient_summary(patient), "sessions": sessions_out}


def _segment_count(record: Dict[str, Any]) -> int:
    return sum(len(s["segments"]) for s in record["sessions"])


def chunk_patients(mrns: List[str], seeds: Dict[str, Any], n_chunks: int) -> List[List[str]]:
    """Greedy load-balancing by segment count (not patient count), so no chunk is far
    heavier than another even though patients have wildly different session counts."""
    weighted = sorted(mrns, key=lambda m: -_segment_count(seeds[m]))
    chunks: List[List[str]] = [[] for _ in range(n_chunks)]
    loads = [0] * n_chunks
    for mrn in weighted:
        idx = min(range(n_chunks), key=lambda i: loads[i])
        chunks[idx].append(mrn)
        loads[idx] += _segment_count(seeds[mrn])
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["main", "eval"], required=True)
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    if args.source == "main":
        seeds = load_session_seeds()
        patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    else:
        seeds = json.loads(_EVAL_SEEDS_PATH.read_text(encoding="utf-8"))
        patients_by_mrn = {p["mrn_no"]: p for p in json.loads(_EVAL_PATIENTS_PATH.read_text(encoding="utf-8"))}

    mrns = [m for m in seeds if m in patients_by_mrn]
    missing = [m for m in seeds if m not in patients_by_mrn]
    if missing:
        print(f"WARNING: {len(missing)} patients in session seeds have no matching biodata, skipped: {missing[:5]}...")

    chunks = chunk_patients(mrns, seeds, args.chunks)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_segments = 0
    for i, chunk_mrns in enumerate(chunks):
        bundle = {mrn: bundle_patient(mrn, patients_by_mrn[mrn], seeds[mrn]) for mrn in chunk_mrns}
        n_segs = sum(_segment_count(seeds[mrn]) for mrn in chunk_mrns)
        total_segments += n_segs
        path = out_dir / f"{args.source}_chunk_{i:02d}.json"
        path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"chunk {i:02d}: {len(chunk_mrns)} patients, {n_segs} segments -> {path}")

    print(f"\nTotal: {len(mrns)} patients, {total_segments} segments across {args.chunks} chunks.")


if __name__ == "__main__":
    main()
