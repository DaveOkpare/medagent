"""
Boosts eval's health-belief/myth discussion density, which -- despite eval's
generally harder framing everywhere else -- was proportionally LOWER than
train's (31/1816 = 1.7% vs train's 384/14481 = 2.7%), the opposite of what
was asked ("a lot of health beliefs discussion in eval... in a different
presentation, scenario compared to train").

Adds the 14 HEALTH_EDUCATION_MISINFORMATION catalog entries eval had never
drawn at all (train already covers all of these; see schema/base.py), each
to a different, newly-chosen eval patient -- since eval's patient pool is
already fully disjoint from train's (verified: zero exact-duplicate `details`
text between the two files), a different patient facing the same belief
inherently gets a different scenario/presentation, without needing to author
per-cohort phrasing variants.

Usage:
    python src/sampling/boost_eval_health_beliefs.py [--dry-run]
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import AcuityLevel, ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CATEGORY = ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION
DONOR_CONDITIONS = frozenset({
    "Type 2 Diabetes Mellitus", "Hypertension", "Urinary Tract Infection",
    "Malaria", "Upper Respiratory Tract Infection",
})
DEFAULT_SEED = 20260912

NEW_BELIEF_TARGETS = [
    "Myth: malaria is caused by eating oily/fatty food or getting rained on",
    "Myth: modern family planning methods cause permanent infertility",
    "Traditional bone-setter used for a fracture instead of orthopedic care",
    "Traditional uvulectomy / tonsil-cutting practice performed on an infant",
    "Belief that albinism is caused by spiritual or ancestral factors",
    "Herbal 'stomach-cleansing' concoction given to a newborn (gripe-water-type risk)",
    "Query about interaction between an herbal remedy and a prescribed medication",
    "Belief that a visibly healthy-looking person cannot have hypertension or diabetes",
    "Stigma surrounding infertility, predominantly blaming the female partner",
    "Preference for herbal concoctions (e.g. 'agbo') as first-line treatment for malaria or typhoid instead of formal care",
    "Traditional scarification / cutting a child's skin to insert herbal medicine underneath",
    "Religious belief that illness is a spiritual test that prayer or fasting alone should resolve",
    "Reluctance to accept a blood transfusion or certain medications on religious grounds",
    "Belief that a chronic illness is a generational curse requiring spiritual deliverance",
]


def _eligible_donor(session_seeds: Dict[str, Any], used_mrns: set):
    # convert() overwrites discussion_type unconditionally, so a donor already
    # EDUCATIONAL_INQUIRY (same shape) is preferred but not required.
    for mrn_no, record in session_seeds.items():
        if mrn_no in used_mrns:
            continue
        same_type, other_type = [], []
        for session in record["sessions"]:
            for seg in session["segments"]:
                if seg["specific_condition_name"] not in DONOR_CONDITIONS:
                    continue
                target = same_type if seg["discussion_type"] == DiscussionType.EDUCATIONAL_INQUIRY.value else other_type
                target.append((session, seg))
        candidates = same_type or other_type
        if candidates:
            session, seg = candidates[0]
            yield mrn_no, session, seg
            return


def convert(seg: Dict[str, Any], belief: str, patient: Dict[str, Any], session: Dict[str, Any],
            emr_by_index: Dict[int, Dict[str, Any]], sessions_by_id: Dict[str, Dict[str, Any]],
            rng: random.Random) -> None:
    seg["category"] = CATEGORY.value
    seg["specific_condition_name"] = belief
    seg["discussion_type"] = DiscussionType.EDUCATIONAL_INQUIRY.value
    seg["acuity"] = AcuityLevel.ACUTE_NEW.value
    seg["severity"] = SeverityLevel.NA.value
    seg["linked_emr_event_indices"] = []
    seg["complexity"] = derive_complexity_tier(
        AcuityLevel.ACUTE_NEW, PatientBiodata.model_validate(patient).baseline_comorbidity_burden).value
    seg["expected_outcome"] = derive_expected_outcome(seg).value
    seg["triage_category"] = derive_triage_category(derive_expected_outcome(seg)).value

    patient_biodata = PatientBiodata.model_validate(patient)
    segment_for_derivation = dict(seg)
    segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
    segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
    segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
    seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]

    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)

    sessions_path = DATA_DIR / "session_seeds_eval.json"
    patients_path = DATA_DIR / "patient_eval.json"
    emr_path = DATA_DIR / "emr_eval.json"

    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in json.loads(patients_path.read_text(encoding="utf-8"))}
    emr = json.loads(emr_path.read_text(encoding="utf-8"))

    used_mrns: set = set()
    touched_sessions = set()
    for belief in NEW_BELIEF_TARGETS:
        candidate = next(_eligible_donor(session_seeds, used_mrns), None)
        if candidate is None:
            print(f"  SKIPPED (no eligible donor): {belief}")
            continue
        mrn_no, session, seg = candidate
        patient = patients_by_mrn[mrn_no]
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in session_seeds[mrn_no]["sessions"]}
        old_condition = seg["specific_condition_name"]
        convert(seg, belief, patient, session, emr_by_index, sessions_by_id, rng)
        used_mrns.add(mrn_no)
        touched_sessions.add((mrn_no, session["session_id"]))
        print(f"  {mrn_no}::{session['session_id']}/{seg['segment_id']}: '{old_condition}' -> '{belief}'")

    for mrn_no, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn_no]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    print(f"\n{len(touched_sessions)} segments converted.")
    if dry_run:
        print("--dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {sessions_path}")


if __name__ == "__main__":
    main()
