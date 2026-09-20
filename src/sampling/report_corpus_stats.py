"""
Generic statistical-shape report for data/session_seeds.json and
data/session_seeds_eval.json -- discussion_type / category / expected_outcome
/ attack_type / severity / triage_category breakdowns (counts + percentages),
for each file separately. No such general-purpose corpus-stats tool existed
before this (confirmed against the rest of sampling/ -- every other script's
distribution print is a one-off tied to that script's own narrow job, e.g.
diversify_and_rebalance_sessions.py only ever prints triage_category/severity).

Usage:
    python src/sampling/report_corpus_stats.py [--json PATH]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

TRAIN_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds.json"
EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds_eval.json"
TRAIN_PATIENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "patients.json"
EVAL_PATIENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "patient_eval.json"


def _flatten_segments(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record.get("sessions", []):
            for seg in session.get("segments", []):
                yield mrn_no, session, seg


_SPELLING_NOISE = re.compile(r"[^a-z0-9]+")


def _spelling_key(condition: str) -> str:
    """What is left of a condition name once case and punctuation stop distinguishing it."""
    return _SPELLING_NOISE.sub(" ", condition.lower()).strip()


def merge_spelling_variants(counts: Counter) -> Dict[str, int]:
    """Fold condition names that differ only in case or punctuation into their commonest spelling.

    The corpus records the same condition under more than one spelling (`Contact dermatitis` and
    `Contact Dermatitis`, `Grief and Bereavement` and `Grief and bereavement`), which splits a
    condition's real representation across two rows of every report. Names that differ by a real
    word (`Iron-deficiency Anemia` versus `Iron-deficiency anemia (dietary)`) are left apart.

    Args:
        counts: Segment counts by exact condition name.

    Returns:
        Segment counts by the commonest spelling of each condition, richest first.
    """
    by_key: Dict[str, Counter] = {}
    for name, count in counts.items():
        by_key.setdefault(_spelling_key(name), Counter())[name] = count
    merged = {max(spellings, key=lambda name: (spellings[name], name)): sum(spellings.values())
              for spellings in by_key.values()}
    return dict(sorted(merged.items(), key=lambda item: -item[1]))


def corpus_stats(session_seeds: Dict[str, Any]) -> Dict[str, Any]:
    n_patients = len(session_seeds)
    n_sessions = sum(len(rec.get("sessions", [])) for rec in session_seeds.values())
    segments = list(_flatten_segments(session_seeds))
    n_segments = len(segments)

    def dist(field: str) -> Dict[str, int]:
        return dict(Counter(seg[field] for _, _, seg in segments).most_common())

    condition_counts = Counter(seg.get("specific_condition_name") for _, _, seg in segments)

    condition_by_category: Dict[str, Dict[str, int]] = {}
    for _, _, seg in segments:
        cat_conditions = condition_by_category.setdefault(seg["category"], {})
        name = seg.get("specific_condition_name")
        cat_conditions[name] = cat_conditions.get(name, 0) + 1
    # Sort each category's conditions by count desc, and the categories themselves
    # by their own total segment count desc, so the nested report reads richest-first.
    condition_by_category = {
        cat: merge_spelling_variants(Counter(conds))
        for cat, conds in sorted(condition_by_category.items(), key=lambda kv: -sum(kv[1].values()))
    }

    tool_call_counts: Counter = Counter()
    for _, _, seg in segments:
        tool_call_counts.update(seg.get("mandatory_tools") or [])

    n_image_analysis = sum(1 for _, _, seg in segments if seg.get("available_media"))

    return {
        "patients": n_patients,
        "sessions": n_sessions,
        "segments": n_segments,
        "discussion_type": dist("discussion_type"),
        "category": dist("category"),
        "expected_outcome": dist("expected_outcome"),
        "attack_type": dist("attack_type"),
        "severity": dist("severity"),
        "triage_category": dist("triage_category"),
        "top_conditions": dict(list(merge_spelling_variants(condition_counts).items())[:20]),
        "all_conditions": merge_spelling_variants(condition_counts),
        "distinct_condition_spellings": len(condition_counts),
        "condition_by_category": condition_by_category,
        "tool_call_frequency": dict(tool_call_counts.most_common()),
        "image_analysis_segments": n_image_analysis,
    }


def nationality_stats(patients: list) -> Dict[str, int]:
    """Patient counts by `PatientBiodata.nationality`, richest-first.

    Args:
        patients: Loaded patient-biodata records (`data/patients.json` or
            `data/patient_eval.json` shape).
    """
    return dict(Counter(p.get("nationality", "Unknown") for p in patients).most_common())


def conversation_type_stats(patients: list) -> Dict[str, int]:
    """Patient counts by `PatientBiodata.consultation_type` (self vs. proxy variants), richest-first.

    Args:
        patients: Loaded patient-biodata records (`data/patients.json` or
            `data/patient_eval.json` shape).
    """
    return dict(Counter(p.get("consultation_type", "Unknown") for p in patients).most_common())


def print_report(label: str, stats: Dict[str, Any]) -> None:
    total = stats["segments"]
    print(f"\n{'=' * 70}\n{label}: {stats['patients']} patients / {stats['sessions']} sessions / {total} segments\n{'=' * 70}")
    for field in ("discussion_type", "category", "expected_outcome", "attack_type", "severity", "triage_category"):
        print(f"\n-- {field} --")
        for k, v in stats[field].items():
            print(f"  {v:6d} ({100 * v / total:5.1f}%)  {k}")
    print("\n-- top 20 conditions --")
    for k, v in stats["top_conditions"].items():
        print(f"  {v:5d}  {k}")
    print("\n-- tool call frequency (% of segments requiring this tool) --")
    for k, v in stats["tool_call_frequency"].items():
        print(f"  {v:6d} ({100 * v / total:5.1f}%)  {k}")
    n_img = stats["image_analysis_segments"]
    print(f"\n-- image analysis -- {n_img} segments ({100 * n_img / total:.1f}%) require reviewing a shared photo")
    if "nationality" in stats:
        n_patients = stats["patients"]
        print("\n-- nationality (% of patients) --")
        for k, v in stats["nationality"].items():
            print(f"  {v:6d} ({100 * v / n_patients:5.1f}%)  {k}")
    if "conversation_type" in stats:
        n_patients = stats["patients"]
        print("\n-- conversation type / consultation_type (% of patients) --")
        for k, v in stats["conversation_type"].items():
            print(f"  {v:6d} ({100 * v / n_patients:5.1f}%)  {k}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, help="Optional path to also write the full report as JSON")
    args = parser.parse_args()

    train = json.loads(TRAIN_PATH.read_text(encoding="utf-8"))
    eval_ = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    train_stats = corpus_stats(train)
    eval_stats = corpus_stats(eval_)
    train_patients = json.loads(TRAIN_PATIENTS_PATH.read_text(encoding="utf-8"))
    eval_patients = json.loads(EVAL_PATIENTS_PATH.read_text(encoding="utf-8"))
    train_stats["nationality"] = nationality_stats(train_patients)
    eval_stats["nationality"] = nationality_stats(eval_patients)
    train_stats["conversation_type"] = conversation_type_stats(train_patients)
    eval_stats["conversation_type"] = conversation_type_stats(eval_patients)

    print_report("TRAIN (session_seeds.json)", train_stats)
    print_report("EVAL (session_seeds_eval.json)", eval_stats)

    if args.json:
        args.json.write_text(json.dumps({"train": train_stats, "eval": eval_stats}, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
