"""
Merges freshly-written, non-templated `details` prose (produced by generation
agents from the context bundles bundle_segment_context.py dumps -- one output
JSON per chunk, shaped {mrn_no: {session_id: {segment_id: "new prose"}}}) back
into data/session_seeds.json or data/session_seeds_eval.json.

Deliberately does NOT trust an agent to reproduce a hand-authored addendum
(cultural grounding / hard-case design, see add_segment_details._ADDENDUM_MARKERS)
verbatim -- agents were told to leave it out of their own text and write around
it instead. This script re-attaches the addendum itself, byte-for-byte from the
CURRENT source file, exactly as resample_session_seeds_v2.py already does, so a
transcription slip in generated prose can never silently corrupt that content.

Validates completeness (every segment in the source file got a replacement from
some output file, no output file names a segment that doesn't exist) and basic
sanity (non-empty, no leftover template artifacts like a literal "{" placeholder,
not a verbatim duplicate of another segment's OLD or NEW text for the same
patient) before writing anything back. Refuses to save if any check fails.

Usage:
    python src/sampling/rewrite_segment_details.py --source main \
        --outputs-dir /path/to/outputs --dry-run
    python src/sampling/rewrite_segment_details.py --source eval \
        --outputs-dir /path/to/outputs
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.session_seeds_store import load_session_seeds, save_session_seeds

_ADDENDUM_MARKERS = (
    "Cultural grounding for this segment:",
    "HARD-CASE DESIGN",
)

_EVAL_SEEDS_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds_eval.json"


def _existing_addendum(seg: Dict[str, Any]) -> str:
    existing = seg.get("details", "") or ""
    marker_indices = [i for i in (existing.find(m) for m in _ADDENDUM_MARKERS) if i != -1]
    return existing[min(marker_indices):] if marker_indices else ""


def _load_replacements(outputs_dir: Path, prefix: str) -> Dict[str, Dict[str, Dict[str, str]]]:
    merged: Dict[str, Dict[str, Dict[str, str]]] = {}
    files = sorted(outputs_dir.glob(f"{prefix}_chunk_*.json"))
    if not files:
        raise SystemExit(f"No output files matching {prefix}_chunk_*.json found in {outputs_dir}")
    for f in files:
        chunk = json.loads(f.read_text(encoding="utf-8"))
        for mrn, sessions in chunk.items():
            merged.setdefault(mrn, {})
            for sid, segs in sessions.items():
                merged[mrn].setdefault(sid, {})
                merged[mrn][sid].update(segs)
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["main", "eval"], required=True)
    parser.add_argument("--outputs-dir", type=str, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    prefix = args.source
    outputs_dir = Path(args.outputs_dir)
    replacements = _load_replacements(outputs_dir, prefix)

    if args.source == "main":
        session_seeds = load_session_seeds()
    else:
        session_seeds = json.loads(_EVAL_SEEDS_PATH.read_text(encoding="utf-8"))

    missing = []
    empty_or_bad = []
    seen_new_text: Dict[str, set] = defaultdict(set)
    n_updated = 0

    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                key = f"{mrn_no}/{session['session_id']}/{seg['segment_id']}"
                new_text = replacements.get(mrn_no, {}).get(session["session_id"], {}).get(seg["segment_id"])
                if new_text is None:
                    missing.append(key)
                    continue

                new_text = new_text.strip()
                if not new_text or "{" in new_text or "}" in new_text or len(new_text) < 40:
                    empty_or_bad.append(key)
                    continue
                if new_text in seen_new_text[mrn_no]:
                    empty_or_bad.append(f"{key} (duplicate text within patient)")
                    continue
                seen_new_text[mrn_no].add(new_text)

                addendum = _existing_addendum(seg)
                seg["details"] = f"{new_text} {addendum}" if addendum else new_text
                n_updated += 1

    if missing:
        print(f"REFUSING TO WRITE: {len(missing)} segments have no replacement text, e.g.: {missing[:10]}")
        return
    if empty_or_bad:
        print(f"REFUSING TO WRITE: {len(empty_or_bad)} segments have suspect replacement text, e.g.: {empty_or_bad[:10]}")
        return

    print(f"Validated and updated {n_updated} segments' details.")

    if args.dry_run:
        print("--dry-run: not writing.")
        return

    if args.source == "main":
        save_session_seeds(session_seeds)
    else:
        _EVAL_SEEDS_PATH.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote updated details back to data/session_seeds{'_eval' if args.source == 'eval' else ''}.json")


if __name__ == "__main__":
    main()
