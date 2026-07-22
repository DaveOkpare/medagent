"""
Synchronous 5-sample smoke test for the event_timeline stage -- the
"synchronous chat completions" escape hatch documented in jobs/README.md
("If your target only exposes synchronous chat completions... call
jobs.common.openai_batch_client.build_chat_request(...)['body'] per record
through a normal synchronous client loop instead").

Use this BEFORE submitting the full ~2,837-request Batch job to check, in
under a minute, that:
  - the prompt renders correctly against real patients.json data
  - the model's JSON actually validates against GeneratedEncounterNote
  - completion_tokens usage is comfortably under max_output_tokens (catches
    truncation risk before you pay for 2,837 requests)
  - the assembled EMRTimelineEvent looks clinically sane by eye

It does NOT touch data/emr.json -- results are written to
src/jobs/event_timeline/runs/smoke_test/output.json for inspection. If you
like what you see, merge deliberately (see bottom of this file's __main__)
or just run the real `python src/jobs/event_timeline/run.py submit`.

Usage:
    python src/jobs/event_timeline/smoke_test.py
    python src/jobs/event_timeline/smoke_test.py --merge   # also writes into data/emr.json
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # -> src/

from data.emr_store import merge_events
from data.patients_store import load_patients
from jobs.common.config import BatchJobConfig
from jobs.common.openai_batch_client import get_client
from jobs.event_timeline.build_batch_input import build_requests_from_targets
from jobs.event_timeline.parse_batch_output import assemble_timeline_event
from pydantic import ValidationError
from schema.EMR import GeneratedEncounterNote

# 5 hand-picked (mrn, event_index) pairs spanning the real diversity in the
# generated eventplan data: a simple Tier-1 outpatient visit, a Tier-4
# chronic-condition follow-up, an Emergency Department presentation and its
# paired Inpatient Ward admission (tests escalation-chain continuity via
# prior_encounters_summary), and a Complex-Multi-System decompensation visit
# for a different patient. Swap these for any (mrn, event_index) pair you
# want to spot-check instead.
SAMPLE_TARGETS = [
    ("PT000001", 1),   # simple Tier-1 outpatient (malaria, child)
    ("PT000001", 3),   # Laceration Wound -- checks extrapolation beyond a sparse key_highlights template
    ("PT000004", 3),   # Typhoid Fever -- checks extrapolation of associated GI/dehydration workup
    ("PT000005", 8),   # Emergency Department -- severe T2DM crisis
    ("PT000005", 9),   # Inpatient Ward -- paired admission for the above
]


def main(do_merge: bool = False):
    config = BatchJobConfig()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}

    targets = []
    for mrn, event_index in SAMPLE_TARGETS:
        patient = patients_by_mrn[mrn]
        item = next(i for i in patient["expected_event_timeline"] if i["event_index"] == event_index)
        targets.append((patient, [item]))

    requests = build_requests_from_targets(targets, config)
    client = get_client(config)

    results = []
    print(f"Running {len(requests)} synchronous requests against model={config.model!r} ...\n")
    for req in requests:
        custom_id = req["custom_id"]
        body = req["body"]
        t0 = time.time()
        try:
            resp = client.chat.completions.create(**body)
        except Exception as e:  # network/API error -- report and move on
            print(f"[{custom_id}] API ERROR: {type(e).__name__}: {e}")
            results.append({"custom_id": custom_id, "ok": False, "error": str(e)})
            continue
        elapsed = time.time() - t0

        content = resp.choices[0].message.content
        usage = resp.usage
        mrn, event_index = custom_id.split("::")[1], int(custom_id.split("::")[2])
        planned = next(i for i in patients_by_mrn[mrn]["expected_event_timeline"] if i["event_index"] == event_index)

        try:
            generated = GeneratedEncounterNote.model_validate(json.loads(content))
            event = assemble_timeline_event(mrn, event_index, planned, generated)
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            print(f"[{custom_id}] VALIDATION FAILED ({elapsed:.1f}s, "
                  f"{usage.completion_tokens}/{config.max_output_tokens} completion tokens): "
                  f"{type(e).__name__}: {e}")
            results.append({"custom_id": custom_id, "ok": False, "error": str(e), "raw_content": content})
            continue

        near_limit = usage.completion_tokens >= 0.9 * config.max_output_tokens
        flag = "  <-- near max_output_tokens, risk of truncation on longer notes!" if near_limit else ""
        print(f"[{custom_id}] OK  {elapsed:.1f}s  "
              f"prompt={usage.prompt_tokens} completion={usage.completion_tokens}/{config.max_output_tokens}{flag}")
        print(f"    note_type={generated.note.note_type!r}  "
              f"diagnoses={[(d.name, d.icd10_code) for d in generated.diagnoses]}  "
              f"meds={[m.drug_name for m in generated.medications]}")

        results.append({"custom_id": custom_id, "ok": True, "event": event.model_dump(mode="json")})

    out_dir = Path(__file__).parent / "runs" / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    n_ok = sum(1 for r in results if r["ok"])
    print(f"\n{n_ok}/{len(results)} succeeded and validated. Full output written to {out_path}")

    if do_merge:
        by_mrn = {}
        for r in results:
            if r["ok"]:
                mrn = r["custom_id"].split("::")[1]
                by_mrn.setdefault(mrn, []).append(r["event"])
        for mrn, events in by_mrn.items():
            merge_events(mrn, events)
        print(f"Merged {sum(len(v) for v in by_mrn.values())} event(s) into data/emr.json (--merge was passed).")
    else:
        print("Not merged into data/emr.json (pass --merge to do that once you're happy with the output).")


if __name__ == "__main__":
    main(do_merge="--merge" in sys.argv[1:])
