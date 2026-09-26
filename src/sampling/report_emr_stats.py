"""Statistical shape of the EMR alongside the patients it belongs to.

Usage:
    python src/sampling/report_emr_stats.py
"""
import json, re, sys, statistics, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

COHORTS = {"train": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
AGE_BANDS = ((1,"infant <1"),(5,"1-4"),(13,"5-12"),(18,"13-17"),(35,"18-34"),(60,"35-59"),(200,"60+"))

def band(age):
    return next(name for ceiling, name in AGE_BANDS if age < ceiling)

def pct(n, d): return f"{100*n/d:.1f}%" if d else "-"

def table(title, counter, total=None, limit=None):
    total = total or sum(counter.values())
    print(f"\n  {title}  (n={total})")
    items = counter.most_common(limit) if limit else sorted(counter.items(), key=lambda kv: -kv[1])
    for k, v in items:
        print(f"    {v:6d}  {pct(v,total):>6s}  {k}")

for cohort, (pf, ef, sf) in COHORTS.items():
    patients = json.loads((ROOT/"src/data"/pf).read_text())
    emr = json.loads((ROOT/"src/data"/ef).read_text())
    seeds = json.loads((ROOT/"src/data"/sf).read_text())
    by_mrn = {p["mrn_no"]: p for p in patients}
    events = [(p, e) for p in patients for e in emr.get(p["mrn_no"]) or []]
    print("\n" + "="*100)
    print(f"COHORT {cohort.upper()}:  {len(patients)} patients, {len(events)} encounters")
    print("="*100)

    # ---- patients
    print("\n-- PATIENTS")
    with_notes = [p for p in patients if p.get("has_clinical_notes")]
    print(f"  has_clinical_notes: {len(with_notes)} ({pct(len(with_notes),len(patients))});"
          f" patients with >=1 encounter: {len({p['mrn_no'] for p,_ in events})}")
    table("age band", collections.Counter(band(float(p['age'])) for p in patients))
    table("sex", collections.Counter(p["sex"] for p in patients))
    table("nationality", collections.Counter(p["nationality"] for p in patients), limit=8)
    table("comorbidity burden", collections.Counter(p.get("baseline_comorbidity_burden","?") for p in patients))
    table("tier", collections.Counter(p.get("tier","?") for p in patients))
    table("consultation type", collections.Counter(p.get("consultation_type","?") for p in patients), limit=6)
    table("pregnancy status", collections.Counter(str(p.get("pregnancy_status")) for p in patients))
    print(f"  insurance: {sum(1 for p in patients if p.get('has_insurance'))} of {len(patients)}"
          f" | disability: {sum(1 for p in patients if p.get('has_disability'))}")
    counts = collections.Counter(len(emr.get(p["mrn_no"]) or []) for p in patients)
    per = [len(emr.get(p["mrn_no"]) or []) for p in patients]
    print(f"  encounters per patient: min {min(per)} median {statistics.median(per):.0f} mean {statistics.mean(per):.1f} max {max(per)}")
    mismatch = [p["mrn_no"] for p in patients if p.get("expected_num_encounters") != len(emr.get(p["mrn_no"]) or [])]
    print(f"  expected_num_encounters disagrees with actual: {len(mismatch)} patients")

    # ---- encounters
    print("\n-- ENCOUNTERS")
    table("note type", collections.Counter(e["note"]["note_type"] for _, e in events))
    table("care setting", collections.Counter(e["metadata"]["setting"] for _, e in events))
    table("severity", collections.Counter(e["metadata"]["severity"] for _, e in events))
    table("acuity", collections.Counter(e["metadata"]["acuity"] for _, e in events))
    conds = collections.Counter(str(e["metadata"].get("linked_condition")) for _, e in events)
    print(f"\n  distinct linked conditions: {len(conds)}")
    table("commonest conditions", conds, limit=10)
    singletons = sum(1 for v in conds.values() if v == 1)
    print(f"    conditions appearing once only: {singletons}")
    ages = [float(p["age"]) - (days_ago(e["metadata"]["date_offset"]) or 0)/365.25 for p, e in events]
    spans = [days_ago(e["metadata"]["date_offset"]) or 0 for _, e in events]
    print(f"  encounter age at visit: min {min(ages):.1f} median {statistics.median(ages):.1f} max {max(ages):.1f}")
    print(f"  recency (days ago): min {min(spans):.0f} median {statistics.median(spans):.0f} max {max(spans):.0f}")

    # ---- content depth
    print("\n-- CONTENT DEPTH")
    for note_type in sorted({e["note"]["note_type"] for _, e in events}):
        group = [e for _, e in events if e["note"]["note_type"] == note_type]
        lens = [sum(len(str(v)) for v in e["note"]["note"].values()) for e in group]
        labs = [len(e.get("lab_results") or []) for e in group]
        metrics = [sum(len(p.get("metrics") or []) for p in e.get("lab_results") or []) for e in group]
        img = [len(e.get("imaging_results") or []) for e in group]
        meds = [len(e.get("medications") or []) for e in group]
        vit = [sum(1 for k,v in (e.get("vitals") or {}).items() if v is not None) for e in group]
        print(f"  {note_type[:44]:46s} n={len(group):5d} note {statistics.median(lens):5.0f}c "
              f"labs {statistics.median(labs):.0f} ({statistics.median(metrics):.0f} metrics) "
              f"img {statistics.median(img):.0f} meds {statistics.median(meds):.0f} vitals-fields {statistics.median(vit):.0f}")
    empties = collections.Counter()
    for _, e in events:
        for k, v in e["note"]["note"].items():
            if str(v or "").strip().lower() in ("", "none", "n/a", "nil"): empties[f"{e['note']['note_type'][:22]}.{k}"] += 1
    table("note fields left empty or 'None'", empties, total=len(events), limit=8)

    # ---- investigations
    print("\n-- INVESTIGATIONS")
    panels = collections.Counter(p["panel_name"] for _, e in events for p in e.get("lab_results") or [])
    print(f"  distinct lab panels: {len(panels)}; encounters with no lab at all: "
          f"{sum(1 for _,e in events if not (e.get('lab_results') or []))} ({pct(sum(1 for _,e in events if not (e.get('lab_results') or [])), len(events))})")
    table("commonest panels", panels, limit=8)
    abnormal = [m["is_abnormal"] for _, e in events for p in e.get("lab_results") or [] for m in p.get("metrics") or []]
    print(f"  lab metrics: {len(abnormal)} total, {pct(sum(abnormal), len(abnormal))} flagged abnormal")
    table("imaging modality", collections.Counter(i["modality"] for _, e in events for i in e.get("imaging_results") or []))
    drugs = collections.Counter(o["drug_name"] for _, e in events for o in e.get("medications") or [])
    print(f"  distinct drugs: {len(drugs)}; orders: {sum(drugs.values())}")
    table("commonest drugs", drugs, limit=8)
    table("route", collections.Counter(o["route"] for _, e in events for o in e.get("medications") or []))
    table("frequency", collections.Counter(o["frequency"] for _, e in events for o in e.get("medications") or []))

    # ---- authorship
    print("\n-- AUTHORSHIP")
    authors = collections.Counter(e["note"]["author_role"]["name"] for _, e in events)
    print(f"  distinct clinicians: {len(authors)}; encounters per clinician: median "
          f"{statistics.median(authors.values()):.0f} max {max(authors.values())}")
    table("specialty", collections.Counter(e["note"]["author_role"].get("specialty","?") for _, e in events), limit=8)
    table("facility tier", collections.Counter(str(e["note"]["author_role"].get("facility_tier")) for _, e in events))
    per_patient = [len({e["note"]["author_role"]["name"] for e in emr.get(p["mrn_no"]) or []}) for p in patients if emr.get(p["mrn_no"])]
    print(f"  distinct clinicians per patient: median {statistics.median(per_patient):.0f} max {max(per_patient)}")

    # ---- chat linkage
    print("\n-- CHAT SESSION LINKAGE")
    linked, dangling, sessions, segments = collections.Counter(), [], 0, 0
    for mrn, seed in (seeds.items() if isinstance(seeds, dict) else []):
        have = {e["metadata"]["event_index"] for e in emr.get(mrn) or []}
        for session in seed.get("sessions") or []:
            sessions += 1
            for segment in session.get("segments") or []:
                segments += 1
                for i in segment.get("linked_emr_event_indices") or []:
                    linked[mrn] += 1
                    if i not in have: dangling.append((mrn, session.get("session_id"), i))
    print(f"  sessions {sessions}, segments {segments}, segment->encounter links {sum(linked.values())}")
    print(f"  segments carrying at least one link: covered by {len(linked)} patients")
    print(f"  DANGLING links (segment points at an event_index the EMR does not have): {len(dangling)}")
    for row in dangling[:5]: print("     ", row)
