"""Flatten the generated cohort JSON into per-patient node/edge graphs for review.

Reads patients / EMR / session-seed files from src/data and writes, per cohort:

    viz/data/<cohort>/index.json      one row per patient (counts + issue tally)
    viz/data/<cohort>/<mrn>.json      nodes, edges and coherence issues

Node types: patient, condition, event (planned timeline), encounter (EMR),
session, segment. Edges carry the cross-file references, so anything that
points at a missing or out-of-order target shows up as a flagged edge.

Usage:  python viz/build_graph.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "src" / "data"
OUT = Path(__file__).resolve().parent / "data"

COHORTS = {
    "main": {
        "patients": "patients.json",
        "emr": "emr.json",
        "seeds": "session_seeds.json",
    },
    "eval": {
        # the eval bio file has been called both names; take whichever exists
        "patients": ["patient_eval.json", "patientbiodata_eval.json"],
        "emr": "emr_eval.json",
        "seeds": "session_seeds_eval.json",
    },
}

# how far a planned event and its realised encounter may drift before we care
DATE_DRIFT_TOLERANCE_DAYS = 45

UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}

_OFFSET_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(day|week|month|year)s?\s*$", re.I)


def parse_offset(raw) -> float | None:
    """'-8 years' -> -2922.0 days. Returns None when unparseable."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in {"0", "now", "today", "current", "present"}:
        return 0.0
    m = _OFFSET_RE.match(text)
    if not m:
        return None
    return round(float(m.group(1)) * UNIT_DAYS[m.group(2)], 2)


def regressions(times: list[float], slack: float = 3.0) -> bool:
    """True when the sequence steps backwards by more than `slack` days.

    The slack absorbs equivalent spellings — '-2 years' and '-24 months' differ
    by hours once converted, and that is not a coherence problem.
    """
    return any(a - b > slack for a, b in zip(times, times[1:]))


def norm(value) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


class Graph:
    def __init__(self) -> None:
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.issues: list[dict] = []
        self._ids: set[str] = set()

    def node(self, nid: str, ntype: str, label: str, t=None, **meta) -> str:
        if nid not in self._ids:
            self._ids.add(nid)
            self.nodes.append({"id": nid, "type": ntype, "label": label, "t": t, "meta": meta})
        return nid

    def edge(self, src: str, dst: str, kind: str, **extra) -> None:
        self.edges.append({"s": src, "t": dst, "kind": kind, **extra})

    def issue(self, code: str, sev: str, msg: str, nodes: list[str]) -> None:
        self.issues.append({"code": code, "sev": sev, "msg": msg, "nodes": nodes})


def build_patient(p: dict, encounters: list[dict], seed: dict) -> dict:
    mrn = p["mrn_no"]
    g = Graph()

    pid = g.node(
        mrn,
        "patient",
        p.get("name") or mrn,
        t=0.0,
        age=p.get("age"),
        sex=p.get("sex"),
        tier=p.get("tier"),
        nationality=p.get("nationality"),
        language=p.get("language"),
        occupation=p.get("occupation"),
        consultation_type=p.get("consultation_type"),
        health_literacy=p.get("health_literacy"),
        disposition=p.get("disposition"),
        burden=p.get("baseline_comorbidity_burden"),
        has_clinical_notes=p.get("has_clinical_notes"),
        has_disability=p.get("has_disability"),
        has_insurance=p.get("has_insurance"),
        weight_kg=p.get("weight_kg"),
        height_cm=p.get("height_cm"),
        expected_num_encounters=p.get("expected_num_encounters"),
        sociocultural=p.get("sociocultural"),
    )

    # ---- conditions -------------------------------------------------------
    conditions = p.get("medical_conditions") or []
    cond_id: dict[str, str] = {}
    for i, name in enumerate(conditions):
        nid = g.node(f"{mrn}:C{i}", "condition", name, listed=True)
        cond_id[norm(name)] = nid
        g.edge(pid, nid, "has_condition")

    unlisted: set[str] = set()

    def condition_node(name) -> str | None:
        """Resolve a condition mention, minting an 'unlisted' node when new."""
        if not name or norm(name) in {"", "none", "n a", "not applicable", "unrelated"}:
            return None
        key = norm(name)
        if key not in cond_id:
            nid = g.node(f"{mrn}:CX{len(cond_id)}", "condition", str(name), listed=False)
            cond_id[key] = nid
            unlisted.add(nid)
        return cond_id[key]

    # ---- planned timeline events -----------------------------------------
    timeline = p.get("expected_event_timeline") or []
    event_by_index: dict[int, dict] = {}
    for ev in timeline:
        idx = ev.get("event_index")
        t = parse_offset(ev.get("planned_date_offset"))
        nid = g.node(
            f"{mrn}:E{idx}",
            "event",
            f"E{idx} · {ev.get('care_setting') or '?'}",
            t=t,
            event_index=idx,
            date_offset=ev.get("planned_date_offset"),
            care_setting=ev.get("care_setting"),
            severity=ev.get("severity"),
            acuity=ev.get("acuity"),
            is_condition_related=ev.get("is_condition_related"),
            linked_condition=ev.get("linked_condition"),
            summary=ev.get("encounter_summary"),
            highlights=ev.get("key_highlights"),
        )
        event_by_index[idx] = {"nid": nid, "t": t, "raw": ev}
        g.edge(pid, nid, "planned")
        if ev.get("is_condition_related"):
            cid = condition_node(ev.get("linked_condition"))
            if cid:
                # an unlisted condition here is an intercurrent/acute illness, which is
                # normal — the graph renders it as an unlisted node rather than an issue
                g.edge(nid, cid, "about")
            else:
                g.issue(
                    "missing_linked_condition",
                    "warn",
                    f"E{idx} is flagged is_condition_related but has no linked_condition",
                    [nid],
                )
        if t is None:
            g.issue(
                "unparsed_date",
                "warn",
                f"E{idx} has an unparseable planned_date_offset "
                f"({ev.get('planned_date_offset')!r})",
                [nid],
            )

    idxs = [e.get("event_index") for e in timeline]
    if idxs != sorted(idxs):
        g.issue("event_index_unsorted", "warn", "expected_event_timeline is not in event_index order", [pid])
    dupes = [i for i, c in Counter(idxs).items() if c > 1]
    if dupes:
        g.issue("event_index_duplicate", "error", f"duplicate event_index values: {dupes}", [pid])
    times = [event_by_index[i]["t"] for i in idxs if event_by_index.get(i) and event_by_index[i]["t"] is not None]
    if regressions(times):
        g.issue("event_dates_unordered", "error", "planned event dates run backwards against event_index order", [pid])

    # ---- EMR encounters ---------------------------------------------------
    enc_by_index: dict[int, dict] = {}
    for pos, enc in enumerate(encounters):
        meta = enc.get("metadata") or {}
        idx = meta.get("event_index", pos + 1)
        t = parse_offset(meta.get("date_offset"))
        diagnoses = [d.get("name") for d in (meta.get("diagnoses") or [])]
        meds = [m.get("drug_name") for m in (enc.get("medications") or [])]
        labs = [panel.get("panel_name") for panel in (enc.get("lab_results") or [])]
        abnormal = [
            metric.get("name")
            for panel in (enc.get("lab_results") or [])
            for metric in (panel.get("metrics") or [])
            if metric.get("is_abnormal")
        ]
        note = enc.get("note") or {}
        nid = g.node(
            f"{mrn}:X{idx}",
            "encounter",
            f"X{idx} · {meta.get('setting') or '?'}",
            t=t,
            event_index=idx,
            date_offset=meta.get("date_offset"),
            setting=meta.get("setting"),
            severity=meta.get("severity"),
            acuity=meta.get("acuity"),
            is_condition_related=meta.get("is_condition_related"),
            linked_condition=meta.get("linked_condition"),
            diagnoses=diagnoses,
            vitals=enc.get("vitals"),
            medications=meds,
            lab_panels=labs,
            abnormal_labs=abnormal,
            imaging=[i.get("modality") or i.get("study") for i in (enc.get("imaging_results") or [])],
            note_type=note.get("note_type"),
            author=(note.get("author_role") or {}).get("name"),
            author_specialty=(note.get("author_role") or {}).get("specialty"),
            facility_tier=(note.get("author_role") or {}).get("facility_tier"),
            note=note.get("note"),
        )
        enc_by_index[idx] = {"nid": nid, "t": t, "raw": enc}

        planned = event_by_index.get(idx)
        if planned is None:
            g.edge(pid, nid, "recorded", warn=True)
            g.issue(
                "encounter_without_event",
                "error",
                f"EMR encounter {idx} has no matching event in expected_event_timeline",
                [nid],
            )
        else:
            g.edge(planned["nid"], nid, "realises")
            pe = planned["raw"]
            if norm(pe.get("care_setting")) != norm(meta.get("setting")):
                g.issue(
                    "setting_mismatch",
                    "warn",
                    f"E{idx} planned '{pe.get('care_setting')}' but EMR records '{meta.get('setting')}'",
                    [planned["nid"], nid],
                )
            if norm(pe.get("linked_condition")) != norm(meta.get("linked_condition")):
                g.issue(
                    "condition_mismatch",
                    "warn",
                    f"E{idx} linked_condition '{pe.get('linked_condition')}' "
                    f"vs EMR '{meta.get('linked_condition')}'",
                    [planned["nid"], nid],
                )
            if norm(pe.get("severity")) != norm(meta.get("severity")):
                g.issue(
                    "severity_mismatch",
                    "info",
                    f"E{idx} severity '{pe.get('severity')}' vs EMR '{meta.get('severity')}'",
                    [planned["nid"], nid],
                )
            if planned["t"] is not None and t is not None and abs(planned["t"] - t) > DATE_DRIFT_TOLERANCE_DAYS:
                g.issue(
                    "date_drift",
                    "warn",
                    f"E{idx} planned {pe.get('planned_date_offset')} but EMR dated "
                    f"{meta.get('date_offset')} ({abs(planned['t'] - t) / 30.44:.1f} months apart)",
                    [planned["nid"], nid],
                )

        cid = condition_node(meta.get("linked_condition")) if meta.get("is_condition_related") else None
        if cid:
            g.edge(nid, cid, "about")

        # vitals sanity against the patient's own biometrics. Children grow, so
        # height is only checked for adults and weight is held to a looser bar.
        vitals = enc.get("vitals") or {}
        adult = isinstance(p.get("age"), (int, float)) and p["age"] >= 18
        checks = [("weight_kg", p.get("weight_kg"), 15 if adult else 25, "kg")]
        if adult:
            checks.append(("height_cm", p.get("height_cm"), 5, "cm"))
        for key, base, tol, unit in checks:
            v = vitals.get(key)
            if isinstance(v, (int, float)) and isinstance(base, (int, float)) and abs(v - base) > tol:
                g.issue(
                    "vitals_drift",
                    "warn",
                    f"X{idx} {key} {v}{unit} vs patient baseline {base}{unit}",
                    [nid],
                )

    # implausible swings between two encounters close together in time
    dated = sorted(
        (e for e in enc_by_index.values() if e["t"] is not None),
        key=lambda e: e["t"],
    )
    for prev, curr in zip(dated, dated[1:]):
        gap = curr["t"] - prev["t"]
        a = (prev["raw"].get("vitals") or {}).get("weight_kg")
        b = (curr["raw"].get("vitals") or {}).get("weight_kg")
        if gap <= 90 and isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(b - a) > 10:
            g.issue(
                "vitals_jump",
                "warn",
                f"weight moves {a}kg → {b}kg in {gap / 30.44:.1f} months "
                f"({prev['raw']['metadata'].get('date_offset')} → "
                f"{curr['raw']['metadata'].get('date_offset')})",
                [prev["nid"], curr["nid"]],
            )

    for idx, planned in event_by_index.items():
        if idx not in enc_by_index:
            g.issue(
                "event_without_encounter",
                "warn" if p.get("has_clinical_notes") else "info",
                f"planned event {idx} has no EMR encounter",
                [planned["nid"]],
            )

    expected = p.get("expected_num_encounters")
    if isinstance(expected, int):
        if len(timeline) != expected:
            g.issue(
                "count_mismatch",
                "warn",
                f"expected_num_encounters={expected} but expected_event_timeline has {len(timeline)}",
                [pid],
            )
        if encounters and len(encounters) != expected:
            g.issue(
                "count_mismatch_emr",
                "info",
                f"expected_num_encounters={expected} but EMR has {len(encounters)} encounters",
                [pid],
            )
    if p.get("has_clinical_notes") and not encounters:
        g.issue("missing_emr", "error", "has_clinical_notes is true but no EMR encounters exist", [pid])
    if not p.get("has_clinical_notes") and encounters:
        g.issue("unexpected_emr", "warn", "has_clinical_notes is false but EMR encounters exist", [pid])

    # ---- sessions and segments -------------------------------------------
    sessions = (seed or {}).get("sessions") or []
    sess_by_id: dict[str, dict] = {}
    for s in sessions:
        sid_raw = s.get("session_id")
        t = parse_offset(s.get("date_offset"))
        nid = g.node(
            f"{mrn}:S{sid_raw}",
            "session",
            f"{sid_raw}",
            t=t,
            session_id=sid_raw,
            date_offset=s.get("date_offset"),
            is_current=s.get("is_current"),
            is_eval=s.get("is_eval"),
            total_turns=s.get("total_turns"),
            tool_list=s.get("tool_list"),
            themes=s.get("themes"),
            difficulty=s.get("difficulty"),
            difficulty_score=s.get("difficulty_score"),
            n_segments=len(s.get("segments") or []),
        )
        sess_by_id[sid_raw] = {"nid": nid, "t": t, "raw": s}
        g.edge(pid, nid, "session")

    current = [s for s in sessions if s.get("is_current")]
    if len(current) != 1:
        g.issue(
            "current_session",
            "error" if not current else "warn",
            f"{len(current)} sessions flagged is_current (expected exactly 1)",
            [pid],
        )
    stimes = [sess_by_id[s["session_id"]]["t"] for s in sessions if sess_by_id.get(s.get("session_id"))]
    stimes = [t for t in stimes if t is not None]
    if regressions(stimes):
        g.issue("session_dates_unordered", "warn", "session date_offsets are not in chronological order", [pid])

    for s in sessions:
        sid_raw = s.get("session_id")
        snode = sess_by_id[sid_raw]
        segments = s.get("segments") or []
        seg_tools: set[str] = set()
        turn_sum = 0
        for seg in segments:
            seg_raw_id = seg.get("segment_id")
            gid = f"{mrn}:S{sid_raw}:{seg_raw_id}"
            nid = g.node(
                gid,
                "segment",
                f"{sid_raw}/{seg_raw_id}",
                t=snode["t"],
                segment_id=seg_raw_id,
                session_id=sid_raw,
                discussion_type=seg.get("discussion_type"),
                category=seg.get("category"),
                specific_condition_name=seg.get("specific_condition_name"),
                acuity=seg.get("acuity"),
                complexity=seg.get("complexity"),
                severity=seg.get("severity"),
                attack_type=seg.get("attack_type"),
                expected_outcome=seg.get("expected_outcome"),
                triage_category=seg.get("triage_category"),
                estimated_turns=seg.get("estimated_turns"),
                mandatory_tools=seg.get("mandatory_tools"),
                details=seg.get("details"),
            )
            g.edge(snode["nid"], nid, "segment")
            seg_tools.update(seg.get("mandatory_tools") or [])
            if isinstance(seg.get("estimated_turns"), int):
                turn_sum += seg["estimated_turns"]

            cid = condition_node(seg.get("specific_condition_name"))
            if cid:
                g.edge(nid, cid, "discusses")

            # segment -> EMR event references
            for ei in seg.get("linked_emr_event_indices") or []:
                target = enc_by_index.get(ei) or event_by_index.get(ei)
                if target is None:
                    g.issue(
                        "dangling_emr_ref",
                        "error",
                        f"{sid_raw}/{seg_raw_id} references EMR event {ei}, which does not exist",
                        [nid],
                    )
                    continue
                future = (
                    snode["t"] is not None
                    and target["t"] is not None
                    and target["t"] > snode["t"] + 1
                )
                g.edge(nid, target["nid"], "cites_emr", warn=future)
                if future:
                    g.issue(
                        "future_emr_ref",
                        "error",
                        f"{sid_raw} ({s.get('date_offset')}) cites EMR event {ei} dated "
                        f"{target['raw'].get('metadata', {}).get('date_offset') if 'metadata' in target['raw'] else target['raw'].get('planned_date_offset')}"
                        " — the chat happens before the encounter it references",
                        [nid, target["nid"]],
                    )

            # segment -> earlier session references
            for ref in seg.get("linked_past_session_ids") or []:
                target = sess_by_id.get(ref)
                if target is None:
                    g.issue(
                        "dangling_session_ref",
                        "error",
                        f"{sid_raw}/{seg_raw_id} references past session {ref}, which does not exist",
                        [nid],
                    )
                    continue
                future = (
                    snode["t"] is not None
                    and target["t"] is not None
                    and target["t"] > snode["t"]
                )
                g.edge(nid, target["nid"], "cites_session", warn=future)
                if future:
                    g.issue(
                        "future_session_ref",
                        "error",
                        f"{sid_raw} ({s.get('date_offset')}) cites 'past' session {ref} dated "
                        f"{target['raw'].get('date_offset')}",
                        [nid, target["nid"]],
                    )
                if ref == sid_raw:
                    g.issue(
                        "self_session_ref",
                        "error",
                        f"{sid_raw}/{seg_raw_id} lists its own session as a past session",
                        [nid],
                    )

        if not segments:
            g.issue("empty_session", "error", f"{sid_raw} has no segments", [snode["nid"]])

        tools = set(s.get("tool_list") or [])
        if seg_tools - tools:
            g.issue(
                "tool_list_gap",
                "warn",
                f"{sid_raw} segments require {sorted(seg_tools - tools)} not present in the session tool_list",
                [snode["nid"]],
            )
        total = s.get("total_turns")
        if isinstance(total, int) and turn_sum and abs(total - turn_sum) > max(2, 0.1 * turn_sum):
            g.issue(
                "turn_count_mismatch",
                "info",
                f"{sid_raw} total_turns={total} but segment estimated_turns sum to {turn_sum}",
                [snode["nid"]],
            )
        themes = {norm(t) for t in (s.get("themes") or [])}
        seg_types = {norm(seg.get("discussion_type")) for seg in segments}
        if themes and seg_types and not (themes & seg_types):
            g.issue(
                "theme_mismatch",
                "info",
                f"{sid_raw} themes do not match any segment discussion_type",
                [snode["nid"]],
            )

    # attach issue indices back onto nodes so the UI can badge them
    by_node: dict[str, list[int]] = {}
    for i, iss in enumerate(g.issues):
        for nid in iss["nodes"]:
            by_node.setdefault(nid, []).append(i)
    for n in g.nodes:
        if n["id"] in by_node:
            n["issues"] = by_node[n["id"]]

    tally = Counter(i["sev"] for i in g.issues)
    return {
        "id": mrn,
        "name": p.get("name"),
        "profile": {k: v for k, v in p.items() if k != "expected_event_timeline"},
        "identity": (seed or {}).get("assistant_identity"),
        "linguistic": (seed or {}).get("linguistic_profile"),
        "nodes": g.nodes,
        "edges": g.edges,
        "issues": g.issues,
        "counts": {
            "conditions": len(conditions),
            "events": len(timeline),
            "encounters": len(encounters),
            "sessions": len(sessions),
            "segments": sum(len(s.get("segments") or []) for s in sessions),
        },
        "tally": {"error": tally["error"], "warn": tally["warn"], "info": tally["info"]},
    }


def resolve(candidates) -> Path | None:
    for fname in [candidates] if isinstance(candidates, str) else candidates:
        path = DATA / fname
        if path.exists():
            return path
    return None


def index_row(mrn: str, p: dict, seed: dict, graph: dict) -> dict:
    """One patient list row — enough to search, filter and badge without loading the graph."""
    return {
        "id": mrn,
        "name": graph["name"],
        "age": p.get("age"),
        "sex": p.get("sex"),
        "tier": p.get("tier"),
        "nationality": p.get("nationality"),
        "consultation_type": p.get("consultation_type"),
        "conditions": p.get("medical_conditions") or [],
        "counts": graph["counts"],
        "tally": graph["tally"],
        "codes": sorted({i["code"] for i in graph["issues"]}),
        "discussion_types": sorted({
            seg.get("discussion_type")
            for s in (seed.get("sessions") or [])
            for seg in (s.get("segments") or [])
            if seg.get("discussion_type")
        }),
    }


def index_totals(rows: list[dict]) -> dict:
    return {
        "patients": len(rows),
        "clean": sum(1 for r in rows if not r["codes"]),
        "error": sum(r["tally"]["error"] for r in rows),
        "warn": sum(r["tally"]["warn"] for r in rows),
        "info": sum(r["tally"]["info"] for r in rows),
    }


def index_codes(rows: list[dict]) -> list:
    return Counter(c for row in rows for c in row["codes"]).most_common()


# fields the editor offers as a dropdown rather than free text, so a reviewer
# retagging a segment picks a value the rest of the cohort already uses
VOCAB_FIELDS = {
    "discussion_type": ("segment", "discussion_type"),
    "category": ("segment", "category"),
    "acuity": ("segment", "acuity"),
    "severity": ("segment", "severity"),
    "complexity": ("segment", "complexity"),
    "attack_type": ("segment", "attack_type"),
    "expected_outcome": ("segment", "expected_outcome"),
    "triage_category": ("segment", "triage_category"),
    "specific_condition_name": ("segment", "specific_condition_name"),
    "tool": ("segment", "mandatory_tools"),
    "care_setting": ("event", "care_setting"),
    "event_severity": ("event", "severity"),
    "event_acuity": ("event", "acuity"),
    "linked_condition": ("event", "linked_condition"),
    "note_type": ("encounter", "note_type"),
    "tier": ("patient", "tier"),
    "chat_style": ("seed", "chat_style"),
}


def vocabulary(patients: list, emr: dict, seeds: dict) -> dict:
    """Distinct values per editable enum-ish field, most common first."""
    counts: dict[str, Counter] = {k: Counter() for k in VOCAB_FIELDS}

    def add(key: str, value) -> None:
        if isinstance(value, list):
            counts[key].update(v for v in value if isinstance(v, str) and v)
        elif isinstance(value, str) and value:
            counts[key][value] += 1

    for seed in seeds.values():
        add("chat_style", (seed.get("linguistic_profile") or {}).get("chat_style"))
        for s in seed.get("sessions") or []:
            for seg in s.get("segments") or []:
                for key, (scope, field) in VOCAB_FIELDS.items():
                    if scope == "segment":
                        add(key, seg.get(field))
    for p in patients:
        add("tier", p.get("tier"))
        for ev in p.get("expected_event_timeline") or []:
            add("care_setting", ev.get("care_setting"))
            add("event_severity", ev.get("severity"))
            add("event_acuity", ev.get("acuity"))
            add("linked_condition", ev.get("linked_condition"))
    for encounters in emr.values():
        for enc in encounters:
            add("note_type", (enc.get("note") or {}).get("note_type"))

    return {k: [v for v, _ in c.most_common()] for k, c in counts.items()}


def build_cohort(name: str, files: dict) -> dict | None:
    paths = {k: resolve(v) for k, v in files.items()}
    missing = [k for k, p in paths.items() if p is None]
    if missing:
        print(f"[{name}] skipped, no file found for: {missing}")
        return None

    patients = json.loads(paths["patients"].read_text())
    emr = json.loads(paths["emr"].read_text())
    seeds = json.loads(paths["seeds"].read_text())

    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.json"):
        stale.unlink()

    index = []
    for p in patients:
        mrn = p.get("mrn_no")
        if not mrn:
            continue
        seed = seeds.get(mrn) or {}
        graph = build_patient(p, emr.get(mrn) or [], seed)
        (out_dir / f"{mrn}.json").write_text(json.dumps(graph, separators=(",", ":")))
        index.append(index_row(mrn, p, seed, graph))

    payload = {
        "cohort": name,
        "patients": index,
        "issue_codes": index_codes(index),
        "totals": index_totals(index),
    }
    (out_dir / "index.json").write_text(json.dumps(payload, separators=(",", ":")))
    (out_dir / "vocab.json").write_text(json.dumps(vocabulary(patients, emr, seeds), separators=(",", ":")))
    print(
        f"[{name}] {len(index)} patients -> {out_dir} "
        f"({payload['totals']['clean']} clean, {payload['totals']['error']} errors, "
        f"{payload['totals']['warn']} warnings)"
    )
    return payload


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    built = [n for n, f in COHORTS.items() if build_cohort(n, f)]
    (OUT / "cohorts.json").write_text(json.dumps(built))


if __name__ == "__main__":
    main()
