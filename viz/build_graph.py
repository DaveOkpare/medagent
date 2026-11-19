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
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The corpus is read through `data.corpus_files`, in `src`, and `viz/data` would otherwise shadow `data`.
sys.path.insert(0, str(ROOT / "src"))

import clinical_rules as rules  # noqa: E402
from dates import parse_offset  # noqa: E402
from semantic_checks import CohortContext, build_record, cohort_context, semantic_findings  # noqa: E402

from data.corpus_files import read  # noqa: E402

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

# How far an encounter's recorded weight may sit from the patient's current weight before it
# stops being a life and starts being a defect. Deliberately wide: the rate of change between
# neighbouring encounters (vitals_jump) is the check that does the real work.
WEIGHT_DRIFT_CAP_KG = 45.0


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


# Rubrics written for individual segments, keyed mrn -> session_id -> segment_id -> [rubric].
# Written by a later stage; absent until then, and the graph simply carries no rubric nodes.
SEGMENT_RUBRICS = "segment_rubrics.json"


def load_segment_rubrics() -> dict:
    """The per-segment rubrics, if they have been generated yet.

    Returns:
        mrn -> session_id -> segment_id -> list of rubrics, or an empty mapping.
    """
    path = DATA / SEGMENT_RUBRICS
    if not path.exists():
        return {}
    try:
        return read(path)
    except json.JSONDecodeError:
        return {}


def _finding_nodes(g: "Graph", mrn: str, idx: int, enc_nid: str, t, enc: dict) -> None:
    """Hang this encounter's diagnoses, investigations and drug orders off it as their own nodes.

    The encounter node already summarises them, but a reviewer checking whether a chat could
    really have retrieved a particular lab value needs the value itself to be a thing on the
    graph, not a line inside a tooltip.
    """
    meta = enc.get("metadata") or {}
    for position, diagnosis in enumerate(meta.get("diagnoses") or []):
        nid = g.node(f"{mrn}:X{idx}:dx{position}", "finding", diagnosis.get("name") or "?", t=t,
                     kind="diagnosis", event_index=idx, name=diagnosis.get("name"),
                     icd10_code=diagnosis.get("icd10_code"))
        g.edge(enc_nid, nid, "found")
    for position, panel in enumerate(enc.get("lab_results") or []):
        metrics = panel.get("metrics") or []
        abnormal = [m.get("name") for m in metrics if m.get("is_abnormal")]
        nid = g.node(f"{mrn}:X{idx}:lab{position}", "finding", panel.get("panel_name") or "lab", t=t,
                     kind="lab", event_index=idx, name=panel.get("panel_name"), specimen=panel.get("specimen"),
                     abnormal=abnormal,
                     values=[f"{m.get('name')} {m.get('observed_value')} (ref {m.get('reference_range')})"
                             for m in metrics])
        g.edge(enc_nid, nid, "found", warn=bool(abnormal))
    for position, study in enumerate(enc.get("imaging_results") or []):
        nid = g.node(f"{mrn}:X{idx}:img{position}", "finding",
                     study.get("modality") or study.get("study") or "imaging", t=t,
                     kind="imaging", event_index=idx, name=study.get("modality") or study.get("study"),
                     body_part=study.get("body_part"), report=study.get("report") or study.get("findings"))
        g.edge(enc_nid, nid, "found")
    for position, drug in enumerate(enc.get("medications") or []):
        label = " ".join(str(part) for part in (drug.get("drug_name"), drug.get("dosage"), drug.get("dosage_unit")) if part)
        nid = g.node(f"{mrn}:X{idx}:rx{position}", "finding", label or "drug", t=t,
                     kind="medication", event_index=idx, name=drug.get("drug_name"),
                     dose=f"{drug.get('dosage')} {drug.get('dosage_unit')}", route=drug.get("route"),
                     frequency=drug.get("frequency"), duration=drug.get("duration"))
        g.edge(enc_nid, nid, "found")


@dataclass
class PatientSources:
    """Everything the cohort files hold about one patient, plus cohort-wide facts."""

    patient: dict
    encounters: list[dict] = field(default_factory=list)
    seed: dict = field(default_factory=dict)
    rubrics: dict = field(default_factory=dict)
    context: CohortContext = field(default_factory=CohortContext)


def build_patient(sources: PatientSources) -> dict:
    """Flatten one patient into graph nodes, edges and coherence issues.

    Args:
        sources: The patient's biodata, EMR, chat seeds and rubrics, plus cohort context.

    Returns:
        The graph payload written to `viz/data/<cohort>/<mrn>.json`.
    """
    p, encounters, seed, rubrics = sources.patient, sources.encounters, sources.seed, sources.rubrics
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
        # A patient speaks more than one, their own first; the panel wants a line, not a list.
        language=", ".join(p.get("language") or []) if isinstance(p.get("language"), list)
        else p.get("language"),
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
        _finding_nodes(g, mrn, idx, nid, t, enc)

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

        # Vitals sanity against the patient's own biometrics, judged by who the patient was
        # AT THE ENCOUNTER rather than who they are now: a twenty-year-old was fourteen seven
        # years ago and was legitimately shorter then.
        #
        # Weight is deliberately held only to a wide absolute bound here. Whether a weight is
        # believable is a question about the rate it changed, which vitals_jump below already
        # asks against the neighbouring encounter; comparing every historical weight to today's
        # instead flagged patients whose weight genuinely moved over years.
        vitals = enc.get("vitals") or {}
        years_ago = abs(t or 0) / 365.0
        age_now = p.get("age") if isinstance(p.get("age"), (int, float)) else None
        age_then = (age_now - years_ago) if age_now is not None else None
        checks = [("weight_kg", p.get("weight_kg"), WEIGHT_DRIFT_CAP_KG, "kg")]
        if age_then is not None and age_then >= 18:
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
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        by_fluid = rules.records_fluid_movement(json.dumps(curr["raw"], ensure_ascii=False))
        believable = rules.believable_weight_change(gap, by_fluid)
        if abs(b - a) > believable:
            g.issue(
                "vitals_jump",
                "warn",
                f"weight moves {a}kg → {b}kg in {gap / 30.44:.1f} months, more than the "
                f"{believable:.1f}kg that {'fluid' if by_fluid else 'tissue'} explains "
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
            for position, rubric in enumerate(((rubrics or {}).get(sid_raw) or {}).get(seg_raw_id) or []):
                entry = rubric if isinstance(rubric, dict) else {"id": rubric}
                rid = g.node(f"{gid}:R{position}", "rubric",
                             entry.get("id") or entry.get("title") or f"R{position}", t=snode["t"],
                             session_id=sid_raw, segment_id=seg_raw_id, **entry)
                g.edge(nid, rid, "graded_by")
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

    record = build_record(p, encounters, seed)
    for finding in semantic_findings(record, sources.context):
        g.issue(finding.code, finding.severity.value, finding.message, list(finding.nodes))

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


def build_cohort(name: str, files: dict) -> dict | None:
    paths = {k: resolve(v) for k, v in files.items()}
    missing = [k for k, p in paths.items() if p is None]
    if missing:
        print(f"[{name}] skipped, no file found for: {missing}")
        return None

    patients = read(paths["patients"])
    emr = read(paths["emr"])
    seeds = read(paths["seeds"])
    all_rubrics = load_segment_rubrics()
    context = cohort_context(patients, emr)

    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.json"):
        stale.unlink()

    index = []
    for p in patients:
        mrn = p.get("mrn_no")
        if not mrn:
            continue
        graph = build_patient(PatientSources(p, emr.get(mrn) or [], seeds.get(mrn) or {},
                                             all_rubrics.get(mrn) or {}, context))
        (out_dir / f"{mrn}.json").write_text(json.dumps(graph, separators=(",", ":")))
        index.append(
            {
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
            }
        )

    codes = Counter(c for row in index for c in row["codes"])
    payload = {
        "cohort": name,
        "patients": index,
        "issue_codes": codes.most_common(),
        "totals": {
            "patients": len(index),
            "clean": sum(1 for r in index if not r["codes"]),
            "error": sum(r["tally"]["error"] for r in index),
            "warn": sum(r["tally"]["warn"] for r in index),
            "info": sum(r["tally"]["info"] for r in index),
        },
    }
    (out_dir / "index.json").write_text(json.dumps(payload, separators=(",", ":")))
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
