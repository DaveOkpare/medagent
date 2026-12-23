/**
 * The linkage schematic: one patient's biodata, conditions, planned timeline,
 * EMR visits (and the diagnoses, labs, imaging and drugs inside them), chat
 * sessions, segments and segment rubrics, on one shared time axis, with the
 * references between them drawn as edges.
 *
 * It answers "does this chat cite things that exist, and that had already
 * happened?": a reference to a visit or session dated after the chat is flagged,
 * and so is one that points at nothing. Pure: bundle in, positioned graph out.
 */
import { parseOffsetDays, offsetLabel } from "./date-offsets.ts";
import { encounterPath, itemAnchor, sessionKeyOf } from "./documents.ts";
import { isEngineerOnly } from "./turn-criteria.ts";
import type { BundleSegment, BundleSession, Criterion, Encounter, PatientBundle } from "./types.ts";

export type LinkageKind = "patient" | "condition" | "event" | "encounter" | "finding" | "session" | "segment" | "rubric";
export type LaneId = "events" | "encounters" | "findings" | "sessions" | "segments" | "rubrics";
export type LinkageEdgeKind = "realises" | "found" | "cites_emr" | "cites_session" | "segment" | "graded_by" | "about" | "discusses";

export const LANE_ORDER: LaneId[] = ["events", "encounters", "findings", "sessions", "segments", "rubrics"];
export const LANE_LABEL: Record<LaneId, string> = {
  events: "Planned timeline",
  encounters: "EMR encounters",
  findings: "Diagnoses, labs, imaging, drugs",
  sessions: "Chat sessions",
  segments: "Chat segments",
  rubrics: "Segment rubrics",
};
/** Lanes the viewer can switch off; the rest are always shown. */
export const OPTIONAL_LANES: LaneId[] = ["findings", "rubrics"];

export interface LinkageNode {
  id: string;
  kind: LinkageKind;
  /** The lane it sits in, or `gutter` for the patient and condition column on the left. */
  lane: LaneId | "gutter";
  label: string;
  title: string;
  /** Left edge; absolute. */
  x: number;
  /** Top edge: within its lane, or absolute for the gutter. */
  y: number;
  width: number;
  height: number;
  /** An abnormal lab, or a record that breaks a reference rule. */
  warn: boolean;
  /** A condition the patient does not carry long-term (an intercurrent illness). */
  dashed: boolean;
  href: string | null;
  detail: string[];
}

export interface LinkageEdge {
  from: string;
  to: string;
  kind: LinkageEdgeKind;
  /** The reference points at something dated after the one citing it. */
  future: boolean;
}

export interface LinkageIssue {
  code: string;
  severity: "error" | "warn";
  message: string;
  nodeIds: string[];
}

export interface LinkageLane {
  id: LaneId;
  label: string;
  height: number;
}

export interface LinkageGraph {
  nodes: LinkageNode[];
  edges: LinkageEdge[];
  issues: LinkageIssue[];
  lanes: LinkageLane[];
  ticks: { x: number; label: string }[];
  width: number;
  /** Height of the gutter column (patient and conditions). */
  gutterHeight: number;
}

export interface LinkageOptions {
  /** Keys of the conversations that exist, so a chat link is never dead. */
  conversationKeys: ReadonlySet<string>;
  /** Engineers also see `tool_use` criteria among the rubrics. */
  includeEngineerCriteria: boolean;
}

const GUTTER_WIDTH = 190;
const LEFT = GUTTER_WIDTH + 24;
const TIME_WIDTH = 1500;
const RIGHT_MARGIN = 40;
const ROW_HEIGHT = 20;
const NODE_HEIGHT = 16;
const LANE_LABEL_HEIGHT = 16;
const LANE_PADDING = 8;
const NODE_GAP = 3;
const TICK_COUNT = 7;
const SLACK_DAYS = 1;
const FINDING_LABEL_MAX = 11;
const NOT_A_CONDITION = new Set(["", "none", "n a", "not applicable", "unrelated"]);

interface Sized {
  id: string;
  x: number;
  width: number;
}

/** Assigns each item a row so that no two in a row overlap; items are taken left to right. */
export function packRows(items: Sized[]): Map<string, number> {
  const rowEnds: number[] = [];
  const rows = new Map<string, number>();
  for (const item of [...items].sort((a, b) => a.x - b.x || a.id.localeCompare(b.id))) {
    let row = rowEnds.findIndex((end) => item.x >= end);
    if (row < 0) row = rowEnds.length;
    rowEnds[row] = item.x + item.width + NODE_GAP;
    rows.set(item.id, row);
  }
  return rows;
}

/** The top of each lane that is shown, and the total height, once hidden lanes collapse. */
export function laneTops(lanes: LinkageLane[], hidden: ReadonlySet<LaneId>): { tops: Map<LaneId, number>; height: number } {
  const tops = new Map<LaneId, number>();
  let y = 0;
  for (const lane of lanes) {
    if (hidden.has(lane.id)) continue;
    tops.set(lane.id, y);
    y += lane.height;
  }
  return { tops, height: y };
}

function shorten(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max - 1).trimEnd()}…`;
}

function normalised(text: unknown): string {
  return String(text ?? "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

interface Pending {
  node: Omit<LinkageNode, "x" | "y">;
  days: number | null;
}

class Builder {
  readonly pending: Pending[] = [];
  readonly edges: LinkageEdge[] = [];
  readonly issues: LinkageIssue[] = [];

  add(node: Omit<LinkageNode, "x" | "y">, days: number | null): void {
    this.pending.push({ node, days });
  }

  link(from: string, to: string, kind: LinkageEdgeKind, future = false): void {
    this.edges.push({ from, to, kind, future });
  }

  flag(code: string, severity: LinkageIssue["severity"], message: string, nodeIds: string[]): void {
    this.issues.push({ code, severity, message, nodeIds });
  }
}

function pendingNode(
  id: string,
  kind: LinkageKind,
  lane: LaneId | "gutter",
  label: string,
  width: number,
  extra: Partial<LinkageNode> & { title: string },
): Omit<LinkageNode, "x" | "y"> {
  return { id, kind, lane, label, width, height: NODE_HEIGHT, warn: false, dashed: false, href: null, detail: [], ...extra };
}

/** Where a dated record sits: its node and its day offset, for reference checks. */
interface Anchor {
  id: string;
  days: number | null;
}

class Conditions {
  private readonly ids = new Map<string, string>();
  readonly names: { id: string; name: string; listed: boolean }[] = [];

  constructor(listed: string[]) {
    for (const name of listed) this.register(name, true);
  }

  private register(name: string, listed: boolean): string {
    const id = `condition:${this.names.length}`;
    this.ids.set(normalised(name), id);
    this.names.push({ id, name, listed });
    return id;
  }

  /** The node for a condition mention, minting an unlisted one the first time it is met. */
  resolve(name: unknown): string | null {
    if (NOT_A_CONDITION.has(normalised(name))) return null;
    return this.ids.get(normalised(name)) ?? this.register(String(name), false);
  }
}

function addEvents(build: Builder, bundle: PatientBundle, conditions: Conditions): Map<number, Anchor> {
  const byIndex = new Map<number, Anchor>();
  for (const event of bundle.planned_events) {
    const index = Number(event.event_index);
    const days = parseOffsetDays(event.planned_date_offset);
    const id = `event:${index}`;
    const summary = String(event.encounter_summary ?? "");
    build.add(
      pendingNode(id, "event", "events", `E${index}`, 30, {
        title: `Planned event ${index} · ${event.care_setting ?? "?"}`,
        detail: [`${event.care_setting ?? "?"} · ${event.severity ?? "?"} · ${event.acuity ?? "?"}`, `Planned ${event.planned_date_offset ?? "?"}`, `Condition: ${event.linked_condition ?? "—"}`, shorten(summary, 400)],
      }),
      days,
    );
    byIndex.set(index, { id, days });
    const condition = event.is_condition_related ? conditions.resolve(event.linked_condition) : null;
    if (condition) build.link(id, condition, "about");
  }
  return byIndex;
}

function findingsOf(encounter: Encounter): { kind: "diagnosis" | "lab" | "imaging" | "medication"; position: number; label: string; warn: boolean; detail: string[] }[] {
  const diagnoses = (encounter.metadata.diagnoses ?? []).map((d, position) => ({ kind: "diagnosis" as const, position, label: d.name, warn: false, detail: [`Diagnosis: ${d.name}`, d.icd10_code ? `ICD-10 ${d.icd10_code}` : ""] }));
  const labs = (encounter.lab_results ?? []).map((panel, position) => {
    const abnormal = panel.metrics.filter((m) => m.is_abnormal);
    const values = panel.metrics.map((m) => `${m.name} ${m.observed_value} (ref ${m.reference_range ?? "?"})${m.is_abnormal ? " ← abnormal" : ""}`);
    return { kind: "lab" as const, position, label: panel.panel_name, warn: abnormal.length > 0, detail: [panel.panel_name, ...values] };
  });
  const imaging = (encounter.imaging_results ?? []).map((study, position) => ({ kind: "imaging" as const, position, label: study.modality ?? "Imaging", warn: false, detail: [`${study.modality ?? "Imaging"} · ${study.anatomical_site ?? ""}`, study.clinical_impression ?? ""] }));
  const drugs = (encounter.medications ?? []).map((drug, position) => ({ kind: "medication" as const, position, label: drug.drug_name, warn: false, detail: [`${drug.drug_name} ${drug.dosage ?? ""} ${drug.dosage_unit ?? ""}`.trim(), `${drug.route ?? ""} ${drug.frequency ?? ""} ${drug.duration ?? ""}`.trim()] }));
  return [...diagnoses, ...labs, ...imaging, ...drugs];
}

function addEncounters(
  build: Builder,
  bundle: PatientBundle,
  events: Map<number, Anchor>,
): Map<number, Anchor> {
  const byIndex = new Map<number, Anchor>();
  for (const encounter of bundle.encounters) {
    const index = encounter.event_index;
    const id = `encounter:${index}`;
    const href = encounterPath(bundle.patient_id, index);
    const diagnoses = (encounter.metadata.diagnoses ?? []).map((d) => d.name);
    build.add(
      pendingNode(id, "encounter", "encounters", `X${index}`, 30, {
        title: `Visit ${index} · ${encounter.metadata.setting ?? "?"}`,
        href,
        detail: [`${encounter.metadata.setting ?? "?"} · ${encounter.metadata.severity ?? "?"}`, `Recorded ${encounter.metadata.date_offset ?? "?"}`, ...diagnoses.map((d) => `Dx: ${d}`)],
      }),
      encounter.offset_days,
    );
    byIndex.set(index, { id, days: encounter.offset_days });
    const planned = events.get(index);
    if (planned) build.link(planned.id, id, "realises");
    else build.flag("encounter_without_event", "error", `Visit ${index} has no matching planned event.`, [id]);
    for (const finding of findingsOf(encounter)) {
      const findingId = `finding:${index}:${finding.kind}:${finding.position}`;
      const anchored = finding.kind === "diagnosis" ? href : `${href}#${itemAnchor(finding.kind, finding.position)}`;
      build.add(pendingNode(findingId, "finding", "findings", shorten(finding.label, FINDING_LABEL_MAX), 66, { title: finding.label, warn: finding.warn, href: anchored, detail: finding.detail.filter(Boolean) }), encounter.offset_days);
      build.link(id, findingId, "found");
    }
  }
  for (const [index, planned] of events) {
    if (!byIndex.has(index)) build.flag("event_without_encounter", "warn", `Planned event ${index} never became a recorded visit.`, [planned.id]);
  }
  return byIndex;
}

function criteriaOf(segment: BundleSegment, includeEngineer: boolean): Criterion[] {
  const all = [...(segment.rubric?.ai_agent ?? []), ...(segment.rubric?.user_agent ?? [])];
  return includeEngineer ? all : all.filter((criterion) => !isEngineerOnly(criterion.category));
}

function citeVisits(
  build: Builder,
  segmentId: string,
  session: BundleSession,
  segment: BundleSegment,
  visits: Map<number, Anchor>,
  events: Map<number, Anchor>,
): void {
  for (const index of segment.linked_emr_event_indices ?? []) {
    const target = visits.get(index) ?? events.get(index);
    if (!target) {
      build.flag("dangling_emr_ref", "error", `${session.session_id}/${segment.segment_id} cites visit ${index}, which does not exist.`, [segmentId]);
      continue;
    }
    const future = session.offset_days !== null && target.days !== null && target.days > session.offset_days + SLACK_DAYS;
    build.link(segmentId, target.id, "cites_emr", future);
    if (future) build.flag("future_emr_ref", "error", `${session.session_id} (${session.date_offset}) cites visit ${index}, which happens after the chat.`, [segmentId, target.id]);
  }
}

function citeSessions(build: Builder, segmentId: string, session: BundleSession, segment: BundleSegment, sessions: Map<string, Anchor>): void {
  for (const past of segment.linked_past_session_ids ?? []) {
    const target = sessions.get(past);
    if (!target) {
      build.flag("dangling_session_ref", "error", `${session.session_id}/${segment.segment_id} cites past session ${past}, which does not exist.`, [segmentId]);
      continue;
    }
    const future = session.offset_days !== null && target.days !== null && target.days > session.offset_days;
    build.link(segmentId, target.id, "cites_session", future);
    if (future) build.flag("future_session_ref", "error", `${session.session_id} cites "past" session ${past}, which is dated after it.`, [segmentId, target.id]);
    if (past === session.session_id) build.flag("self_session_ref", "error", `${session.session_id}/${segment.segment_id} lists its own session as a past session.`, [segmentId]);
  }
}

function addSessions(
  build: Builder,
  bundle: PatientBundle,
  options: LinkageOptions,
  context: { conditions: Conditions; visits: Map<number, Anchor>; events: Map<number, Anchor> },
): void {
  const sessions = new Map<string, Anchor>();
  for (const session of bundle.sessions) {
    const id = `session:${session.session_id}`;
    const key = sessionKeyOf(bundle.patient_id, session.session_id);
    const href = options.conversationKeys.has(key) ? `/chats/${key}` : null;
    build.add(
      pendingNode(id, "session", "sessions", session.session_id.replace(/^S-?/, "S"), 36, {
        title: `Session ${session.session_id}`,
        href,
        detail: [`${session.date_offset ?? "?"}${session.is_current ? " · current" : ""}`, `${session.segments.length} segments`, ...(session.themes ?? []), href ? "A conversation is imported: open it." : "Chat seed only; no conversation imported."],
      }),
      session.offset_days,
    );
    sessions.set(session.session_id, { id, days: session.offset_days });
  }
  for (const session of bundle.sessions) addSegments(build, bundle, session, options, { ...context, sessions });
}

function addSegments(
  build: Builder,
  bundle: PatientBundle,
  session: BundleSession,
  options: LinkageOptions,
  context: { conditions: Conditions; visits: Map<number, Anchor>; events: Map<number, Anchor>; sessions: Map<string, Anchor> },
): void {
  const sessionId = `session:${session.session_id}`;
  const key = sessionKeyOf(bundle.patient_id, session.session_id);
  for (const segment of session.segments) {
    const id = `segment:${session.session_id}:${segment.segment_id}`;
    build.add(
      pendingNode(id, "segment", "segments", segment.segment_id.replace(/^SEG-0?/, "g"), 28, {
        title: `${session.session_id} · ${segment.segment_id}`,
        href: options.conversationKeys.has(key) ? `/chats/${key}` : null,
        detail: [String(segment.discussion_type ?? ""), `Condition: ${segment.specific_condition_name ?? "—"}`, `${segment.category ?? ""} · ${segment.severity ?? "?"}`, `Expected outcome: ${segment.expected_outcome ?? "—"}`, `Cites visits: ${(segment.linked_emr_event_indices ?? []).join(", ") || "none"}`].filter(Boolean),
      }),
      session.offset_days,
    );
    build.link(sessionId, id, "segment");
    const condition = context.conditions.resolve(segment.specific_condition_name);
    if (condition) build.link(id, condition, "discusses");
    citeVisits(build, id, session, segment, context.visits, context.events);
    citeSessions(build, id, session, segment, context.sessions);
    criteriaOf(segment, options.includeEngineerCriteria).forEach((criterion, position) => {
      const rubricId = `rubric:${session.session_id}:${segment.segment_id}:${position}`;
      const code = criterion.id.split(/[-:]/).pop() ?? criterion.id;
      build.add(pendingNode(rubricId, "rubric", "rubrics", shorten(code, 6), 38, { title: criterion.title, detail: [`${criterion.category} · weight ${criterion.weight}`, criterion.match_criteria] }), session.offset_days);
      build.link(id, rubricId, "graded_by");
    });
  }
}

function timeAxis(daysList: (number | null)[]): { xOf: (days: number | null) => number; ticks: { x: number; label: string }[] } {
  const known = daysList.filter((d): d is number => d !== null);
  const earliest = Math.min(0, ...known);
  const span = Math.max(1, Math.max(0, ...known) - earliest);
  const xOf = (days: number | null): number => LEFT + (((days ?? earliest) - earliest) / span) * TIME_WIDTH;
  const ticks = Array.from({ length: TICK_COUNT }, (_, i) => {
    const days = earliest + (span * i) / (TICK_COUNT - 1);
    return { x: xOf(days), label: offsetLabel(days) };
  });
  return { xOf, ticks };
}

function placeInLanes(pending: Pending[], xOf: (days: number | null) => number): { nodes: LinkageNode[]; lanes: LinkageLane[] } {
  const nodes: LinkageNode[] = [];
  const lanes: LinkageLane[] = [];
  for (const laneId of LANE_ORDER) {
    const inLane = pending.filter((p) => p.node.lane === laneId).map((p) => ({ ...p, x: xOf(p.days) - p.node.width / 2 }));
    if (inLane.length === 0) continue;
    const rows = packRows(inLane.map((p) => ({ id: p.node.id, x: p.x, width: p.node.width })));
    for (const p of inLane) {
      nodes.push({ ...p.node, x: p.x, y: LANE_LABEL_HEIGHT + (rows.get(p.node.id) ?? 0) * ROW_HEIGHT });
    }
    const rowCount = Math.max(...rows.values()) + 1;
    lanes.push({ id: laneId, label: LANE_LABEL[laneId], height: LANE_LABEL_HEIGHT + rowCount * ROW_HEIGHT + LANE_PADDING });
  }
  return { nodes, lanes };
}

function gutterNodes(bundle: PatientBundle, conditions: Conditions): { nodes: LinkageNode[]; height: number } {
  const patient = bundle.patient;
  const nodes: LinkageNode[] = [
    {
      ...pendingNode("patient", "patient", "gutter", shorten(patient.name, 26), GUTTER_WIDTH, {
        title: patient.name,
        href: `/patients/${bundle.patient_id}`,
        detail: [`${patient.age} y · ${patient.sex} · ${patient.nationality ?? ""}`, String(patient.tier ?? ""), `Occupation: ${patient.occupation ?? "—"}`, `Language: ${(patient.language ?? []).join(", ") || "—"}`, `Health literacy: ${String(patient.health_literacy ?? "—")}`, `Disposition: ${String(patient.disposition ?? "—")}`, `Visit planned: ${patient.expected_num_encounters ?? "?"} · recorded: ${bundle.encounters.length}`].filter(Boolean),
      }),
      x: 0,
      y: 0,
      height: 28,
    },
  ];
  conditions.names.forEach(({ id, name, listed }, i) => {
    nodes.push({
      ...pendingNode(id, "condition", "gutter", shorten(name, 30), GUTTER_WIDTH, {
        title: name,
        dashed: !listed,
        detail: [listed ? "Long-term condition on the patient's list" : "Intercurrent illness: mentioned by an event or a chat, not on the long-term list"],
      }),
      x: 0,
      y: 36 + i * (NODE_HEIGHT + 6),
      height: NODE_HEIGHT,
    });
  });
  return { nodes, height: 36 + conditions.names.length * (NODE_HEIGHT + 6) };
}

/** Builds the positioned linkage graph for one patient. */
export function buildLinkageGraph(bundle: PatientBundle, options: LinkageOptions): LinkageGraph {
  const build = new Builder();
  const conditions = new Conditions(bundle.patient.medical_conditions ?? []);
  const events = addEvents(build, bundle, conditions);
  const visits = addEncounters(build, bundle, events);
  addSessions(build, bundle, options, { conditions, visits, events });
  const { xOf, ticks } = timeAxis(build.pending.map((p) => p.days));
  const placed = placeInLanes(build.pending, xOf);
  const gutter = gutterNodes(bundle, conditions);
  const warned = new Set(build.issues.flatMap((issue) => (issue.severity === "error" ? issue.nodeIds : [])));
  const nodes = [...gutter.nodes, ...placed.nodes].map((node) => (warned.has(node.id) ? { ...node, warn: true } : node));
  return { nodes, edges: build.edges, issues: build.issues, lanes: placed.lanes, ticks, width: LEFT + TIME_WIDTH + RIGHT_MARGIN, gutterHeight: gutter.height };
}
