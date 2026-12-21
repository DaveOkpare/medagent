/**
 * The patient map: biodata -> encounters -> their labs, imaging studies and
 * prescriptions, and the chat segments that cite them. Pure: it takes a
 * patient bundle plus the citations the imported conversations make, and
 * returns positioned nodes and edges for the SVG view.
 *
 * Time runs left to right (oldest encounter first). Segments sit above the
 * encounters they cite; an edge that points at an encounter dated after the
 * chat is flagged, because a chat cannot know about a visit that has not
 * happened yet.
 */
import type { Citation } from "./citations.ts";
import { itemAnchor, encounterPath } from "./documents.ts";
import type { PatientBundle } from "./types.ts";

export type MapNodeKind = "patient" | "encounter" | "lab" | "imaging" | "medication" | "segment";

export interface MapNode {
  id: string;
  kind: MapNodeKind;
  label: string;
  sublabel: string;
  x: number;
  y: number;
  width: number;
  height: number;
  /** True for a lab panel with an abnormal result. */
  warn: boolean;
  /** The app page that shows this record, if it has one. */
  href: string | null;
  detail: string[];
}

export type MapEdgeKind = "spine" | "has" | "linked" | "opened";

export interface MapEdge {
  from: string;
  to: string;
  kind: MapEdgeKind;
  /** The chat cites something dated after it. */
  future: boolean;
}

export interface PatientMap {
  nodes: MapNode[];
  edges: MapEdge[];
  width: number;
  height: number;
}

const COLUMN_WIDTH = 190;
const LEFT_MARGIN = 230;
const ENCOUNTER_Y = 250;
const ENCOUNTER_HEIGHT = 56;
const ITEM_START_Y = ENCOUNTER_Y + 96;
const ITEM_HEIGHT = 26;
const ITEM_GAP = 6;
const SEGMENT_LANES = 3;
const SEGMENT_LANE_HEIGHT = 58;
const SEGMENT_TOP = 24;
const SEGMENT_WIDTH = 150;
const SLACK_DAYS = 3;
const MAX_ITEMS_PER_ENCOUNTER = 9;

export interface MapOptions {
  /** Keys of conversations that exist (a segment link to one opens it). */
  conversationKeys: ReadonlySet<string>;
  citations: Citation[];
}

function itemId(eventIndex: number, kind: "lab" | "imaging" | "medication", position: number): string {
  return `${kind}:${eventIndex}:${position}`;
}

function shorten(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max - 1).trimEnd()}…`;
}

interface SegmentRef {
  id: string;
  sessionId: string;
  sessionKey: string;
  segmentId: string;
  label: string;
  outcome: string;
  offsetDays: number | null;
  linked: Set<number>;
  opened: Citation[];
  hasRecord: boolean;
}

function collectSegments(bundle: PatientBundle, options: MapOptions): SegmentRef[] {
  const refs: SegmentRef[] = [];
  for (const session of bundle.sessions) {
    const sessionKey = `${bundle.patient_id}_${session.session_id}`;
    const hasRecord = options.conversationKeys.has(sessionKey);
    for (const segment of session.segments) {
      const opened = options.citations.filter((c) => c.sessionKey === sessionKey && c.segmentId === segment.segment_id && c.how === "opened");
      const linked = new Set<number>(segment.linked_emr_event_indices ?? []);
      for (const citation of options.citations) {
        if (citation.sessionKey === sessionKey && citation.segmentId === segment.segment_id && citation.how === "linked") linked.add(citation.eventIndex);
      }
      if (linked.size === 0 && opened.length === 0) continue;
      refs.push({
        id: `segment:${sessionKey}:${segment.segment_id}`,
        sessionId: session.session_id,
        sessionKey,
        segmentId: segment.segment_id,
        label: `${session.session_id} · ${segment.segment_id}`,
        outcome: String(segment.specific_condition_name ?? segment.discussion_type ?? ""),
        offsetDays: session.offset_days,
        linked,
        opened,
        hasRecord,
      });
    }
  }
  return refs;
}

export function buildPatientMap(bundle: PatientBundle, options: MapOptions): PatientMap {
  const nodes: MapNode[] = [];
  const edges: MapEdge[] = [];
  const encounters = [...bundle.encounters].sort((a, b) => (a.offset_days ?? 0) - (b.offset_days ?? 0) || a.event_index - b.event_index);
  const columnOf = new Map<number, number>();
  encounters.forEach((encounter, i) => columnOf.set(encounter.event_index, LEFT_MARGIN + i * COLUMN_WIDTH));
  const offsetOf = new Map(encounters.map((e) => [e.event_index, e.offset_days]));
  const patient = bundle.patient;

  nodes.push({
    id: "patient",
    kind: "patient",
    label: patient.name,
    sublabel: `${patient.age} y · ${patient.sex} · ${patient.nationality ?? ""}`,
    x: 20,
    y: ENCOUNTER_Y - 14,
    width: 170,
    height: 84,
    warn: false,
    href: `/patients/${bundle.patient_id}`,
    detail: [
      `Conditions: ${(patient.medical_conditions ?? []).join(", ") || "none recorded"}`,
      `Occupation: ${patient.occupation ?? "—"}`,
      `Language: ${(patient.language ?? []).join(", ") || "—"}`,
      `Health literacy: ${String(patient.health_literacy ?? "—").replace(/\s*\(.*\)/, "")}`,
    ],
  });

  let deepest = ITEM_START_Y;
  encounters.forEach((encounter, i) => {
    const x = columnOf.get(encounter.event_index) ?? 0;
    const labs = encounter.lab_results ?? [];
    const diagnoses = (encounter.metadata.diagnoses ?? []).map((d) => d.name);
    const id = `encounter:${encounter.event_index}`;
    nodes.push({
      id,
      kind: "encounter",
      label: `Visit ${encounter.event_index}`,
      sublabel: shorten(diagnoses[0] ?? encounter.metadata.linked_condition ?? "", 24),
      x,
      y: ENCOUNTER_Y,
      width: 150,
      height: ENCOUNTER_HEIGHT,
      warn: false,
      href: encounterPath(bundle.patient_id, encounter.event_index),
      detail: [
        `${encounter.metadata.setting ?? "?"} · ${encounter.metadata.severity ?? "?"}`,
        ...diagnoses.map((d) => `Dx: ${d}`),
        `${labs.length} lab panels · ${(encounter.imaging_results ?? []).length} imaging · ${(encounter.medications ?? []).length} prescriptions`,
      ],
    });
    edges.push({ from: i === 0 ? "patient" : `encounter:${encounters[i - 1].event_index}`, to: id, kind: "spine", future: false });

    let row = 0;
    const addItem = (kind: "lab" | "imaging" | "medication", position: number, label: string, detail: string[], warn: boolean) => {
      if (row >= MAX_ITEMS_PER_ENCOUNTER) return;
      const y = ITEM_START_Y + row * (ITEM_HEIGHT + ITEM_GAP);
      deepest = Math.max(deepest, y + ITEM_HEIGHT);
      const node: MapNode = {
        id: itemId(encounter.event_index, kind, position),
        kind,
        label: shorten(label, 22),
        sublabel: "",
        x: x + 6,
        y,
        width: 138,
        height: ITEM_HEIGHT,
        warn,
        href: `${encounterPath(bundle.patient_id, encounter.event_index)}#${itemAnchor(kind, position)}`,
        detail,
      };
      nodes.push(node);
      edges.push({ from: id, to: node.id, kind: "has", future: false });
      row += 1;
    };
    labs.forEach((panel, p) => {
      const abnormal = panel.metrics.filter((m) => m.is_abnormal);
      addItem("lab", p, panel.panel_name, [panel.panel_name, ...abnormal.map((m) => `Abnormal: ${m.name} ${m.observed_value} (ref ${m.reference_range ?? "?"})`)], abnormal.length > 0);
    });
    (encounter.imaging_results ?? []).forEach((study, p) => addItem("imaging", p, `${study.modality ?? "Imaging"}`, [`${study.modality} — ${study.anatomical_site ?? ""}`, study.clinical_impression ?? ""], false));
    (encounter.medications ?? []).forEach((drug, p) => addItem("medication", p, `${drug.drug_name}`, [`${drug.drug_name} ${drug.dosage ?? ""} ${drug.dosage_unit ?? ""}`, `${drug.route ?? ""} ${drug.frequency ?? ""} ${drug.duration ?? ""}`], false));
  });

  const segments = collectSegments(bundle, options);
  const placed = placeSegments(segments, columnOf, encounters.map((e) => ({ index: e.event_index, offset: e.offset_days })));
  for (const { ref, x, lane } of placed) {
    const node: MapNode = {
      id: ref.id,
      kind: "segment",
      label: ref.label,
      sublabel: shorten(ref.outcome, 22),
      x,
      y: SEGMENT_TOP + lane * SEGMENT_LANE_HEIGHT,
      width: SEGMENT_WIDTH,
      height: 44,
      warn: false,
      href: ref.hasRecord ? `/chats/${ref.sessionKey}` : null,
      detail: [
        `Session ${ref.sessionId}, segment ${ref.segmentId}`,
        ref.outcome,
        ref.hasRecord ? "Conversation imported: open it to read the messages." : "No conversation imported for this session yet (segment metadata only).",
      ],
    };
    nodes.push(node);
    for (const eventIndex of ref.linked) {
      if (!columnOf.has(eventIndex)) continue;
      edges.push({ from: node.id, to: `encounter:${eventIndex}`, kind: "linked", future: isFuture(ref.offsetDays, offsetOf.get(eventIndex)) });
    }
    const seen = new Set<string>();
    for (const citation of ref.opened) {
      if (citation.kind === "encounter" || citation.position === null) continue;
      const target = itemId(citation.eventIndex, citation.kind, citation.position);
      if (seen.has(target) || !nodes.some((n) => n.id === target)) continue;
      seen.add(target);
      edges.push({ from: node.id, to: target, kind: "opened", future: isFuture(ref.offsetDays, offsetOf.get(citation.eventIndex)) });
    }
  }
  return { nodes, edges, width: LEFT_MARGIN + Math.max(encounters.length, 1) * COLUMN_WIDTH + 40, height: deepest + 60 };
}

function isFuture(sessionOffset: number | null, encounterOffset: number | null | undefined): boolean {
  if (sessionOffset === null || encounterOffset === null || encounterOffset === undefined) return false;
  return encounterOffset > sessionOffset + SLACK_DAYS;
}

/** Puts each segment above the encounters it cites, bumping to another lane when two would overlap. */
export function placeSegments(
  segments: SegmentRef[],
  columnOf: Map<number, number>,
  encounters: { index: number; offset: number | null }[],
): { ref: SegmentRef; x: number; lane: number }[] {
  const anchored = segments.map((ref) => {
    const columns = [...ref.linked, ...ref.opened.map((c) => c.eventIndex)].map((i) => columnOf.get(i)).filter((c): c is number => c !== undefined);
    const x = columns.length ? columns.reduce((a, b) => a + b, 0) / columns.length : columnFromTime(ref.offsetDays, columnOf, encounters);
    return { ref, x };
  });
  anchored.sort((a, b) => a.x - b.x || a.ref.id.localeCompare(b.ref.id));
  const laneEnds: number[] = Array.from({ length: SEGMENT_LANES }, () => Number.NEGATIVE_INFINITY);
  return anchored.map(({ ref, x }) => {
    let lane = laneEnds.findIndex((end) => x >= end);
    if (lane < 0) lane = laneEnds.indexOf(Math.min(...laneEnds));
    const left = Math.max(x, laneEnds[lane]);
    laneEnds[lane] = left + SEGMENT_WIDTH + 10;
    return { ref, x: left, lane };
  });
}

function columnFromTime(offset: number | null, columnOf: Map<number, number>, encounters: { index: number; offset: number | null }[]): number {
  const dated = encounters.filter((e) => e.offset !== null && columnOf.has(e.index));
  if (offset === null || dated.length === 0) return LEFT_MARGIN;
  const before = [...dated].reverse().find((e) => (e.offset ?? 0) <= offset);
  return (columnOf.get((before ?? dated[0]).index) ?? LEFT_MARGIN) + (before ? COLUMN_WIDTH / 2 : 0);
}
