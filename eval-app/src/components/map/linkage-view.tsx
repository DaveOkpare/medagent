"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import clsx from "clsx";
import { AlertTriangle, CheckCircle2, ExternalLink, Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { laneTops, OPTIONAL_LANES, type LaneId, type LinkageEdge, type LinkageGraph, type LinkageKind, type LinkageNode } from "@/lib/linkage-graph";
import { useViewport } from "./use-viewport";

const VIEW_WIDTH = 1000;
const VIEW_HEIGHT = 640;
const AXIS_HEIGHT = 30;
const GUTTER_GAP = 14;

const KIND_LABEL: Record<LinkageKind, string> = {
  patient: "Patient biodata",
  condition: "Condition",
  event: "Planned event",
  encounter: "EMR visit",
  finding: "Diagnosis, lab, imaging or drug",
  session: "Chat session",
  segment: "Chat segment",
  rubric: "Segment rubric criterion",
};

/** Same hues as the cohort viz, with a text colour that reads on each. */
const KIND_STYLE: Record<LinkageKind, { fill: string; text: string }> = {
  patient: { fill: "#c9a227", text: "#1a1405" },
  condition: { fill: "#b06fd6", text: "#ffffff" },
  event: { fill: "#4c9aff", text: "#04122b" },
  encounter: { fill: "#2ec4a6", text: "#03221c" },
  finding: { fill: "#7f8fa4", text: "#0b1220" },
  session: { fill: "#f0883e", text: "#2b1202" },
  segment: { fill: "#8b97a6", text: "#0b1220" },
  rubric: { fill: "#d06fa0", text: "#2b0a1b" },
};

const LEGEND: LinkageKind[] = ["patient", "condition", "event", "encounter", "finding", "session", "segment", "rubric"];
const FUTURE_COLOR = "#f2545b";

const EDGE_STYLE: Record<LinkageEdge["kind"], { color: string; width: number; opacity: number }> = {
  realises: { color: "#4c9aff", width: 1, opacity: 0.55 },
  found: { color: "#7f8fa4", width: 0.8, opacity: 0.45 },
  cites_emr: { color: "#2ec4a6", width: 1.1, opacity: 0.6 },
  cites_session: { color: "#f0883e", width: 1.1, opacity: 0.6 },
  segment: { color: "#8b97a6", width: 0.8, opacity: 0.4 },
  graded_by: { color: "#d06fa0", width: 0.8, opacity: 0.5 },
  about: { color: "#b06fd6", width: 0.7, opacity: 0.3 },
  discusses: { color: "#b06fd6", width: 0.7, opacity: 0.3 },
};
const CONDITION_EDGES = new Set<LinkageEdge["kind"]>(["about", "discusses"]);

interface Placed extends LinkageNode {
  top: number;
}

function edgePath(from: Placed, to: Placed): string {
  if (from.kind === "condition" || to.kind === "condition") {
    const condition = from.kind === "condition" ? from : to;
    const other = condition === from ? to : from;
    const startX = condition.x + condition.width;
    const startY = condition.top + condition.height / 2;
    const endX = other.x;
    const endY = other.top + other.height / 2;
    const midX = (startX + endX) / 2;
    return `M${startX},${startY} C${midX},${startY} ${midX},${endY} ${endX},${endY}`;
  }
  const downward = to.top >= from.top;
  const x1 = from.x + from.width / 2;
  const x2 = to.x + to.width / 2;
  const y1 = downward ? from.top + from.height : from.top;
  const y2 = downward ? to.top : to.top + to.height;
  const midY = (y1 + y2) / 2;
  return `M${x1},${y1} C${x1},${midY} ${x2},${midY} ${x2},${y2}`;
}

function placeNodes(graph: LinkageGraph, hidden: ReadonlySet<LaneId>): { nodes: Placed[]; height: number; laneTopsById: Map<LaneId, number> } {
  const { tops, height } = laneTops(graph.lanes, hidden);
  const nodes: Placed[] = [];
  for (const node of graph.nodes) {
    if (node.lane === "gutter") nodes.push({ ...node, top: node.y });
    else if (tops.has(node.lane)) nodes.push({ ...node, top: (tops.get(node.lane) ?? 0) + node.y });
  }
  return { nodes, height: Math.max(height, graph.gutterHeight), laneTopsById: tops };
}

/** The schematic: records, chat seeds and the references between them on one time axis. */
export function LinkageView({ graph }: { graph: LinkageGraph }) {
  const [hiddenLanes, setHiddenLanes] = useState<Set<LaneId>>(new Set(OPTIONAL_LANES));
  const [conditionLinks, setConditionLinks] = useState(true);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const placed = useMemo(() => placeNodes(graph, hiddenLanes), [graph, hiddenLanes]);
  const contentHeight = placed.height + AXIS_HEIGHT;
  const fitScale = Math.min(1, VIEW_WIDTH / graph.width, VIEW_HEIGHT / contentHeight);
  const { view, setView, zoomIn, zoomOut, handlers } = useViewport({ x: 0, y: 0, scale: fitScale }, VIEW_WIDTH);
  const byId = useMemo(() => new Map(placed.nodes.map((n) => [n.id, n])), [placed]);
  const selected = selectedId ? byId.get(selectedId) ?? null : null;

  const neighbours = useMemo(() => {
    const set = new Set<string>();
    if (!selectedId) return set;
    set.add(selectedId);
    for (const e of graph.edges) {
      if (e.from === selectedId) set.add(e.to);
      if (e.to === selectedId) set.add(e.from);
    }
    return set;
  }, [graph, selectedId]);

  const toggleLane = (lane: LaneId) =>
    setHiddenLanes((current) => {
      const next = new Set(current);
      if (next.has(lane)) next.delete(lane);
      else next.add(lane);
      return next;
    });

  const shownEdges = graph.edges.filter((e) => byId.has(e.from) && byId.has(e.to) && (conditionLinks || !CONDITION_EDGES.has(e.kind)));
  const errors = graph.issues.filter((i) => i.severity === "error").length;

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_320px]">
      <div className="card overflow-hidden">
        <div className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-2">
          <button type="button" aria-pressed={conditionLinks} onClick={() => setConditionLinks((v) => !v)} className={clsx("chip", !conditionLinks && "opacity-45")}>Condition links</button>
          {OPTIONAL_LANES.map((lane) => (
            <button key={lane} type="button" aria-pressed={!hiddenLanes.has(lane)} onClick={() => toggleLane(lane)} className={clsx("chip", hiddenLanes.has(lane) && "opacity-45")}>
              {lane === "findings" ? "EMR detail (labs, imaging, drugs)" : "Rubrics"}
            </button>
          ))}
          <div className="ml-auto flex items-center gap-1">
            <button type="button" className="btn-icon" onClick={zoomOut} aria-label="Zoom out"><ZoomOut className="h-4 w-4" /></button>
            <button type="button" className="btn-icon" onClick={zoomIn} aria-label="Zoom in"><ZoomIn className="h-4 w-4" /></button>
            <button type="button" className="btn-icon" onClick={() => setView({ x: 0, y: 0, scale: fitScale })} aria-label="Fit the whole schematic" title="Fit the whole schematic"><Maximize2 className="h-4 w-4" /></button>
          </div>
        </div>
        <div className="flex flex-wrap gap-x-3 gap-y-1 border-b border-border px-3 py-1.5 text-[11px] text-ink-muted">
          {LEGEND.map((kind) => (
            <span key={kind} className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: KIND_STYLE[kind].fill }} />{KIND_LABEL[kind].split(",")[0].split(" or ")[0]}</span>
          ))}
          <span className="inline-flex items-center gap-1"><span className="h-0 w-4 border-t-2 border-dashed" style={{ borderColor: FUTURE_COLOR }} />Cites something dated after the chat</span>
        </div>
        <svg
          role="img"
          aria-label="Schematic of the patient's records, chats and the references between them"
          className="block h-[640px] w-full cursor-grab touch-none select-none bg-surface-2/40 active:cursor-grabbing"
          viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
          {...handlers}
          onClick={(e) => { if (e.target === e.currentTarget) setSelectedId(null); }}
        >
          <g transform={`translate(${view.x} ${view.y}) scale(${view.scale})`}>
            <LaneBands graph={graph} hidden={hiddenLanes} tops={placed.laneTopsById} bottom={placed.height} />
            {shownEdges.map((edge) => {
              const style = EDGE_STYLE[edge.kind];
              const dim = selectedId !== null && !(neighbours.has(edge.from) && neighbours.has(edge.to));
              return (
                <path
                  key={`${edge.kind}:${edge.from}>${edge.to}`}
                  d={edgePath(byId.get(edge.from)!, byId.get(edge.to)!)}
                  fill="none"
                  stroke={edge.future ? FUTURE_COLOR : style.color}
                  strokeWidth={edge.future ? 1.6 : style.width}
                  strokeDasharray={edge.future ? "5 3" : undefined}
                  opacity={dim ? 0.07 : edge.future ? 0.95 : style.opacity}
                />
              );
            })}
            {placed.nodes.map((node) => (
              <NodeShape key={node.id} node={node} selected={node.id === selectedId} dim={selectedId !== null && !neighbours.has(node.id)} onSelect={() => setSelectedId(node.id)} />
            ))}
          </g>
        </svg>
        <p className="border-t border-border px-3 py-2 text-xs text-ink-muted">Time runs left to right, oldest first. Drag to pan, scroll to zoom, click a box to see what it holds and what it links to. Red dashed lines are references that point forward in time.</p>
      </div>
      <aside className="space-y-4">
        <Inspector node={selected} />
        <Checks graph={graph} errors={errors} onSelect={(id) => setSelectedId(id)} />
      </aside>
    </div>
  );
}

function LaneBands({ graph, hidden, tops, bottom }: { graph: LinkageGraph; hidden: ReadonlySet<LaneId>; tops: Map<LaneId, number>; bottom: number }) {
  const left = graph.ticks[0]?.x ?? 0;
  const width = graph.width - left + GUTTER_GAP;
  return (
    <g>
      {graph.lanes.filter((lane) => !hidden.has(lane.id)).map((lane, i) => (
        <g key={lane.id}>
          <rect x={left - GUTTER_GAP} y={tops.get(lane.id)} width={width} height={lane.height} fill="rgb(var(--surface))" opacity={i % 2 === 0 ? 0.7 : 0.35} rx={6} />
          <text x={left - GUTTER_GAP + 6} y={(tops.get(lane.id) ?? 0) + 11} fontSize={9} fontWeight={600} letterSpacing={0.6} fill="rgb(var(--ink-faint))">{lane.label.toUpperCase()}</text>
        </g>
      ))}
      {graph.ticks.map((tick) => (
        <g key={tick.x}>
          <line x1={tick.x} x2={tick.x} y1={0} y2={bottom} stroke="rgb(var(--border))" strokeDasharray="2 4" />
          <text x={tick.x} y={bottom + 16} fontSize={10} textAnchor="middle" fill="rgb(var(--ink-muted))">{tick.label}</text>
        </g>
      ))}
    </g>
  );
}

function NodeShape({ node, selected, dim, onSelect }: { node: Placed; selected: boolean; dim: boolean; onSelect: () => void }) {
  const style = KIND_STYLE[node.kind];
  const stroke = node.warn ? FUTURE_COLOR : selected ? "rgb(var(--ink))" : style.fill;
  return (
    <g
      transform={`translate(${node.x} ${node.top})`}
      opacity={dim ? 0.25 : 1}
      className="cursor-pointer"
      role="button"
      tabIndex={0}
      aria-label={`${KIND_LABEL[node.kind]}: ${node.title}`}
      onClick={(e) => { e.stopPropagation(); onSelect(); }}
      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(); } }}
    >
      <title>{node.title}</title>
      <rect
        width={node.width}
        height={node.height}
        rx={3}
        fill={node.dashed ? "rgb(var(--surface))" : style.fill}
        stroke={stroke}
        strokeWidth={node.warn || selected ? 2 : 1}
        strokeDasharray={node.dashed ? "3 2" : undefined}
      />
      <text x={node.width / 2} y={node.height / 2 + 3} fontSize={node.kind === "patient" ? 11 : 9} fontWeight={node.kind === "patient" ? 700 : 600} textAnchor="middle" fill={node.dashed ? "rgb(var(--ink))" : style.text} pointerEvents="none">{node.label}</text>
    </g>
  );
}

function Inspector({ node }: { node: Placed | null }) {
  if (!node) {
    return (
      <div className="card p-4 text-sm text-ink-muted">
        <h3 className="mb-2 font-semibold text-ink">Nothing selected</h3>
        <p>Click any box: a visit shows its diagnoses and results, a chat segment shows what it cites, and the lines light up.</p>
      </div>
    );
  }
  return (
    <div className="card p-4 text-sm">
      <p className="text-xs uppercase tracking-wide text-ink-muted">{KIND_LABEL[node.kind]}</p>
      <h3 className="mt-0.5 text-base font-semibold text-ink">{node.title}</h3>
      <ul className="mt-3 space-y-1.5 text-ink-muted">
        {node.detail.filter(Boolean).map((line) => <li key={line}>{line}</li>)}
      </ul>
      {node.href && (
        <Link href={node.href} className="btn-primary mt-4 inline-flex items-center gap-1.5">
          Open <ExternalLink className="h-3.5 w-3.5" />
        </Link>
      )}
    </div>
  );
}

function Checks({ graph, errors, onSelect }: { graph: LinkageGraph; errors: number; onSelect: (id: string) => void }) {
  return (
    <div className="card p-4 text-sm">
      <h3 className="mb-2 flex items-center gap-2 font-semibold text-ink">
        {graph.issues.length === 0 ? <CheckCircle2 className="h-4 w-4 text-ok" /> : <AlertTriangle className="h-4 w-4 text-warn" />}
        Reference checks
        <span className="ml-auto text-xs font-normal text-ink-muted">{errors} errors · {graph.issues.length - errors} warnings</span>
      </h3>
      {graph.issues.length === 0 ? (
        <p className="text-ink-muted">Every chat cites records that exist and had already happened.</p>
      ) : (
        <ul className="max-h-64 space-y-1.5 overflow-auto">
          {graph.issues.map((issue, i) => (
            <li key={`${issue.code}:${i}`}>
              <button type="button" onClick={() => onSelect(issue.nodeIds[0])} className="w-full rounded-md px-2 py-1 text-left hover:bg-surface-2">
                <span className={clsx("mr-1.5 text-[11px] font-semibold uppercase", issue.severity === "error" ? "text-danger" : "text-warn")}>{issue.code.replaceAll("_", " ")}</span>
                <span className="text-ink-muted">{issue.message}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-3 text-xs text-ink-faint">Clinical coherence checks (doses, ages, sex, dates) stay in the cohort viz tool.</p>
    </div>
  );
}
