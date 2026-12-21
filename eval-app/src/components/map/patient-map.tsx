"use client";

import Link from "next/link";
import { useMemo, useRef, useState } from "react";
import clsx from "clsx";
import { ExternalLink, Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import type { MapEdge, MapNode, MapNodeKind, PatientMap } from "@/lib/map-graph";

const KIND_LABEL: Record<MapNodeKind, string> = {
  patient: "Biodata",
  encounter: "Visits",
  lab: "Labs",
  imaging: "Imaging",
  medication: "Prescriptions",
  segment: "Chat segments",
};

const KIND_COLOR: Record<MapNodeKind, string> = {
  patient: "rgb(var(--accent))",
  encounter: "#3b82f6",
  lab: "#14b8a6",
  imaging: "#a855f7",
  medication: "#f59e0b",
  segment: "#ec4899",
};

const FILTERABLE: MapNodeKind[] = ["lab", "imaging", "medication", "segment"];
const MIN_SCALE = 0.4;
const MAX_SCALE = 2.5;
const ZOOM_STEP = 1.25;
const VIEW_WIDTH = 1000;
const VIEW_HEIGHT = 640;
const START_SCALE = 0.85;

function edgePath(from: MapNode, to: MapNode): string {
  const downward = to.y > from.y;
  const x1 = from.x + from.width / 2;
  const x2 = to.x + to.width / 2;
  const y1 = downward ? from.y + from.height : from.y;
  const y2 = downward ? to.y : to.y + to.height;
  if (from.kind === "patient") return `M${from.x + from.width},${from.y + from.height / 2} L${to.x},${to.y + to.height / 2}`;
  if (from.kind === "encounter" && to.kind === "encounter") return `M${from.x + from.width},${from.y + from.height / 2} L${to.x},${to.y + to.height / 2}`;
  const mid = (y1 + y2) / 2;
  return `M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2}`;
}

/** Interactive patient map: pan with the mouse, zoom with the buttons or the wheel, click a node to inspect it. */
export function PatientMapView({ map }: { map: PatientMap }) {
  const [hidden, setHidden] = useState<Set<MapNodeKind>>(new Set());
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [view, setView] = useState({ x: 8, y: 0, scale: START_SCALE });
  const fitScale = Math.min(1, VIEW_WIDTH / map.width, VIEW_HEIGHT / map.height);
  const drag = useRef<{ x: number; y: number; originX: number; originY: number } | null>(null);
  const byId = useMemo(() => new Map(map.nodes.map((n) => [n.id, n])), [map]);
  const selected = selectedId ? byId.get(selectedId) ?? null : null;

  const neighbours = useMemo(() => {
    const set = new Set<string>();
    if (!selectedId) return set;
    set.add(selectedId);
    for (const e of map.edges) {
      if (e.from === selectedId) set.add(e.to);
      if (e.to === selectedId) set.add(e.from);
    }
    return set;
  }, [map, selectedId]);

  const visibleEdge = (e: MapEdge) => {
    const a = byId.get(e.from);
    const b = byId.get(e.to);
    return !!a && !!b && !hidden.has(a.kind) && !hidden.has(b.kind);
  };
  const zoom = (factor: number) => setView((v) => ({ ...v, scale: Math.min(MAX_SCALE, Math.max(MIN_SCALE, v.scale * factor)) }));
  const toggle = (kind: MapNodeKind) => setHidden((h) => { const next = new Set(h); if (next.has(kind)) next.delete(kind); else next.add(kind); return next; });

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_320px]">
      <div className="card overflow-hidden">
        <div className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-2">
          {FILTERABLE.map((kind) => (
            <button key={kind} type="button" onClick={() => toggle(kind)} aria-pressed={!hidden.has(kind)} className={clsx("chip", hidden.has(kind) && "opacity-45")}>
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: KIND_COLOR[kind] }} />
              {KIND_LABEL[kind]}
            </button>
          ))}
          <span className="chip"><span className="h-2.5 w-2.5 rounded-full border-2 border-rose-500" />Abnormal result</span>
          <span className="chip"><span className="h-0 w-4 border-t-2 border-dashed border-amber-500" />Cites a later visit</span>
          <div className="ml-auto flex items-center gap-1">
            <button type="button" className="btn-icon" onClick={() => zoom(1 / ZOOM_STEP)} aria-label="Zoom out"><ZoomOut className="h-4 w-4" /></button>
            <button type="button" className="btn-icon" onClick={() => zoom(ZOOM_STEP)} aria-label="Zoom in"><ZoomIn className="h-4 w-4" /></button>
            <button type="button" className="btn-icon" onClick={() => setView({ x: 0, y: 0, scale: fitScale })} aria-label="Fit the whole map" title="Fit the whole map"><Maximize2 className="h-4 w-4" /></button>
          </div>
        </div>
        <svg
          role="img"
          aria-label="Map of the patient's records and the chats that cite them"
          className="block h-[620px] w-full cursor-grab touch-none select-none bg-surface-2/40 active:cursor-grabbing"
          viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
          onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, originX: view.x, originY: view.y }; }}
          onPointerMove={(e) => {
            if (!drag.current) return;
            const unitsPerPixel = VIEW_WIDTH / e.currentTarget.getBoundingClientRect().width;
            const dx = (e.clientX - drag.current.x) * unitsPerPixel;
            const dy = (e.clientY - drag.current.y) * unitsPerPixel;
            setView((v) => ({ ...v, x: drag.current!.originX + dx, y: drag.current!.originY + dy }));
          }}
          onPointerUp={() => { drag.current = null; }}
          onPointerLeave={() => { drag.current = null; }}
          onWheel={(e) => zoom(e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP)}
          onClick={(e) => { if (e.target === e.currentTarget) setSelectedId(null); }}
        >
          <g transform={`translate(${view.x} ${view.y}) scale(${view.scale})`}>
            {map.edges.filter(visibleEdge).map((edge) => {
              const a = byId.get(edge.from)!;
              const b = byId.get(edge.to)!;
              const dim = selectedId !== null && !(neighbours.has(edge.from) && neighbours.has(edge.to));
              return (
                <path
                  key={`${edge.from}>${edge.to}`}
                  d={edgePath(a, b)}
                  fill="none"
                  stroke={edge.future ? "#f59e0b" : edge.kind === "opened" || edge.kind === "linked" ? KIND_COLOR.segment : "rgb(var(--ink-faint))"}
                  strokeWidth={edge.kind === "spine" ? 2.5 : 1.5}
                  strokeDasharray={edge.future ? "5 4" : edge.kind === "opened" ? "2 3" : undefined}
                  opacity={dim ? 0.12 : 0.85}
                />
              );
            })}
            {map.nodes.filter((n) => !hidden.has(n.kind)).map((node) => (
              <MapNodeShape key={node.id} node={node} selected={node.id === selectedId} dim={selectedId !== null && !neighbours.has(node.id)} onSelect={() => setSelectedId(node.id)} />
            ))}
          </g>
        </svg>
        <p className="border-t border-border px-3 py-2 text-xs text-ink-muted">Drag to pan, scroll or use the buttons to zoom, click a box for details. Pink lines are chats: dotted = a document the assistant opened, solid = a visit the segment is about.</p>
      </div>
      <Inspector node={selected} />
    </div>
  );
}

function MapNodeShape({ node, selected, dim, onSelect }: { node: MapNode; selected: boolean; dim: boolean; onSelect: () => void }) {
  const color = KIND_COLOR[node.kind];
  const compact = node.height < 40;
  return (
    <g
      transform={`translate(${node.x} ${node.y})`}
      opacity={dim ? 0.3 : 1}
      className="cursor-pointer"
      role="button"
      tabIndex={0}
      aria-label={`${KIND_LABEL[node.kind]}: ${node.label}`}
      onClick={(e) => { e.stopPropagation(); onSelect(); }}
      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(); } }}
    >
      <rect width={node.width} height={node.height} rx={8} fill="rgb(var(--surface))" stroke={node.warn ? "#f43f5e" : color} strokeWidth={selected ? 3 : node.warn ? 2.5 : 1.5} />
      <rect width={5} height={node.height} rx={2} fill={color} />
      <text x={14} y={compact ? node.height / 2 + 4 : 22} fontSize={compact ? 11 : 13} fontWeight={600} fill="rgb(var(--ink))">{node.label}</text>
      {!compact && node.sublabel && <text x={14} y={40} fontSize={11} fill="rgb(var(--ink-muted))">{node.sublabel}</text>}
    </g>
  );
}

function Inspector({ node }: { node: MapNode | null }) {
  if (!node) {
    return (
      <aside className="card p-4 text-sm text-ink-muted">
        <h3 className="mb-2 font-semibold text-ink">Nothing selected</h3>
        <p>Click a visit, a result or a chat segment to see what it holds and open it. Pink chat boxes sit above the visits they talk about.</p>
      </aside>
    );
  }
  return (
    <aside className="card p-4 text-sm">
      <p className="text-xs uppercase tracking-wide text-ink-muted">{KIND_LABEL[node.kind]}</p>
      <h3 className="mt-0.5 text-base font-semibold text-ink">{node.label}</h3>
      <ul className="mt-3 space-y-1.5 text-ink-muted">
        {node.detail.filter(Boolean).map((line) => <li key={line}>{line}</li>)}
      </ul>
      {node.href && (
        <Link href={node.href} className="btn-primary mt-4 inline-flex items-center gap-1.5">
          Open <ExternalLink className="h-3.5 w-3.5" />
        </Link>
      )}
    </aside>
  );
}
