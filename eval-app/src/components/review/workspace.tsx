"use client";

import { useCallback, useRef, useState } from "react";
import Link from "next/link";
import clsx from "clsx";
import {
  ArrowLeft,
  Check,
  CheckCircle2,
  ChevronDown,
  Cloud,
  CloudOff,
  Loader2,
  Plus,
  User,
  Terminal,
} from "lucide-react";
import type { ChatTurn, ReviewBundle, ReviewStatus, Role } from "@/lib/types";
import { ContextPanel } from "./context-panel";
import { TurnCard } from "./turn-card";

let uid = 0;
const nextId = () => `n${Date.now()}-${uid++}`;

function blankTurn(role: Role): ChatTurn {
  return {
    id: nextId(),
    turnIndex: 0,
    role,
    content: "",
    thought: role === "assistant" ? "" : null,
    segmentId: null,
    toolCalls: [],
    toolResults: [],
  };
}

type SaveState = "idle" | "saving" | "saved" | "error";

function InsertBar({ onInsert }: { onInsert: (role: Role) => void }) {
  return (
    <div className="group/insert relative flex h-6 items-center justify-center">
      <div className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-border opacity-0 transition-opacity group-hover/insert:opacity-100" />
      <div className="z-10 flex items-center gap-1 opacity-0 transition-opacity group-hover/insert:opacity-100">
        <button onClick={() => onInsert("user")} className="btn-ghost h-6 gap-1 px-2 text-[11px]">
          <User className="h-3 w-3 text-user" /> Patient
        </button>
        <button onClick={() => onInsert("assistant")} className="btn-ghost h-6 gap-1 px-2 text-[11px]">
          <Terminal className="h-3 w-3 text-ai" /> AI
        </button>
      </div>
    </div>
  );
}

export function ReviewWorkspace({ bundle }: { bundle: ReviewBundle }) {
  const { patient, encounterSummaries, objectives } = bundle;
  const [turns, setTurns] = useState<ChatTurn[]>(bundle.session.turns);
  const [status, setStatus] = useState<ReviewStatus>(bundle.session.reviewStatus);
  const [save, setSave] = useState<SaveState>("idle");
  const [showPrompt, setShowPrompt] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const persist = useCallback(
    (nextTurns: ChatTurn[], nextStatus: ReviewStatus) => {
      if (timer.current) clearTimeout(timer.current);
      setSave("saving");
      timer.current = setTimeout(async () => {
        try {
          const res = await fetch(`/api/sessions/${bundle.session.sessionId}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ turns: nextTurns, reviewStatus: nextStatus }),
          });
          setSave(res.ok ? "saved" : "error");
        } catch {
          setSave("error");
        }
      }, 700);
    },
    [bundle.session.sessionId],
  );

  // Any edit promotes an untouched session to in-progress and schedules a save.
  const commit = useCallback(
    (nextTurns: ChatTurn[]) => {
      const renumbered = nextTurns.map((t, i) => ({ ...t, turnIndex: i + 1 }));
      const nextStatus: ReviewStatus = status === "untouched" ? "in_progress" : status;
      setTurns(renumbered);
      setStatus(nextStatus);
      persist(renumbered, nextStatus);
    },
    [status, persist],
  );

  const updateTurn = (i: number, t: ChatTurn) => commit(turns.map((x, j) => (j === i ? t : x)));
  const deleteTurn = (i: number) => commit(turns.filter((_, j) => j !== i));
  const insertTurn = (i: number, role: Role) => {
    const next = [...turns];
    next.splice(i, 0, blankTurn(role));
    commit(next);
  };

  function markVerified() {
    setStatus("verified");
    persist(turns, "verified");
  }

  return (
    <div className="flex h-[calc(100vh-3.5rem)] flex-col">
      {/* Sub-header */}
      <div className="flex items-center gap-3 border-b border-border bg-surface px-4 py-2.5">
        <Link href="/" className="btn-subtle h-8 w-8 p-0" title="Back to queue">
          <ArrowLeft className="h-4 w-4" />
        </Link>
        <div className="min-w-0">
          <p className="truncate text-sm font-medium text-ink">{bundle.session.sessionId}</p>
          <p className="truncate text-xs text-ink-faint">
            {bundle.session.scenarioId} · {patient.name} · {turns.length} turns
          </p>
        </div>
        <div className="ml-auto flex items-center gap-3">
          <SaveIndicator state={save} />
          {status === "verified" ? (
            <span className="inline-flex items-center gap-1.5 rounded-lg bg-ok/10 px-3 py-1.5 text-sm font-medium text-ok">
              <CheckCircle2 className="h-4 w-4" /> Verified
            </span>
          ) : (
            <button onClick={markVerified} className="btn-primary h-9">
              <Check className="h-4 w-4" /> Mark verified
            </button>
          )}
        </div>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-[minmax(320px,380px)_1fr]">
        {/* Context */}
        <aside className="hidden min-h-0 overflow-hidden border-r border-border bg-surface md:block">
          <ContextPanel patient={patient} encounterSummaries={encounterSummaries} objectives={objectives} />
        </aside>

        {/* Transcript */}
        <section className="min-h-0 overflow-y-auto bg-canvas">
          <div className="mx-auto max-w-3xl px-4 py-5">
            {/* System prompt */}
            {bundle.session.systemPrompt && (
              <div className="mb-4 card overflow-hidden">
                <button
                  onClick={() => setShowPrompt((s) => !s)}
                  className="flex w-full items-center gap-2 px-4 py-2.5 text-left text-sm font-medium text-ink-muted"
                >
                  <Cloud className="h-4 w-4" /> System prompt
                  <ChevronDown className={clsx("ml-auto h-4 w-4 transition-transform", showPrompt && "rotate-180")} />
                </button>
                {showPrompt && (
                  <p className="border-t border-border px-4 py-3 text-[13px] leading-relaxed text-ink-muted">
                    {bundle.session.systemPrompt}
                  </p>
                )}
              </div>
            )}

            <InsertBar onInsert={(role) => insertTurn(0, role)} />
            {turns.map((turn, i) => (
              <div key={turn.id}>
                <TurnCard turn={turn} onChange={(t) => updateTurn(i, t)} onDelete={() => deleteTurn(i)} />
                <InsertBar onInsert={(role) => insertTurn(i + 1, role)} />
              </div>
            ))}

            {turns.length === 0 && (
              <div className="card p-8 text-center text-sm text-ink-muted">
                <p>This conversation is empty.</p>
                <div className="mt-3 flex justify-center gap-2">
                  <button onClick={() => insertTurn(0, "user")} className="btn-ghost">
                    <Plus className="h-4 w-4" /> Add patient turn
                  </button>
                  <button onClick={() => insertTurn(0, "assistant")} className="btn-ghost">
                    <Plus className="h-4 w-4" /> Add AI turn
                  </button>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

function SaveIndicator({ state }: { state: SaveState }) {
  if (state === "idle") return null;
  const map = {
    saving: { icon: <Loader2 className="h-3.5 w-3.5 animate-spin" />, text: "Saving…", c: "text-ink-muted" },
    saved: { icon: <Cloud className="h-3.5 w-3.5" />, text: "Saved", c: "text-ok" },
    error: { icon: <CloudOff className="h-3.5 w-3.5" />, text: "Save failed", c: "text-danger" },
  }[state];
  return (
    <span className={clsx("inline-flex items-center gap-1.5 text-xs font-medium", map.c)}>
      {map.icon}
      {map.text}
    </span>
  );
}
