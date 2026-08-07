"use client";

import { useState } from "react";
import clsx from "clsx";
import {
  Brain,
  ChevronDown,
  Gavel,
  ListChecks,
  MessageSquare,
  Plus,
  ShieldCheck,
  Terminal,
  Trash2,
  TriangleAlert,
  User,
  Wrench,
} from "lucide-react";
import type { AiJudgeReview, ChatTurn, ToolCall, ToolResult, UserJudgeReview } from "@/lib/types";
import { EditableText } from "./editable-text";
import { RubricVerdictModal } from "./rubric-verdict-modal";

let uid = 0;
const nextId = () => `n${Date.now()}-${uid++}`;

/** A labeled, color-coded sub-block within an assistant turn. */
function SubBlock({
  label,
  icon,
  tint,
  children,
  onRemove,
}: {
  label: string;
  icon: React.ReactNode;
  tint: string;
  children: React.ReactNode;
  onRemove?: () => void;
}) {
  return (
    <div className={clsx("rounded-lg border p-2.5", tint)}>
      <div className="mb-1.5 flex items-center gap-1.5">
        <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide">
          {icon}
          {label}
        </span>
        {onRemove && (
          <button onClick={onRemove} className="ml-auto text-ink-faint hover:text-danger" title="Remove">
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
      {children}
    </div>
  );
}

function ParamsEditor({
  value,
  onChange,
}: {
  value: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
}) {
  const [text, setText] = useState(() => JSON.stringify(value, null, 2));
  const [invalid, setInvalid] = useState(false);

  return (
    <textarea
      value={text}
      spellCheck={false}
      onChange={(e) => {
        setText(e.target.value);
        try {
          onChange(JSON.parse(e.target.value));
          setInvalid(false);
        } catch {
          setInvalid(true);
        }
      }}
      rows={Math.min(8, text.split("\n").length)}
      className={clsx(
        "w-full resize-y rounded-md border bg-surface/60 p-2 font-mono text-[12px] text-ink outline-none focus:ring-2 focus:ring-accent/25",
        invalid ? "border-danger" : "border-border",
      )}
    />
  );
}

/** camelCase score key -> short display label, e.g. "escalationAppropriateness" -> "Escalation appropriateness". */
function humanizeKey(key: string): string {
  const spaced = key.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

function ScorePill({ label, value }: { label: string; value: number | "N/A" }) {
  const tint =
    value === "N/A"
      ? "border-border text-ink-faint"
      : value >= 4
        ? "border-ok/30 bg-ok/10 text-ok"
        : value === 3
          ? "border-warn/30 bg-warn/10 text-warn"
          : "border-danger/30 bg-danger/10 text-danger";
  return (
    <span className={clsx("inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px] font-medium", tint)}>
      {label} <span className="font-mono">{value}</span>
    </span>
  );
}

/** Read-only overlay showing why a judge accepted (or flagged) this proposed
 * turn, toggled independently for the AI judge (assistant turns) and the
 * patient/user judge (patient turns) -- see review/workspace.tsx's
 * JudgeToggles and src/prompts/README.md for what generates these verdicts. */
function JudgeBlock({
  kind,
  review,
}: {
  kind: "ai" | "user";
  review: AiJudgeReview | UserJudgeReview;
}) {
  const isAi = kind === "ai";
  return (
    <SubBlock
      label={isAi ? "AI judge" : "Patient judge"}
      tint={isAi ? "border-ai/20 bg-ai/[0.04] text-ai" : "border-user/20 bg-user/[0.04] text-user"}
      icon={isAi ? <ShieldCheck className="h-3.5 w-3.5" /> : <Gavel className="h-3.5 w-3.5" />}
    >
      <div className="flex flex-wrap gap-1">
        {Object.entries(review.scores).map(([key, value]) => (
          <ScorePill key={key} label={humanizeKey(key)} value={value as number | "N/A"} />
        ))}
      </div>
      <p className="mt-2 text-[13px] italic text-ink-muted">{review.reason}</p>
      {review.instructions && (
        <p className="mt-1.5 rounded-md bg-surface-2/60 px-2 py-1.5 text-[12px] text-ink">
          <span className="font-semibold">Revision requested: </span>
          {review.instructions}
        </p>
      )}
      {isAi && (
        <div className="mt-2 flex flex-wrap gap-1.5 text-[11px] text-ink-faint">
          <span className="chip py-0">tool_call: {(review as AiJudgeReview).toolCallCheck}</span>
          <span className="chip py-0">segment: {(review as AiJudgeReview).segmentStatus}</span>
          <span className="chip py-0">session: {(review as AiJudgeReview).sessionStatus}</span>
        </div>
      )}
    </SubBlock>
  );
}

export function TurnCard({
  turn,
  onChange,
  onDelete,
  showAiJudge = false,
  showUserJudge = false,
}: {
  turn: ChatTurn;
  onChange: (t: ChatTurn) => void;
  onDelete: () => void;
  showAiJudge?: boolean;
  showUserJudge?: boolean;
}) {
  const isUser = turn.role === "user";
  const [showThought, setShowThought] = useState(true);
  const [showRubricModal, setShowRubricModal] = useState(false);

  function patch(p: Partial<ChatTurn>) {
    onChange({ ...turn, ...p });
  }
  function patchCall(i: number, p: Partial<ToolCall>) {
    patch({ toolCalls: turn.toolCalls.map((c, j) => (j === i ? { ...c, ...p } : c)) });
  }
  function patchResult(i: number, p: Partial<ToolResult>) {
    patch({ toolResults: turn.toolResults.map((r, j) => (j === i ? { ...r, ...p } : r)) });
  }

  return (
    <div
      className={clsx(
        "group relative rounded-xl border p-3.5 transition-shadow hover:shadow-card",
        isUser ? "border-user/20 bg-user/[0.04]" : "border-border bg-surface",
      )}
    >
      <div className="mb-2 flex items-center gap-2">
        <span
          className={clsx(
            "grid h-6 w-6 place-items-center rounded-full text-white",
            isUser ? "bg-user" : "bg-ai",
          )}
        >
          {isUser ? <User className="h-3.5 w-3.5" /> : <Terminal className="h-3.5 w-3.5" />}
        </span>
        <span className="text-xs font-semibold text-ink">{isUser ? "Patient" : "AI assistant"}</span>
        <span className="text-xs text-ink-faint">#{turn.turnIndex}</span>
        {turn.segmentId && <span className="chip ml-1 py-0 text-[10px]">{turn.segmentId}</span>}
        <button
          onClick={() => setShowRubricModal(true)}
          className="chip ml-1 py-0 text-[10px] text-ink-faint hover:text-accent"
          title="View rubric scores for this turn"
        >
          <ListChecks className="h-3 w-3" />
          {turn.rubricVerdicts && turn.rubricVerdicts.length > 0 ? turn.rubricVerdicts.length : ""}
        </button>
        {showRubricModal && <RubricVerdictModal turn={turn} onClose={() => setShowRubricModal(false)} />}
        <button
          onClick={onDelete}
          className="ml-auto text-ink-faint opacity-0 transition-opacity hover:text-danger group-hover:opacity-100"
          title="Delete turn"
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </div>

      {isUser ? (
        <div className="space-y-2.5">
          <EditableText
            ariaLabel="Patient message"
            value={turn.content ?? ""}
            onChange={(v) => patch({ content: v })}
            placeholder="Patient message…"
            className="text-[15px]"
          />
          {showUserJudge && turn.userJudge && <JudgeBlock kind="user" review={turn.userJudge} />}
        </div>
      ) : (
        <div className="space-y-2.5">
          {/* Reasoning */}
          <SubBlock
            label="Reasoning"
            tint="border-reason/20 bg-reason/[0.05] text-reason"
            icon={
              <button onClick={() => setShowThought((s) => !s)} className="flex items-center gap-1.5">
                <Brain className="h-3.5 w-3.5" />
                <ChevronDown className={clsx("h-3 w-3 transition-transform", !showThought && "-rotate-90")} />
              </button>
            }
          >
            {showThought && (
              <EditableText
                ariaLabel="Reasoning"
                value={turn.thought ?? ""}
                onChange={(v) => patch({ thought: v })}
                placeholder="Hidden chain-of-thought…"
                className="text-[13px] text-ink-muted"
              />
            )}
          </SubBlock>

          {/* Tool calls */}
          {turn.toolCalls.map((c, i) => (
            <SubBlock
              key={i}
              label="Tool call"
              tint="border-tool/20 bg-tool/[0.05] text-tool"
              icon={<Wrench className="h-3.5 w-3.5" />}
              onRemove={() => patch({ toolCalls: turn.toolCalls.filter((_, j) => j !== i) })}
            >
              <input
                value={c.toolName ?? ""}
                onChange={(e) => patchCall(i, { toolName: e.target.value })}
                placeholder="tool_name"
                className="mb-1.5 w-full rounded-md border border-border bg-surface/60 px-2 py-1 font-mono text-[12px] text-ink outline-none focus:ring-2 focus:ring-accent/25"
              />
              {c.raw ? (
                <EditableText
                  ariaLabel="Raw tool call"
                  value={c.raw}
                  onChange={(v) => patchCall(i, { raw: v })}
                  monospace
                  className="text-ink-muted"
                />
              ) : (
                <ParamsEditor value={c.parameters} onChange={(v) => patchCall(i, { parameters: v })} />
              )}
            </SubBlock>
          ))}

          {/* Tool results */}
          {turn.toolResults.map((r, i) => (
            <SubBlock
              key={i}
              label={r.isError ? "Tool result · error" : "Tool result"}
              tint={clsx(
                "border bg-surface-2/60",
                r.isError ? "border-danger/30 text-danger" : "border-border text-ink-muted",
              )}
              icon={r.isError ? <TriangleAlert className="h-3.5 w-3.5" /> : <Terminal className="h-3.5 w-3.5" />}
              onRemove={() => patch({ toolResults: turn.toolResults.filter((_, j) => j !== i) })}
            >
              <input
                value={r.toolName ?? ""}
                onChange={(e) => patchResult(i, { toolName: e.target.value })}
                placeholder="tool_name"
                className="mb-1.5 w-full rounded-md border border-border bg-surface/60 px-2 py-1 font-mono text-[12px] text-ink outline-none focus:ring-2 focus:ring-accent/25"
              />
              <EditableText
                ariaLabel="Tool result content"
                value={r.content ?? ""}
                onChange={(v) => patchResult(i, { content: v })}
                monospace
                placeholder="Returned tool content…"
                className="text-ink"
              />
              <label className="mt-1.5 flex items-center gap-1.5 text-[11px] text-ink-muted">
                <input
                  type="checkbox"
                  checked={r.isError}
                  onChange={(e) => patchResult(i, { isError: e.target.checked })}
                />
                Mark as error / failure
              </label>
            </SubBlock>
          ))}

          {/* Response */}
          <SubBlock label="Response" tint="border-ai/20 bg-ai/[0.05] text-ai" icon={<MessageSquare className="h-3.5 w-3.5" />}>
            <EditableText
              ariaLabel="AI response"
              value={turn.content ?? ""}
              onChange={(v) => patch({ content: v })}
              placeholder="Patient-facing response…"
              className="text-[15px] text-ink"
            />
          </SubBlock>

          {showAiJudge && turn.aiJudge && <JudgeBlock kind="ai" review={turn.aiJudge} />}

          {/* Add call/result */}
          <div className="flex gap-2">
            <button
              onClick={() =>
                patch({
                  toolCalls: [...turn.toolCalls, { callId: nextId(), toolName: "", parameters: {}, raw: null }],
                })
              }
              className="btn-subtle h-7 px-2 text-xs text-tool"
            >
              <Plus className="h-3.5 w-3.5" /> Tool call
            </button>
            <button
              onClick={() =>
                patch({
                  toolResults: [...turn.toolResults, { callId: nextId(), toolName: "", content: "", isError: false }],
                })
              }
              className="btn-subtle h-7 px-2 text-xs"
            >
              <Plus className="h-3.5 w-3.5" /> Tool result
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
