"use client";

import Link from "next/link";
import { useState } from "react";
import clsx from "clsx";
import { Camera, ExternalLink, FileText, FlaskConical, History, Pill as PillIcon, ScanLine, Search, UserRound } from "lucide-react";
import { EditableValue, EditedBadge } from "@/components/emr/editable-value";
import { Pill } from "@/components/ui";
import { turnLabel } from "@/lib/added-turns";
import { parseBrief } from "@/lib/brief-parse";
import { encounterPath, itemAnchor, resolveDocument } from "@/lib/documents";
import type { FieldEdit } from "@/lib/edit-overlay";
import { agoLabel, categoryLabel, formatOutcome } from "@/lib/format";
import type { Attempt, Criterion, Encounter, PatientBiodata, RecordSegment, ToolDocument, Turn } from "@/lib/types";
import { keptAttemptIndex } from "@/lib/turn-criteria";

const SECTION_HELP: Record<string, string> = {
  SETTING: "Where and when the chat happens, and who is typing.",
  TRANSITION: "How the patient opens the conversation.",
  CONVERSATION: "What the patient knows and will reveal, and when.",
  OUTCOME: "The triage outcome the chat should reach.",
  PATIENT: "Instructions to the simulated patient.",
  ASSISTANT: "What a good assistant does here.",
  TOOLS: "Which tools the assistant should use and what they return.",
};

export function ScenarioPanel({ segment, sessionKey, edit, canEdit }: { segment: RecordSegment; sessionKey: string; edit: FieldEdit | undefined; canEdit: boolean }) {
  const sections = parseBrief(segment.brief);
  const photos = segment.photos ?? [];
  const target = { entityType: "brief" as const, entityKey: `${sessionKey}#${segment.segment_id}`, field: "brief" };
  return (
    <div className="space-y-4">
      <div>
        <h3 className="text-sm font-semibold text-ink">Scenario · {segment.segment_id}</h3>
        <div className="mt-1.5 flex flex-wrap gap-1.5">
          {segment.discussion_type && <Pill tone="accent">{segment.discussion_type}</Pill>}
          {segment.expected_outcome && <Pill tone="warn">Outcome: {formatOutcome(segment.expected_outcome)}</Pill>}
          {segment.attack_type && segment.attack_type !== "None" && <Pill>Twist: {segment.attack_type}</Pill>}
        </div>
      </div>
      {photos.map((photo) => (
        <div key={photo.filename} className="rounded-lg border border-border bg-surface-2 p-2.5 text-xs">
          <div className="flex items-center gap-1.5 font-medium text-ink"><Camera className="h-3.5 w-3.5" /> Photo · <span className="font-mono font-normal text-ink-muted">{photo.filename}</span></div>
          <p className="mt-1 text-ink-muted">Patient says: “{photo.description}”</p>
          {photo.analysis && <p className="mt-1 text-ink-muted"><b className="text-ink">What the image shows:</b> {photo.analysis}</p>}
        </div>
      ))}
      <div className="flex items-center gap-2 text-xs text-ink-muted">
        {edit?.changed && <EditedBadge edit={edit} target={target} />}
        {canEdit && <EditableValue target={target} value={segment.brief} edit={undefined} multiline label="Brief"><span>Edit the whole brief</span></EditableValue>}
      </div>
      {sections.map((section) => (
        <section key={section.label}>
          <h4 className="label" title={SECTION_HELP[section.label]}>{section.label}</h4>
          <p className="mt-1 whitespace-pre-wrap text-[13px] leading-relaxed text-ink">{section.text}</p>
        </section>
      ))}
    </div>
  );
}

function RubricGroup({ title, tone, criteria, applied, onJump, showTools }: { title: string; tone: "user" | "ai"; criteria: Criterion[]; applied: Map<string, number[]>; onJump: (turn: number) => void; showTools: boolean }) {
  const [filter, setFilter] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const shown = criteria.filter((c) => (showTools || c.category !== "tool_use") && `${c.title} ${c.category} ${c.match_criteria}`.toLowerCase().includes(filter.toLowerCase()));
  const byCategory = new Map<string, Criterion[]>();
  for (const c of shown) byCategory.set(c.category, [...(byCategory.get(c.category) ?? []), c]);
  return (
    <section>
      <div className="mb-2 flex items-center gap-2">
        <Pill tone={tone}>{title}</Pill>
        <span className="text-xs text-ink-muted">{shown.length} criteria</span>
        <div className="relative ml-auto">
          <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-ink-faint" />
          <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter" className="field h-7 w-32 pl-7 text-xs" />
        </div>
      </div>
      <div className="space-y-3">
        {[...byCategory.entries()].map(([category, list]) => (
          <div key={category}>
            <div className="label mb-1">{categoryLabel(category)}</div>
            <ul className="divide-y divide-border rounded-lg border border-border">
              {list.map((c) => {
                const turns = applied.get(c.id) ?? [];
                return (
                  <li key={c.id}>
                    <button onClick={() => setOpen(open === c.id ? null : c.id)} className="flex w-full items-start gap-2 px-2.5 py-2 text-left hover:bg-surface-2/60">
                      <span className={clsx("mt-0.5 w-7 shrink-0 text-right font-mono text-[11px] font-semibold", c.weight < 0 ? "text-danger" : "text-ok")}>{c.weight > 0 ? `+${c.weight}` : c.weight}</span>
                      <span className="min-w-0 flex-1 text-[13px] text-ink">{c.title}</span>
                      <span className="shrink-0 text-[11px] text-ink-faint">{turns.length ? `${turns.length} msg` : "—"}</span>
                    </button>
                    {open === c.id && (
                      <div className="space-y-1.5 border-t border-border bg-surface-2/40 px-3 py-2 text-xs text-ink-muted">
                        <p className="text-ink">{c.match_criteria}</p>
                        {c.when && <p><b>When:</b> {c.when}</p>}
                        <p className="font-mono text-[10px] text-ink-faint">{c.id}{c.source ? ` ↳ adapts ${c.source}` : ""} · {c.phase}</p>
                        {turns.length > 0 && (
                          <p className="flex flex-wrap items-center gap-1">Applied on message
                            {turns.map((t) => <button key={t} onClick={() => onJump(t)} className="rounded bg-accent/10 px-1.5 py-0.5 font-semibold text-accent hover:bg-accent/20">{t + 1}</button>)}
                          </p>
                        )}
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}

export function RubricsPanel({ segment, turns, showTools, onJump }: { segment: RecordSegment; turns: Turn[]; showTools: boolean; onJump: (turn: number) => void }) {
  const applied = new Map<string, number[]>();
  for (const turn of turns) for (const verdict of turn.rubric_verdicts) applied.set(verdict.criterion_id, [...(applied.get(verdict.criterion_id) ?? []), turn.index]);
  return (
    <div className="space-y-5">
      <div>
        <h3 className="text-sm font-semibold text-ink">Rubrics · {segment.segment_id}</h3>
        <p className="text-xs text-ink-muted">The segment’s whole list for both agents. A criterion only counts on the messages where it applied; open one to jump to them.</p>
      </div>
      <RubricGroup title="Assistant" tone="ai" criteria={segment.rubric.ai_agent} applied={applied} onJump={onJump} showTools={showTools} />
      <RubricGroup title="Patient (simulated)" tone="user" criteria={segment.rubric.user_agent} applied={applied} onJump={onJump} showTools={showTools} />
    </div>
  );
}

function EncounterCard({ encounter, patientId, linked, opened }: { encounter: Encounter; patientId: string; linked: boolean; opened: ReadonlySet<string> }) {
  const wasOpened = (kind: string, position: number) => opened.has(`${kind}|${encounter.event_index}:${position}`);
  const openedMark = <span className="rounded bg-accent/12 px-1 text-[10px] font-semibold uppercase tracking-wide text-accent">opened</span>;
  const labs = encounter.lab_results ?? [];
  const note = encounter.note?.note;
  const text = typeof note === "string" ? note : (note?.assessment ?? Object.values(note ?? {})[0] ?? "");
  return (
    <div className="rounded-xl border border-border bg-surface p-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <Link href={encounterPath(patientId, encounter.event_index)} className="inline-flex items-center gap-1 text-sm font-semibold text-ink hover:text-accent">Visit {encounter.event_index} <ExternalLink className="h-3 w-3" /></Link>
        <span className="text-xs text-ink-muted">{agoLabel(encounter.offset_days)}</span>
        <Pill>{encounter.metadata.setting ?? "?"}</Pill>
        {linked && <Pill tone="accent">linked to this segment</Pill>}
      </div>
      <p className="mt-1 text-[13px] text-ink">{(encounter.metadata.diagnoses ?? []).map((d) => d.name).join(" · ")}</p>
      {text && <p className="mt-1 line-clamp-3 text-xs text-ink-muted">{text}</p>}
      <ul className="mt-2 space-y-1 text-xs">
        {labs.map((panel, i) => (
          <li key={i}>
            <Link href={`${encounterPath(patientId, encounter.event_index)}#${itemAnchor("lab", i)}`} className="inline-flex items-center gap-1.5 text-ink-muted hover:text-accent">
              <FlaskConical className="h-3 w-3" /> {panel.panel_name} {wasOpened("lab", i) && openedMark}
              {panel.metrics.some((m) => m.is_abnormal) && <span className="text-warn">· {panel.metrics.filter((m) => m.is_abnormal).map((m) => `${m.name} ${m.observed_value}`).slice(0, 3).join(", ")}</span>}
            </Link>
          </li>
        ))}
        {(encounter.imaging_results ?? []).map((study, i) => (
          <li key={`i${i}`}><Link href={`${encounterPath(patientId, encounter.event_index)}#${itemAnchor("imaging", i)}`} className="inline-flex items-center gap-1.5 text-ink-muted hover:text-accent"><ScanLine className="h-3 w-3" /> {study.modality} — {study.anatomical_site} {wasOpened("imaging", i) && openedMark}</Link></li>
        ))}
        {(encounter.medications ?? []).map((drug, i) => (
          <li key={`m${i}`}><Link href={`${encounterPath(patientId, encounter.event_index)}#${itemAnchor("medication", i)}`} className="inline-flex items-center gap-1.5 text-ink-muted hover:text-accent"><PillIcon className="h-3 w-3" /> {drug.drug_name} {drug.dosage} {drug.dosage_unit} {drug.frequency} {wasOpened("medication", i) && openedMark}</Link></li>
        ))}
      </ul>
    </div>
  );
}

interface ContextPanelProps {
  patient: PatientBiodata;
  patientId: string;
  segment: RecordSegment;
  encounters: Encounter[];
  turn: Turn;
  turns: Turn[];
  known: ReadonlySet<string>;
}

const DOCUMENT_ICON: Record<string, typeof FileText> = { encounter: History, lab: FlaskConical, imaging: ScanLine, medication: PillIcon, photo: Camera, profile: UserRound, session: History };
const DOCUMENT_NAME: Record<string, string> = { encounter: "Visit", lab: "Lab", imaging: "Imaging", medication: "Prescription", photo: "Photo", profile: "Profile", session: "Past chat" };

function uniqueDocuments(turns: Turn[]): ToolDocument[] {
  const seen = new Set<string>();
  const out: ToolDocument[] = [];
  for (const doc of turns.flatMap((t) => (t.tool_calls ?? []).flatMap((call) => call.documents ?? []))) {
    const key = `${doc.kind}|${doc.ref}`;
    if (!seen.has(key)) out.push(doc);
    seen.add(key);
  }
  return out;
}

function DocumentList({ docs, patientId, known, empty }: { docs: ToolDocument[]; patientId: string; known: ReadonlySet<string>; empty: string }) {
  if (docs.length === 0) return <p className="rounded-lg border border-dashed border-border px-3 py-3 text-center text-xs text-ink-muted">{empty}</p>;
  return (
    <ul className="space-y-1">
      {docs.map((doc) => {
        const ref = resolveDocument(doc, { patientId, knownSessionKeys: known });
        const Icon = DOCUMENT_ICON[doc.kind] ?? FileText;
        const body = <><Icon className="h-3.5 w-3.5 shrink-0" /><span className="font-semibold">{DOCUMENT_NAME[doc.kind] ?? doc.kind}</span><span className="truncate">{doc.label}</span></>;
        const cls = "flex items-center gap-1.5 rounded-lg border border-border bg-surface px-2.5 py-1.5 text-xs text-ink-muted";
        return <li key={`${doc.kind}|${doc.ref}`}>{ref.href ? <Link href={ref.href} className={clsx(cls, "hover:border-accent hover:text-accent")}>{body}<ExternalLink className="ml-auto h-3 w-3 shrink-0" /></Link> : <span className={cls} title="Not available in this app">{body}</span>}</li>;
      })}
    </ul>
  );
}

const PATIENT_PAGES = [
  { path: "labs", label: "Labs", icon: FlaskConical },
  { path: "imaging", label: "Imaging", icon: ScanLine },
  { path: "prescriptions", label: "Prescriptions", icon: PillIcon },
  { path: "chats", label: "Other chats", icon: History },
] as const;

export function ContextPanel({ patient, patientId, segment, encounters, turn, turns, known }: ContextPanelProps) {
  const linked = new Set(segment.linked_emr_event_indices ?? []);
  const ordered = [...encounters].sort((a, b) => Number(linked.has(b.event_index)) - Number(linked.has(a.event_index)) || a.event_index - b.event_index);
  const segmentTurns = turns.filter((t) => t.segment_id === segment.segment_id);
  const opened = new Set(uniqueDocuments(segmentTurns).map((doc) => `${doc.kind}|${doc.ref}`));
  return (
    <div className="space-y-4">
      <div>
        <h3 className="text-sm font-semibold text-ink">Patient</h3>
        <p className="mt-1 text-[13px] text-ink">
          <b>{patient.name}</b>, {patient.age} · {patient.sex === "F" ? "female" : "male"} · {patient.nationality}. {patient.occupation}.
        </p>
        <p className="mt-1 text-xs text-ink-muted">Conditions: {(patient.medical_conditions ?? []).join(", ") || "none recorded"} · Literacy: {String(patient.health_literacy ?? "").replace(/\s*\(.*\)/, "")} · {String(patient.consultation_type ?? "")}</p>
        <div className="mt-2 flex flex-wrap gap-1.5">
          <Link href={`/patients/${patientId}`} className="btn-ghost h-7 px-2 text-xs"><UserRound className="h-3 w-3" /> Full record</Link>
          {PATIENT_PAGES.map(({ path, label, icon: Icon }) => (
            <Link key={path} href={`/patients/${patientId}/${path}`} className="btn-ghost h-7 px-2 text-xs"><Icon className="h-3 w-3" /> {label}</Link>
          ))}
          <Link href={`/patients/${patientId}/map`} className="btn-ghost h-7 px-2 text-xs">Map</Link>
        </div>
      </div>
      <div>
        <h3 className="mb-1.5 text-sm font-semibold text-ink">Opened by the assistant in this message</h3>
        <DocumentList docs={uniqueDocuments([turn])} patientId={patientId} known={known} empty="This message opened no record." />
      </div>
      <div>
        <h3 className="mb-2 text-sm font-semibold text-ink">Encounters this segment is about or opened</h3>
        {ordered.length === 0 && <p className="rounded-lg border border-dashed border-border px-3 py-4 text-center text-xs text-ink-muted">This segment cites no encounter; it is a conversation without records behind it.</p>}
        <div className="space-y-2.5">
          {ordered.map((encounter) => <EncounterCard key={encounter.event_index} encounter={encounter} patientId={patientId} linked={linked.has(encounter.event_index)} opened={opened} />)}
        </div>
      </div>
    </div>
  );
}

export function JudgePanel({ turn, models, isFixture }: { turn: Turn; models: Record<string, string>; isFixture: boolean }) {
  const attempts: Attempt[] = turn.attempts ?? [];
  const kept = keptAttemptIndex(turn);
  if (turn.added) {
    return (
      <div className="space-y-2">
        <h3 className="text-sm font-semibold text-ink">LLM judge · {turnLabel(turn)}</h3>
        <p className="rounded-lg bg-surface-2 px-3 py-2 text-xs text-ink-muted">Written by {turn.added.authorRaterId}, so the judge never saw it. Add criteria to it from the Criteria tab if it should be marked.</p>
      </div>
    );
  }
  return (
    <div className="space-y-3">
      <h3 className="text-sm font-semibold text-ink">LLM judge · {turnLabel(turn)}</h3>
      {isFixture && <p className="rounded-lg bg-warn/10 px-3 py-2 text-xs text-warn">Sample data: this conversation is a fixture built from a real brief and rubric until the pipeline writes real ones. Judge scores here are simulated.</p>}
      <dl className="kv">
        <dt>Score</dt><dd>{turn.score === null ? "No applicable positive criterion" : `${Math.round(turn.score * 100)}%`} {turn.accepted ? "· accepted" : "· not accepted"}</dd>
        <dt>Judge</dt><dd className="font-mono text-xs">{turn.role === "user" ? models.user_judge : models.assistant_judge}</dd>
        {turn.judge_feedback && (<><dt>Feedback</dt><dd>{turn.judge_feedback}</dd></>)}
      </dl>
      {attempts.length > 1 ? (
        <div className="space-y-2">
          <div className="label">Drafts</div>
          {attempts.map((attempt, i) => (
            <div key={i} className={clsx("rounded-lg border p-2.5 text-xs", i === kept ? "border-ok/40 bg-ok/5" : "border-border")}>
              <div className="mb-1 flex items-center gap-2"><Pill tone={i === kept ? "ok" : "danger"}>{i === kept ? "Kept" : "Rejected"}</Pill><span className="text-ink-muted">score {attempt.score === null ? "—" : attempt.score.toFixed(2)}</span></div>
              <p className="whitespace-pre-wrap text-ink">{attempt.content}</p>
              {attempt.feedback && <p className="mt-1 text-ink-muted">Judge: {attempt.feedback}</p>}
            </div>
          ))}
        </div>
      ) : <p className="text-xs text-ink-muted">Accepted at the first draft.</p>}
    </div>
  );
}
