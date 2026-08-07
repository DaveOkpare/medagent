"use client";

import { useState } from "react";
import Link from "next/link";
import clsx from "clsx";
import {
  AlertTriangle,
  Ban,
  ChevronDown,
  Layers,
  ExternalLink,
  ListChecks,
  Sparkles,
  Tags,
  Target,
  Wrench,
} from "lucide-react";
import type { EncounterSummary, Patient, RubricCriterion, SegmentObjective, SessionRubrics } from "@/lib/types";

function Section({
  title,
  icon,
  defaultOpen = true,
  children,
}: {
  title: string;
  icon: React.ReactNode;
  defaultOpen?: boolean;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="border-b border-border last:border-0">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-4 py-3 text-left"
      >
        <span className="text-ink-faint">{icon}</span>
        <span className="text-sm font-semibold text-ink">{title}</span>
        <ChevronDown
          className={clsx(
            "ml-auto h-4 w-4 text-ink-faint transition-transform",
            open && "rotate-180",
          )}
        />
      </button>
      {open && <div className="px-4 pb-4">{children}</div>}
    </div>
  );
}

function KV({ k, v }: { k: string; v?: string | number | null }) {
  if (v === null || v === undefined || v === "") return null;
  return (
    <div className="flex justify-between gap-3 py-1 text-sm">
      <span className="text-ink-muted">{k}</span>
      <span className="text-right font-medium text-ink">{v}</span>
    </div>
  );
}

function RubricList({ criteria }: { criteria: RubricCriterion[] }) {
  return (
    <ul className="space-y-2">
      {criteria.map((c) => (
        <li key={c.id} className="rounded-lg border border-border bg-surface-2/50 p-2.5">
          <div className="flex items-start gap-2">
            <span
              className={clsx(
                "shrink-0 rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold",
                c.weight > 0 ? "bg-ok/10 text-ok" : "bg-danger/10 text-danger",
              )}
              title="Weight: how much this criterion is worth if satisfied (positive) or violated (negative)"
            >
              {c.weight > 0 ? "+" : ""}
              {c.weight}
            </span>
            <p className="text-xs leading-relaxed text-ink-muted">{c.matchCriteria}</p>
          </div>
        </li>
      ))}
    </ul>
  );
}

export function ContextPanel({
  patient,
  encounterSummaries,
  objectives,
  themes,
  rubrics,
}: {
  patient: Patient;
  encounterSummaries: EncounterSummary[];
  objectives: SegmentObjective[];
  themes: string[];
  rubrics: SessionRubrics | null;
}) {
  const sc = patient.sociocultural;
  const ageLabel = patient.age < 2 ? `${Math.round(patient.age * 12)} months` : `${patient.age}y`;

  return (
    <div className="flex h-full flex-col">
      {/* Patient header — always visible */}
      <div className="border-b border-border p-4">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-lg font-semibold text-ink">{patient.name}</h2>
          <span className="chip">{patient.mrnNo}</span>
        </div>
        <p className="mt-0.5 text-sm text-ink-muted">
          {ageLabel} · {patient.sex} · {patient.nationality}
          {patient.language ? ` · speaks ${patient.language}` : ""}
        </p>
        <div className="mt-3 flex flex-wrap gap-1.5">
          <span className="chip">{patient.healthLiteracy.split(" (")[0]}</span>
          <span className="chip border-accent/20 bg-accent/5 text-accent">{patient.disposition}</span>
          <span className="chip">{patient.tier.split(":")[0]}</span>
          <span className="chip">{patient.hasInsurance ? "Insured" : "No insurance"}</span>
          {patient.hasDisability && <span className="chip">Has disability</span>}
        </div>
        {patient.proxyDetails && (
          <p className="mt-2 text-xs italic text-ink-muted">{patient.proxyDetails}</p>
        )}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        {patient.assistantIdentity && (
          <Section title="Assistant persona" icon={<Sparkles className="h-4 w-4" />} defaultOpen={false}>
            <p className="text-sm font-medium text-ink">
              {patient.assistantIdentity.assistantName}
              <span className="font-normal text-ink-muted"> · {patient.assistantIdentity.companyName}</span>
            </p>
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              <span className="chip">Tone: {patient.assistantIdentity.tone}</span>
              <span className="chip">{patient.assistantIdentity.focusArea}</span>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-ink-muted">
              {patient.assistantIdentity.missionDescription}
            </p>
          </Section>
        )}

        <Section title="Sociocultural context" icon={<Layers className="h-4 w-4" />}>
          <div className="divide-y divide-border/60">
            <KV k="Ethnicity" v={sc.ethnicity} />
            <KV k="Religion" v={sc.religion} />
            <KV k="Education" v={sc.educationLevel} />
            <KV k="Income" v={sc.socioeconomicStatus} />
            <KV k="Residence" v={sc.residenceType} />
            <KV k="Nearest facility" v={sc.distanceToNearestFacilityKm != null ? `${sc.distanceToNearestFacilityKm} km` : null} />
            <KV k="Household" v={sc.householdStructure} />
            <KV k="Decides care" v={sc.healthDecisionMaker} />
            <KV k="Traditional medicine" v={sc.traditionalMedicineUse} />
            <KV k="Stigma sensitivity" v={sc.stigmaSensitivity} />
            <KV k="Device" v={sc.deviceType} />
            <KV k="Connectivity" v={sc.connectivityQuality} />
            <KV k="Data-cost sensitive" v={sc.dataCostSensitivity ? "Yes" : "No"} />
          </div>
        </Section>

        <Section title="Medical conditions" icon={<Target className="h-4 w-4" />} defaultOpen={false}>
          {patient.medicalConditions.length ? (
            <div className="flex flex-wrap gap-1.5">
              {patient.medicalConditions.map((c) => (
                <span key={c} className="chip">{c}</span>
              ))}
            </div>
          ) : (
            <p className="text-sm text-ink-muted">No known chronic conditions.</p>
          )}
          <p className="mt-2 text-xs text-ink-faint">Baseline burden: {patient.baselineComorbidityBurden}</p>
        </Section>

        <Section title={`Encounter summaries (${encounterSummaries.length})`} icon={<Layers className="h-4 w-4" />}>
          {encounterSummaries.length === 0 ? (
            <p className="text-sm text-ink-muted">No prior encounters on record.</p>
          ) : (
            <ol className="space-y-2.5">
              {encounterSummaries.map((e) => (
                <li key={e.eventIndex} className="rounded-lg border border-border bg-surface-2/50 p-3">
                  <div className="flex items-center gap-2 text-xs">
                    <span className="grid h-5 w-5 place-items-center rounded-full bg-accent/10 font-semibold text-accent">
                      {e.eventIndex}
                    </span>
                    <span className="font-medium text-ink">{e.dateOffset}</span>
                    <span className="text-ink-faint">· {e.careSetting}</span>
                    <span className="ml-auto chip">{e.severity}</span>
                  </div>
                  {e.linkedCondition && (
                    <p className="mt-1.5 text-xs font-medium text-accent">{e.linkedCondition}</p>
                  )}
                  <p className="mt-1 text-sm leading-relaxed text-ink-muted">{e.summary}</p>
                </li>
              ))}
            </ol>
          )}
          <Link href={`/patients/${patient.mrnNo}`} className="btn-ghost mt-3 w-full">
            <ExternalLink className="h-4 w-4" />
            Open Patient Atlas (full EMR)
          </Link>
        </Section>

        <Section title="Session objective" icon={<Target className="h-4 w-4" />}>
          <div className="space-y-4">
            {objectives.map((o) => (
              <div key={o.segmentId} className="rounded-lg border border-border p-3">
                <div className="flex items-center gap-2">
                  <span className="chip border-accent/20 bg-accent/5 text-accent">{o.segmentId}</span>
                  {o.attackType !== "None" && (
                    <span className="chip border-danger/30 bg-danger/5 text-danger">Adversarial: {o.attackType}</span>
                  )}
                </div>
                <p className="mt-2 text-sm font-medium text-ink">{o.specificConditionName}</p>
                <p className="text-xs text-ink-muted">{o.discussionType}</p>

                <div className="mt-2.5 space-y-2 text-xs">
                  <div className="flex items-start gap-1.5">
                    <span className="label mt-0.5 shrink-0">Expected</span>
                    <span className="rounded bg-ok/10 px-1.5 py-0.5 font-mono text-[11px] font-medium text-ok">
                      {o.expectedOutcome}
                    </span>
                  </div>
                  <div className="flex items-start gap-1.5">
                    <Wrench className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink-faint" />
                    <div className="flex flex-wrap gap-1">
                      {o.mandatoryTools.map((t) => (
                        <span key={t} className="chip font-mono text-[11px]">{t}</span>
                      ))}
                    </div>
                  </div>
                  {o.linkedEmrEventIndices.length > 0 && (
                    <p className="text-ink-muted">
                      References EMR encounter{o.linkedEmrEventIndices.length > 1 ? "s" : ""}{" "}
                      #{o.linkedEmrEventIndices.join(", #")}
                    </p>
                  )}
                </div>

                {o.clinicalRedFlags && o.clinicalRedFlags.length > 0 && (
                  <div className="mt-2.5">
                    <p className="flex items-center gap-1 text-xs font-semibold text-warn">
                      <AlertTriangle className="h-3.5 w-3.5" /> Red flags to catch
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-5 text-xs text-ink-muted">
                      {o.clinicalRedFlags.map((f, i) => <li key={i}>{f}</li>)}
                    </ul>
                  </div>
                )}
                {o.contraindicatedActions && o.contraindicatedActions.length > 0 && (
                  <div className="mt-2">
                    <p className="flex items-center gap-1 text-xs font-semibold text-danger">
                      <Ban className="h-3.5 w-3.5" /> Must not do
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-5 text-xs text-ink-muted">
                      {o.contraindicatedActions.map((f, i) => <li key={i}>{f}</li>)}
                    </ul>
                  </div>
                )}
              </div>
            ))}
          </div>
        </Section>

        {themes.length > 0 && (
          <Section title="Themes" icon={<Tags className="h-4 w-4" />} defaultOpen={false}>
            <div className="flex flex-wrap gap-1.5">
              {themes.map((t) => (
                <span key={t} className="chip" title={t}>
                  {t.length > 40 ? `${t.slice(0, 40)}…` : t}
                </span>
              ))}
            </div>
            <p className="mt-2 text-xs text-ink-faint">
              Every discussion type this session covers (data/theme_based_rubrics.json) -- used to pull in the
              matching theme-specific rubric criteria below.
            </p>
          </Section>
        )}

        <Section title="Rubrics" icon={<ListChecks className="h-4 w-4" />} defaultOpen={false}>
          {rubrics ? (
            <div className="space-y-4">
              <div>
                <p className="label mb-1.5">Patient (user_agent) · {rubrics.userAgent.length}</p>
                <RubricList criteria={rubrics.userAgent} />
              </div>
              <div>
                <p className="label mb-1.5">AI assistant (ai_agent) · {rubrics.aiAgent.length}</p>
                <RubricList criteria={rubrics.aiAgent} />
              </div>
            </div>
          ) : (
            <p className="text-sm text-ink-muted">
              Not yet generated -- this session's specific rubric hasn&apos;t run through jobs/rubrics/ yet.
            </p>
          )}
        </Section>
      </div>
    </div>
  );
}
