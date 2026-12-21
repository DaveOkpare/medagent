import Link from "next/link";
import { AlertTriangle, ArrowUpRight } from "lucide-react";
import { Pill } from "@/components/ui";
import type { ClinicalItem } from "@/lib/clinical-items";
import { encounterPath, itemAnchor } from "@/lib/documents";
import { agoLabel } from "@/lib/format";

function Summary({ item }: { item: ClinicalItem }) {
  if (item.kind === "lab") {
    const shown = item.panel.metrics.filter((m) => m.is_abnormal).slice(0, 4);
    const fallback = item.panel.metrics.slice(0, 3);
    return (
      <div className="mt-1 flex flex-wrap gap-1.5 text-xs">
        {(shown.length ? shown : fallback).map((metric) => (
          <span key={metric.name} className={`rounded-md px-1.5 py-0.5 ${metric.is_abnormal ? "bg-warn/12 text-warn" : "bg-surface-2 text-ink-muted"}`}>
            {metric.name} <b className="tabular-nums">{String(metric.observed_value)}</b>
          </span>
        ))}
        {item.panel.metrics.length > (shown.length || fallback.length) && <span className="text-ink-faint">+{item.panel.metrics.length - (shown.length || fallback.length)} more</span>}
      </div>
    );
  }
  if (item.kind === "imaging") {
    return <p className="mt-1 line-clamp-2 text-xs text-ink-muted">{item.study.clinical_impression || item.study.description}</p>;
  }
  const { drug } = item;
  return <p className="mt-1 text-xs text-ink-muted">{[drug.dosage, drug.dosage_unit, drug.route, drug.frequency, drug.duration].filter(Boolean).join(" · ")}</p>;
}

function titleOf(item: ClinicalItem): string {
  if (item.kind === "lab") return item.panel.panel_name;
  if (item.kind === "imaging") return `${item.study.modality ?? "Imaging"}${item.study.anatomical_site ? ` — ${item.study.anatomical_site}` : ""}`;
  return item.drug.drug_name;
}

export function ClinicalList({ items, showPatient }: { items: ClinicalItem[]; showPatient: boolean }) {
  return (
    <ul className="space-y-2">
      {items.map((item) => (
        <li key={`${item.patientId}-${item.eventIndex}-${item.kind}-${item.position}`}>
          <Link href={`${encounterPath(item.patientId, item.eventIndex)}#${itemAnchor(item.kind, item.position)}`} className="card group flex items-start justify-between gap-4 p-3.5 transition hover:border-accent/50 hover:shadow-lift">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-medium text-ink">{titleOf(item)}</span>
                {item.abnormal > 0 && <Pill tone="warn"><AlertTriangle className="h-3 w-3" />{item.abnormal} abnormal</Pill>}
              </div>
              <Summary item={item} />
              <p className="mt-1.5 text-[11px] text-ink-faint">
                {showPatient && <><b className="font-medium text-ink-muted">{item.patientName}</b> · </>}
                Visit {item.eventIndex} · {agoLabel(item.offsetDays)} · {item.setting}
                {item.diagnoses[0] ? ` · ${item.diagnoses[0]}` : ""}
              </p>
            </div>
            <ArrowUpRight className="mt-1 h-4 w-4 shrink-0 text-ink-faint transition group-hover:text-accent" />
          </Link>
        </li>
      ))}
    </ul>
  );
}
