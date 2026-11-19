"use client";

import { useState, type FormEvent } from "react";
import {
  apiSideOf,
  MAX_CUSTOM_TEXT_LENGTH,
  MAX_CUSTOM_WEIGHT,
  MIN_CUSTOM_WEIGHT,
  validateCustomCriterionInput,
  type ApiSide,
  type CustomCriterionInput,
} from "@/lib/custom-criteria";
import { SIDE_LABEL } from "@/lib/rubrics";

const SIDE_OPTIONS: { value: ApiSide; label: string }[] = [
  { value: "ai_agent", label: SIDE_LABEL.assistant },
  { value: "user_agent", label: SIDE_LABEL.patient },
];

const BLANK: CustomCriterionInput = { text: "", side: "assistant", weight: 5, theme: null };

/**
 * Add or edit a clinician criterion. Weight uses the corpus scale: positive is
 * desired behaviour, negative a penalty. The server validates again.
 */
export function CriterionForm({
  initial = BLANK,
  themes,
  submitLabel,
  onSubmit,
  onCancel,
}: {
  initial?: CustomCriterionInput;
  themes: string[];
  submitLabel: string;
  onSubmit: (input: CustomCriterionInput) => Promise<void>;
  onCancel: () => void;
}) {
  const [text, setText] = useState(initial.text);
  const [side, setSide] = useState<ApiSide>(apiSideOf(initial.side));
  const [weight, setWeight] = useState(String(initial.weight));
  const [theme, setTheme] = useState(initial.theme ?? "");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const checked = validateCustomCriterionInput({ text, side, weight: weight === "" ? NaN : Number(weight), theme }, themes);
    if (!checked.ok) return setError(checked.error);
    setBusy(true);
    setError(null);
    try {
      await onSubmit(checked.value);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed.");
      setBusy(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-3 rounded-lg border border-accent/40 bg-surface p-3">
      <label className="block">
        <span className="label">Criterion</span>
        <textarea
          className="field mt-1 min-h-[64px] resize-y"
          placeholder="Verb-first, e.g. “Ensures that the assistant asks about …” or “Fails to include …”"
          maxLength={MAX_CUSTOM_TEXT_LENGTH}
          value={text}
          onChange={(e) => setText(e.target.value)}
          autoFocus
        />
        <span className="text-[11px] text-ink-faint">
          {text.trim().length} / {MAX_CUSTOM_TEXT_LENGTH}
        </span>
      </label>
      <div className="flex flex-wrap gap-3">
        <label className="block">
          <span className="label">Judges</span>
          <select className="field mt-1" value={side} onChange={(e) => setSide(e.target.value as ApiSide)}>
            {SIDE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="label">Weight</span>
          <input
            type="number"
            className="field mt-1 w-24"
            min={MIN_CUSTOM_WEIGHT}
            max={MAX_CUSTOM_WEIGHT}
            step={1}
            value={weight}
            onChange={(e) => setWeight(e.target.value)}
          />
        </label>
        <label className="block min-w-0 flex-1">
          <span className="label">Theme (optional)</span>
          <select className="field mt-1" value={theme} onChange={(e) => setTheme(e.target.value)}>
            <option value="">No theme</option>
            {themes.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="text-[11px] text-ink-faint">
        Weight {MIN_CUSTOM_WEIGHT} to {MAX_CUSTOM_WEIGHT}, not 0. Positive: desired behaviour. Negative: a penalty
        (the criterion is met only if the undesirable behaviour occurred). The other rater will mark it too.
      </p>
      {error && <p className="text-xs text-danger">{error}</p>}
      <div className="flex justify-end gap-2">
        <button type="button" className="btn-ghost h-8" onClick={onCancel} disabled={busy}>
          Cancel
        </button>
        <button type="submit" className="btn-primary h-8" disabled={busy}>
          {submitLabel}
        </button>
      </div>
    </form>
  );
}
