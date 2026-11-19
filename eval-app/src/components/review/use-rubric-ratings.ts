"use client";

import { useCallback, useRef, useState } from "react";
import type { RatingEntry, Verdict } from "@/lib/types";

export type RatingSaveState = "idle" | "saving" | "saved" | "error";
export type RatingMap = Record<string, RatingEntry>;
export type RubricRatings = ReturnType<typeof useRubricRatings>;

function toMap(entries: RatingEntry[]): RatingMap {
  return Object.fromEntries(entries.map((entry) => [entry.criterionId, entry]));
}

async function readError(res: Response): Promise<string> {
  const data = await res.json().catch(() => ({}));
  return typeof data.error === "string" ? data.error : "Request failed.";
}

/**
 * The signed-in rater's verdicts for one session. Changes apply to local state
 * at once and are sent one at a time, in order, so two quick edits of the same
 * criterion cannot land out of order. If a save fails the server's copy is
 * fetched back, so what is on screen is always what is stored.
 */
export function useRubricRatings(sessionId: string, initial: RatingEntry[], initialSubmittedAt: string | null) {
  const [ratings, setRatings] = useState<RatingMap>(() => toMap(initial));
  const [submittedAt, setSubmittedAt] = useState<string | null>(initialSubmittedAt);
  const [saveState, setSaveState] = useState<RatingSaveState>("idle");
  const [error, setError] = useState<string | null>(null);
  const queue = useRef<Promise<void>>(Promise.resolve());
  const inFlight = useRef(0);
  const failed = useRef(false);
  const url = `/api/sessions/${sessionId}/ratings`;

  const resync = useCallback(async () => {
    const res = await fetch(url);
    if (res.ok) setRatings(toMap(((await res.json()) as { ratings: RatingEntry[] }).ratings));
  }, [url]);

  const send = useCallback(
    (criterionId: string, verdict: Verdict | null, comment: string) => {
      inFlight.current += 1;
      setSaveState("saving");
      queue.current = queue.current.then(async () => {
        try {
          const res = await fetch(url, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ criterionId, verdict, comment }),
          });
          if (!res.ok) {
            failed.current = true;
            setError(await readError(res));
            await resync();
          }
        } catch {
          failed.current = true;
          setError("Network error — your last change may not have saved.");
        } finally {
          inFlight.current -= 1;
          if (inFlight.current === 0) {
            setSaveState(failed.current ? "error" : "saved");
            failed.current = false;
          }
        }
      });
    },
    [url, resync],
  );

  const setVerdict = useCallback(
    (criterionId: string, verdict: Verdict | null) => {
      if (submittedAt) return;
      setError(null);
      const comment = ratings[criterionId]?.comment ?? "";
      setRatings((prev) => {
        const next = { ...prev };
        if (verdict === null) delete next[criterionId];
        else next[criterionId] = { criterionId, verdict, comment: prev[criterionId]?.comment ?? "" };
        return next;
      });
      send(criterionId, verdict, verdict === null ? "" : comment);
    },
    [ratings, send, submittedAt],
  );

  /** Stores a comment on an already-rated criterion (called when the comment
   * field loses focus, so typing does not re-render the whole list). */
  const saveComment = useCallback(
    (criterionId: string, comment: string) => {
      const entry = ratings[criterionId];
      if (!entry || submittedAt || entry.comment === comment) return;
      setRatings((prev) => ({ ...prev, [criterionId]: { ...entry, comment } }));
      send(criterionId, entry.verdict, comment);
    },
    [ratings, send, submittedAt],
  );

  /** Drops a rating locally after its criterion was deleted on the server. */
  const forget = useCallback((criterionId: string) => {
    setRatings((prev) => {
      const next = { ...prev };
      delete next[criterionId];
      return next;
    });
  }, []);

  const submit = useCallback(async (): Promise<boolean> => {
    setError(null);
    await queue.current;
    try {
      const res = await fetch(`/api/sessions/${sessionId}/submit`, { method: "POST" });
      if (!res.ok) {
        setError(await readError(res));
        return false;
      }
      setSubmittedAt(((await res.json()) as { submittedAt: string }).submittedAt);
      return true;
    } catch {
      setError("Network error — the review was not submitted.");
      return false;
    }
  }, [sessionId]);

  return { ratings, submittedAt, saveState, error, setVerdict, saveComment, forget, submit };
}
