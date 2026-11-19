"use client";

import { useCallback, useState } from "react";
import { apiSideOf, type CustomCriterionInput } from "@/lib/custom-criteria";
import type { SessionCriterion } from "@/lib/types";

export type SessionCriteria = ReturnType<typeof useSessionCriteria>;

function toBody({ text, side, weight, theme }: CustomCriterionInput) {
  return { text, side: apiSideOf(side), weight, theme };
}

async function request<T>(url: string, method: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.error === "string" ? data.error : "Request failed.");
  return data as T;
}

/**
 * The criteria this session is marked against: the corpus list plus the
 * clinician-added ones. Additions are stored on the server; `refresh` picks up
 * the other rater's. Mutations reject with the server's message.
 */
export function useSessionCriteria(sessionId: string, initial: SessionCriterion[]) {
  const [criteria, setCriteria] = useState(initial);
  const base = `/api/sessions/${sessionId}/criteria`;

  const refresh = useCallback(async () => {
    try {
      setCriteria((await request<{ criteria: SessionCriterion[] }>(base, "GET")).criteria);
    } catch {
      // keep the list on screen; the next action reports the problem
    }
  }, [base]);

  const add = useCallback(
    async (input: CustomCriterionInput): Promise<SessionCriterion> => {
      const { criterion } = await request<{ criterion: SessionCriterion }>(base, "POST", toBody(input));
      await refresh();
      return criterion;
    },
    [base, refresh],
  );

  const update = useCallback(
    async (criterionId: string, input: CustomCriterionInput): Promise<void> => {
      await request(`${base}/${encodeURIComponent(criterionId)}`, "PATCH", toBody(input));
      await refresh();
    },
    [base, refresh],
  );

  const remove = useCallback(
    async (criterionId: string): Promise<void> => {
      await request(`${base}/${encodeURIComponent(criterionId)}`, "DELETE");
      await refresh();
    },
    [base, refresh],
  );

  return { criteria, refresh, add, update, remove };
}
