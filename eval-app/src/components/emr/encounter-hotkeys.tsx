"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

/** `[` and `]` move between encounters; `v` marks this one valid. */
export function EncounterHotkeys({ previousHref, nextHref, onValid }: { previousHref: string | null; nextHref: string | null; onValid?: () => void }) {
  const router = useRouter();
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const el = event.target as HTMLElement;
      if (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName)) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === "[" && previousHref) router.push(previousHref);
      if (event.key === "]" && nextHref) router.push(nextHref);
      if (event.key === "v") onValid?.();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [router, previousHref, nextHref, onValid]);
  return null;
}
