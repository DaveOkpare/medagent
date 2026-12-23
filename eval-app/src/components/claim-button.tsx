"use client";

import { useRouter } from "next/navigation";
import { useState, useTransition } from "react";
import { Loader2 } from "lucide-react";

interface ClaimButtonProps {
  url: string;
  label: string;
  /** Open the chat that was handed over; otherwise the page just refreshes. */
  openAfter?: boolean;
  className?: string;
}

/** Asks the server for a chat and shows its refusal in plain words. */
export function ClaimButton({ url, label, openAfter = false, className = "btn-primary" }: ClaimButtonProps) {
  const router = useRouter();
  const [error, setError] = useState<string | null>(null);
  const [pending, startTransition] = useTransition();

  const claim = () =>
    startTransition(async () => {
      const res = await fetch(url, { method: "POST" });
      const data = (await res.json().catch(() => ({}))) as { sessionKey?: string; error?: string };
      if (!res.ok) return setError(data.error ?? "That did not work.");
      setError(null);
      if (openAfter && data.sessionKey) router.push(`/chats/${data.sessionKey}`);
      else router.refresh();
    });

  return (
    <span className="inline-flex flex-col items-start gap-1">
      <button type="button" onClick={claim} disabled={pending} className={className}>
        {pending && <Loader2 className="h-4 w-4 animate-spin" />} {label}
      </button>
      {error && <span role="alert" className="text-xs text-danger">{error}</span>}
    </span>
  );
}
