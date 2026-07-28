"use client";

import { useRouter } from "next/navigation";
import { ArrowLeft } from "lucide-react";

export function BackButton({ label = "Back" }: { label?: string }) {
  const router = useRouter();
  return (
    <button onClick={() => router.back()} className="btn-subtle mb-4 h-8 px-2 text-sm">
      <ArrowLeft className="h-4 w-4" /> {label}
    </button>
  );
}
