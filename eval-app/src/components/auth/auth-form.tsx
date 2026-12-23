"use client";

import { useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { CheckCircle2, Loader2, Stethoscope } from "lucide-react";

const WHAT_YOU_DO = [
  "Check patient records against your clinical eye",
  "Mark what a chat got right and wrong, criterion by criterion",
  "Correct mistakes: your edit sits beside the original, never over it",
];

export function AuthForm({ mode }: { mode: "login" | "register" }) {
  const router = useRouter();
  const params = useSearchParams();
  const next = params.get("next") || "/";
  const isRegister = mode === "register";

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await fetch(`/api/auth/${mode}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(isRegister ? { fullName, email, password } : { email, password }),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        setError(data.error || "Something went wrong.");
        setLoading(false);
        return;
      }
      router.push(next);
      router.refresh();
    } catch {
      setError("Network error. Please try again.");
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto grid min-h-[calc(100vh-3.5rem)] max-w-5xl items-center gap-8 px-4 py-10 lg:grid-cols-[1.05fr_1fr]">
      <aside className="hero rise hidden p-10 lg:block">
        <span className="grid h-12 w-12 place-items-center rounded-xl bg-white/20"><Stethoscope className="h-6 w-6" /></span>
        <h2 className="mt-6 text-3xl font-semibold leading-tight tracking-tight">Make the AI safe for the clinic. Start with your judgment.</h2>
        <ul className="mt-6 space-y-3 text-white/90">
          {WHAT_YOU_DO.map((line) => (
            <li key={line} className="flex gap-3"><CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0" /><span>{line}</span></li>
          ))}
        </ul>
        <p className="mt-8 text-sm text-white/70">Every patient here is synthetic. Nothing you do touches a real record.</p>
      </aside>

      <div className="rise" style={{ "--rise-delay": "0.1s" } as React.CSSProperties}>
        <div className="mb-6 lg:text-left text-center">
          <span className="mx-auto grid h-12 w-12 place-items-center rounded-xl bg-brand text-white shadow-lift lg:hidden">
            <Stethoscope className="h-6 w-6" />
          </span>
          <h1 className="mt-4 text-2xl font-semibold tracking-tight text-ink lg:mt-0">
            {isRegister ? "Create your account" : "Welcome back, doctor"}
          </h1>
          <p className="mt-1 text-sm text-ink-muted">
            {isRegister ? "Register to start validating records and conversations." : "Sign in to pick up where you left off."}
          </p>
        </div>

      <form onSubmit={submit} className="card space-y-4 p-6">
        {isRegister && (
          <div>
            <label className="label">Full name</label>
            <input className="field mt-1" value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="Dr. Ada Obi" autoComplete="name" />
          </div>
        )}
        <div>
          <label className="label">Email</label>
          <input className="field mt-1" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@hospital.org" autoComplete="email" />
        </div>
        <div>
          <label className="label">Password</label>
          <input className="field mt-1" type="password" required value={password} onChange={(e) => setPassword(e.target.value)} placeholder={isRegister ? "At least 8 characters" : "••••••••"} autoComplete={isRegister ? "new-password" : "current-password"} />
        </div>

        {error && <p className="rounded-lg bg-danger/10 px-3 py-2 text-sm text-danger">{error}</p>}

        <button type="submit" className="btn-primary w-full" disabled={loading}>
          {loading && <Loader2 className="h-4 w-4 animate-spin" />}
          {isRegister ? "Create account" : "Sign in"}
        </button>
      </form>

      <p className="mt-4 text-center text-sm text-ink-muted lg:text-left">
        {isRegister ? (
          <>
            Already have an account?{" "}
            <Link href="/login" className="font-medium text-accent hover:underline">Sign in</Link>
          </>
        ) : (
          <>
            New reviewer?{" "}
            <Link href="/register" className="font-medium text-accent hover:underline">Create an account</Link>
          </>
        )}
      </p>
      </div>
    </div>
  );
}
