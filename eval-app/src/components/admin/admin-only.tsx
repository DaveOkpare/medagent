import Link from "next/link";

/** Shown in place of an admin page to a signed-in non-admin. */
export function AdminOnly() {
  return (
    <div className="mx-auto max-w-md px-4 py-16 text-center">
      <h1 className="text-xl font-semibold text-ink">Admins only</h1>
      <p className="mt-2 text-sm text-ink-muted">This page is available to the admin account.</p>
      <Link href="/" className="btn-ghost mt-5">
        Back to queue
      </Link>
    </div>
  );
}
