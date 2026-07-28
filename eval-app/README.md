# MedAgent Review (eval-app)

A physician review interface for verifying and refining generated MedAgent chat
sessions. Reviewers read the full patient context, work through a conversation
turn by turn, correct anything unsafe or inaccurate, and mark it verified.

Self-contained Next.js app — deploys to Vercel on its own, independent of the
Python data pipeline in the repo root.

## Stack

- **Next.js 15** (App Router) + **React 19** + **TypeScript**
- **Tailwind CSS** with a calm, theme-aware (light/dark) clinical design system
- **jose** (JWT sessions) + **bcryptjs** (password hashing)
- Data behind a **repository seam** (`src/lib/repo.ts`) — realistic mock data now,
  swappable to the migrated database later with no UI changes

## Run locally

```bash
cd eval-app
npm install
npm run dev            # http://localhost:3000
```

The first account you register becomes the admin. About and How-to are public;
everything else requires sign-in.

Useful scripts: `npm run build`, `npm run start`, `npm run typecheck`.

## Environment

| Variable        | Purpose                                          | Default (dev)                     |
|-----------------|--------------------------------------------------|-----------------------------------|
| `AUTH_SECRET`   | HMAC secret for signing 24h session JWTs         | an insecure dev fallback          |
| `DATABASE_URL`  | (later) Postgres/SQLite for the real data layer  | unused while on mock data         |

Set a strong `AUTH_SECRET` in production.

## Deploy to Vercel

Import the repo and set the project **Root Directory** to `eval-app`. Add
`AUTH_SECRET` (and later `DATABASE_URL`) as environment variables. Framework
preset: Next.js.

## What's here

| Route                   | Purpose                                                      |
|-------------------------|--------------------------------------------------------------|
| `/`                     | Review queue — search + filter by status                     |
| `/review/[sessionId]`   | Two-pane workspace: context + editable transcript, autosave  |
| `/patients/[mrn]`       | Patient Atlas — full manual EMR walkthrough                  |
| `/contributors`         | Per-reviewer verified/edit counts                            |
| `/about`, `/how-to`     | Objective and the step-by-step evaluation workflow           |
| `/login`, `/register`   | Auth                                                         |

## Wiring the real database (later)

Everything data-related goes through `src/lib/repo.ts` and `src/lib/auth.ts`.
The Python migration (`src/migrations/`) already builds the schema these map to.
To go live:

1. Point the Python migration at Postgres (`DATABASE_URL=...`, then
   `uv run python -m migrations.run_all --fresh` — or a venv, see repo root).
2. Add a DB client (e.g. Drizzle introspecting the migrated schema) and replace
   the mock-backed functions in `repo.ts` / `auth.ts` with real queries.
3. No changes needed in API routes, pages, or components.

Types in `src/lib/types.ts` mirror the DB rows, so the swap is mechanical.
