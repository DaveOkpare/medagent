# MedAgent Validate (eval-app)

The physician validation platform for the synthetic primary-care dataset. Doctors view, edit and
validate patient records (biodata, encounters, labs, imaging, prescriptions), see how they connect on a
map, and review generated chats criterion by criterion. Full guide: [`docs/validation_platform.md`](../docs/validation_platform.md);
the in-app tutorial is at `/how-to`.

## Run

```bash
npm install
npm run dev          # http://localhost:3000
npm test             # unit and store tests, no credentials needed
npm run typecheck
```

On macOS with the repo in iCloud Drive, keep dependencies out of sync: install into `node_modules.nosync` and link it (`mkdir node_modules.nosync && ln -s node_modules.nosync node_modules`) before `npm ci`; iCloud otherwise evicts the files and tools hang.

The first account you register is the admin. With no Supabase variables the app uses a local SQLite file
(`data/validation.db`) and imports `corpus/` on first start.

## Stack

Next.js 15 (App Router) · React 19 · TypeScript (strict) · Tailwind · `jose` session cookie.
Storage sits behind one seam, `src/lib/store/`: `schema.ts` (every table), `sqlite-gateway.ts`
(default) and `supabase-gateway.ts` (Postgres + Supabase Auth, chosen when `NEXT_PUBLIC_SUPABASE_URL` and
`SUPABASE_SERVICE_ROLE_KEY` are set). The schema for Supabase is `../supabase/migrations/`.

## Data

`corpus/` is written by `python -m review_export` (run from `../src`): patient bundles, an index, and one
`ConversationRecord` per chat (see `../docs/conversation_record.md`). `npm run import` (or Admin ▸ Re-import)
loads it into the active backend. Records whose run id is `FIXTURE` are labelled "Sample".

## Layout

- `src/lib/` pure logic and services (`review-service`, `edit-service`, `map-graph`, `assignment-service`, ...), tested in `tests/`
- `src/app/` pages and API routes; `src/components/` UI
- `public/howto/` screenshots used by the How to validate page
- `scripts/import-corpus.ts` corpus importer
