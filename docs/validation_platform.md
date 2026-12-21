# Physician validation platform

One web app (`eval-app/`) for doctors to view, edit, analyse and validate the whole synthetic
dataset: patient biodata, EMR encounters, labs, imaging, prescriptions, a map of how they
connect, and the generated chats with their rubrics and LLM-judge verdicts.

## Run it (no accounts, no keys)

```bash
cd eval-app
npm install
npm run dev        # http://localhost:3000
```

With no Supabase variables set the app uses a SQLite file (`eval-app/data/validation.db`) and
imports `eval-app/corpus/` on first start. The first account you register becomes the admin.
`npm test` and `npm run typecheck` need no credentials.

## Data flow

```
src/data/*, corpus files ──► python -m review_export ──► eval-app/corpus/
                                (from src/, reads via data.corpus_files.read)
   patients/<PT>.json   biodata + encounters (labs, imaging, prescriptions) + sessions/segments
                        (brief, photos, both rubrics), edit-free originals
   records/<PT>_<S>.json  one ConversationRecord per chat (docs/conversation_record.md)
   index.json           what was exported
                                         │
              npm run import  (or first start on SQLite, or Admin ▸ Re-import corpus)
                                         ▼
                        active backend: SQLite  or  Supabase (Postgres + Auth)
```

Export the pilot (8 patients, 8 segments with real briefs and rubrics) or more:

```bash
cd src
PYTHONPYCACHEPREFIX=/tmp/pyc python -m review_export                    # pilot patients
PYTHONPYCACHEPREFIX=/tmp/pyc python -m review_export --patients PT000004
PYTHONPYCACHEPREFIX=/tmp/pyc python -m review_export --all              # whole cohort
```

Until the pipeline has produced real conversations, `records/` holds **sample** conversations
written from the real briefs and rubrics (their `run.run_id` is `FIXTURE`; the app labels them
"Sample"). Real `ConversationRecord` files dropped into `eval-app/corpus/records/` import the
same way and replace a sample with the same key.

Doctors' edits never overwrite the originals: they are rows in `record_edits` (who, when, why,
before, after) and the screens overlay the latest edit.

## What doctors can do

| Area | Where | Notes |
| --- | --- | --- |
| EMR | Patients ▸ patient ▸ timeline / encounter | biodata always visible; edit any value with a reason; mark each record Valid / Issue |
| Labs, imaging, prescriptions | top-bar pages and patient tabs | each result shows its encounter; abnormal filter |
| Map | Map, patient ▸ Map | biodata → encounters → results → chat segments that cite them (linked encounters and opened documents) |
| Chats | Chats ▸ chat | scenario brief, both rubrics, EMR context, photos, judge reasons; click a message for only its criteria; mark met / not met / n/a; add criteria; edit messages |
| How to validate | `/how-to` | screenshots in `eval-app/public/howto/` |
| Admin | Admin, Agreement, Contributors | two raters per chat, auto-assign, compare, agreement, CSV/JSON export, roles |

Roles: `clinician`, `engineer`, `admin`. `tool_use` criteria and tool-call arguments/results are
removed **on the server** for everyone but engineers (and admins who switch the engineer view on).

## Supabase (optional)

Set three variables and restart; the backend is chosen only by the environment:

| Variable | Where in Supabase |
| --- | --- |
| `NEXT_PUBLIC_SUPABASE_URL` | Project Settings ▸ API ▸ Project URL |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Project Settings ▸ API ▸ `anon` public key |
| `SUPABASE_SERVICE_ROLE_KEY` | Project Settings ▸ API ▸ `service_role` key (server only, never in the browser) |

### What you must do in Supabase

1. **Create a project** (any region). Note the project URL and the two keys above.
2. **Run the schema**: open SQL editor and run `supabase/migrations/0001_validation_platform.sql`
   (or `supabase link` then `supabase db push`). It creates the tables, indexes, the
   `next_sequence` function and row level security.
3. **Auth ▸ Providers ▸ Email**: enable email + password. For a closed team, turn **Confirm email
   off** (the app creates users with `auth.admin.createUser`, already confirmed, so confirmation
   is not needed either way) and turn **Allow new users to sign up** off if you do not want
   anyone to register through Supabase directly; the app registers users itself.
4. **Environment** for the app (`eval-app/.env.local`, copy `.env.example`): the three variables
   above and `AUTH_SECRET` (any long random string; signs the session cookie, required in
   production).
5. **Load the data**: `cd eval-app && npm run import` (or Admin ▸ Re-import corpus). On Supabase
   the corpus is never auto-imported.
6. **Register the first account** in the app; it becomes admin.

No Storage bucket is used (photos are descriptions in the record). No Supabase Edge Functions.

How it fits: the server uses the service-role key (bypasses RLS) and enforces roles itself;
users sign in with email and password against Supabase Auth, the app issues its own signed
cookie. RLS exists so the anon key, which is public, can read little and write nothing; the
`conversations` table has no read policy because its records contain engineer-only criteria.
`eval-app/src/lib/store/` holds the seam: `schema.ts` (one description of every table),
`sqlite-gateway.ts`, `supabase-gateway.ts`; a test checks the migration against `schema.ts`.

## Limits

- The `viz/` tool is not folded in as-is: the patient map is rebuilt in the app from the
  exported bundles and chat citations. The Python integrity checks in `viz/build_graph.py`
  (issues, semantic checks) are not reproduced.
- Sample conversations are illustrative, not pipeline output.
- Engineers and admins can see tool arguments; the engineer view is a role or an admin toggle.
