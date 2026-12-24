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
PYTHONPYCACHEPREFIX=/tmp/pyc python -m review_export --cohort eval       # the 40 evaluation pilot patients
PYTHONPYCACHEPREFIX=/tmp/pyc python -m review_export --records-from RUN/records   # copy a pipeline run's chats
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
| Map | Map, patient ▸ Map | **Linkages**: biodata, conditions, planned timeline, visits, diagnoses/labs/imaging/drugs, chat sessions, segments and rubrics on one time axis, with reference checks. **Records & chats**: visits with their results and the segments that cite them |
| Chats | Chats ▸ chat | scenario brief, both rubrics, EMR context, photos, judge reasons; click a message for only its criteria; mark met / not met / n/a; add criteria; edit messages |
| How to validate | `/how-to` | screenshots in `eval-app/public/howto/` |
| Admin | Admin, Agreement, Contributors | two raters per chat, auto-assign, compare, agreement, CSV/JSON export, roles |

## What doctors add, and how it is tagged

Nothing a doctor writes replaces corpus material. It is stored beside it, tagged with an `origin`, with
who wrote it (the anonymised rater id), when, and why.

| Doctor action | Table | `origin` | Link to the original |
|---|---|---|---|
| Correct a message, brief, EMR value or a criterion's title, text or weight | `record_edits` | `clinician_edit` | `entity_type` + `entity_key`; keeps the value before and after |
| Add a message (patient or assistant) after any message | `added_turns` | `clinician_added` | `after_turn_index` (where it sits); its index is 10000 + a sequence number |
| Add a criterion to a message | `custom_criteria` | `clinician_added` | `turn_index` (the message it applies to) |

Reworded criteria are a separate path from added ones: they are corrections linked to the original
criterion (shown as "Reworded by R001, see the original"), refused once the other rater has marked the
criterion, and not allowed on auto-verified (code) criteria or on `tool_use` criteria the viewer cannot see.
An added message belongs to its author until another doctor rates it, adds a criterion to it or writes a
message after it. After that it is fixed.

`/api/export?format=contributions` (Admin page) lists all three kinds, one row each, with the origin
column. The ratings export carries `turn_origin` (`corpus` or `clinician_added`) per row.

## Who gets which chat

Two doctors review every chat. Doctors take chats themselves with **Take my next chat** on the home
page; the Admin page's auto-assign button fills the same queue in bulk.

- **Coverage first:** every chat gets a first doctor before any chat gets a second. A second doctor is
  offered a chat the first has already submitted before one that is merely claimed.
- **Evaluation first:** the `eval` cohort is the default. The training (`main`) cohort stays closed
  until every evaluation chat has two submitted reviews, then each doctor may take one with
  **Take a training chat**. With no evaluation chats imported, training is open.
- **Open limit:** a doctor holds at most 3 unsubmitted chats (`MAX_OPEN_ASSIGNMENTS`).
- **Admins** are outside all of this: they open any chat, press **Review this chat**, and mark it. Their
  reviews never count towards the two doctors or the training unlock.

The rules are pure functions in `eval-app/src/lib/assignment.ts`; the cohort comes from the patient
bundle's `cohort` field (`python -m review_export --cohort eval` exports the evaluation pilot patients). Chats come from the
pipeline: run it, then `--records-from <run>/records` copies the `EV*` records in unchanged. Verdicts the pipeline decided from the
tool calls carry `source: "code"` and show as **Auto-verified** to engineers.

Roles: `clinician`, `engineer`, `admin`. `tool_use` criteria and tool-call arguments/results are
removed **on the server** until the viewer has the engineering checks on. Engineers always do; a clinician or
admin switches them on with the wrench in the top bar. For them marking those checks is optional: submitting a
review never waits on them.

## Supabase (optional)

Set three variables and restart; the backend is chosen only by the environment:

| Variable | Where in Supabase |
| --- | --- |
| `NEXT_PUBLIC_SUPABASE_URL` | Project Settings ▸ API ▸ Project URL |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Project Settings ▸ API Keys ▸ the **publishable** key (`sb_publishable_…`); on the "Legacy" tab it is the `anon` key |
| `SUPABASE_SERVICE_ROLE_KEY` | Project Settings ▸ API Keys ▸ "Publishable and secret API keys" tab ▸ the **secret** key (`sb_secret_…`, click Reveal); on the "Legacy anon, service_role API keys" tab it is `service_role`. Either works. Server only, never in the browser |

### What you must do in Supabase

1. **Create a project** (any region). Note the project URL and the two keys above.
2. **Run the schema**: open SQL editor and run `supabase/migrations/0001_validation_platform.sql`, then `0002_clinician_contributions.sql` (adds the `origin` tags and the `added_turns` table; run it before deploying a version that uses them)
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

- The `viz/` graph is rebuilt in the app (`linkage-graph.ts`) from the exported bundles. It keeps the
  reference checks (dangling or forward-in-time citations, visits without a planned event) but not the
  clinical coherence checks in `viz/semantic_checks.py` (doses, ages, sex, dates); run `viz/` for those.
- Sample conversations are illustrative, not pipeline output.
- Tool arguments and `tool_use` criteria are visible to engineers and to anyone who switches the engineering view on.
