# MedAgent Review (eval-app)

A physician review interface for verifying and refining generated MedAgent chat
sessions. Reviewers read the full patient context, work through a conversation
turn by turn, correct anything unsafe or inaccurate, mark every rubric
criterion Met / Not met / N/A, and submit. Every session is rated independently
by exactly two raters; admins assign sessions, compare the two ratings, and
export the data.

Self-contained Next.js app, deployed from the `eval-app/` root and independent
of the Python data pipeline in the repo root.

## Stack

- **Next.js 15** (App Router) + **React 19** + **TypeScript** (strict)
- **Tailwind CSS** with a calm, theme-aware (light/dark) clinical design system
- **jose** (JWT sessions) + **bcryptjs** (password hashing)
- **SQLite** via `better-sqlite3` for all persistent state; no external
  infrastructure
- Data behind a **repository seam** (`src/lib/repo.ts`, `assignment-repo.ts`,
  `rating-repo.ts`, `auth.ts`)

## Run locally

```bash
cd eval-app
npm install
npm run dev            # http://localhost:3000
```

The first account you register becomes the admin. About and How-to are public;
everything else requires sign-in.

Scripts: `npm run build`, `npm run start`, `npm run typecheck`, `npm test`
(Node's built-in test runner over the pure logic), `npm run sync-rubrics`.

## Environment

| Variable        | Purpose                                              | Default                                        |
|-----------------|------------------------------------------------------|------------------------------------------------|
| `AUTH_SECRET`   | HMAC secret for signing 24h session JWTs             | insecure dev value, **only** when `NODE_ENV !== "production"`; in production an unset secret throws |
| `EVAL_DB_PATH`  | SQLite file                                          | `./data/review.db` (git-ignored; directory is created) |
| `DATABASE_URL`  | (future) Postgres / Turso for hosted deployments     | not read yet                                   |

## Persistence

All state lives in one SQLite file (`EVAL_DB_PATH`), created and migrated on
first use (`CREATE TABLE IF NOT EXISTS`, WAL mode, foreign keys on). Sessions
are seeded from the mock data in `src/lib/seed-data.ts` when the `sessions`
table is empty; patients, EMR and segment objectives are still read from that
module.

| Table                | Holds                                                                                   |
|----------------------|-----------------------------------------------------------------------------------------|
| `users`              | account, bcrypt hash, `is_admin`, stable `rater_id` (`R001`, `R002`, ...)               |
| `contributions`, `session_verifications` | per-user verified / edit counts (Contributors page)                 |
| `sessions`           | transcript (turns as JSON), transcript review status, themes, seed rubrics              |
| `assignments`        | (session, user) pairs; at most 2 per session                                            |
| `ratings`            | one row per session x rater x criterion: verdict, comment, timestamps, rater id, and the side and weight at rating time |
| `custom_criteria`, `custom_criterion_counters` | criteria raters add during review (see below), and the per-session counter behind their ids |
| `rater_submissions`  | a rater's completed review of a session                                                 |

The first registered account becomes admin (the rule is evaluated inside the
insert transaction, so it persists and cannot race).

The SQL is portable on purpose (standard types, `CHECK` / `FOREIGN KEY`,
`INSERT ... ON CONFLICT`, ISO-8601 text timestamps, no SQLite-only functions),
so it can move to Postgres later. Swapping needs a new `db.ts` and `?` to `$n`
placeholders; not implemented now.

**Vercel caveat:** Vercel serverless filesystems are not persistent (and are
per-instance), so a SQLite file there loses data. Run this app on a host with a
persistent disk, or implement the `DATABASE_URL` path (Postgres or Turso)
before hosting on Vercel. Deploying to Vercel as-is would not retain accounts or
ratings.

## Rubrics

A session's rubric is the generic criteria for each side (assistant / simulated
patient) plus, for each discussion type in `session.themes`, that theme's
criteria for the same side. The Python repo owns the data
(`src/data/general_rubrics_ai_agent.json`, `general_rubrics_user_agent.json`,
`theme_based_rubrics.json`); because the app deploys standalone it cannot read
files outside `eval-app/`, so the three files are copied to
`eval-app/src/data/`:

```bash
npm run sync-rubrics            # copy from ../src/data, then validate
npm run sync-rubrics -- --check # exit 1 if the copies are stale
```

Run it from a full checkout whenever the Python-side files change and commit the
result. The script also checks ids are unique and weights are integers in -10..10.

Scoring (`src/lib/scoring.ts`, the rule in `schema/rubrics.py`): `met` awards the
criterion's signed weight (a met negative-weight criterion is a penalty),
`not_met` awards 0, `na` is excluded. `earned` = sum of met weights; `available`
= sum of positive weights of applicable criteria; `score` = earned / available
clipped to [0, 1], or "no score" when available is 0. Unrated criteria are left
out, so a partial rating shows the score so far.

### Clinician-added criteria

In the rubric window, **Add criterion** lets a rater add a criterion to the
session: text (required, trimmed, 300 characters at most), side (`ai_agent` or
`user_agent` in the API), an integer weight from -10 to 10 excluding 0 (the
corpus scale: positive is desired behaviour, negative a penalty), and an
optional tag from the session's own themes. It is stored on the session
(`id` = `CUSTOM-<session>-<n>`, never reused, plus the author's rater id and
`created_at`), so both raters mark the same list. It is marked, scored and
required for submit like any corpus criterion.

- The author can edit or delete it only while no other rater has rated it;
  after that it shows as locked. Raters see "Added by you" or "Clinician-added",
  never the other rater's id.
- Adding is refused once any rater of the session has submitted (the list is
  frozen so both reviews cover the same criteria), and at 25 per rater per
  session. The other rater sees new criteria when they next open the rubric
  window; a submit that misses one reports it as unrated.
- API: `GET`/`POST /api/sessions/[id]/criteria`, `PATCH`/`DELETE
  /api/sessions/[id]/criteria/[criterionId]`; assigned raters only (401 / 403
  like the ratings route), validated server-side. Deleting also removes the
  author's rating of it.
- Comparison, agreement and exports include them. Export rows gain `source`
  (`corpus` or `clinician`), `author_rater_id` and `criterion_text` (both empty for
  corpus criteria, whose wording lives in the rubric files);
  the comparison page marks them with the author's rater id.

## Assignment, rating and double rating

- Every account is a rater with a stable id (`R001`...) shown in the header and
  stored on each rating.
- **Admin > `/admin`**: auto-assign (balanced greedy fill to 2 raters per
  session across non-admin accounts), manual assign / unassign (a rater who has
  started cannot be unassigned; a session never exceeds 2 raters).
- **Rater queue (`/`)**: only the sessions assigned to you, in a "To review" and
  a "Finished" tab. `/review/[id]` for a session that is not yours shows "Not
  assigned"; the APIs return 403.
- **Rubric window** (header button on the review page): criteria grouped by side
  then category with title, category, match criteria and signed weight
  (penalties in red); Met / Not met / N/A plus an optional comment; filter to
  unrated; live score per side. Keyboard on a row: `M` met, `N` not met, `A` n/a,
  `X`/Backspace clear, `C` comment, `J`/`K` or arrows to move. Each change is
  saved at once.
- **Submit** needs every criterion rated, then locks the rater's ratings. A
  rater never sees the other rater's verdicts: rater endpoints return only your
  own rows, and the comparison is admin-only and only after both have submitted.
- **Comparison** (`/admin/compare/[id]`): side by side, disagreements
  highlighted, "disagreements only" filter. **Agreement** is percent agreement over
  criteria both raters marked applicable (met / not met), plus Cohen's kappa on
  that same 2x2 table (`n/a` when not computable, e.g. no shared criteria or one
  verdict used throughout). Criteria where only one rater said N/A are counted
  separately as "applicability splits". **`/agreement`** pools every double-rated
  session by summing the 2x2 tables (a micro average). No adjudication workflow.

## Export

Admin-only, submitted reviews only, raters as anonymised ids (never email or name):

| Request                          | Rows                                                                                 |
|----------------------------------|--------------------------------------------------------------------------------------|
| `GET /api/export?format=csv`     | one per session x rater x criterion: `session_id, mrn, rater_id, side, criterion_id, weight, verdict (met/not_met/na), comment, submitted_at, source, author_rater_id, criterion_text` |
| `GET /api/export?format=json`    | the same rows as JSON                                                                |
| `GET /api/export?format=scores`  | one per session x rater x side: `earned, available, score` (CSV; add `&as=json`)     |

CSV follows RFC 4180 (CRLF records; fields with commas, quotes or line breaks are
quoted with doubled quotes). A text cell beginning with `=`, `+`, `-`, `@`,
tab or CR gets a leading apostrophe so a spreadsheet does not run it as a
formula (numbers are written as they are; JSON is unchanged). Buttons are on
`/admin`.

## Choices worth reviewing

- The transcript stays editable by both raters of a session (unchanged feature);
  ratings are against whatever the transcript is at the time. "Mark verified"
  remains a separate, session-level transcript status and is not the rubric
  submission.
- Only generic + theme criteria are rated; the per-session `rubrics` generated by
  `jobs/rubrics/` are still shown in the context panel but are not markable (their
  ids are not globally unique).
- `ratings.weight` and `side` are copied at rating time, so exports and scores
  stay stable if the rubric files are re-synced later. Comparison views use the
  current files.
- Auto-assign excludes admin accounts; an admin can be assigned by hand.
- A rater must rate every criterion before submitting (there is no bulk
  "mark rest N/A").
- Clinician-added criteria are not part of the synced rubric files, so they
  never reach the Python pipeline unless an admin copies them over from the
  export.

## Routes

| Route                       | Purpose                                                        |
|-----------------------------|----------------------------------------------------------------|
| `/`                         | Your assigned sessions (To review / Finished)                  |
| `/review/[sessionId]`       | Context + editable transcript + rubric rating window           |
| `/admin`                    | Admin: assignment, progress, export buttons                    |
| `/admin/compare/[sessionId]`| Admin: side-by-side comparison of a double-rated session       |
| `/agreement`                | Admin: pooled and per-session agreement                        |
| `/patients/[mrn]`           | Patient Atlas, full manual EMR walkthrough                     |
| `/contributors`             | Per-reviewer verified/edit counts                              |
| `/about`, `/how-to`         | Objective and the step-by-step evaluation workflow             |
| `/login`, `/register`       | Auth                                                           |

## Wiring the real clinical data (later)

Patients, EMR and objectives are still mock (`src/lib/seed-data.ts`); sessions
are seeded from it. To use the migrated database, replace the seed reads in
`repo.ts` with queries; callers (API routes, pages, components) do not change.
Types in `src/lib/types.ts` mirror the DB rows.
