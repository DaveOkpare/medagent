# migrations

Loads the project's established JSON datasets into the relational database the
physician review web app reads from. Built on the same SQLModel schema and
loaders as [`sandbox/db.py`](../sandbox/db.py) — the patient and EMR tables and
their JSON→row mapping are **reused**, not reimplemented. This package only adds
what `sandbox/db.py` does not cover.

## What migrates where

| Source (`src/data/…`)      | Tables                                                              | Loader |
|----------------------------|--------------------------------------------------------------------|--------|
| `patients.json`            | `patient`, `sociocultural`, `encounter_plan`, `encounter_highlight`| `sandbox.db.load_patients` (reused) |
| `emr.json`                 | `emr_timeline_event`, `vital_signs`, `clinical_note_record`, `diagnosis_entry`, `lab_investigation_report`, `lab_metric`, `imaging_investigation_report`, `medication_record`, `practitioner` | `sandbox.db.load_emr` (reused) |
| `session_seeds.json`       | `assistant_identity`, `session_seed`, `session_segment`            | `migrations.migrate_session_seeds` |
| `chat_sessions/*.json`     | `chat_session`, `chat_turn`, `chat_tool_call`, `chat_tool_result` | `migrations.migrate_chat_sessions` |
| — (created empty, filled by the app) | `doctor`, `review_event`                                | schema only (`migrations.models`) |

The two context views the review UI needs are already served by the patient/EMR
tables:

- **Ordered encounter summaries** (the compact context panel) → `encounter_plan.encounter_summary`, ordered by `event_index`.
- **Patient Atlas** (full manual EMR walkthrough) → `emr_timeline_event` + its vitals / note / labs / imaging / medication children.

## The generated chat-session format

Real generated sessions are not on disk yet. The loader accepts each session as
one JSON object in `src/data/chat_sessions/<session_id>.json` and normalizes
**either** the codebase `HistoricalChatSession` shape (`dialogue_trajectory`,
`speaker`, `CoT`, `executed_tool`) **or** the friendlier engine-output shape
(`turns`, `role`, `thought`, structured `tool_calls`). Both collapse to:

```
chat_session ── chat_turn (ordered) ── chat_tool_call   (what the AI invoked)
                                     └─ chat_tool_result (what came back — editable)
```

`chat_tool_result` is a first-class table so reviewers can edit returned tool
content directly, per the agreed schema addition.

## Running

From `src/`:

```bash
# Full clean rebuild (drops + recreates every table, then loads all sources).
uv run python -m migrations.run_all --fresh

# Idempotent top-up of just the generated sessions as they are produced
# (upserts by session_id; does not touch patient/EMR/seed data or review edits).
uv run python -m migrations.migrate_chat_sessions
```

## Choosing the database

Set `DATABASE_URL` to point anywhere; unset, it uses the local SQLite file the
EMR API already serves (`sandbox/medagent.db`).

```bash
# Postgres for production (Vercel / Neon / Supabase):
export DATABASE_URL='postgresql+psycopg://user:pass@host:5432/medagent'
uv run python -m migrations.run_all --fresh
```

> **Note on re-runs once reviewers are live:** `--fresh` drops everything,
> including doctors' work in `chat_session` review columns and `review_event`.
> After go-live, top up with the per-domain scripts (which upsert by natural
> key) instead of `--fresh`.
