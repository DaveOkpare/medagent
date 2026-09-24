# medagent

A read-only EHR (electronic health record) service. It ships a seeded SQLite
database and a FastAPI app that exposes the records over HTTP, so an agent can
call the endpoints as tools.

The database is built into the image at build time and opened read-only, so the
container is immutable and needs no volumes, no migrations, and no external
database.

## Requirements

Docker. Everything else — Python 3.13, dependencies, the database — is built
inside the image.

## Quick start

Build the image:

```sh
docker build -t medagent .
```

Run it:

```sh
docker run -d --name medagent -p 8000:8000 medagent
```

Check that it's up:

```sh
curl http://localhost:8000/health
# {"ok":true}
```

Then open http://localhost:8000/docs for the interactive API browser.

To follow logs, stop, or remove the container:

```sh
docker logs -f medagent
docker stop medagent
docker rm -f medagent
```

If port 8000 is already in use on your machine, map a different host port. Only
the left side changes — the app always listens on 8000 inside the container:

```sh
docker run -d --name medagent -p 8001:8000 medagent
```

## API

| Method | Path                    | Description                                     |
| ------ | ----------------------- | ----------------------------------------------- |
| `GET`  | `/health`               | Liveness check. Returns `{"ok": true}`.         |
| `GET`  | `/patients`             | List all patients. Optional `condition` filter. |
| `GET`  | `/patients/{id}`        | Fetch one patient by id. `404` if absent.       |

A patient record looks like this:

```json
{ "id": 3, "name": "Amara Nwosu", "dob": "1990-01-05", "condition": "asthma" }
```

List every patient:

```sh
curl http://localhost:8000/patients
```

Filter by condition — the value must match the stored string exactly:

```sh
curl "http://localhost:8000/patients?condition=hypertension"
```

Fetch a single patient:

```sh
curl http://localhost:8000/patients/3
```

An unknown id returns `404` with `{"detail":"patient not found"}`.

## Using the endpoints as agent tools

FastAPI serves an OpenAPI schema at http://localhost:8000/openapi.json. It
describes every endpoint, parameter, and response, so most agent frameworks can
generate tool definitions from it directly rather than hand-writing them:

```sh
curl http://localhost:8000/openapi.json
```

The three endpoints map onto tools cleanly: `/patients` is the search tool
(narrow it with `condition`), `/patients/{id}` is the lookup tool for a known
patient, and `/health` is a cheap readiness probe. Every endpoint is a `GET`
over a read-only database, so tool calls are side-effect free and safe to
retry.

## Seed data

The database is created by `seed/build_db.py`, which runs during the image
build. It defines the `patients` schema and inserts five records covering
hypertension, type 2 diabetes, asthma, and migraine.

The data is fixed at build time. To change it, edit `SEED_ROWS` (or `SCHEMA`)
in `seed/build_db.py` and rebuild the image — writes at runtime are rejected,
since the app opens the database with `mode=ro&immutable=1`. A local
`medagent.db` is ignored by `.dockerignore` and never copied in, so the image
always carries a database built fresh from the seed script.

## Rebuilding the session corpus

The evaluation and training corpus in `src/data` is built by a set of passes that
depend on each other. Running them out of order silently undoes work: each one
derives fields from what the one before it settled. One command runs them all in
the right order, and stops at the first failure rather than leaving a corpus that
looks finished and is not:

```sh
uv run python src/sampling/rebuild_corpus.py
```

Add `--dry-run` to see what each pass would change without writing.

The order, and what each step owes the one before it:

| # | Pass | Depends on the previous because |
| - | ---- | ------------------------------- |
| 1 | `fix_session_integrity.py` | Corrects conditions, severities, outcomes and EMR citations. It can change a segment's severity or discussion type, and every later pass reads those. |
| 2 | `rebalance_eval_attacks.py` | Final authority on evaluation attack types, which step 1 retires when a segment stops having anything for a thread to act on. |
| 3 | `apply_escalation_routes.py` | An emergency's route and dispatch request follow the condition and severity step 1 settled, and its MPDS determinant code changes with severity. |
| 4 | `apply_appointment_booking.py` | A booking follows the expected outcome, and the extra turns a negotiation needs are derived from the attack types step 2 settled. |
| 5 | `apply_segment_clock.py` | The time a segment's last message lands follows how many turns it takes, which step 4 changes. |

Anything that reads the finished corpus runs after all five:

```sh
uv run python viz/build_graph.py                        # cohort graph for the viewer
uv run python src/sampling/generate_statistical_report.py
uv run python src/jobs/segment_details/run.py submit    # needs API_KEY/MODEL/BASE_URL in .env
```
