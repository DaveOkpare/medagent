"""
Migration scripts that load the project's established JSON datasets into the
relational database the review web app reads from.

Data sources and where each lands:

  data/patients.json      -> patient / sociocultural / encounter_plan / ...   (via sandbox.db, reused)
  data/emr.json           -> emr_timeline_event / vitals / notes / labs / ...  (via sandbox.db, reused)
  data/session_seeds.json -> assistant_identity / session_seed / session_segment
  data/chat_sessions/*    -> chat_session / chat_turn / chat_tool_call / chat_tool_result

The patient + EMR tables and their loaders already exist in sandbox/db.py; this
package deliberately reuses them rather than duplicating that mapping, and only
adds the tables sandbox/db.py does not cover (session seeds, generated chat
sessions, and the app's auth/contribution tables). See migrations/README.md.

Run everything, from src/:  uv run python -m migrations.run_all
"""
