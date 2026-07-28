"""
Build the whole review-app database from the established JSON datasets, in
dependency order: patients -> EMR -> session seeds -> generated chat sessions.

Patients and EMR are loaded by sandbox/db.py's own loaders (reused verbatim);
this orchestrator only adds the session-seed and chat-session steps and wires
them onto one engine, so every table -- sandbox's and this package's -- is
created together on the shared SQLModel.metadata.

From src/:
  uv run python -m migrations.run_all            # build; loads patients/EMR only if empty
  uv run python -m migrations.run_all --fresh    # drop everything first, then full rebuild

Target database is chosen by DATABASE_URL (see migrations/engine.py).
"""

import argparse

from sqlalchemy import func
from sqlmodel import Session, SQLModel, select

import sandbox.db as sdb  # registers patient/EMR tables + provides their loaders
from migrations import models  # noqa: F401  -- registers the app's tables on the shared metadata
from migrations.engine import describe_target, get_engine
from migrations.migrate_chat_sessions import load_chat_sessions
from migrations.migrate_session_seeds import load_session_seeds


def run(fresh: bool = False, echo: bool = False) -> None:
    engine = get_engine(echo=echo)
    print(f"target: {describe_target()}")

    if fresh:
        print("  --fresh: dropping all tables")
        SQLModel.metadata.drop_all(engine)
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        existing_patients = session.exec(select(func.count()).select_from(sdb.Patient)).one()
        if existing_patients == 0:
            patients = sdb.load_patients(session)
            emr = sdb.load_emr(session)
            print(f"  patients            {patients}")
            print(f"  emr_timeline_event  {emr}")
        else:
            print(f"  patients            skipped ({existing_patients} already present; --fresh to rebuild)")

        seed_counts = load_session_seeds(session)
        print("  session_seeds       " + ", ".join(f"{k}={v}" for k, v in seed_counts.items()))

        chat_counts = load_chat_sessions(session)
        print("  chat_sessions       " + ", ".join(f"{k}={v}" for k, v in chat_counts.items()))

    print("done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the review-app database from the JSON datasets.")
    parser.add_argument("--fresh", action="store_true",
                        help="Drop every table before loading (wipes reviewer edits; use only pre-go-live).")
    parser.add_argument("--echo", action="store_true", help="Echo emitted SQL.")
    args = parser.parse_args()
    run(fresh=args.fresh, echo=args.echo)


if __name__ == "__main__":
    main()
