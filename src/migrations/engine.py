"""
One database engine for every migration script, chosen from the environment so
the same code targets local SQLite in development and Postgres in production
(e.g. Vercel Postgres / Neon / Supabase) with no edits.

  DATABASE_URL unset  -> sqlite:///src/sandbox/medagent.db   (the file sandbox/api.py serves)
  DATABASE_URL set    -> used verbatim, e.g. postgresql+psycopg://user:pass@host/db

Defaulting to sandbox/medagent.db means the read-only EMR API (sandbox/api.py)
and the review app share a single database: the app's extra tables (session
seeds, chat sessions, doctors) are simply invisible to the API, which only ever
queries the patient/EMR tables.
"""

import os
import pathlib

from sqlalchemy.engine import Engine
from sqlmodel import create_engine

# src/sandbox/medagent.db -- resolved relative to this file so it works from any cwd.
DEFAULT_SQLITE_PATH = pathlib.Path(__file__).resolve().parents[1] / "sandbox" / "medagent.db"


def database_url() -> str:
    """The configured DATABASE_URL, or the local SQLite file the API already uses."""
    return os.environ.get("DATABASE_URL") or f"sqlite:///{DEFAULT_SQLITE_PATH}"


def is_sqlite(url: str | None = None) -> bool:
    return (url or database_url()).startswith("sqlite")


def get_engine(echo: bool = False) -> Engine:
    """A SQLModel/SQLAlchemy engine for the configured database.

    check_same_thread=False lets a SQLite-backed dev database be shared across a
    web server's request threads; it is a no-op for Postgres.
    """
    url = database_url()
    connect_args = {"check_same_thread": False} if is_sqlite(url) else {}
    return create_engine(url, echo=echo, connect_args=connect_args)


def describe_target() -> str:
    """A human-readable, credential-free description of where a migration will write."""
    url = database_url()
    if is_sqlite(url):
        return f"SQLite file: {DEFAULT_SQLITE_PATH}" if "DATABASE_URL" not in os.environ else url
    # Strip any user:pass@ from a Postgres-style URL before printing.
    scheme, _, rest = url.partition("://")
    host = rest.split("@")[-1]
    return f"{scheme}://{host}"
