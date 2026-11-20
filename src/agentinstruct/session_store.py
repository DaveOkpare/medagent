"""The scratchpad the tools read and write.

The sandbox is read only, so nothing the assistant learns or decides has anywhere
to go. This is that somewhere, and it is nothing more than that: every tool the
sandbox does not answer records its call here and reads back what it recorded
earlier. No other code puts anything in it, so what ends up in the file is
exactly the traffic of one session's tool calls.

Entries are keyed by the tool that made them, so the store learns its shape from
the toolset rather than from a list of kinds written down here. A tool added to
`tools.py` needs no change in this module.

One JSON file per session, written next to the trace and flushed on every write,
for the same reason `Runner.converse` writes the trace after every exchange -- a
crash must cost one entry rather than the whole session. A file rather than a
table because there is no query load here, and a person checking a bad transcript
can read a file.

The trace carries a copy under `recorded`, which is an audit snapshot rather than
a second source of truth. Both are rendered from the one dict this class holds,
at moments the runner controls, so neither can drift from the other.

The store belongs to the runner and survives every segment boundary within a
session. Surviving the boundary is the point -- what the assistant saves in
segment one has to be readable in segment three.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, Callable

STORE_SUFFIX = ".scratch.json"


@dataclass
class SessionStore:
    """One session's scratchpad, and the file holding it.

    A store built without a path keeps its calls in memory and never writes.
    That is what a test gets; a real run always goes through `for_session`.
    """

    path: Path | None = None
    calls: dict[str, list[dict]] = field(default_factory=dict)
    # What the assistant knows about the patient, as against what it has done. The calls are a log
    # and only grow; this is a state and is kept current, which is what makes it worth reading back
    # into a context before answering.
    patient_state: dict[str, object] = field(default_factory=dict)
    # What the running segment's tools resolve and the assistant is never told. The runner replaces it
    # at each segment boundary, so a tool always reads the segment that is open.
    facts: dict[str, str] = field(default_factory=dict)
    # How many tool calls the session has made, which a toolset can ration. Not part of `as_json`: it is
    # a running total, not something the assistant did.
    tool_calls_made: int = 0

    @classmethod
    def for_session(cls, seed_id: str, output_dir: Path) -> SessionStore:
        """A scratchpad that persists beside this session's trace.

        Args:
            seed_id: The session's seed id, e.g. `PT000001/S-001`.
            output_dir: The directory the trace is written to.
        """
        return cls(path=output_dir / f"{seed_id.replace('/', '_')}{STORE_SUFFIX}")

    def entries(self, tool: str) -> list[dict]:
        """Everything one tool has recorded this session, oldest first.

        Args:
            tool: The tool's name.
        """
        return self.calls.get(tool, [])

    def record(self, tool: str, arguments: dict) -> None:
        """Append one call and put it on disk before returning.

        Args:
            tool: The tool making the call.
            arguments: What the model passed it.
        """
        self.calls.setdefault(tool, []).append(arguments)
        self.flush()

    def clear(self) -> None:
        """Discard a previous session, on disk as well as in memory."""
        self.calls = {}
        self.patient_state = {}
        self.facts = {}
        self.tool_calls_made = 0
        self.flush()

    def flush(self) -> None:
        """Write the scratchpad out, or do nothing if it has no file."""
        if self.path is None:
            return
        self.path.write_text(
            json.dumps(self.as_json(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def as_json(self) -> dict:
        """Every call this session has recorded, keyed by tool, and the state it has built."""
        recorded = dict(self.calls)
        return {**recorded, "patient_state": dict(self.patient_state)} if self.patient_state else recorded


def use_scratchpad(handler: Callable[..., Any]) -> Callable[..., Any]:
    """Record each decorated handler call in its supplied session store.

    Args:
        handler: Domain handler whose first argument is a `SessionStore`.
    """

    @wraps(handler)
    def recorded(store: SessionStore, **arguments: Any) -> Any:
        store.record(handler.__name__, arguments)
        return handler(store, **arguments)

    return recorded
