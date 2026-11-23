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

The patient state outlives the session. It is one state per patient, handed from
session to session in the order they are held: a store built with a `StateLedger`
starts each session from the state the previous sessions left, writes its own
state back to the ledger as it changes, and is reset to the state as it stood
before it, so a replay is idempotent (see `agentinstruct/state_ledger.py`). The
calls, the facts and the call count are still the session's own.

The store also carries when the session takes place, `days_ago`, which the tools
forward so that the sandbox shows only what existed before the conversation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from agentinstruct.state_ledger import StateLedger

STORE_SUFFIX = ".scratch.json"


@dataclass
class SessionStore:
    """One session's scratchpad, and the file holding it.

    A store built without a path keeps its calls in memory and never writes.
    That is what a test gets; a real run always goes through `for_session`.
    A store built without a ledger keeps its patient state to itself, as a test does.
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
    # How many days before the dataset's "now" this session takes place, or `None` for no cut. The tools
    # forward it, and the sandbox then answers only from records dated up to that day; the ledger orders
    # a patient's sessions by it. Configuration, not scratch: a reset leaves it alone.
    days_ago: float | None = None
    # The highest event index among the visits this session is about, or 0. Of the visits dated the
    # session's own day, the sandbox shows those up to it, since the corpus cannot order a day's visits.
    max_linked_visit: int = 0
    # Whose state this is and which session of theirs is running, for the ledger that carries the state
    # from one session to the next. Without all three the state is this session's alone.
    ledger: StateLedger | None = None
    subject: str = ""
    session_id: str = ""

    def __post_init__(self) -> None:
        self.patient_state = self.patient_state or self._state_before()

    @classmethod
    def for_session(cls, seed_id: str, output_dir: Path, ledger: StateLedger | None = None,
                    days_ago: float | None = None) -> SessionStore:
        """A scratchpad that persists beside this session's trace and shares its patient's state.

        Args:
            seed_id: The session's seed id, e.g. `PT000001/S-001`: the patient, then the session.
            output_dir: The directory the trace is written to, which also holds the patient's ledger.
            ledger: Where the patient's state is carried between sessions; by default the files in
                `output_dir`, which is what makes one patient's sessions run in separate processes
                still share it.
            days_ago: How many days before the dataset's "now" the session takes place.
        """
        subject, _, session_id = seed_id.partition("/")
        return cls(path=output_dir / f"{seed_id.replace('/', '_')}{STORE_SUFFIX}",
                   ledger=(ledger or StateLedger(output_dir)) if session_id else None,
                   subject=subject, session_id=session_id, days_ago=days_ago)

    @property
    def carries_state_between_sessions(self) -> bool:
        """Whether this store shares its patient state with the patient's other sessions."""
        return self.ledger is not None and bool(self.subject) and bool(self.session_id)

    def _state_before(self) -> dict[str, object]:
        if not self.carries_state_between_sessions:
            return {}
        return self.ledger.state_before(self.subject, self.session_id, self.days_ago)

    def begin_session(self) -> None:
        """Start from the patient state as it stood before this session, whatever ran since the last start.

        The sessions held after this one are forgotten, because what they wrote was built on a state
        that is changing; they have to be run again. A store with no ledger keeps the state it has.
        """
        if self.carries_state_between_sessions:
            self.patient_state = self._state_before()
            self.ledger.drop_after(self.subject, self.session_id, self.days_ago)
        self.flush()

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
        """Discard a previous run of this session, on disk as well as in memory.

        The patient state goes back to what the patient's earlier sessions left, not to empty.
        """
        self.calls = {}
        self.patient_state = {}
        self.facts = {}
        self.tool_calls_made = 0
        self.begin_session()

    def flush(self) -> None:
        """Write the scratchpad out, and the patient state to the ledger, where either has a home."""
        if self.carries_state_between_sessions:
            self.ledger.record(self.subject, self.session_id, self.days_ago, self.patient_state)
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
