"""One state per subject, carried from session to session in the order the sessions are held.

A patient's sessions are a series, not isolated runs: what the assistant learned in the first is
there at the start of the second. The ledger keeps, for each subject, the state each session ended
with. A session starts from the state of the latest session held before it, so:

- a session never reads what a later session wrote, because only earlier entries are looked at;
- a replayed session starts from the state as it stood before it, however often it is replayed,
  because the entry it reads is its predecessor's, never its own;
- two subjects never share anything, because each has its own entries (and its own file).

"Before" is the sandbox's own sense of it (`sandbox.session_clock.was_held_before`): an earlier day,
or the same day with a lower session id. The day comes first because 138 patients have a session
dated before one with a lower id, and the tools already show those sessions in date order. Entries
are whole-state snapshots rather than a log of writes, because the state is itself kept current: a
field written again replaces the old value and writing nothing forgets it, so a snapshot loses
nothing a replay of the writes would have kept.

Held in memory when no directory is given, which is what a test gets; otherwise one JSON file per
subject, read afresh on every call so that two runners in one process, or two processes one after
the other, see the same ledger. Sessions of one subject are meant to be run one after another.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from data.corpus_files import read
from sandbox.session_clock import was_held_before

LEDGER_SUFFIX = ".patient_state.json"
DAYS_AGO, STATE = "days_ago", "state"


class StateLedger:
    """The state each session of each subject ended with.

    Args:
        directory: Where the per-subject files live, or `None` to keep the ledger in memory.
    """

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory
        self._in_memory: dict[str, dict[str, dict]] = {}

    def state_before(self, subject: str, session_id: str, days_ago: float | None) -> dict:
        """The state the latest earlier session of this subject ended with, or an empty one.

        Args:
            subject: Whose state, such as a record number.
            session_id: The session about to start; its own entry and later ones are never read.
            days_ago: Days before the anchor that session is held, or `None` if unknown.

        Returns:
            A copy, so the caller's writes cannot reach the ledger.
        """
        entries = self._entries(subject)
        earlier = [held for held, entry in entries.items()
                   if was_held_before(entry[DAYS_AGO], held, days_ago, session_id)]
        if not earlier:
            return {}
        latest = earlier[0]
        for held in earlier[1:]:
            if was_held_before(entries[latest][DAYS_AGO], latest, entries[held][DAYS_AGO], held):
                latest = held
        return copy.deepcopy(entries[latest][STATE])

    def record(self, subject: str, session_id: str, days_ago: float | None, state: dict) -> None:
        """Set the state this session has ended with so far, replacing its previous entry.

        Args:
            subject: Whose state.
            session_id: The session writing.
            days_ago: Days before the anchor that session is held, or `None` if unknown.
            state: The whole state, copied in.
        """
        entries = self._entries(subject)
        entries[session_id] = {DAYS_AGO: days_ago, STATE: copy.deepcopy(state)}
        self._save(subject, entries)

    def drop_after(self, subject: str, session_id: str, days_ago: float | None) -> None:
        """Forget the sessions held after this one, whose entries were built on a state about to change.

        Args:
            subject: Whose state.
            session_id: The session starting; later sessions must be run again to write theirs.
            days_ago: Days before the anchor that session is held, or `None` if unknown.
        """
        entries = self._entries(subject)
        kept = {held: entry for held, entry in entries.items()
                if held == session_id or not was_held_before(days_ago, session_id, entry[DAYS_AGO], held)}
        if len(kept) != len(entries):
            self._save(subject, kept)

    def _path(self, subject: str) -> Path:
        return self.directory / f"{subject.replace('/', '_')}{LEDGER_SUFFIX}"

    def _entries(self, subject: str) -> dict[str, dict]:
        if self.directory is None:
            return self._in_memory.setdefault(subject, {})
        path = self._path(subject)
        return read(path) if path.exists() else {}

    def _save(self, subject: str, entries: dict[str, dict]) -> None:
        if self.directory is None:
            self._in_memory[subject] = entries
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(subject).write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
