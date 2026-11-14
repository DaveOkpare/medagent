"""Reads and writes the corpus's big JSON files, one patient to a line.

`emr.json` reached 86 MB, of which 29 MB was indentation: a deeply nested record indented two spaces a
level spends more bytes on whitespace than on some of its fields, and GitHub refuses a file over 100 MB
outright. Written compactly the same data is 57 MB.

Compact JSON on one enormous line would make every diff useless, though, and knowing which patients a
sweep touched is how its work gets checked. So the layout keeps a newline between top-level entries and
nothing else: one line per patient, valid JSON, a third smaller, and a diff that still names the
patients that changed.

Minified, two files still sat above GitHub's 50 MB recommendation, because one field in each held most
of the bytes: the chat briefs were 60% of `session_seeds.json` and the lab panels 46% of `emr.json`.
Each of those two fields now lives in a file of its own, and `read` joins it back in. Every reader
therefore reads through `read` rather than `json.loads`, so which fields are stored apart is decided
here, once, and splitting another field later costs its owner a registry entry and nobody else
anything.

Usage:
    python src/data/corpus_files.py            # rewrite every corpus file in this layout
    python src/data/corpus_files.py --check    # report what each file would save
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.segment_details import the_briefs_relinked, the_briefs_unlinked
from data.visit_labs import the_panels_relinked, the_panels_unlinked

DATA_DIR = Path(__file__).resolve().parent
# The files big enough for the layout to matter. The rest are small and stay indented.
BIG_FILES = ("emr.json", "emr_eval.json", "session_seeds.json", "session_seeds_eval.json",
             "patients.json", "patient_eval.json", "past_session_summaries.json",
             "eval_pilot_40_sessions.json", "segment_details.json", "segment_details_eval.json",
             "emr_labs.json", "emr_labs_eval.json",
             "brief_rewrites.json", "brief_rewrites_eval.json")
# Compact within an entry: no space after a comma or a colon.
TIGHT = (",", ":")


@dataclass(frozen=True)
class Sidecar:
    """One field stored in a file of its own, and the pair of functions that move it.

    Both functions work in place on the payload they are given, which is what lets a 54 MB record
    set be split and rejoined without a second copy of it in memory.
    """

    filename: str
    taken_out: Callable[[Any], Any]
    put_back: Callable[[Any, Any], int]


# Which field each big file keeps elsewhere. A file absent from here is read and written whole.
SIDECARS = {
    "session_seeds.json": Sidecar("segment_details.json", the_briefs_unlinked, the_briefs_relinked),
    "session_seeds_eval.json": Sidecar("segment_details_eval.json", the_briefs_unlinked,
                                       the_briefs_relinked),
    "emr.json": Sidecar("emr_labs.json", the_panels_unlinked, the_panels_relinked),
    "emr_eval.json": Sidecar("emr_labs_eval.json", the_panels_unlinked, the_panels_relinked),
}


def as_rows(payload: Any) -> str:
    """One JSON document with a line per top-level entry.

    Args:
        payload: A dict keyed by record number, or a list of records.

    Returns:
        The document, ending in a newline.
    """
    if isinstance(payload, dict):
        rows = [f"{json.dumps(key, ensure_ascii=False)}:{_tight(value)}" for key, value in payload.items()]
        return _wrapped(rows, "{", "}")
    if isinstance(payload, list):
        return _wrapped([_tight(entry) for entry in payload], "[", "]")
    return _tight(payload) + "\n"


def _tight(value: Any) -> str:
    """One entry, with no whitespace inside it."""
    return json.dumps(value, ensure_ascii=False, separators=TIGHT)


def _wrapped(rows: List[str], opens: str, closes: str) -> str:
    """The entries between their brackets, one to a line."""
    return f"{opens}\n" + ",\n".join(rows) + f"\n{closes}\n" if rows else f"{opens}{closes}\n"


def read(path: Path) -> Any:
    """One data file, with any field stored in a file of its own joined back in.

    A file with no field stored apart reads exactly as `json.loads` would, so this is the one way
    to read any of the corpus's files. The file a field is joined from is looked for beside the
    file being read, which is what lets a test build a cohort of its own in a temporary directory.

    Args:
        path: The file to read.

    Returns:
        The payload as every reader expects it, joined field included.

    Raises:
        FileNotFoundError: If the file itself is missing.
        ValueError: If a stored field names an entry the file does not hold.
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    sidecar = SIDECARS.get(path.name)
    if sidecar is None:
        return payload
    stored = path.parent / sidecar.filename
    if stored.exists():
        sidecar.put_back(payload, json.loads(stored.read_text(encoding="utf-8")))
    return payload


def write(path: Path, payload: Any) -> None:
    """Write one data file, in the layout that file wants, with its stored field split back out.

    Every pass writes through here, so which files get the compact layout is decided once. A pass
    that wrote a big file itself undid the layout the moment it ran: `apply_segment_clock` took
    `session_seeds.json` from 55 MB to 67 MB and `emr.json` to 82 MB, silently, on a run that
    changed nothing else.

    The payload is left holding what it held. The field is taken out to write the two files and
    put straight back, so a pass that writes and then keeps reading sees no difference, and a
    payload that never held the field at all leaves the file storing it untouched.

    Args:
        path: Where to write.
        payload: What to write.
    """
    path = Path(path)
    sidecar = SIDECARS.get(path.name)
    taken = sidecar.taken_out(payload) if sidecar else None
    _write_one(path, payload)
    if not taken:
        return
    _write_one(path.parent / sidecar.filename, taken)
    sidecar.put_back(payload, taken)


def _write_one(path: Path, payload: Any) -> None:
    """One file, in the layout its name asks for."""
    if path.name in BIG_FILES:
        path.write_text(as_rows(payload), encoding="utf-8")
        return
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def rewrite(path: Path) -> int:
    """Rewrite one file in the layout, changing nothing it holds.

    Args:
        path: The file to rewrite.

    Returns:
        Bytes saved.

    Raises:
        ValueError: If the rewritten file would not read back identically.
    """
    before = path.read_bytes()
    payload = json.loads(before)
    text = as_rows(payload)
    if json.loads(text) != payload:
        msg = f"rewriting {path.name} would change what it holds"
        raise ValueError(msg)
    path.write_text(text, encoding="utf-8")
    return len(before) - len(text.encode("utf-8"))


def main() -> None:
    """Rewrites the corpus's big files with one patient to a line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    saved = 0
    for name in BIG_FILES:
        path = DATA_DIR / name
        if not path.exists():
            continue
        before = path.stat().st_size
        if arguments.check:
            payload = json.loads(path.read_text(encoding="utf-8"))
            after = len(as_rows(payload).encode("utf-8"))
        else:
            after = before - rewrite(path)
        saved += before - after
        print(f"  {name:32} {before / 1e6:7.1f} -> {after / 1e6:7.1f} MB")
    print(f"  {'total saved':32} {saved / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
