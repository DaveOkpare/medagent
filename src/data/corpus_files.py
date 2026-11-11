"""
Writes the corpus's big JSON files with one patient to a line.

`emr.json` reached 86 MB, of which 29 MB was indentation: a deeply nested record indented two spaces a
level spends more bytes on whitespace than on some of its fields, and GitHub refuses a file over 100 MB
outright. Written compactly the same data is 57 MB.

Compact JSON on one enormous line would make every diff useless, though, and knowing which patients a
sweep touched is how its work gets checked. So the layout keeps a newline between top-level entries and
nothing else: one line per patient, valid JSON, a third smaller, and a diff that still names the
patients that changed.

Usage:
    python src/data/corpus_files.py            # rewrite every corpus file in this layout
    python src/data/corpus_files.py --check    # report what each file would save
"""

import argparse
import json
from pathlib import Path
from typing import Any, List

DATA_DIR = Path(__file__).resolve().parent
# The files big enough for the layout to matter. The rest are small and stay indented.
BIG_FILES = ("emr.json", "emr_eval.json", "session_seeds.json", "session_seeds_eval.json",
             "patients.json", "patient_eval.json", "past_session_summaries.json",
             "eval_pilot_40_sessions.json", "segment_details.json", "segment_details_eval.json")
# Compact within an entry: no space after a comma or a colon.
TIGHT = (",", ":")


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


def write(path: Path, payload: Any) -> None:
    """Write one data file, in the layout that file wants.

    Every pass writes through here, so which files get the compact layout is decided once. A pass that
    wrote a big file itself undid the layout the moment it ran: `apply_segment_clock` took
    `session_seeds.json` from 55 MB to 67 MB and `emr.json` to 82 MB, silently, on a run that changed
    nothing else.

    Args:
        path: Where to write.
        payload: What to write.
    """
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
