"""
Turns the escape for a newline back into a newline, in the 213 records that print it as text.

One thousand seven hundred and forty-three places in the notes hold the two characters `\\` and
`n` where a line break belongs. A reader sees them: PT000301's visit 24 objective runs six headings
together as `...therapy.\\nMild peripheral oedema...`, and PT001343's intensive care notes walk
four days as `...33 °C.\\nDay 2: ...\\nDay 3:` on one line.

Every one of them is a line break and the surrounding text says so. A thousand six hundred and
forty-eight follow a full stop, a semicolon or a colon, and what comes after is a numbered item in
six hundred and forty-nine, a day of the stay in five hundred and seventy-one, a lettered sub-item
in a hundred and ninety-four, another of the same escape in eighty-seven, a bullet in eighty-two, a
ward clock time in seventy-two, a capital letter in fifty-one and indented space in thirty-seven.
Not one is a place where a backslash and an `n` would be meant literally, and some fields hold both
forms at once -- PT000221's plan breaks one line properly and the next with the escape.

`let_an_acronym_keep_its_capital` found this class while counting glued-on capitals, measured it at
the same figure, and left it: read as text the escape produces an `n`-prefixed family -- fifty-one
`nHEENT`, forty-two `nAVAILABLE`, nine `nBP` -- which is not words at all. It is taken here.

Two readings elsewhere follow it. `let_the_aldosterone_antagonist_answer_to_the_kidney` anchors one
of its rows on PT000209's plan through `– indefinite.\\n2.`, which becomes a real break, and
`let_a_finding_be_one_the_record_supports` ends a sentence on the escape and now ends it on either.
A third, `let_the_diagnosis_not_precede_itself`, anchors on a clause it has already deleted, so
nothing of it is left to find.

Nothing but the break changes. Each field is written only where the new text is the old one with
those two characters replaced, and only where every figure the old text held is still in it.

Usage:
    python src/sampling/let_a_note_break_its_lines_where_it_means_to.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# The escape as it stands in the text: a backslash and an `n`, not a newline.
THE_ESCAPE = chr(92) + "n"
A_FIGURE = re.compile(r"\d+(?:[.,]\d+)?")

LITERAL_NEWLINES = 1743
ACROSS_RECORDS = 213
IN_FIELDS = 8
OF_THOSE_AFTER_A_SENTENCE_ENDS = 1648
OF_THOSE_BEFORE_A_NUMBERED_ITEM = 649
OF_THOSE_BEFORE_A_DAY_OF_THE_STAY = 571
OF_THOSE_BEFORE_A_LETTERED_SUB_ITEM = 194
OF_THOSE_BEFORE_ANOTHER_OF_THE_SAME = 87
OF_THOSE_BEFORE_A_BULLET = 82
OF_THOSE_BEFORE_A_WARD_CLOCK_TIME = 72
OF_THOSE_BEFORE_A_CAPITAL = 51
OF_THOSE_BEFORE_INDENTED_SPACE = 37


def the_lines_broken(text: str) -> str:
    """One passage with the escape for a newline written as a newline.

    Args:
        text: The passage as the record holds it.

    Returns:
        The passage with each escape replaced by the break it stands for.
    """
    return text.replace(THE_ESCAPE, "\n")


def nothing_but_the_break_changed(was: str, now: str) -> bool:
    """Whether a rewrite replaced the escapes and did nothing else.

    A note rewritten by offset or by a pattern can lose a figure without saying so, so the figures
    are compared as well as the text.

    Args:
        was: The passage before.
        now: The passage after.

    Returns:
        Whether the only difference is the break, and every figure survived.
    """
    if the_lines_broken(was) != now:
        return False
    return A_FIGURE.findall(was) == A_FIGURE.findall(now)


def the_breaks_written(event: Dict[str, Any]) -> Tuple[int, int]:
    """Write every escaped newline in one visit's note as a newline, in place.

    Args:
        event: The visit, corrected in place.

    Returns:
        How many fields were written and how many escapes they held.

    Raises:
        ValueError: If a rewrite would change anything but the break.
    """
    body = (event.get("note") or {}).get("note") or {}
    fields = escapes = 0
    for field, text in list(body.items()):
        if not isinstance(text, str) or THE_ESCAPE not in text:
            continue
        broken = the_lines_broken(text)
        if not nothing_but_the_break_changed(text, broken):
            mrn = (event.get("metadata") or {}).get("mrn_no")
            at = (event.get("metadata") or {}).get("event_index")
            msg = f"{mrn} visit {at}: rewriting {field} would change more than the break"
            raise ValueError(msg)
        fields += 1
        escapes += text.count(THE_ESCAPE)
        body[field] = broken
    return fields, escapes


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Write one cohort's escaped newlines as the breaks they stand for."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    records = fields = escapes = 0
    for events in charts.values():
        held = 0
        for event in events:
            written, counted = the_breaks_written(event)
            fields += written
            escapes += counted
            held += counted
        records += bool(held)
    if escapes and not dry_run:
        write(path, charts)
    if not escapes:
        return {}
    return {"a note printing the escape for a newline": records,
            "fields written": fields, "breaks restored": escapes}


def main() -> None:
    """Let every note break its lines where it means to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
