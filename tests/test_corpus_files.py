"""The layout the corpus's big JSON files are written in."""

import json
import re
from pathlib import Path

import pytest

from data.corpus_files import as_rows, rewrite, write


def test_a_record_keyed_store_gets_a_line_per_patient():
    text = as_rows({"PT1": [{"a": 1}], "PT2": [{"b": 2}]})
    assert text.splitlines() == ["{", '"PT1":[{"a":1}],', '"PT2":[{"b":2}]', "}"]


def test_a_list_of_records_gets_a_line_per_record():
    text = as_rows([{"mrn_no": "PT1"}, {"mrn_no": "PT2"}])
    assert text.splitlines() == ["[", '{"mrn_no":"PT1"},', '{"mrn_no":"PT2"}', "]"]


def test_the_layout_is_still_valid_json():
    payload = {"PT1": [{"note": "a, b: c"}], "PT2": []}
    assert json.loads(as_rows(payload)) == payload


def test_an_empty_store_is_still_valid_json():
    assert json.loads(as_rows({})) == {}
    assert json.loads(as_rows([])) == []


def test_typography_survives_the_layout():
    payload = {"PT1": [{"note": "pCO₂ 4.3 kPa, non‑breaking"}]}
    assert json.loads(as_rows(payload)) == payload


def test_the_document_ends_in_a_newline():
    assert as_rows({"PT1": []}).endswith("\n")


def test_rewriting_a_file_keeps_what_it_holds(tmp_path):
    path = tmp_path / "store.json"
    payload = {"PT1": [{"a": 1}], "PT2": [{"b": [1, 2, 3]}]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    saved = rewrite(path)
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert saved > 0


def test_rewriting_a_file_twice_changes_nothing_the_second_time(tmp_path):
    path = tmp_path / "store.json"
    path.write_text(json.dumps({"PT1": [{"a": 1}]}, indent=2), encoding="utf-8")
    rewrite(path)
    assert rewrite(path) == 0


def test_a_file_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "store.json"
    path.write_text("not json at all", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        rewrite(path)


# ---- nothing writes a data file behind this module's back ----------------------------------------

SOURCE = Path(__file__).resolve().parents[1] / "src"
# Where the passes that build the corpus live. `src/batch` and `src/clinical` write a batch sidecar and
# a task file of their own, neither of which is a data file.
BUILDS_THE_CORPUS = ("sampling", "jobs", "data")
# A raw `json.dumps(..., indent=...)` is fine for these: a batch job's own state, a scratch index, and
# a report a command writes where the caller asked for it. None of them lives in `src/data`.
NOT_A_DATA_FILE = re.compile(r"RUN_DIR|WORK_DIR|run_dir|retry_dir|state_path|trace_path|out_path"
                             r"|arguments\.report|args\.report|args\.json|Path\(args\.report\)", re.I)
KNOWS_THE_DATA_DIRECTORY = re.compile(r"DATA_DIR|DATA_PATH|KB_TOPICS_PATH|MEDIA_FINDINGS")
WRITES_JSON = re.compile(r"\.write_text\(\s*json\.dumps\(")


def _modules_writing_json_themselves() -> list[str]:
    """Every module that writes JSON with its own `json.dumps` instead of through `write`."""
    found = []
    for folder in BUILDS_THE_CORPUS:
        found += _writers_under(SOURCE / folder)
    return found


def _writers_under(folder: Path) -> list[str]:
    """Every module in one folder that writes JSON with its own `json.dumps`."""
    found = []
    for path in sorted(folder.rglob("*.py")):
        if path.name == "corpus_files.py":
            continue
        text = path.read_text(encoding="utf-8")
        if not KNOWS_THE_DATA_DIRECTORY.search(text):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if WRITES_JSON.search(line) and not NOT_A_DATA_FILE.search(line):
                found.append(f"{path.relative_to(SOURCE)}:{number}")
    return found


def test_every_pass_writes_a_data_file_through_this_module():
    """A pass that wrote `emr.json` itself undid the layout, silently, the moment it ran."""
    assert _modules_writing_json_themselves() == []


def test_a_big_file_is_written_in_the_compact_layout(tmp_path):
    written = tmp_path / "emr.json"
    write(written, {"PT1": [{"a": 1}], "PT2": [{"b": 2}]})
    assert written.read_text(encoding="utf-8").splitlines()[1] == '"PT1":[{"a":1}],'


def test_a_small_file_stays_indented(tmp_path):
    """The layout only pays for itself on the big files, and the rest are read by people."""
    written = tmp_path / "media_findings.json"
    write(written, {"one": {"two": 3}})
    assert written.read_text(encoding="utf-8").splitlines()[1] == '  "one": {'
