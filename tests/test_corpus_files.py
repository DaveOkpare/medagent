"""The layout the corpus's big JSON files are written in."""

import json

import pytest

from data.corpus_files import as_rows, rewrite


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
