"""The guideline documents attached to each topic a segment can need at run time."""

import json

import pytest

from sampling.curate_kb_documents import (
    KB_TOPICS_PATH,
    STATPEARLS_CHAPTERS,
    WHO_FACT_SHEETS,
    curated_worklist,
    documents_for,
)


@pytest.fixture(scope="module")
def worklist():
    return json.loads(KB_TOPICS_PATH.read_text(encoding="utf-8"))


def test_a_who_topic_gets_its_fact_sheet():
    assert documents_for("Hypertension") == ["https://www.who.int/news-room/fact-sheets/detail/hypertension"]


def test_a_statpearls_topic_gets_its_chapter():
    assert documents_for("Mumps") == ["https://www.ncbi.nlm.nih.gov/books/NBK534785/"]


def test_a_slug_with_brackets_keeps_them_as_who_serves_them():
    assert documents_for("Influenza") == ["https://www.who.int/news-room/fact-sheets/detail/influenza-(seasonal)"]


def test_a_topic_with_no_curated_document_gets_an_empty_list():
    assert documents_for("General weakness or malaise") == []


def test_every_curated_topic_is_one_the_corpus_actually_asks_for(worklist):
    topics = {entry["topic"] for entry in worklist}
    assert sorted((set(WHO_FACT_SHEETS) | set(STATPEARLS_CHAPTERS)) - topics) == []


def test_every_statpearls_accession_is_well_formed():
    assert [a for a in STATPEARLS_CHAPTERS.values() if not a.startswith("NBK") or not a[3:].isdigit()] == []


def test_no_topic_is_curated_from_both_sources_by_accident():
    both = set(WHO_FACT_SHEETS) & set(STATPEARLS_CHAPTERS)
    assert both == set(), f"{sorted(both)} would get two unrelated documents"


def test_curation_leaves_an_already_curated_topic_alone():
    entries = [{"topic": "Hypertension", "url": ["https://example.org/existing"]}]
    updated, attached = curated_worklist(entries, skip=[])
    assert attached == 0 and updated[0]["url"] == ["https://example.org/existing"]


def test_an_unreachable_document_is_not_attached():
    entries = [{"topic": "Mumps", "url": []}]
    updated, attached = curated_worklist(entries, skip=["https://www.ncbi.nlm.nih.gov/books/NBK534785/"])
    assert attached == 0 and updated[0]["url"] == []


def test_most_guideline_topics_now_carry_a_document(worklist):
    covered = sum(1 for entry in worklist if entry["url"])
    assert covered / len(worklist) > 0.9


def test_every_stored_document_is_an_https_url(worklist):
    assert [url for entry in worklist for url in entry["url"] if not url.startswith("https://")] == []
