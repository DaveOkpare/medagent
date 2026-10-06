"""Reading guideline pages down to their prose, and finding the passages that answer a question."""

import json

from data.knowledge_base_store import NOT_GUIDANCE, search
from jobs.knowledge_base.page_text import prose_of, sections_of
from jobs.knowledge_base.run import _slug, page_record, topics_by_url

A_PAGE = """<html><head><title>Cholera</title><script>var tracking=1;</script></head>
<body><nav>Home Health topics</nav><h1>Cholera</h1>
<p>Cholera is an acute diarrhoeal infection caused by contaminated food or water.</p>
<h2>Treatment</h2><ul><li>Oral rehydration salts for most cases</li>
<li>Intravenous fluids for severe dehydration</li></ul>
<h2>References</h2><p>WHO fact sheet, 2024, and other sources listed here.</p>
<footer>© WHO</footer></body></html>"""


# ---- reading a page ------------------------------------------------------------------------------


def test_the_title_is_read_from_the_head():
    assert sections_of(A_PAGE)[0] == "Cholera"


def test_the_prose_under_each_heading_is_kept():
    headings = [entry["heading"] for entry in sections_of(A_PAGE)[1]]
    assert "Treatment" in headings


def test_a_list_reads_as_the_prose_it_is():
    treatment = next(e for e in sections_of(A_PAGE)[1] if e["heading"] == "Treatment")
    assert "Oral rehydration salts" in treatment["text"]


def test_the_page_s_machinery_is_left_out():
    whole = prose_of(A_PAGE)
    assert "tracking" not in whole and "Home Health topics" not in whole and "© WHO" not in whole


def test_a_heading_with_nothing_under_it_is_not_a_section():
    assert all(entry["text"] for entry in sections_of(A_PAGE)[1])


def test_a_page_with_no_prose_reads_as_nothing():
    assert sections_of("<html><body><script>x=1</script></body></html>")[1] == []


# ---- storing one ---------------------------------------------------------------------------------


def test_a_page_is_named_by_where_it_lives():
    assert _slug("https://www.who.int/news-room/fact-sheets/detail/cholera") == (
        "who-news-room-fact-sheets-detail-cholera")


def test_a_record_carries_the_topics_that_asked_for_it():
    record = page_record("https://www.who.int/x", A_PAGE,
                         [{"category": "Water & Sanitation", "topic": "Cholera outbreak"}])
    assert record["categories"] == ["Water & Sanitation"]


def test_each_section_carries_an_id_an_index_can_be_built_against():
    record = page_record("https://www.who.int/x", A_PAGE, [])
    assert all(section["section_id"].startswith(record["document_id"]) for section in record["sections"])


def test_the_same_page_digests_the_same_way_twice():
    first = page_record("https://www.who.int/x", A_PAGE, [])
    second = page_record("https://www.who.int/x", A_PAGE, [])
    assert first["content_sha256"] == second["content_sha256"]


def test_a_page_two_topics_want_is_stored_once_and_carries_both():
    listed = [{"category": "A", "topic": "one", "url": ["https://x/y"]},
              {"category": "B", "topic": "two", "url": ["https://x/y"]}]
    wanted = topics_by_url(listed)
    assert list(wanted) == ["https://x/y"] and len(wanted["https://x/y"]) == 2


# ---- finding a passage ---------------------------------------------------------------------------


def test_a_contents_list_is_not_guidance():
    assert NOT_GUIDANCE.match("In this Page") and NOT_GUIDANCE.match("References")


def test_a_real_heading_is_guidance():
    assert not NOT_GUIDANCE.match("Treatment") and not NOT_GUIDANCE.match("Key facts")


def test_a_question_nobody_wrote_about_finds_nothing():
    assert search("xyzzy plugh frobnicate") == []


def test_a_search_returns_no_more_than_it_was_asked_for():
    assert len(search("cholera treatment", limit=3)) <= 3


def test_every_hit_can_be_cited():
    found = search("cholera treatment", limit=3)
    assert all(hit["url"] and hit["section_id"] for hit in found)


# ---- what is cleaned out of a stored page -------------------------------------------------------

from jobs.knowledge_base.page_text import is_a_web_page, is_the_guidance, tidied  # noqa: E402
from jobs.knowledge_base.tidy import tidied_sections, was_never_a_web_page  # noqa: E402


def document(*texts: str) -> dict:
    return {"document_id": "x", "url": "https://x/y",
            "sections": [{"section_id": f"x#{at}", "heading": "Heading", "text": text}
                         for at, text in enumerate(texts)]}


def test_a_pdf_is_not_a_web_page():
    assert not is_a_web_page("%PDF-1.5 %\xd0\xd4\xc5\xd8 1 0 obj <> endobj")


def test_html_is():
    assert is_a_web_page("<!DOCTYPE html><html><body>")


def test_a_surviving_tag_is_taken_out():
    assert tidied("Stanley Wang, <br/> MD") == "Stanley Wang, MD"


def test_an_entity_becomes_the_punctuation_it_stands_for():
    assert tidied("salt &amp; sugar") == "salt & sugar"


def test_an_entity_nothing_stands_for_is_taken_out():
    assert "&xq;" not in tidied("a &xq; b")


def test_a_cookie_banner_is_not_guidance():
    assert not is_the_guidance("We Use Cookies", "ACOG uses cookies and pixels to personalise")


def test_an_author_disclosure_is_not_guidance():
    assert not is_the_guidance("Contributor Information and Disclosures", "Stanley Wang, MD, FACC")


def test_leaked_script_is_not_guidance():
    assert not is_the_guidance("Types", "function (a) { return a; } var x = 1;")


def test_real_guidance_survives_all_of_it():
    assert is_the_guidance("Treatment", "Oral rehydration salts for most cases of cholera")


def test_a_document_that_was_a_pdf_is_recognised_in_what_was_stored():
    assert was_never_a_web_page(document("%PDF-1.5 %oooo 1 0 obj <> endobj 2 0 obj"))


def test_cleaning_renumbers_the_sections_it_keeps():
    held = document("function (x) { return 1; }" , " ".join(["treatment"] * 30))
    kept = tidied_sections(held)
    assert [section["section_id"] for section in kept] == ["x#0"]


def test_a_section_too_short_to_answer_anything_is_dropped():
    assert tidied_sections(document("Updated 1 September 2025")) == []


# ---- what a page is about, against what it mentions ------------------------------------------------


def test_a_page_about_the_thing_asked_about_wins():
    """A passage inside a page titled for the condition beats a passing mention elsewhere."""
    found = search("Influenza", limit=1)
    assert found and "Influenza" in str(found[0]["title"])


def test_a_numeral_is_a_word_worth_matching():
    """Without it, "type 2 diabetes" and "type 1 diabetes" are the same question."""
    from data.knowledge_base_store import _words
    assert "2" in _words("type 2 diabetes mellitus")


def test_a_category_alongside_the_condition_does_not_drown_it():
    found = search("Influenza Respiratory Health (Acute & Chronic)", limit=1)
    assert found and "Influenza" in str(found[0]["title"])
