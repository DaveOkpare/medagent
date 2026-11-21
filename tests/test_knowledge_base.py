"""Reading guideline pages down to their prose, and finding the passages that answer a question."""


import pytest

from data.corpus_files import read
from data.knowledge_base_store import KNOWLEDGE_BASE, NOT_GUIDANCE, _fold, _words, search, split_off_category
from jobs.knowledge_base.page_text import is_a_bot_check, prose_of, sections_of
from jobs.knowledge_base.pdf_text import is_a_pdf, prose_of_pdf, sections_of_pdf
from jobs.knowledge_base.run import _slug, document_record, page_record, topics_by_url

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


# ---- reading a document that is not a page -------------------------------------------------------
# Three of the pages the corpus needs are PDFs. A minimal one is built here rather than fetched, so
# the test says what the reader does with headings and prose without reaching the network.

A_HEADING_AND_PROSE = (
    "Misuse and overuse of injections worldwide\n"
    "There are 16 billion injections administered every year around the world.\n"
    "Out of these 5% are given for immunisation.\n"
    "Burden of disease\n"
    "Unsafe injections have the potential to transmit infections including hepatitis B virus.\n"
    "7\n"
    "WHO/HIS/SDS/2016\n"
)


def _a_pdf_holding(text: str) -> bytes:
    """One single-page PDF carrying the lines given, built by hand so nothing is fetched."""
    lines = "".join(f"({one.replace('(', '').replace(')', '')}) Tj 0 -14 Td\n"
                    for one in text.splitlines())
    stream = f"BT /F1 11 Tf 40 760 Td\n{lines}ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = "%PDF-1.4\n"
    offsets = []
    for at, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{at} 0 obj\n{body}\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n")
    return out.encode("latin-1")


def test_a_pdf_is_recognised_by_how_it_opens():
    assert is_a_pdf(b"%PDF-1.4\n1 0 obj")
    assert not is_a_pdf(b"<!DOCTYPE html>")


def test_a_documents_prose_is_read_under_its_headings():
    title, sections = sections_of_pdf(_a_pdf_holding(A_HEADING_AND_PROSE))
    assert sections, "the reader found no prose in the document"
    under = {entry["heading"]: entry["text"] for entry in sections}
    assert "Misuse and overuse of injections worldwide" in under
    assert "16 billion injections" in under["Misuse and overuse of injections worldwide"]
    assert title == "Misuse and overuse of injections worldwide"


def test_a_running_head_is_not_prose():
    """A page number and a document reference repeat on every page and are not what it says."""
    said = prose_of_pdf(_a_pdf_holding(A_HEADING_AND_PROSE))
    assert "WHO/HIS/SDS/2016" not in said
    assert "\n7\n" not in said


def test_a_document_that_cannot_be_opened_is_refused():
    with pytest.raises(ValueError, match="could not be read"):
        sections_of_pdf(b"%PDF-1.4 and then nothing that parses")


def test_a_document_is_stored_in_the_shape_a_page_is():
    page = page_record("https://x/y", A_PAGE, [{"category": "c", "topic": "t",
                                                "segments_referencing_it": 1}])
    document = document_record("https://x/y.pdf", _a_pdf_holding(A_HEADING_AND_PROSE),
                               [{"category": "c", "topic": "t", "segments_referencing_it": 1}])
    assert set(document) == set(page)
    assert document["source"] == "x"
    assert document["sections"] and document["word_count"] > 0


# ---- a host that answers a machine with a challenge ----------------------------------------------


def test_a_challenge_is_recognised_as_one():
    assert is_a_bot_check("<title>Checking your browser - reCAPTCHA</title>")
    assert is_a_bot_check("Please verify you are human before continuing")


def test_a_guideline_page_is_not_read_as_a_challenge():
    assert not is_a_bot_check(A_PAGE)


def test_every_recorded_challenge_is_one_the_run_will_not_repeat():
    """A host that said no is not asked again, so the record has to say so."""
    held = read(KNOWLEDGE_BASE)
    challenged = [one for one in held["failures"] if "caller is a person" in one["reason"]]
    assert challenged, "no challenge is recorded, so this no longer pins anything"
    for one in challenged:
        assert one["ask_again"] is False, one["url"]


def test_a_dead_address_is_not_asked_again_either():
    held = read(KNOWLEDGE_BASE)
    for one in held["failures"]:
        if str(one.get("http_status")).startswith("4"):
            assert one["ask_again"] is False, one["url"]


def test_every_topic_the_corpus_needs_has_a_document():
    """The coverage that matters: a topic with one dead address among three is still served."""
    held = read(KNOWLEDGE_BASE)
    stored = {one["url"] for one in held["documents"]}
    listed = read(KNOWLEDGE_BASE.parent / "kb_topics_needed.json")
    unserved = [one["topic"] for one in listed
                if not any(url in stored for url in one.get("url") or [])]
    assert unserved == []


# ---- a spelling, a possessive or a category must not decide which illness is found ---------------

A_NUTRITION = "Nutrition, Lifestyle & Wellness"
A_CHRONIC = "Chronic Disease & Non-Communicable Disease (NCD) Management"


def _titles(query: str, limit: int = 4) -> list:
    return [str(one["title"]) for one in search(query, limit=limit)]


@pytest.mark.parametrize("american, british", [("anemia", "anaemia"), ("diarrhea", "diarrhoea"),
                                               ("hemorrhage", "haemorrhage"), ("edema", "oedema"),
                                               ("tumor", "tumour"), ("immunization", "immunisation")])
def test_a_british_spelling_folds_to_the_american(american, british):
    assert _fold(british) == _fold(american)


def test_a_plural_folds_to_its_singular():
    assert _fold("infections") == _fold("infection")


def test_a_word_that_is_its_own_plural_shape_is_left_alone():
    assert _fold("tuberculosis") == "tuberculosis"


def test_a_possessive_and_a_hyphen_split_into_the_words_they_join():
    assert _words("Parkinson's iron-deficiency") == ["parkinson", "iron", "deficiency"]


def test_an_accent_is_dropped():
    assert _words("Guillain-Barré") == _words("Guillain-Barre")


def test_a_category_is_split_off_the_condition():
    assert split_off_category(f"Hypertension {A_CHRONIC}") == ("Hypertension", A_CHRONIC)


def test_a_query_that_is_only_a_category_is_not_split():
    assert split_off_category(A_CHRONIC) == (A_CHRONIC, "")


def test_a_query_with_no_category_is_left_whole():
    assert split_off_category("cholera treatment") == ("cholera treatment", "")


def test_us_spelling_finds_the_uk_titled_page():
    assert _titles(f"Dyslipidemia {A_CHRONIC}")[0] == "Dyslipidaemia"


def test_a_possessive_condition_finds_its_page():
    assert _titles("Parkinson's disease Geriatric & Elderly Care")[0] == "Parkinson disease"


def test_a_diarrhea_query_finds_the_diarrhoeal_page():
    assert _titles("Acute watery diarrhea Gastrointestinal & Digestive Health")[0] == "Diarrhoeal disease"


def test_the_condition_outweighs_the_category_words():
    """The words of the category sit in the title of a hundred pages; "hypertension" does not."""
    assert _titles(f"Hypertension {A_CHRONIC}")[0] == "Hypertension"


def test_a_condition_no_page_covers_finds_nothing_rather_than_another_illness():
    assert search(f"Pellagra (Niacin deficiency) {A_NUTRITION}") == []


def test_an_organ_alone_does_not_stand_for_an_illness():
    """"Upper respiratory tract infections" shares "tract" with a urinary tract infection."""
    assert not any("Respiratory" in title for title in _titles("Urinary Tract Infection"))


def test_a_bracketed_abbreviation_does_not_name_the_condition():
    """SAM is also a supplement; a passage mentioning only that is not about malnutrition."""
    assert not any("Osteoarthritis" in title for title in _titles("Severe Acute Malnutrition (SAM)"))


def test_a_table_caption_is_not_guidance():
    assert NOT_GUIDANCE.match("Table 15Studies excluded") and NOT_GUIDANCE.match("Figure 7")


def test_a_heading_that_merely_starts_with_the_letters_is_guidance():
    assert not NOT_GUIDANCE.match("Tablets and capsules")


def test_a_page_fetched_for_exactly_the_condition_comes_first():
    found = search("Hypertension", limit=1)
    assert found and found[0]["title"] == "Hypertension"


def test_a_tool_call_with_a_category_still_narrows_to_it():
    cat = "Child & Pediatric Health (incl. IMCI Danger Signs)"
    assert all(cat in one["categories"] for one in search("diarrhoea", category=cat, limit=3))


def test_an_empty_question_finds_nothing():
    assert search("") == [] and search("   ") == []


def test_a_question_of_only_common_words_finds_nothing():
    assert search("the and of") == []
