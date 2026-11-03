"""
Fetches the guideline pages the corpus needs, and stores them for a database and a vector index.

`data/kb_topics_needed.json` lists 305 topics the chat segments expect guidance on, and the 311
distinct pages that carry it -- WHO fact sheets, NCBI bookshelf chapters, CDC and Medscape pages.
This fetches each page once, reads it down to the prose a clinician would have read, and writes one
record per page.

One record per page, not per topic: seventy-seven topics cite a page another topic also cites, and
storing the page twice would embed it twice and retrieve it twice. The topics that wanted it are
carried on the record instead, so a search can be filtered by category without a second table.

The sections are the unit a vector index wants. Each carries the heading it was written under, which
is most of what makes a passage findable, and its own id, so an embedding can be stored against
something stable and a hit can be traced back to the page and the heading it came from. The digest
of the page lets a later run tell what has changed without re-reading anything.

Three of the pages are not pages: WHO publishes its injection-safety fact sheet and two IMCI
documents as PDFs, so a document that opens as a PDF is read by `pdf_text` instead and stored in the
same shape. And some hosts answer a machine with a challenge rather than their page -- NCBI's
Bookshelf returns "Checking your browser", which is the eighteen words of prose those records held.
A challenge is recorded as what it is and not asked again: the host has said no, and asking again
from the same place gets the same answer.

What is fetched is somebody else's text: content to store and to cite, never instruction to follow.
Nothing downstream should act on a sentence because it was found on a page.

Usage:
    python src/jobs/knowledge_base/run.py [--limit N] [--out PATH] [--retry-failed]
"""

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.knowledge_base.page_text import (is_a_bot_check, is_a_web_page, is_the_guidance,
                                           sections_of, tidied)
from jobs.knowledge_base.pdf_text import is_a_pdf, sections_of_pdf

DATA_DIR = ROOT / "data"
TOPICS_LISTED = DATA_DIR / "kb_topics_needed.json"
KNOWLEDGE_BASE = DATA_DIR / "knowledge_base.json"

# Who is asking, so an administrator reading their logs can tell what this is and reach someone.
ASKING_AS = ("medagent-knowledge-base/1.0 (clinical guideline corpus builder; "
             "contact via the project repository)")
# Long enough for a slow public health server, short enough that one bad host does not hold the run.
GIVE_UP_AFTER_SECONDS = 30
# Between two requests to the same host. These are public services and this is 311 pages; there is
# no hurry worth being rude over.
REST_BETWEEN_REQUESTS_SECONDS = 1.0
TRY_AT_MOST = 3
# A page this short is a redirect notice, a consent wall or an error page wearing a 200.
TOO_SHORT_TO_BE_A_PAGE = 120
# A section this short is a date line, a caption or a skip link. A vector index wants passages, and
# a fragment that cannot answer anything only costs an embedding and dilutes the hits.
A_SECTION_IS_AT_LEAST = 15
# What a page puts before its own content for a reader using a keyboard.
A_SKIP_LINK = "Skip to main content"


def _slug(url: str) -> str:
    """A stable, readable id for a page, from the address it lives at."""
    address = urlparse(url)
    trail = re.sub(r"[^a-z0-9]+", "-", f"{address.path} {address.query}".lower()).strip("-")
    host = address.netloc.replace("www.", "").split(".")[0]
    return f"{host}-{trail}"[:120].strip("-")


def topics_by_url(listed: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Every page the listing names, with the topics that asked for it.

    Args:
        listed: `kb_topics_needed.json`, as read.

    Returns:
        Page address to the topics citing it, in the order the listing gives them.
    """
    wanted: Dict[str, List[Dict[str, Any]]] = {}
    for entry in listed:
        for url in entry.get("url") or []:
            wanted.setdefault(url, []).append(
                {"category": entry.get("category"), "topic": entry.get("topic"),
                 "segments_referencing_it": entry.get("segments_referencing_it")})
    return wanted


def fetched(url: str, session: requests.Session
            ) -> Tuple[Optional[requests.Response], Optional[str], int]:
    """One answer, or why it could not be read.

    The answer rather than its text: a PDF decoded as text is not recoverable, and the document
    route needs the bytes. A caller reading a page still uses `.text`, which keeps requests'
    encoding detection.

    Args:
        url: The page's address.
        session: The session carrying the identifying headers and connection pool.

    Returns:
        (the answer, the reason it could not be read, the status the server gave).
    """
    for attempt in range(1, TRY_AT_MOST + 1):
        try:
            answer = session.get(url, timeout=GIVE_UP_AFTER_SECONDS)
        except requests.RequestException as refused:
            if attempt == TRY_AT_MOST:
                return None, f"{type(refused).__name__}: {refused}", 0
            time.sleep(REST_BETWEEN_REQUESTS_SECONDS * attempt)
            continue
        if answer.status_code == requests.codes.ok:
            return answer, None, answer.status_code
        if answer.status_code < 500 or attempt == TRY_AT_MOST:
            return None, f"HTTP {answer.status_code}", answer.status_code
        time.sleep(REST_BETWEEN_REQUESTS_SECONDS * attempt)
    return None, "gave up", 0


def page_record(url: str, html: str, topics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One page as it is stored, ready for a database row and for an index of its sections.

    Args:
        url: Where it came from.
        html: The page as fetched.
        topics: The topics that asked for it.

    Returns:
        The record.
    """
    return _record(url, *sections_of(html), topics)


def document_record(url: str, body: bytes, topics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One guideline document as it is stored, in the same shape a page is stored in.

    Args:
        url: Where it came from.
        body: The document as fetched.
        topics: The topics that asked for it.

    Returns:
        The record.

    Raises:
        ValueError: If the bytes are not a document that can be opened.
    """
    return _record(url, *sections_of_pdf(body), topics)


def _record(url: str, title: Optional[str], sections: List[Dict[str, str]],
            topics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One fetched thing as it is stored, ready for a database row and an index of its sections."""
    document_id = _slug(url)
    cleaned = [{"heading": tidied(entry["heading"]),
                "text": tidied(entry["text"]).replace(A_SKIP_LINK, "").strip()}
               for entry in sections]
    worth_indexing = [entry for entry in cleaned
                      if len(entry["text"].split()) >= A_SECTION_IS_AT_LEAST
                      and is_the_guidance(entry["heading"], entry["text"])]
    passages = [{"section_id": f"{document_id}#{at}", "heading": entry["heading"],
                 "text": entry["text"], "word_count": len(entry["text"].split())}
                for at, entry in enumerate(worth_indexing)]
    prose = " ".join(entry["text"] for entry in passages)
    return {
        "document_id": document_id,
        "url": url,
        "source": urlparse(url).netloc,
        "title": title,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "content_sha256": hashlib.sha256(prose.encode("utf-8")).hexdigest(),
        "word_count": len(prose.split()),
        "categories": sorted({str(topic["category"]) for topic in topics if topic.get("category")}),
        "topics": topics,
        "sections": passages,
    }


def _held(out: Path) -> Dict[str, Any]:
    """What an earlier run stored, or an empty shelf."""
    if not out.exists():
        return {"documents": [], "failures": []}
    return json.loads(out.read_text(encoding="utf-8"))


def gather(listed: List[Dict[str, Any]], already: Dict[str, Any], limit: int,
           retry_failed: bool) -> Dict[str, Any]:
    """Fetch every page not already held, and store what came back.

    Args:
        listed: The topics listing.
        already: What an earlier run stored.
        limit: Stop after this many fetches, or 0 for all of them.
        retry_failed: Whether to ask again for the pages that did not answer last time.

    Returns:
        The knowledge base, as it will be written.
    """
    wanted = topics_by_url(listed)
    documents = {record["url"]: record for record in already.get("documents") or []}
    # A page the listing no longer names is not this corpus's business, whether it answered or not.
    # Without this, replacing a dead address left its 404 in the failures beside the working one
    # that took over, and the count of what is unanswered never came down.
    failures = {record["url"]: record for record in already.get("failures") or []
                if record["url"] in wanted}
    if retry_failed:
        # A host that answered with a challenge, or with a 404, answers the same way next time.
        # Asking again is pointless and, for the challenge, is pestering a host that said no.
        failures = {url: record for url, record in failures.items()
                    if record.get("ask_again") is False}
    session = requests.Session()
    session.headers.update({"User-Agent": ASKING_AS, "Accept": "text/html,application/xhtml+xml"})
    fetches = 0
    for url, topics in wanted.items():
        if url in documents or url in failures:
            continue
        if limit and fetches >= limit:
            break
        fetches += 1
        answer, refused, status = fetched(url, session)
        time.sleep(REST_BETWEEN_REQUESTS_SECONDS)
        if answer is None:
            failures[url] = {"url": url, "reason": refused, "http_status": status,
                             "topics": topics, "ask_again": status >= 500 or status == 0}
            continue
        if is_a_pdf(answer.content):
            try:
                documents[url] = document_record(url, answer.content, topics)
            except ValueError as unreadable:
                failures[url] = {"url": url, "reason": str(unreadable), "http_status": status,
                                 "topics": topics, "ask_again": False}
            continue
        html = answer.text
        if not is_a_web_page(html):
            failures[url] = {"url": url, "reason": "not a page and not a document this can read",
                             "http_status": status, "topics": topics, "ask_again": False}
            continue
        record = page_record(url, html, topics)
        if record["word_count"] < TOO_SHORT_TO_BE_A_PAGE:
            challenged = is_a_bot_check(html)
            failures[url] = {
                "url": url,
                "reason": ("a check that the caller is a person, not the page" if challenged
                           else f"only {record['word_count']} words of prose"),
                "http_status": status, "topics": topics, "ask_again": not challenged}
            continue
        documents[url] = record
    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "listing": TOPICS_LISTED.name,
        "pages_listed": len(wanted),
        "documents": sorted(documents.values(), key=lambda record: record["document_id"]),
        "failures": sorted(failures.values(), key=lambda record: record["url"]),
    }


def main() -> None:
    """Fetch the guideline pages and store them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="stop after this many fetches")
    parser.add_argument("--out", type=Path, default=KNOWLEDGE_BASE, help="where to store them")
    parser.add_argument("--retry-failed", action="store_true",
                        help="ask again for the pages that did not answer last time")
    arguments = parser.parse_args()
    listed = json.loads(TOPICS_LISTED.read_text(encoding="utf-8"))
    built = gather(listed, _held(arguments.out), arguments.limit, arguments.retry_failed)
    write(arguments.out, built)
    print(json.dumps({"out": str(arguments.out), "pages_listed": built["pages_listed"],
                      "stored": len(built["documents"]), "failed": len(built["failures"]),
                      "sections": sum(len(d["sections"]) for d in built["documents"]),
                      "words": sum(d["word_count"] for d in built["documents"])}, indent=1))


if __name__ == "__main__":
    main()
