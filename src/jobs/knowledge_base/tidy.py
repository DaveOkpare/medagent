"""
Cleans the stored pages with the rules the fetcher now applies at source.

Three hundred pages were stored before the fetcher knew what to leave out, and refetching them to
remove a cookie banner would be three hundred requests to public services for nothing. The same
rules are applied here to what is already held: a passage is tidied of whatever survived the parse,
and dropped where it is the page talking about itself rather than about medicine.

A document that was never a web page -- a PDF fetched at a page's address and read as though it were
one -- has no recoverable text at all, so it moves to the failures with the reason, where a later
stage with a PDF reader can pick it up.

Usage:
    python src/jobs/knowledge_base/tidy.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.knowledge_base.page_text import NOT_A_WEB_PAGE, is_the_guidance, tidied
from jobs.knowledge_base.run import A_SECTION_IS_AT_LEAST, KNOWLEDGE_BASE


def was_never_a_web_page(document: Dict[str, Any]) -> bool:
    """Whether this document is a file that was read as though it were a page."""
    return any(NOT_A_WEB_PAGE.match((section.get("text") or "")[:64])
               for section in document.get("sections") or [])


def tidied_sections(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One document's passages, cleaned and with its apparatus left out."""
    kept = []
    for section in document.get("sections") or []:
        heading, text = tidied(section.get("heading") or ""), tidied(section.get("text") or "")
        if len(text.split()) < A_SECTION_IS_AT_LEAST or not is_the_guidance(heading, text):
            continue
        kept.append({"section_id": f"{document['document_id']}#{len(kept)}", "heading": heading,
                     "text": text, "word_count": len(text.split())})
    return kept


def tidy(held: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Clean every stored page, moving the ones that were never pages to the failures.

    Args:
        held: The knowledge base, as stored.

    Returns:
        (the knowledge base as it will be written, what changed).
    """
    documents, failures = [], list(held.get("failures") or [])
    counts = {"documents": 0, "sections_dropped": 0, "documents_dropped": 0}
    for document in held.get("documents") or []:
        if was_never_a_web_page(document):
            failures.append({"url": document["url"], "http_status": 200,
                             "reason": "not a web page -- a PDF or an image, which needs a reader "
                                       "this stage does not have",
                             "topics": document.get("topics") or []})
            counts["documents_dropped"] += 1
            continue
        kept = tidied_sections(document)
        counts["sections_dropped"] += len(document.get("sections") or []) - len(kept)
        if not kept:
            failures.append({"url": document["url"], "http_status": 200,
                             "reason": "nothing on the page was guidance", "topics": document.get("topics") or []})
            counts["documents_dropped"] += 1
            continue
        prose = " ".join(section["text"] for section in kept)
        documents.append({**document, "sections": kept, "word_count": len(prose.split())})
        counts["documents"] += 1
    return {**held, "documents": documents,
            "failures": sorted(failures, key=lambda row: row["url"])}, counts


def main() -> None:
    """Clean the stored pages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    held = json.loads(KNOWLEDGE_BASE.read_text(encoding="utf-8"))
    cleaned, counts = tidy(held)
    if not arguments.dry_run:
        write(KNOWLEDGE_BASE, cleaned)
    print(json.dumps({**counts, "sections_kept": sum(len(d["sections"]) for d in cleaned["documents"]),
                      "failures": len(cleaned["failures"])}, indent=1))


if __name__ == "__main__":
    main()
