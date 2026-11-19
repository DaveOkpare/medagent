"""Build `data/who_outbreak_news.json` from the WHO Disease Outbreak News of the corpus's own year.

WHO publishes each Disease Outbreak News item at `https://www.who.int/api/news/diseaseoutbreaknews`, a
public feed. The sandbox's clock stands at `sandbox.db.ANCHOR` (31 December 2025), so the items kept are
those published in the year up to it: an alert is honest about the same present the records are, and the
snapshot never changes under a later run of the benchmark. The feed answers an ordinary download and
caps a page at 100 items, so this job reads a file already downloaded:

    curl -G "https://www.who.int/api/news/diseaseoutbreaknews" \\
      --data-urlencode '$filter=PublicationDateAndTime ge 2025-01-01T00:00:00Z and PublicationDateAndTime lt 2026-01-01T00:00:00Z' \\
      --data-urlencode '$select=DonId,Title,PublicationDateAndTime,UrlName,Summary' \\
      --data-urlencode '$orderby=PublicationDateAndTime desc' -o don.json
    python src/jobs/build_outbreak_news.py don.json
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read

DEFAULT_OUTPUT = ROOT / "data" / "who_outbreak_news.json"
ITEM_ADDRESS = "https://www.who.int/emergencies/disease-outbreak-news/item/{url_name}"
SUMMARY_CHARACTERS = 600
FEED_NAME = "WHO Disease Outbreak News"


def plain_text(markup: str, limit: int = SUMMARY_CHARACTERS) -> str:
    """A feed field's HTML as one line of text, cut at a word to at most `limit` characters.

    Args:
        markup: The field as the feed serves it.
        limit: The most characters to keep.
    """
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup or ""))).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


def item_of(entry: Dict[str, Any]) -> Dict[str, str]:
    """One feed entry as the snapshot keeps it.

    Args:
        entry: An item from the feed's `value` list.
    """
    return {"title": re.sub(r"\s+", " ", entry["Title"]).strip(),
            "published": entry["PublicationDateAndTime"][:10],
            "url": ITEM_ADDRESS.format(url_name=entry["UrlName"]),
            "summary": plain_text(entry.get("Summary", ""))}


def items_in(feed: Dict[str, Any]) -> List[Dict[str, str]]:
    """Every item of a downloaded feed, newest first."""
    return sorted((item_of(entry) for entry in feed["value"]), key=lambda item: item["published"], reverse=True)


def main() -> None:
    """Write the snapshot from a downloaded feed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feed", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    items = items_in(read(arguments.feed))
    document = {"source": FEED_NAME, "items": items}
    arguments.output.write_text(json.dumps(document, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"items": len(items), "from": items[-1]["published"], "to": items[0]["published"]}))


if __name__ == "__main__":
    main()
