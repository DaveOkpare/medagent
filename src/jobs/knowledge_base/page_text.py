"""
Reads a guideline page down to the words a clinician would have read on it.

A fetched page is mostly not the guidance: it is navigation, cookie banners, related-link rails and
scripts. What is wanted is the prose under its headings, in order, so a reader -- or an embedding of
one section of it -- gets the advice and nothing else.

This is deliberately the standard library rather than a parser that understands pages better. The
project installs with one command and this is the only stage that reads HTML, so the cost of a
dependency falls on everybody to serve one job. What it gives up is the hard cases; what it keeps is
headings, paragraphs and lists, which is what these pages are.

Everything read here is somebody else's text. It is content to store and cite, never instruction to
follow, and nothing downstream should treat a sentence found on a page as a direction.
"""

import re
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple

# Elements whose content is never prose: the page's machinery, not its words.
NOT_PROSE = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header",
                       "form", "button", "select", "aside", "iframe", "template"})
# Elements that open a new section of the page.
A_HEADING = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# Elements that end a line of prose without opening a section.
A_BLOCK = frozenset({"p", "li", "br", "div", "tr", "td", "th", "blockquote", "section", "article",
                     "dd", "dt", "figcaption"})
# A line of prose shorter than this is a label, a crumb or a button. A heading is not held to it:
# "Symptoms" and "Treatment" are one word and are what these pages are organised under.
WORTH_KEEPING = 2
_WHITESPACE = re.compile(r"\s+")


class _Reading(HTMLParser):
    """Collects a page's headings and the prose under each."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: Optional[str] = None
        self.sections: List[Tuple[str, List[str]]] = [("", [])]
        self._ignoring = 0
        self._in_title = False
        self._in_heading = False
        self._line: List[str] = []

    def handle_starttag(self, tag: str, attributes) -> None:
        if tag in NOT_PROSE:
            self._ignoring += 1
        elif tag == "title":
            self._in_title = True
        elif tag in A_HEADING:
            self._close_line()
            self._in_heading = True
        elif tag in A_BLOCK:
            self._close_line()

    def handle_endtag(self, tag: str) -> None:
        if tag in NOT_PROSE:
            self._ignoring = max(0, self._ignoring - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in A_HEADING:
            heading = _tidied("".join(self._line))
            self._line = []
            self._in_heading = False
            if heading:
                self.sections.append((heading, []))
        elif tag in A_BLOCK:
            self._close_line()

    def handle_data(self, data: str) -> None:
        if self._in_title and self.title is None:
            self.title = _tidied(data) or None
            return
        if self._ignoring:
            return
        self._line.append(data)

    def _close_line(self) -> None:
        """End the line being gathered and keep it if it is prose."""
        written = _tidied("".join(self._line))
        self._line = []
        if self._in_heading or len(written.split()) < WORTH_KEEPING:
            return
        self.sections[-1][1].append(written)

    def close(self) -> None:
        super().close()
        self._close_line()


def _tidied(text: str) -> str:
    """One run of text with its whitespace collapsed."""
    return _WHITESPACE.sub(" ", text).strip()


def sections_of(html: str) -> Tuple[Optional[str], List[Dict[str, str]]]:
    """A page's title, and its prose under the headings it was written under.

    Args:
        html: The page as fetched.

    Returns:
        (the page title, one entry per section carrying its heading and its text). A section with
        no prose under it is left out, and prose before the first heading is kept under no heading.
    """
    reading = _Reading()
    reading.feed(html)
    reading.close()
    return reading.title, [{"heading": heading, "text": " ".join(lines)}
                           for heading, lines in reading.sections if lines]


def prose_of(html: str) -> str:
    """Everything a page says, in the order it says it."""
    _, sections = sections_of(html)
    return "\n\n".join(f"{entry['heading']}\n{entry['text']}".strip() for entry in sections)


# ---- what is not guidance even when it parses -------------------------------------------------------
# A document that is not a web page at all. A PDF fed to an HTML parser comes out as the bytes it is.
NOT_A_WEB_PAGE = re.compile(r"^\s*%PDF-|^\s*\x89PNG|^\s*GIF8|^\s*\xff\xd8\xff")
# A tag or an entity that survived the parse, and the scripts and styles that leaked with them.
A_SURVIVING_TAG = re.compile(r"<[a-zA-Z/!][^>]{0,200}>")
A_SURVIVING_ENTITY = re.compile(r"&(?:[a-zA-Z]{2,10}|#\d{2,5});")
LEAKED_CODE = re.compile(r"function\s*\(|var\s+\w+\s*=|\bdocument\.(?:getElement|write)|@media\b"
                         r"|\{[^{}]{0,200}\}\s*[.#@a-zA-Z]")
# The page's own apparatus: what it says about cookies, about itself, and about who wrote it.
NOT_THE_GUIDANCE = re.compile(
    r"\b(?:we use cookies|uses cookies|cookie (?:policy|settings|preferences)|privacy policy"
    r"|accept all cookies|contributor information and disclosures|disclosure: nothing to disclose"
    r"|terms of use|all rights reserved|sign in to continue|subscribe to continue)\b", re.I)
# Entities a page writes for punctuation, which do have a plain form worth keeping.
PUNCTUATION_ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'",
                        "&nbsp;": " ", "&ndash;": "-", "&mdash;": "--", "&rsquo;": "'",
                        "&lsquo;": "'", "&ldquo;": '"', "&rdquo;": '"', "&hellip;": "...",
                        "&deg;": " degrees ", "&times;": "x", "&micro;": "u"}


def is_a_web_page(text: str) -> bool:
    """Whether what came back is a page to read, rather than a file wearing a page's address."""
    return not NOT_A_WEB_PAGE.match(text[:64])


# What a host serves instead of the page when it has decided the caller is a machine. These are not
# pages that came back short: they are a refusal, and asking again from the same place gets the same
# refusal, so a run that reads one records it and does not come back.
A_BOT_CHECK = re.compile(
    r"checking your browser|recaptcha|are you a human|enable javascript and cookies to continue"
    r"|request unsuccessful\. incapsula|attention required!\s*\|\s*cloudflare"
    r"|access denied|verify you are human|unusual traffic from your", re.I)


def is_a_bot_check(html: str) -> bool:
    """Whether what came back is a challenge to prove the caller is a person.

    Only asked of an answer that held too little prose to be the page, so a guideline page that
    happens to mention one of these phrases is never read as a refusal.

    Args:
        html: The answer as fetched.

    Returns:
        Whether the host answered with a challenge rather than its page.
    """
    return bool(A_BOT_CHECK.search(html[:4000]))


def tidied(text: str) -> str:
    """One passage with whatever survived the parse taken out of it."""
    for entity, plain in PUNCTUATION_ENTITIES.items():
        text = text.replace(entity, plain)
    text = A_SURVIVING_TAG.sub(" ", text)
    text = A_SURVIVING_ENTITY.sub(" ", text)
    return _tidied(text)


def is_the_guidance(heading: str, text: str) -> bool:
    """Whether a passage is what the page is for, rather than what it says about itself."""
    written = f"{heading} {text}"
    return not (NOT_THE_GUIDANCE.search(written) or LEAKED_CODE.search(written))
