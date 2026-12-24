"""Read the saved guidance pages into blocks of visible text (headings, paragraphs, list items)."""

import html
import re
from html.parser import HTMLParser

KEEP = {"h1", "h2", "h3", "h4", "p", "li"}
SKIP = {"script", "style", "nav", "header", "footer", "noscript", "svg", "button", "form"}
SPACE = re.compile(r"\s+")


def clean(text):
    """One line of text: entities decoded, curly quotes and dashes made plain, spaces collapsed."""
    text = html.unescape(text)
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u2013", "-"), ("\u2014", "-"), ("\xa0", " ")):  # fmt: skip
        text = text.replace(a, b)
    return SPACE.sub(" ", text).strip()


class _Blocks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.stack, self.skip, self.buf = [], [], 0, None

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip += 1
        elif tag in KEEP and not self.skip:
            self._flush()
            self.stack.append(tag)
            self.buf = []

    def handle_endtag(self, tag):
        if tag in SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in KEEP and self.stack and self.stack[-1] == tag:
            self._flush()
            self.stack.pop()
            self.buf = [] if self.stack else None

    def handle_data(self, data):
        if self.buf is not None and not self.skip:
            self.buf.append(data)

    def _flush(self):
        if self.buf and self.stack:
            text = clean("".join(self.buf))
            if text:
                self.out.append((self.stack[-1], text))
        self.buf = [] if self.stack else None


def blocks(page_html):
    """[(tag, text)] in page order. A list item that contains a paragraph appears once."""
    p = _Blocks()
    p.feed(page_html)
    p.close()
    return p.out


def page_text(page_html):
    """All visible blocks joined, for checking that a quote is on the page word for word."""
    return " \n".join(text for _, text in blocks(page_html))
