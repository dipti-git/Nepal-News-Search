"""Step 2 - Text preparation.

Every method needs the HTML stripped. After that the two families want
different things:

* BM25 matches exact tokens, so it gets lowercased, stop-word-free, stemmed
  tokens ("Elections" and "election" should be the same term).
* The embedding model was trained on natural sentences, so it gets the
  original text, only split into passages short enough for the model.
"""
import html
import re

from bs4 import BeautifulSoup
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config

_stemmer = PorterStemmer()
_stem_cache: dict[str, str] = {}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘])")


# --- shared: HTML -> plain text ------------------------------------------------
def clean_title(title: str) -> str:
    return html.unescape(BeautifulSoup(title, "html.parser").get_text()).strip()


def html_to_paragraphs(content: str) -> list[str]:
    """Strip tags, drop images/captions/embeds, return one string per paragraph."""
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "figure", "figcaption", "iframe", "noscript"]):
        tag.decompose()
    blocks = soup.find_all(["p", "li", "h2", "h3", "h4", "blockquote"])
    if not blocks:  # no block markup at all: fall back to the raw text
        blocks = [soup]
    paragraphs = []
    for block in blocks:
        if block.find_parent(["li", "blockquote"]):
            continue  # already covered by its parent block
        text = re.sub(r"\s+", " ", block.get_text(" ")).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def clean_article(raw: dict) -> dict:
    paragraphs = html_to_paragraphs(raw["content"])
    return {
        "id": raw["id"],
        "date": raw["date"],
        "link": raw["link"],
        "title": clean_title(raw["title"]),
        "paragraphs": paragraphs,
        "text": "\n".join(paragraphs),
    }


# --- sparse (BM25) preparation -------------------------------------------------
def _stem(word: str) -> str:
    if word not in _stem_cache:
        _stem_cache[word] = _stemmer.stem(word)
    return _stem_cache[word]


def tokenize(text: str) -> list[str]:
    """Lowercase, keep alphanumeric tokens, remove stop words, stem."""
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def bm25_tokens(article: dict) -> list[str]:
    """Title is repeated so that a title match counts for more than a body match."""
    return tokenize(article["title"]) * config.TITLE_WEIGHT + tokenize(article["text"])


# --- dense (embedding) preparation ---------------------------------------------
def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def chunk_article(article: dict, max_words: int = config.CHUNK_WORDS) -> list[str]:
    """Group whole paragraphs into passages of roughly `max_words` words.

    The embedding model only reads the first few hundred tokens, so embedding a
    full article would silently ignore most of it. Text is left as written.
    """
    units: list[str] = []
    for paragraph in article["paragraphs"]:
        if len(paragraph.split()) <= max_words:
            units.append(paragraph)
        else:  # a very long paragraph is split at sentence boundaries
            units.extend(split_sentences(paragraph))

    chunks, current, count = [], [], 0
    for unit in units:
        n = len(unit.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(unit)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks or [article["title"]]


def passage_for_embedding(title: str, chunk: str) -> str:
    """The title gives every passage its context (who/what the article is about)."""
    return f"{title}. {chunk}"
