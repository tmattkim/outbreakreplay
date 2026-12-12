"""Small text utilities: tokenization, shingling, Jaccard, and a BM25 index.

Everything is pure Python so the benchmark has no heavy dependencies.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# Runs of lowercase letters and digits (applied after lower-casing). Punctuation splits words: "haven't" gives
# "haven" and "t".
_TOKEN = re.compile(r"[a-z0-9]+")

# Common English function words plus "said", "says", and "also". tokenize drops them by default (search queries and
# the BM25 index); shingles keep them.
STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being it its this
    that these those i we you he she they them our your their my me us not no so do does did have has had
    will would can could should may might than then there here who whom which what when where why how all
    any some more most other such only own same too very just about into over after before up down out off
    again further once said says also""".split()
)


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    """Return lowercase alphanumeric tokens, optionally without stopwords."""
    toks = _TOKEN.findall(text.lower())
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def shingles(text: str, k: int = 4) -> set[tuple[str, ...]]:
    """Return the set of k-token shingles of a text (for near-duplicate detection)."""
    # Stopwords are kept, so shingles follow the exact word sequence and a near-verbatim copy shares most of them.
    toks = tokenize(text, drop_stop=False)
    # A text shorter than k tokens yields one shorter shingle (or none if it has no tokens).
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a: set, b: set) -> float:
    """Return the Jaccard similarity of two sets (0 if either is empty)."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# Abbreviations whose period must not end a sentence (the generator writes clinicians as "Dr. <Surname>").
_ABBREV = re.compile(r"\b(Dr|Mr|Mrs|Ms|St)\.\s")


def sentences(text: str) -> list[str]:
    """Split text into sentences without breaking at abbreviations such as 'Dr.'."""
    # Swap the abbreviation's period for U+2024 (ONE DOT LEADER) so the split below ignores it, then swap it back.
    protected = _ABBREV.sub(lambda m: m.group(1) + "\u2024 ", text)
    # Split after ., !, or ? followed by whitespace, and at line breaks (forum signatures sit on their own line).
    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [p.strip().replace("\u2024", ".") for p in parts if p.strip()]


def stem(tok: str) -> str:
    """Light suffix stripping: 'diarrheal'/'diarrhea' -> 'diarrh', 'vomiting' -> 'vomit', 'illnesses' -> 'illness'."""
    t = tok
    # Short words are left alone.
    if len(t) <= 4:
        return t
    # Plurals first ("illnesses" -> "illness", "injuries" -> "injury", "cases" -> "case"; "ss" endings are kept).
    if t.endswith("sses"):
        t = t[:-2]
    elif t.endswith("ies"):
        t = t[:-3] + "y"
    elif not t.endswith("ss") and t.endswith("s"):
        t = t[:-1]
    # Then at most one suffix, and only if at least four letters remain. "eal" is tried before "al" so that
    # "diarrheal" gives "diarrh" (not "diarrhe"), the same stem as "diarrhea".
    for suf in ("ing", "eal", "ea", "al", "ed"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


class BM25Index:
    """Incremental BM25 index. Documents can be added as they are published."""

    def __init__(self, k1: float = 1.4, b: float = 0.75):
        """Create an empty index with BM25 parameters k1 and b."""
        # k1 controls how quickly repeated terms saturate; b controls document length normalization.
        self.k1, self.b = k1, b
        self.doc_tokens: dict[str, Counter] = {}  # doc id -> stemmed term frequencies
        self.doc_len: dict[str, int] = {}  # doc id -> number of indexed tokens
        self.df: Counter = Counter()  # term -> number of documents containing it
        self.postings: dict[str, set[str]] = defaultdict(set)  # term -> ids of documents containing it
        self.total_len = 0  # sum of doc_len, for the average document length

    def add(self, doc_id: str, text: str) -> None:
        """Index a document's stemmed tokens (no-op if it is already indexed)."""
        # The environment adds each document on its publication day, so document frequencies and the average length
        # only ever reflect documents published so far.
        if doc_id in self.doc_tokens:
            return
        toks = [stem(t) for t in tokenize(text)]
        tf = Counter(toks)
        self.doc_tokens[doc_id] = tf
        self.doc_len[doc_id] = len(toks)
        self.total_len += len(toks)
        for t in tf:
            self.df[t] += 1
            self.postings[t].add(doc_id)

    def search(self, query: str, allowed: set[str] | None = None, top_k: int = 10) -> list[tuple[str, float]]:
        """Return the top_k (doc_id, score) pairs for a query, optionally restricted to an allowed set of ids."""
        q = [stem(t) for t in tokenize(query)]
        if not q or not self.doc_tokens:
            return []
        # Collection statistics cover every indexed document, including ones outside `allowed`. (In OutbreakEnv the
        # index holds only published documents, and `allowed` is all of them.)
        n = len(self.doc_tokens)
        avgdl = self.total_len / max(n, 1)
        scores: dict[str, float] = defaultdict(float)
        # Each distinct query term counts once, so repeating a word in the query does not weight it more.
        for t in set(q):
            if t not in self.postings:
                continue
            # BM25 IDF in the "+1 inside the log" form, which stays positive even for terms in most documents.
            idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            for d in self.postings[t]:
                if allowed is not None and d not in allowed:
                    continue
                tf = self.doc_tokens[d][t]
                dl = self.doc_len[d]
                scores[d] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / avgdl))
        # Highest score first; ties broken by doc id so results are deterministic.
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]
