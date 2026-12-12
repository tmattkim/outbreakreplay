"""Agent-facing, time-gated environment.

The agent lives on day t. It receives the day's feed and may call tools that only ever expose
documents with pub_day <= t. Tools change the agent's knowledge, never the world or the release
schedule. Hidden annotations are never reachable from here: the environment only holds the
public projection of each document.

Tools
  search(query, top_k)          BM25 over the archive published so far
  open_document(doc_id)         full public text of a published document
  source_history(source_id)     a source's published documents and correction count
  follow_citations(doc_id)      documents this doc cites, and published docs that cite it
  new_documents()               crawler interface: everything published today (pipelines)
  submit(action)                alert | revise | retract, with location, syndrome, confidence, evidence
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .episode import Episode
from .textutil import BM25Index

# Characters of a document's body shown on a card (feed items, search hits, source and citation listings). Reading
# more requires open_document, which counts against the daily document budget.
SNIPPET = 180
VALID_SYNDROMES = ("gastrointestinal", "respiratory", "rash_fever")


@dataclass
class Budget:
    """Daily limits on tool calls and opened documents."""

    # The same defaults apply to every system, scripted and LLM. They reset at the start of each day (advance).
    tool_calls_per_day: int = 40
    docs_opened_per_day: int = 25


@dataclass
class ToolEvent:
    """One entry in the environment's trace: a tool call (or the day's feed) and the document ids it returned."""

    day: int
    tool: str
    args: dict
    result_ids: list[str] = field(default_factory=list)
    note: str = ""


class BudgetExceeded(Exception):
    """Raised when a tool call would exceed today's budget."""


class OutbreakEnv:
    """Time-gated tool environment over one episode's public documents (see the module docstring)."""

    def __init__(self, episode: Episode, budget: Budget | None = None):
        """Index the episode's public documents by day and by citation, load the directory, and reset the clock, index,
        trace and usage counters."""
        self.episode = episode
        self.budget = budget or Budget()
        # Only the public projection of each document (PUBLIC_DOC_FIELDS) is stored, so no tool can return hidden
        # annotations such as claims, accuracy, or copy-of links. This holds every document, including ones not yet
        # published; each tool checks pub_day before returning anything.
        self._docs = {d["doc_id"]: d for d in episode.public_docs()}
        # Release schedule: publication day -> ids of documents published that day.
        self._by_day: dict[int, list[str]] = defaultdict(list)
        for d in self._docs.values():
            self._by_day[d["pub_day"]].append(d["doc_id"])
        # Reverse citation index: doc id -> ids of documents that cite it (filtered by publication in follow_citations).
        self._cited_by: dict[str, list[str]] = defaultdict(list)
        for d in self._docs.values():
            for c in d["citations"]:
                self._cited_by[c].append(d["doc_id"])
        self.directory = episode.directory()
        self.n_days = episode.world.n_days
        # -1 means "before day 0": the first advance() moves to day 0.
        self.day = -1
        # The search index starts empty and grows as documents are published (see advance).
        self.index = BM25Index()
        self.trace: list[ToolEvent] = []
        # Every submitted action, valid or not, in submission order; this is what the scorer reads.
        self.actions: list[dict] = []
        # usage: cumulative counters over the episode, copied into the score row. _day_usage: today's counts,
        # compared against the budget. violations: number of tool calls refused for exceeding the budget.
        self.usage = Counter()
        self._day_usage = Counter()
        self.violations = 0

    # ---------------- clock ----------------
    def advance(self) -> list[dict]:
        """Move to the next day and return that day's feed (titles + snippets only)."""
        self.day += 1
        # New day, fresh budget.
        self._day_usage = Counter()
        # Time gating for search: a document enters the index only on its publication day. Every published document
        # is indexed, including archive-only ones that never appear in the feed (site notices, for example), so
        # search is the only way to find those.
        for did in sorted(self._by_day.get(self.day, [])):
            d = self._docs[did]
            self.index.add(did, d["title"] + " " + d["body"] + " " + d["source_name"])
        # The feed shows only today's documents flagged in_feed, as cards. The feed is free: it costs no tool call.
        feed = [self._card(self._docs[i]) for i in sorted(self._by_day.get(self.day, [])) if self._docs[i]["in_feed"]]
        self.trace.append(ToolEvent(self.day, "feed", {}, [f["doc_id"] for f in feed]))
        self.usage["feed_items"] += len(feed)
        self.usage["chars_read"] += sum(len(f["title"]) + len(f["snippet"]) for f in feed)
        return feed

    def done(self) -> bool:
        """Return True once the last day has been reached."""
        # Agents loop "while not done: advance, act", so days 0 .. n_days - 1 are each played exactly once.
        return self.day >= self.n_days - 1

    def published(self, doc_id: str) -> bool:
        """Return True if the document exists and was published on or before the current day."""
        d = self._docs.get(doc_id)
        return d is not None and d["pub_day"] <= self.day

    # ---------------- tools ----------------
    def _charge(self, tool: str, opened: int = 0) -> None:
        """Count a tool call (and any opened documents) against today's budget; raise BudgetExceeded when over."""
        # Budget enforcement. Today's counters are incremented before the check and are not rolled back when the
        # call is refused, so once either limit is crossed every later tool call that day is refused as well, and
        # remaining() can go negative. Refused calls are counted in `violations` but not in the cumulative usage.
        self._day_usage["tool_calls"] += 1
        self._day_usage["docs_opened"] += opened
        if (self._day_usage["tool_calls"] > self.budget.tool_calls_per_day
                or self._day_usage["docs_opened"] > self.budget.docs_opened_per_day):
            self.violations += 1
            raise BudgetExceeded(tool)
        self.usage["tool_calls"] += 1
        self.usage[f"calls_{tool}"] += 1
        self.usage["docs_opened"] += opened

    def remaining(self) -> dict:
        """Return today's remaining tool calls and document opens."""
        return {"tool_calls": self.budget.tool_calls_per_day - self._day_usage["tool_calls"],
                "docs_opened": self.budget.docs_opened_per_day - self._day_usage["docs_opened"]}

    def search(self, query: str, top_k: int = 8) -> list[dict]:
        """BM25 search over documents published so far; return up to top_k document cards."""
        self._charge("search")
        # The index only holds documents added by advance(), so this filter is a second guard on time gating.
        allowed = {i for i in self.index.doc_tokens if self._docs[i]["pub_day"] <= self.day}
        hits = self.index.search(query, allowed=allowed, top_k=top_k)
        res = [self._card(self._docs[i]) for i, _ in hits]
        self.trace.append(ToolEvent(self.day, "search", {"query": query}, [r["doc_id"] for r in res]))
        self.usage["chars_read"] += sum(len(r["title"]) + len(r["snippet"]) for r in res)
        return res

    def open_document(self, doc_id: str) -> dict | None:
        """Return the full public view of a published document, or None if it is unknown or not yet published (still
        costs a call)."""
        # A future or unknown id is answered the same way ("not available"), so the reply does not reveal whether a
        # document with that id will be published later. It costs a tool call but not a document open.
        if not self.published(doc_id):
            self._charge("open_document")
            self.trace.append(ToolEvent(self.day, "open_document", {"doc_id": doc_id}, [], "not available"))
            return None
        self._charge("open_document", opened=1)
        # Return a shallow copy of the public view, without the in_feed flag.
        d = dict(self._docs[doc_id])
        d.pop("in_feed", None)
        self.trace.append(ToolEvent(self.day, "open_document", {"doc_id": doc_id}, [doc_id]))
        self.usage["chars_read"] += len(d["title"]) + len(d["body"])
        return d

    def source_history(self, source_id: str, limit: int = 15) -> dict:
        """Return a source's type, number of published documents, number of corrections, and its most recent documents."""
        self._charge("source_history")
        # Only documents published so far count, so n_published and n_corrections reflect the source's record up to
        # today. An unknown source (or one with nothing published yet) gets source_type None and no documents.
        docs = [d for d in self._docs.values() if d["source_id"] == source_id and d["pub_day"] <= self.day]
        docs.sort(key=lambda d: (d["pub_day"], d["doc_id"]))
        prof = {
            "source_id": source_id,
            "source_type": docs[0]["source_type"] if docs else None,
            "n_published": len(docs),
            # Corrections are counted from the public "Correction:" title prefix.
            "n_corrections": sum(d["title"].startswith("Correction:") for d in docs),
            # The `limit` most recent documents, oldest first.
            "recent": [self._card(d) for d in docs[-limit:]],
        }
        self.trace.append(ToolEvent(self.day, "source_history", {"source_id": source_id}, [r["doc_id"] for r in prof["recent"]]))
        self.usage["chars_read"] += sum(len(r["title"]) + len(r["snippet"]) for r in prof["recent"])
        return prof

    def follow_citations(self, doc_id: str) -> dict:
        """Return the published documents this document cites and the published documents that cite it."""
        self._charge("follow_citations")
        # An unpublished or unknown id still costs the call but returns nothing (and is not traced).
        if not self.published(doc_id):
            return {"cites": [], "cited_by": []}
        # Both directions are time-gated: a later copy or correction that cites this document appears in cited_by
        # only from its own publication day.
        cites = [self._card(self._docs[c]) for c in self._docs[doc_id]["citations"] if self.published(c)]
        cited_by = [self._card(self._docs[c]) for c in self._cited_by.get(doc_id, []) if self.published(c)]
        self.trace.append(ToolEvent(self.day, "follow_citations", {"doc_id": doc_id},
                                    [c["doc_id"] for c in cites + cited_by]))
        return {"cites": cites, "cited_by": cited_by}

    def new_documents(self) -> list[dict]:
        """Crawler interface for pipeline baselines: every document published today, full text."""
        # Not charged against the daily budget and not traced: it models a crawler that ingests everything, as the
        # keyword counting and pipeline baselines do. The volume is recorded in usage["docs_crawled"] so the cost of
        # reading is still reported.
        out = []
        for did in sorted(self._by_day.get(self.day, [])):
            d = dict(self._docs[did])
            d.pop("in_feed", None)
            out.append(d)
        self.usage["docs_crawled"] += len(out)
        self.usage["chars_read"] += sum(len(d["title"]) + len(d["body"]) for d in out)
        return out

    def submit(self, action: dict) -> dict:
        """Validate and record an alert, revise or retract action; evidence ids that are not yet published are flagged.

        Returns {"ok": bool, "problems": [...]}. Submitting costs no tool call.
        """
        a = dict(action)
        # The environment stamps the day, so an agent cannot backdate an alert to look timely.
        a["day"] = self.day
        problems = []
        if a.get("type") not in ("alert", "revise", "retract"):
            problems.append("type must be alert|revise|retract")
        if a.get("district") not in {d["id"] for d in self.directory["districts"]}:
            problems.append("unknown district")
        if a.get("syndrome") not in VALID_SYNDROMES:
            problems.append("unknown syndrome")
        # Evidence can only cite documents already published. Unpublished or unknown ids are moved aside (the scorer
        # reports them as invalid_evidence) rather than making the action invalid.
        ev = list(a.get("evidence", []))
        a["evidence_unavailable"] = [e for e in ev if not self.published(e)]
        a["evidence"] = [e for e in ev if self.published(e)]
        # Invalid actions are still recorded (for the trace and display) but the scorer ignores invalid alerts.
        a["valid"] = not problems
        a["problems"] = problems
        self.actions.append(a)
        self.trace.append(ToolEvent(self.day, "submit", {k: a.get(k) for k in ("type", "district", "syndrome", "setting", "confidence")},
                                    a["evidence"]))
        return {"ok": not problems, "problems": problems}

    # ---------------- helpers ----------------
    def _card(self, d: dict) -> dict:
        """Return the card view of a document: metadata, title and a snippet."""
        return {"doc_id": d["doc_id"], "source_id": d["source_id"], "source_name": d["source_name"],
                "source_type": d["source_type"], "pub_day": d["pub_day"], "title": d["title"],
                "snippet": d["body"][:SNIPPET]}
