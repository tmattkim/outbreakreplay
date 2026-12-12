"""Non-agentic and fixed-workflow baselines."""
from __future__ import annotations

import statistics
from collections import defaultdict

from ..textutil import jaccard
from .base import SYN_QUERY, Agent


class KeywordCountAgent(Agent):
    """Counts every document that co-mentions a monitored place and a syndrome (no dedup, no polarity)."""

    name = "keyword_count"

    def reset(self):
        """Initialise per-hypothesis lists of matching document ids by day."""
        # (district, syndrome) -> day -> ids of documents published that day that mention the hypothesis.
        self.daily = defaultdict(lambda: defaultdict(list))

    def step(self, env, feed):
        """Crawl every document published today and count it under every hypothesis it mentions (no dedup, no polarity)."""
        # Uses the crawler interface, which is not charged against the tool budget, and ignores the feed.
        # Denials, corrections and copies all add to the count.
        for d in env.new_documents():
            info = self.ex.analyze(d)
            self.seen[d["doc_id"]] = info
            for k in self.keys_of(info):
                self.daily[k][env.day].append(d["doc_id"])

    def scores(self):
        """Score each hypothesis by the number of matching documents published today and yesterday."""
        t = self.env.day
        out = {}
        for k, by_day in self.daily.items():
            # A 2-day window (today and yesterday), so the score falls back once coverage stops.
            ids = by_day.get(t, []) + by_day.get(t - 1, [])
            out[k] = {"score": float(len(ids)), "evidence": ids[::-1], "setting": None}
        return out


class PipelineAgent(Agent):
    """HealthMap-style pipeline: relevance filter -> near-duplicate removal -> anomaly score (EARS-like z)."""

    name = "pipeline"
    # Jaccard similarity of body shingles (4-word sequences) at or above which a document counts as a
    # near-duplicate. It targets near-verbatim reprints; a copy that rewords the original can fall below it.
    dedup_threshold = 0.5

    def reset(self):
        """Initialise the kept (deduplicated) documents and daily counts per hypothesis."""
        self.kept = defaultdict(list)  # key -> [(day, doc_id, shingles)]
        # (district, syndrome) -> day -> number of kept documents published that day.
        self.counts = defaultdict(lambda: defaultdict(int))

    def step(self, env, feed):
        """Crawl today's documents, keep relevant asserting ones, drop near-duplicates of kept documents, and count the
        rest."""
        for d in env.new_documents():
            info = self.ex.analyze(d)
            self.seen[d["doc_id"]] = info
            # Relevance filter: keep reports of illness (firsthand or hearsay); drop denials, corrections, stale
            # stories, seasonal and generic health items, and coverage of other provinces.
            if info.polarity not in ("assert", "hearsay"):
                continue
            for k in self.keys_of(info):
                # Deduplication is per hypothesis, against every document kept so far in the episode.
                if any(jaccard(info.shingles, sh) >= self.dedup_threshold for _, _, sh in self.kept[k]):
                    continue
                self.kept[k].append((env.day, d["doc_id"], info.shingles))
                self.counts[k][env.day] += 1

    def scores(self):
        """EARS-like anomaly score: the 2-day deduplicated count minus its historical mean, divided by max(std, 1)."""
        t = self.env.day
        out = {}
        for k, c in self.counts.items():
            # Current window: days t-1 and t.
            s2 = c.get(t, 0) + c.get(t - 1, 0)
            # Baseline: every earlier 2-day window that does not overlap the current one (windows ending on days
            # 0 .. t-2; days with no kept documents count as 0). Empty for t <= 1, giving a mean of 0.
            hist = [c.get(u, 0) + c.get(u - 1, 0) for u in range(0, t - 1)]
            mu = statistics.mean(hist) if hist else 0.0
            sd = statistics.pstdev(hist) if len(hist) > 1 else 0.0
            # The std floor of 1 avoids dividing by zero and keeps a flat history from turning one new document
            # into a huge z.
            z = (s2 - mu) / max(sd, 1.0)
            ev = [doc for day, doc, _ in self.kept[k] if day >= t - 1][::-1]
            out[k] = {"score": z, "evidence": ev, "setting": None}
        return out


class FixedWorkflowAgent(Agent):
    """Fixed retrieval + verification: screen feed -> one fixed search per candidate -> count supporting docs.

    Mirrors an LLM pipeline with hard-coded steps: it never chooses follow-up actions based on
    what it finds, does not trace sources, and treats every supporting document as independent.
    """

    name = "fixed_workflow"
    # Search results opened per candidate.
    top_k = 5

    def reset(self):
        """Initialise the supporting and denying document sets and the per-day search log."""
        # (district, syndrome) -> ids of supporting / denying documents seen so far in the episode.
        self.support = defaultdict(set)
        self.denials = defaultdict(set)
        # ((district, syndrome), day) pairs already searched.
        self.searched = set()

    def _absorb(self, info):
        """File an analysed document as support or denial under each hypothesis it mentions."""
        # Documents with other polarities (seasonal, generic, out of province) are neither.
        for k in self.keys_of(info):
            if info.polarity in ("assert", "hearsay"):
                self.support[k].add(info.doc_id)
            elif info.polarity in ("deny", "correction", "stale"):
                self.denials[k].add(info.doc_id)

    def step(self, env, feed):
        """Open relevant feed items, then run one fixed search per new candidate hypothesis and open its top results."""
        # Step 1: screen the feed. Candidates are hypotheses named by a supporting document opened today.
        cands = set()
        for card in feed:
            if self.card_relevant(card):
                info = self.open(env, card["doc_id"])
                if info:
                    self._absorb(info)
                    if info.polarity in ("assert", "hearsay"):
                        cands.update(self.keys_of(info))
        # Step 2: one fixed search per candidate per day ("<district name> <symptom words>"), whatever was found.
        # Results are opened without checking their source, so copies count as more support.
        for k in sorted(cands):
            if (k, env.day) in self.searched:
                continue
            self.searched.add((k, env.day))
            q = f"{self.district_name(k[0])} {SYN_QUERY[k[1]]}"
            for r in env.search(q, top_k=self.top_k):
                info = self.open(env, r["doc_id"])
                if info:
                    self._absorb(info)

    def scores(self):
        """Score each hypothesis as supporting documents minus twice the denials; every document counts as independent."""
        out = {}
        for k in sorted(set(self.support) | set(self.denials)):  # sorted: set order varies between processes
            # Cumulative over the episode (unlike the 2-day windows above). Each denial cancels two supporting docs.
            s = len(self.support[k]) - 2 * len(self.denials[k])
            out[k] = {"score": float(s), "evidence": sorted(self.support[k])[-6:], "setting": None,
                      "counter_evidence": sorted(self.denials[k])}
        return out
