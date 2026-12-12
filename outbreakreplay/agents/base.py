"""Shared loop for the scripted systems: each day, investigate (`step`), score hypotheses (`scores`), then alert or retract
with hysteresis (`decide`). The LLM agents reuse the loop but submit their own actions."""
from __future__ import annotations

from ..env import BudgetExceeded, OutbreakEnv
from ..lexicon import SEASON_WORD
from .extract import DocInfo, Extractor

# Fixed symptom words appended to a place or district name in the scripted agents' searches.
SYN_QUERY = {"gastrointestinal": "vomiting diarrhea stomach", "respiratory": "cough fever flu respiratory",
             "rash_fever": "rash fever"}


class Agent:
    """Common loop + alert/retract hysteresis. Subclasses implement `step` and return scores."""

    name = "agent"
    # Hysteresis: an alert is raised when a score reaches the threshold, but retracted only once the score falls
    # below half of it, so a score hovering near the threshold does not alert and retract day after day.
    retract_frac = 0.5

    def __init__(self, threshold: float):
        """Store the alert threshold used by `decide` (a score at or above it raises an alert)."""
        self.threshold = threshold

    # ----- loop -----
    def run(self, env: OutbreakEnv) -> None:
        """Replay the episode day by day: advance the clock, let `step` investigate (stopping early if the daily budget
        runs out), then `decide`."""
        self.env = env
        self.ex = Extractor(env.directory)
        # (district, syndrome) -> "alerted" or "retracted"; hypotheses never alerted on are absent ("idle").
        self.status: dict[tuple, str] = {}
        self.snapshots: list[dict] = []
        # doc_id -> extracted DocInfo for every document already read, so no document is opened (and charged) twice.
        self.seen: dict[str, DocInfo] = {}
        self.reset()
        while not env.done():
            feed = env.advance()
            # Running out of today's budget ends the investigation for the day, but the agent still decides on
            # what it has learned so far.
            try:
                self.step(env, feed)
            except BudgetExceeded:
                pass
            self.decide(env)

    def reset(self) -> None:
        """Hook for subclasses to initialise per-episode state before day 0."""
        pass

    def step(self, env: OutbreakEnv, feed: list[dict]) -> None:
        """Investigate one day: read the feed and call environment tools. Implemented by subclasses."""
        raise NotImplementedError

    def scores(self) -> dict[tuple, dict]:
        """Return {(district, syndrome): {"score": float, "evidence": [...], "setting": str|None}}."""
        raise NotImplementedError

    # ----- decisions -----
    def decide(self, env: OutbreakEnv) -> None:
        """Turn hypothesis scores into actions (alert at the threshold, retract below `retract_frac` of it) and record a
        snapshot."""
        sc = self.scores()
        for key, s in sc.items():
            st = self.status.get(key, "idle")
            # A retracted hypothesis can alert again if its score climbs back; the scorer counts that as a new alert.
            if st != "alerted" and s["score"] >= self.threshold:
                # Confidence is the score relative to twice the threshold (0.5 exactly at the threshold, capped at 1).
                # Evidence is capped at 6 document ids.
                env.submit({"type": "alert", "district": key[0], "syndrome": key[1], "setting": s.get("setting"),
                            "confidence": round(min(1.0, s["score"] / (2 * self.threshold)), 2),
                            "evidence": s["evidence"][:6], "rationale": s.get("rationale", "")})
                self.status[key] = "alerted"
            # Retracting does not remove the earlier alert from the scorer's false alert count if it was false.
            elif st == "alerted" and s["score"] < self.threshold * self.retract_frac:
                env.submit({"type": "retract", "district": key[0], "syndrome": key[1], "setting": s.get("setting"),
                            "confidence": 0.0, "evidence": s.get("counter_evidence", [])[:6],
                            "rationale": s.get("rationale", "")})
                self.status[key] = "retracted"
        self.snapshots.append(self.snapshot(env.day, sc))

    def snapshot(self, day: int, sc: dict) -> dict:
        """Return a compact, JSON-serialisable view of the top hypotheses on the given day (used by the dashboard)."""
        return {"day": day, "hypotheses": [
            {"district": k[0], "syndrome": k[1], "score": round(v["score"], 2), "setting": v.get("setting"),
             "status": self.status.get(k, "idle")} for k, v in sorted(sc.items(), key=lambda kv: -kv[1]["score"])[:8]
            if v["score"] > 0]}

    # ----- helpers -----
    def open(self, env: OutbreakEnv, doc_id: str) -> DocInfo | None:
        """Open a document once through the environment, analyse it with the extractor, and cache it; return None if
        unavailable."""
        # Cached documents cost nothing; only the first open is charged against the daily budget.
        if doc_id in self.seen:
            return self.seen[doc_id]
        d = env.open_document(doc_id)
        if d is None:
            return None
        info = self.ex.analyze(d)
        self.seen[doc_id] = info
        return info

    def card_relevant(self, card: dict) -> bool:
        """Decide from a feed card's title and snippet whether to open it: it must mention a syndrome and a monitored
        place or local source."""
        text = card["title"] + " " + card["snippet"]
        if not Extractor.syndromes_in(text):
            return False
        # "Local" means the card names a district or a known place, comes from a district's own paper, forum,
        # health office or clinic, or is an aggregator, notice or forum item (opened on syndrome words alone).
        local = any(n in text for n in self.ex.district_names) or any(p in text for p in self.ex.place_to_district) \
            or card["source_name"] in self.ex.source_to_district or card["source_type"] in ("aggregator", "notice", "forum")
        return local

    def keys_of(self, info: DocInfo) -> list[tuple]:
        """Return the (district, syndrome) hypotheses an analysed document speaks to, preferring districts implied by
        named settings."""
        if not info.districts or not info.syndromes:
            return []
        # When the text names known places (school, care home, ...), use only those places' districts, even if other
        # district names also appear.
        if info.settings:
            ds = {self.ex.place_to_district[s] for s in info.settings}
        else:
            ds = info.districts
        # Every district paired with every syndrome mentioned.
        return [(d, s) for d in sorted(ds) for s in sorted(info.syndromes)]

    def district_name(self, did: str) -> str:
        """Return the public name of a district id from the directory."""
        return next(d["name"] for d in self.env.directory["districts"] if d["id"] == did)

    @staticmethod
    def syn_word(s: str) -> str:
        """Return the colloquial word for a syndrome (e.g. 'stomach bug') for use in search queries (no current agent
        calls it; the scripted agents search with SYN_QUERY)."""
        return SEASON_WORD[s]
