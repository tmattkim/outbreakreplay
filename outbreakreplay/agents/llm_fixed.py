"""LLM fixed workflow: the proposal's "LLM with fixed retrieval and verification steps" baseline.

Same backbone, environment, and budgets as the LLM agents, but no adaptive tool use. Every day:
  1. Screen (one LLM call): read today's feed cards and name at most three possible local outbreak signals
     (district, syndrome, setting, supporting doc ids).
  2. Retrieve (fixed, no LLM): for each candidate, run one fixed search "<setting or district> <syndrome words>" and
     open the candidate's documents plus the top unseen search results (at most six documents per candidate).
  3. Verify (one LLM call per candidate): read every document gathered so far for that hypothesis and decide whether
     to alert, with a confidence, cited evidence, and a rationale.
An alerted hypothesis is not re-verified, and the workflow never retracts. The LLM chooses what to flag and whether
to alert; the code chooses what to read.
"""
from __future__ import annotations

import json
import re

from ..env import BudgetExceeded, OutbreakEnv
from .base import Agent
from .llm_agent import SYNDROMES, _card_text, _directory_text

# Symptom words appended to the fixed retrieval query for each syndrome.
SYN_WORDS = {"gastrointestinal": "vomiting diarrhea stomach", "respiratory": "cough fever respiratory",
             "rash_fever": "rash fever"}

# The three prompts below are sent without tool schemas; the model answers in plain text that _parse_json reads.
# SYSTEM is the same for every call; SCREEN and VERIFY are the user messages for steps 1 and 3.
SYSTEM = """You are a public-health surveillance analyst monitoring three districts of {region} for local disease outbreaks.
Goal: alert human reviewers early about TRUE local outbreaks (a district + syndrome), while avoiding false alarms. False alerts waste scarce analyst time.
Syndromes: gastrointestinal, respiratory, rash_fever.

Monitored districts and named places (public directory):
{directory}

Always answer with a single JSON object and nothing else."""

SCREEN = """Today is day {day} of {last}.
Hypotheses you are already tracking: {tracked}

Today's feed ({n} items):
{feed}

List at most 3 possible local outbreak signals in today's feed worth verifying (new ones or new evidence for tracked ones).
Answer as JSON: {{"candidates": [{{"district": "D0", "syndrome": "gastrointestinal", "setting": "<named place or null>", "doc_ids": ["doc0123"]}}]}}
Use an empty list if nothing is worth verifying."""

VERIFY = """Today is day {day} of {last}.
Hypothesis: possible {syndrome} outbreak in {district} ({district_name}){setting}.

Documents gathered for this hypothesis (full text, published up to today):
{docs}

Should human reviewers be alerted about this hypothesis now?
Answer as JSON: {{"alert": true or false, "confidence": <0 to 1>, "evidence": ["doc ids that support the alert"], "rationale": "<one or two sentences>"}}"""


def _parse_json(text: str) -> dict:
    """Parse the JSON object in a model reply (tolerates code fences and surrounding text). Return {} if the reply has
    no braces or the text between them is not valid JSON."""
    text = text or ""
    # Greedy match from the first "{" to the last "}" (re.S lets it span lines). If the reply holds anything else in
    # braces after the object, the span is not valid JSON and the result is {}, which the caller reads as "no
    # candidates" (screen) or "no alert" (verify).
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


class LLMFixedWorkflowAgent(Agent):
    """LLM fixed workflow: screen, retrieve, and verify each day with fixed steps (see the module docstring)."""

    name = "llm_fixed"

    def __init__(self, client, threshold: float = 0.5, max_candidates: int = 3, max_open: int = 6, max_docs: int = 10):
        """Bind the LLM client and the workflow's fixed limits (candidates per day, documents newly gathered per
        candidate per day, documents shown per verification)."""
        super().__init__(threshold)
        self.client = client
        self.max_candidates, self.max_open, self.max_docs = max_candidates, max_open, max_docs

    def reset(self):
        """Initialise per-episode memory: opened documents, documents gathered per hypothesis, alerts, and logs."""
        # doc_id -> full document, shared by all hypotheses, so each document is paid for once per episode.
        self.opened: dict[str, dict] = {}
        # (district, syndrome) -> doc ids gathered for that hypothesis, oldest first, across all days.
        self.gathered: dict[tuple, list[str]] = {}
        # Hypotheses already alerted; they are skipped from then on (never re-verified or retracted).
        self.alerted: set[tuple] = set()
        self.day_logs: list[dict] = []

    def decide(self, env):
        """Record a snapshot only; this workflow submits its alerts during `step`."""
        self.snapshots.append({"day": env.day, "alerts": [{"district": k[0], "syndrome": k[1]} for k in self.alerted],
                               "tracked": {f"{k[0]}|{k[1]}": v for k, v in self.gathered.items()}})

    def scores(self):
        """Return an empty dict: the LLM decides alerts directly."""
        return {}

    def _chat(self, env, user: str, tag: str) -> dict:
        """One JSON-answer LLM call with the fixed system prompt; return the parsed object, or {} if the reply could not
        be parsed."""
        sys_msg = SYSTEM.format(region=env.directory["region"], directory=_directory_text(env.directory))
        # Each call is a new two-message conversation (no tools); the workflow keeps no chat history between calls.
        resp = self.client.chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
                                tag=f"{env.episode.episode_id}:d{env.day}:{tag}")
        return _parse_json(resp["message"].get("content") or "")

    def _open(self, env, doc_id: str) -> dict | None:
        """Open a document once (later reads come from memory, as an analyst's notes would)."""
        if doc_id not in self.opened:
            # Charged to the environment's budget (and may raise BudgetExceeded, which step catches).
            d = env.open_document(doc_id)
            # Unknown or not-yet-published id: the call is still charged, and nothing is cached, so a later attempt
            # will call the environment again.
            if d is None:
                return None
            self.opened[doc_id] = d
        return self.opened[doc_id]

    def step(self, env: OutbreakEnv, feed: list[dict]):
        """Screen the feed, retrieve with one fixed search per candidate, verify each candidate, and alert."""
        log = {"day": env.day, "steps": []}
        # Step 1, screen: one LLM call over today's feed cards. The model is told which hypotheses it already tracks.
        tracked = ", ".join(f"{k[0]}|{k[1]}{' (alerted)' if k in self.alerted else ''}" for k in self.gathered) or "none"
        feed_txt = "\n".join(_card_text(c) for c in feed) or "(no new feed items)"
        scr = self._chat(env, SCREEN.format(day=env.day, last=env.n_days - 1, tracked=tracked, n=len(feed), feed=feed_txt), "screen")
        # A malformed reply gives {} and so no candidates; entries that are not objects are dropped; at most
        # max_candidates are kept, in the model's order.
        cands = [c for c in (scr.get("candidates") or []) if isinstance(c, dict)][: self.max_candidates]
        log["steps"].append({"tool": "screen", "args": {}, "result": json.dumps(cands)[:400]})
        names = {d["id"]: d["name"] for d in env.directory["districts"]}
        # If the environment's daily budget runs out, the remaining candidates are skipped for today.
        try:
            for c in cands:
                key = (str(c.get("district")), str(c.get("syndrome")))
                # Skip candidates with an unknown district id or syndrome name, and hypotheses already alerted.
                if key[0] not in names or key[1] not in SYNDROMES or key in self.alerted:
                    continue
                # The model may write the string "null" for no setting.
                setting = c.get("setting") if c.get("setting") not in (None, "", "null") else None
                # Step 2, retrieve (no LLM): at most 3 doc ids from the screen, then one fixed search.
                ids = [str(x) for x in (c.get("doc_ids") or [])][:3]
                query = f"{setting or names[key[0]]} {SYN_WORDS[key[1]]}"
                hits = env.search(query, top_k=8)
                log["steps"].append({"tool": "search", "args": {"query": query}, "result": f"{len(hits)} results"})
                # Add up to max_open documents not yet gathered for this hypothesis: the screen's ids first, then the
                # search hits in rank order. A document opened earlier for another hypothesis is reused without a new
                # environment call but still counts toward max_open; unavailable ids do not count.
                new = 0
                for did in ids + [h["doc_id"] for h in hits]:
                    if new >= self.max_open:
                        break
                    if did in self.gathered.get(key, []):
                        continue
                    if self._open(env, did) is not None:
                        self.gathered.setdefault(key, []).append(did)
                        new += 1
                # Step 3, verify: one LLM call over the max_docs most recently gathered documents for this hypothesis
                # (from today and earlier days).
                docs = self.gathered.get(key, [])[-self.max_docs:]
                doc_txt = "\n\n".join(f"[{d['doc_id']}] day {d['pub_day']} | {d['source_type']} | {d['source_name']}"
                                      f"{' | cites: ' + ', '.join(d['citations']) if d['citations'] else ''}\n{d['title']}\n{d['body']}"
                                      for d in (self.opened[x] for x in docs))
                ver = self._chat(env, VERIFY.format(day=env.day, last=env.n_days - 1, syndrome=key[1], district=key[0],
                                                    district_name=names[key[0]], setting=f", setting: {setting}" if setting else "",
                                                    docs=doc_txt or "(none)"), f"verify:{key[0]}:{key[1]}")
                log["steps"].append({"tool": "verify", "args": {"district": key[0], "syndrome": key[1]}, "result": json.dumps(ver)[:400]})
                # Only the JSON value true raises an alert; a malformed reply ({}), false, or the string "true" won't.
                if ver.get("alert") is True:
                    r = env.submit({"type": "alert", "district": key[0], "syndrome": key[1], "setting": setting,
                                    "confidence": ver.get("confidence"), "evidence": [str(x) for x in (ver.get("evidence") or [])],
                                    "rationale": str(ver.get("rationale", ""))})
                    if r["ok"]:
                        self.alerted.add(key)
        except BudgetExceeded:
            log["steps"].append({"tool": "budget", "args": {}, "result": "daily budget exhausted"})
        self.day_logs.append(log)
        # Copy the client's running totals into the environment's usage (overwriting); see LLMReActAgent.step.
        env.usage["prompt_tokens"] = self.client.usage.get("prompt_tokens", 0)
        env.usage["completion_tokens"] = self.client.usage.get("completion_tokens", 0)
        env.usage["cost_usd"] = self.client.usage.get("cost_usd", 0.0)
