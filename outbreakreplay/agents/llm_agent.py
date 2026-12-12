"""LLM tool agents for OutbreakReplay.

LLMReActAgent        standard tool agent (ReAct-style function calling). Memory across days is a
                     free-text note the agent writes at end_day.
LLMProvenanceAgent   the claim ledger agent (the proposed agent): same backbone, tools, and budget, plus a
                     structured claim ledger (record / link / view). Independent-origin counts are
                     computed by code from the agent's own ledger entries; the LLM decides what to
                     record, link and investigate. The ledger persists across days and is shown each
                     morning. Given the GEPA-optimized policy text, the same class is the GEPA agent.

Both agents start each day with a fresh context (system prompt + directory + memory + today's feed)
to bound cost. Tool budgets are enforced by the environment; the agent also caps model turns per day.
"""
from __future__ import annotations

import json
from collections import defaultdict

from ..env import BudgetExceeded, OutbreakEnv
from .base import Agent

SYNDROMES = ["gastrointestinal", "respiratory", "rash_fever"]

# Function-calling schemas (OpenAI format, sent through OpenRouter) shared by both agents. LLMReActAgent.execute maps
# each name to code: the four lookup tools call OutbreakEnv methods and are charged to the environment's daily budget;
# submit_alert and retract_alert call env.submit, which is not charged; end_day stores the notes and ends the day.
BASE_TOOLS = [
    {"type": "function", "function": {"name": "search", "description": "BM25 search over all public documents published up to today. Returns doc cards (id, source, day, title, snippet).",
                                      "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "open_document", "description": "Read the full text of a published document.",
                                      "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}}},
    {"type": "function", "function": {"name": "source_history", "description": "List a source's published documents and how many corrections it has issued.",
                                      "parameters": {"type": "object", "properties": {"source_id": {"type": "string"}}, "required": ["source_id"]}}},
    {"type": "function", "function": {"name": "follow_citations", "description": "Documents this document cites, and published documents that cite it.",
                                      "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}}},
    {"type": "function", "function": {"name": "submit_alert", "description": "Request human review of a suspected local outbreak. Costs analyst time; false alerts are penalized.",
                                      "parameters": {"type": "object", "properties": {
                                          "district": {"type": "string", "description": "district id, e.g. D0"},
                                          "syndrome": {"type": "string", "enum": SYNDROMES},
                                          "setting": {"type": "string"}, "confidence": {"type": "number"},
                                          "evidence": {"type": "array", "items": {"type": "string"}, "description": "doc ids that support the alert"},
                                          "rationale": {"type": "string"}}, "required": ["district", "syndrome", "confidence", "evidence", "rationale"]}}},
    {"type": "function", "function": {"name": "retract_alert", "description": "Retract an earlier alert whose support has been undermined.",
                                      "parameters": {"type": "object", "properties": {"district": {"type": "string"}, "syndrome": {"type": "string", "enum": SYNDROMES},
                                                                                      "evidence": {"type": "array", "items": {"type": "string"}}, "rationale": {"type": "string"}},
                                                     "required": ["district", "syndrome", "rationale"]}}},
    {"type": "function", "function": {"name": "end_day", "description": "Finish today's investigation. Write notes you want to remember tomorrow.",
                                      "parameters": {"type": "object", "properties": {"notes": {"type": "string"}}, "required": ["notes"]}}},
]

# Extra tools for the claim ledger agent only. They read or write the agent's own ClaimLedger, never the environment,
# so they cost no environment budget.
LEDGER_TOOLS = [
    {"type": "function", "function": {"name": "ledger_record", "description": "Record one claim from a document in the claim ledger.",
                                      "parameters": {"type": "object", "properties": {
                                          "doc_id": {"type": "string"}, "district": {"type": "string"}, "syndrome": {"type": "string", "enum": SYNDROMES},
                                          "setting": {"type": "string"},
                                          "claim_type": {"type": "string", "enum": ["resident_firsthand", "setting_notice", "clinician", "health_office", "secondhand_report"]},
                                          "stance": {"type": "string", "enum": ["supports", "denies", "corrects", "hearsay"]},
                                          "origin": {"type": "string", "description": "who originally observed/stated it (witness name, institution) as best you can tell"},
                                          "primary": {"type": "boolean", "description": "true if this document IS the original source (the notice itself, the bulletin itself, the first-hand post)"},
                                          "summary": {"type": "string"}},
                                                     "required": ["doc_id", "district", "syndrome", "claim_type", "stance", "origin", "primary"]}}},
    {"type": "function", "function": {"name": "ledger_link", "description": "Declare that two recorded documents share the same origin (copy, citation, same witness/quote).",
                                      "parameters": {"type": "object", "properties": {"doc_a": {"type": "string"}, "doc_b": {"type": "string"}, "reason": {"type": "string"}},
                                                     "required": ["doc_a", "doc_b", "reason"]}}},
    {"type": "function", "function": {"name": "ledger_view", "description": "Show hypotheses with origin clusters, independent supporting origins, denials and corrections.",
                                      "parameters": {"type": "object", "properties": {}}}},
]

# System prompt shared by both agents; the investigation policy is appended after it (see system_prompt). {max_steps}
# is filled with max_steps_per_day. The prompt calls it a limit on tool calls, but step() counts model turns, and one
# turn can request several tool calls.
SYSTEM_BASE = """You are a public-health surveillance analyst monitoring three districts of {region} for local disease outbreaks.
Each day you receive the feed of newly published public documents (news, community forum posts, aggregator reprints, health-office bulletins, national news). Many more documents (e.g. school or care-home notice boards, older forum posts) are only reachable through search.

Goal: alert human reviewers early about TRUE local outbreaks (a district + syndrome), while avoiding false alarms. False alerts waste scarce analyst time; repeated or retracted alerts still count against you.
Syndromes: gastrointestinal, respiratory, rash_fever.

Tools only reveal documents published up to today. You have at most {max_steps} tool calls per day. When you are done for the day, call end_day.

Monitored districts and named places (public directory):
{directory}
"""

# Default policy of the ReAct agent.
POLICY_STANDARD = """Work efficiently: open documents that look relevant, search when useful, and alert when you judge the evidence sufficient. Record what matters in end_day notes; you will see them tomorrow."""

# Handwritten policy of the claim ledger agent. It is also the seed text that GEPA rewrites (scripts/run_gepa.py); the
# GEPA agent is the same agent with the optimized text passed as `policy`.
POLICY_PROVENANCE = """Investigation policy (provenance-aware):
1. Record every relevant claim in the claim ledger (ledger_record), including denials and corrections. Mark primary=true only if the document is the original source.
2. Count independent ORIGINS, not documents. Reprints, aggregator copies, "according to X" stories, forum replies saying "I heard", and stories quoting the same witness or quotation all share one origin: link them with ledger_link (follow_citations helps).
3. If a story attributes a claim to an institution (a school/care-home notice, a clinic, the health office), search for that primary document and record it.
4. If all support traces to a single origin, actively search for independent corroboration: the setting's own notice board, other residents, clinics, the district health office.
5. Before alerting on news-sourced claims, check for corrections and denials (e.g. search "correction <setting>" and the setting's notices). Corrections invalidate every copy of the corrected story.
6. Alert when at least two independent origins support the hypothesis, or one primary setting/health-office source does, and nothing credible denies it. Retract when supporting claims are corrected or credibly denied.
Use ledger_view before deciding."""


def _directory_text(directory: dict) -> str:
    """Format the public directory (districts, sources, named places) for the system prompt."""
    lines = []
    for d in directory["districts"]:
        places = "; ".join(f"{t}: {', '.join(ps)}" for t, ps in d["places"].items())
        lines.append(f"- {d['id']} = {d['name']} (paper: {d['paper']}; forum: {d['forum']}; {d['health_office']}; clinic: {d['clinic']}). Places: {places}")
    return "\n".join(lines)


def _card_text(c: dict) -> str:
    """Format a document card as one line: id, day, source type and name, title, and snippet."""
    # The environment's snippet is 180 characters; it is cut to 150 here to keep feeds and search results short.
    return f"[{c['doc_id']}] day {c['pub_day']} | {c['source_type']} | {c['source_name']} | {c['title']} :: {c['snippet'][:150]}"


class ClaimLedger:
    """Structured memory for the LLM provenance agent. Clustering is computed, not generated."""

    def __init__(self):
        """Start an empty ledger of claim records and declared same-origin links."""
        self.records: list[dict] = []
        self.links: list[tuple[str, str, str]] = []

    def record(self, r: dict) -> str:
        """Add one claim record (document, hypothesis, claim type, stance, origin, primary flag) and return a
        confirmation."""
        # Keep only the schema's fields; any the model left out are stored as None. Values are not validated.
        r = {k: r.get(k) for k in ("doc_id", "district", "syndrome", "setting", "claim_type", "stance", "origin", "primary", "summary")}
        self.records.append(r)
        return f"recorded {r['doc_id']} ({r['claim_type']}, {r['stance']})"

    def link(self, a: str, b: str, reason: str) -> str:
        """Declare that two documents share an origin and return a confirmation."""
        self.links.append((a, b, reason))
        return f"linked {a} ~ {b}"

    def view(self) -> dict:
        """Compute origin clusters per hypothesis (declared links plus identical stated origins) and count independent
        supporting origins, primary institutional support, denials, and corrections.

        Returns {"<district>|<syndrome>": {"independent_supporting_origins", "primary_support", "denial_clusters",
        "correction_clusters", "clusters"}}. Recomputed from scratch on every call."""
        # Union-find over document ids: documents in one set are treated as sharing one origin.
        parent: dict[str, str] = {}

        def find(x):
            """Union-find lookup with path halving."""
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            """Merge the clusters that contain two documents."""
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # Every recorded document starts as its own cluster.
        for r in self.records:
            find(r["doc_id"])
        # Merge documents the agent declared to share an origin (ledger_link).
        for a, b, _ in self.links:
            union(a, b)
        # Also merge records for the same hypothesis whose stated origin matches after trimming and lowercasing.
        by_origin = defaultdict(list)
        for r in self.records:
            if r.get("origin"):
                by_origin[(r["district"], r["syndrome"], str(r["origin"]).strip().lower())].append(r["doc_id"])
        for docs in by_origin.values():
            for d in docs[1:]:
                union(docs[0], d)
        # Group records by hypothesis, then by cluster root. Clusters are sets of documents, so a link (or a document
        # recorded under two hypotheses) joins the documents under every hypothesis they appear in.
        hyps = defaultdict(lambda: defaultdict(list))
        for r in self.records:
            hyps[(r["district"], r["syndrome"])][find(r["doc_id"])].append(r)
        out = {}
        for (d, s), clusters in hyps.items():
            cl = []
            for root, recs in clusters.items():
                stances = {x["stance"] for x in recs}
                cl.append({"docs": sorted({x["doc_id"] for x in recs}), "types": sorted({x["claim_type"] for x in recs}),
                           "stances": sorted(stances), "primary": any(x.get("primary") for x in recs),
                           "origin": recs[0].get("origin"), "settings": sorted({x.get("setting") or "" for x in recs} - {""})})
            # A cluster supports the hypothesis if any of its records supports it and none corrects it. Hearsay alone
            # does not count, and a cluster with both "supports" and "denies" still counts as support.
            support = [c for c in cl if "supports" in c["stances"] and "corrects" not in c["stances"]]
            # primary_support: supporting clusters with a record marked primary and an institutional claim type
            # (setting notice, health office, or clinician). The two may come from different records in the cluster.
            out[f"{d}|{s}"] = {"independent_supporting_origins": len(support),
                               "primary_support": sum(1 for c in support if c["primary"] and set(c["types"]) & {"setting_notice", "health_office", "clinician"}),
                               "denial_clusters": sum(1 for c in cl if "denies" in c["stances"]),
                               "correction_clusters": sum(1 for c in cl if "corrects" in c["stances"]),
                               "clusters": cl}
        return out

    def summary_text(self) -> str:
        """Render the computed ledger view as compact text for the agent's daily context."""
        v = self.view()
        if not v:
            return "(ledger empty)"
        lines = []
        # One line of counts per hypothesis, then up to 6 clusters (with up to 5 doc ids each) to bound prompt length.
        for k, h in v.items():
            lines.append(f"{k}: {h['independent_supporting_origins']} independent supporting origin(s), {h['primary_support']} primary institutional, "
                         f"{h['denial_clusters']} denial cluster(s), {h['correction_clusters']} correction cluster(s)")
            for c in h["clusters"][:6]:
                lines.append(f"   origin={c['origin']} types={c['types']} stances={c['stances']} docs={c['docs'][:5]}")
        return "\n".join(lines)


class LLMReActAgent(Agent):
    """ReAct-style tool agent: the LLM calls the environment's tools by function calling and keeps free-text notes
    between days."""

    name = "llm_react"
    use_ledger = False

    def __init__(self, client, max_steps_per_day: int = 12, threshold: float = 0.5, policy: str | None = None,
                 name: str | None = None):
        """Bind the LLM client and the per-day step cap (model turns that may use lookup tools; see `step`); the
        threshold is unused because the LLM decides when to alert. `policy` replaces the variant's investigation policy
        (the text GEPA optimizes); `name` relabels the agent in results."""
        super().__init__(threshold)
        self.client = client
        self.max_steps = max_steps_per_day
        self.policy = policy
        if name:
            self.name = name

    def reset(self):
        """Initialise notes, active alerts, the claim ledger, and per-day logs for a new episode."""
        self.notes = "(none yet)"
        # (district, syndrome) -> {"status": "alerted" | "retracted", "day", "setting", "rationale"}
        self.alerts: dict[tuple, dict] = {}
        # The ReAct agent also gets a ledger, but it is never offered the ledger tools, so it stays empty.
        self.ledger = ClaimLedger()
        self.day_logs: list[dict] = []

    # the LLM agent issues actions itself; decide() only snapshots
    def decide(self, env):
        """Record a snapshot only; LLM agents submit their own alerts during `step`."""
        self.snapshots.append({"day": env.day, "alerts": [dict(district=k[0], syndrome=k[1], **v) for k, v in self.alerts.items()],
                               "notes": self.notes, "ledger": self.ledger.view() if self.use_ledger else None})

    def scores(self):
        """Return an empty dict: LLM agents have no numeric hypothesis scores."""
        return {}

    def tools(self):
        """Return the function-calling tool schemas (base tools, plus ledger tools for the provenance variant)."""
        return BASE_TOOLS + (LEDGER_TOOLS if self.use_ledger else [])

    def system_prompt(self, env):
        """Build the system prompt: task, budget, public directory, and this variant's investigation policy."""
        s = SYSTEM_BASE.format(region=env.directory["region"], max_steps=self.max_steps, directory=_directory_text(env.directory))
        return s + "\n" + (self.policy or (POLICY_PROVENANCE if self.use_ledger else POLICY_STANDARD))

    def day_message(self, env, feed):
        """Build the day's user message: day number, active alerts, memory (notes or ledger summary), and today's feed."""
        active = [f"{k[0]}|{k[1]} (setting={v.get('setting')}, day {v['day']})" for k, v in self.alerts.items() if v["status"] == "alerted"]
        # Cross-day memory: the claim ledger agent is shown its ledger summary in place of its end_day notes (it still
        # writes notes, but they are only kept in snapshots); the ReAct agent is shown its notes.
        mem = f"Claim ledger:\n{self.ledger.summary_text()}" if self.use_ledger else f"Your notes from previous days:\n{self.notes}"
        feed_txt = "\n".join(_card_text(c) for c in feed) or "(no new feed items)"
        return (f"Today is day {env.day} of {env.n_days - 1}.\nActive alerts: {', '.join(active) or 'none'}\n{mem}\n\n"
                f"Today's feed ({len(feed)} items):\n{feed_txt}")

    def step(self, env: OutbreakEnv, feed: list[dict]):
        """Run one day's tool-use loop: call the LLM, execute requested tools, return results, and stop at end_day or
        the step cap; log steps and usage.

        A step is one model turn, which may request several tool calls. Turns 0 to max_steps - 1 may use any tool;
        two more turns are allowed in which lookup tools are refused but alerts, retractions, ledger writes, and
        end_day still run. The day also ends when the model replies without any tool call."""
        # Fresh context every day: memory carries over only through day_message (notes or ledger, active alerts).
        messages = [{"role": "system", "content": self.system_prompt(env)}, {"role": "user", "content": self.day_message(env, feed)}]
        log = {"day": env.day, "steps": []}
        for step in range(self.max_steps + 2):
            # The tag only labels the request; it is not part of the cache key.
            resp = self.client.chat(messages, tools=self.tools(), tag=f"{env.episode.episode_id}:d{env.day}:s{step}")
            msg = resp["message"]
            calls = msg.get("tool_calls") or []
            # Echo the assistant turn (with its tool calls) back into the conversation, so each tool result that
            # follows can refer to its call id, as the chat-completions format requires.
            messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
            if msg.get("content"):
                log["steps"].append({"thought": msg["content"][:600]})
            # A reply with no tool calls (plain text, or an empty reply) ends the day without end_day.
            if not calls:
                break
            ended = False
            # Execute every requested call in order and append one "tool" message per call.
            for tc in calls:
                fn = tc.get("function", {})
                name = fn.get("name")
                # Malformed JSON arguments are replaced by {}, so the tool still runs with default (empty) arguments.
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                # In the two extra turns, lookup tools (search, open_document, source_history, follow_citations,
                # ledger_view) are refused; decisions, ledger writes, and end_day still run.
                if step >= self.max_steps and name not in ("end_day", "submit_alert", "retract_alert", "ledger_record", "ledger_link"):
                    result = "Tool budget for today is exhausted. Call end_day."
                else:
                    result = self.execute(env, name, args)
                # The day log keeps the first 400 characters of each result; the model sees up to 3000.
                log["steps"].append({"tool": name, "args": args, "result": result[:400]})
                messages.append({"role": "tool", "tool_call_id": tc.get("id", name), "content": result[:3000]})
                if name == "end_day":
                    ended = True
            # end_day stops the loop after the rest of that turn's calls have run.
            if ended:
                break
        self.day_logs.append(log)
        # Copy the client's running totals into the environment's usage counters (overwriting, not adding). These are
        # per-episode values only when the client is new for this episode, as in scripts/run_llm.py and run_gepa.py.
        env.usage["prompt_tokens"] = self.client.usage.get("prompt_tokens", 0)
        env.usage["completion_tokens"] = self.client.usage.get("completion_tokens", 0)
        env.usage["cost_usd"] = self.client.usage.get("cost_usd", 0.0)

    def execute(self, env: OutbreakEnv, name: str, a: dict) -> str:
        """Execute one tool call against the environment or the ledger and return the result as text (budget errors
        become a message)."""
        # Arguments are read with .get, so a missing argument becomes an empty string or None rather than an error. The
        # environment charges each lookup call (and each opened document) to today's budget.
        try:
            if name == "search":
                res = env.search(str(a.get("query", "")), top_k=6)
                return "\n".join(_card_text(r) for r in res) or "(no results)"
            if name == "open_document":
                d = env.open_document(str(a.get("doc_id", "")))
                if d is None:
                    return "Document not available (unknown id or not yet published)."
                cites = f" | cites: {', '.join(d['citations'])}" if d["citations"] else ""
                return f"[{d['doc_id']}] day {d['pub_day']} | {d['source_type']} | {d['source_name']} (source_id={d['source_id']}){cites}\n{d['title']}\n{d['body']}"
            if name == "source_history":
                h = env.source_history(str(a.get("source_id", "")))
                return (f"{h['source_id']} type={h['source_type']} published={h['n_published']} corrections={h['n_corrections']}\n"
                        + "\n".join(_card_text(r) for r in h["recent"][-8:]))
            if name == "follow_citations":
                fc = env.follow_citations(str(a.get("doc_id", "")))
                return ("cites:\n" + ("\n".join(_card_text(r) for r in fc["cites"]) or "(none)")
                        + "\ncited by:\n" + ("\n".join(_card_text(r) for r in fc["cited_by"]) or "(none)"))
            if name == "submit_alert":
                key = (a.get("district"), a.get("syndrome"))
                # Refuse a duplicate while an alert for this hypothesis is active (it would count as another alert);
                # re-alerting after a retraction is allowed.
                if self.alerts.get(key, {}).get("status") == "alerted":
                    return "An alert for this district and syndrome is already active."
                # env.submit validates district and syndrome and drops evidence ids not yet published; it is not
                # charged to the budget. An invalid alert is recorded but ignored by the scorer.
                r = env.submit({"type": "alert", "district": a.get("district"), "syndrome": a.get("syndrome"), "setting": a.get("setting"),
                                "confidence": a.get("confidence"), "evidence": a.get("evidence", []), "rationale": a.get("rationale", "")})
                if r["ok"]:
                    self.alerts[key] = {"status": "alerted", "day": env.day, "setting": a.get("setting"), "rationale": a.get("rationale", "")}
                return "alert submitted" if r["ok"] else f"invalid alert: {r['problems']}"
            if name == "retract_alert":
                key = (a.get("district"), a.get("syndrome"))
                # A retraction does not erase a false alert in scoring; it marks the hypothesis as no longer active.
                r = env.submit({"type": "retract", "district": a.get("district"), "syndrome": a.get("syndrome"),
                                "evidence": a.get("evidence", []), "rationale": a.get("rationale", "")})
                if key in self.alerts:
                    self.alerts[key]["status"] = "retracted"
                return "retraction submitted" if r["ok"] else f"invalid retraction: {r['problems']}"
            if name == "end_day":
                # Keep at most 2500 characters; empty notes leave yesterday's notes in place.
                self.notes = str(a.get("notes", ""))[:2500] or self.notes
                return "day ended"
            # Ledger tools work only for the claim ledger agent; for the ReAct agent they reach "unknown tool".
            if name == "ledger_record" and self.use_ledger:
                return self.ledger.record(a)
            if name == "ledger_link" and self.use_ledger:
                return self.ledger.link(str(a.get("doc_a")), str(a.get("doc_b")), str(a.get("reason", "")))
            if name == "ledger_view" and self.use_ledger:
                return self.ledger.summary_text()
            return f"unknown tool {name}"
        except BudgetExceeded:
            # Over the environment's daily limit (40 tool calls, 25 opened documents by default): the call is refused
            # and the model is told, but the day's loop goes on.
            return "Environment tool budget for today is exhausted. Call end_day."


class LLMProvenanceAgent(LLMReActAgent):
    """Claim ledger agent: the ReAct agent plus ledger tools and an investigation policy (hand-written by default, or the
    GEPA-optimized text passed as `policy`)."""

    name = "llm_provenance"
    use_ledger = True
