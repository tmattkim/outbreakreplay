"""Optimize the LLM ledger agent's investigation policy with GEPA (outbreakreplay/gepa.py).

  .venv/bin/python scripts/run_gepa.py --budget 15 --iters 10        # the reported run: ~1 h, $6.40 (--budget caps it)
  .venv/bin/python scripts/run_gepa.py --dry-run                     # print the reflection prompt for the seed only

What is optimized: the policy text appended to the ledger agent's system prompt (POLICY_PROVENANCE is the seed).
The backbone model, tools, budgets, and the rest of the prompt stay fixed, so any change in behavior comes from the
policy. Feedback episodes are the dev split; the Pareto (selection) set is the val split. Test episodes are never
used. Per-episode score: outbreaks detected on time minus 0.5 per false alert, so an alert is worth raising when it is
at least 1/3 likely to be real.

Outputs (results/gepa/): log.json (every candidate, minibatch, score, and reflection), best_policy.txt, and
candidate_<k>.txt for every candidate in the pool (candidate_0.txt is the seed; the others were accepted children).

Needs an OpenRouter key except with --dry-run. --out writes elsewhere. --seed seeds GEPA's own random choices (minibatch
order and parent sampling); the agent's model requests use the client's default request seed, so a (policy, episode)
pair that was already run is served from .llm_cache/. --budget stops the search before an iteration that would exceed
it, estimated from the most expensive iteration so far.
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.agents.llm_agent import BASE_TOOLS, LEDGER_TOOLS, POLICY_PROVENANCE, SYSTEM_BASE, LLMProvenanceAgent  # noqa: E402
from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.feedback import trajectory_feedback  # noqa: E402
from outbreakreplay.gepa import optimize  # noqa: E402
from outbreakreplay.llm import LLMClient  # noqa: E402
from outbreakreplay.runner import run_agent  # noqa: E402

FA_PENALTY = 0.5  # points lost per false alert; 1 point per outbreak detected on time

# The reflection prompt is the GEPA paper's instruction-proposal prompt with the fixed context (system prompt and
# tools) and the task constraints added. build_prompt in main() fills the placeholders.
REFLECTION_PROMPT = """I provided an assistant with the following instructions to perform a task for me:
```
{policy}
```

These instructions are appended to a fixed system prompt that you cannot change:
```
{fixed}
```
Tools available to the assistant (fixed): {tools}.

The following are examples of different task inputs provided to the assistant along with the assistant's response for each of them, and some feedback on how the assistant's response could be better:
```
{examples}
```

Your task is to write a new instruction for the assistant.
Read the inputs carefully and identify the input format and infer detailed task description about the task I wish to solve with the assistant.
Read all the assistant responses and the corresponding feedback. Identify all niche and domain specific factual information about the task and include it in the instruction, as a lot of it may not be available to the assistant in the future. The assistant may have utilized a generalizable strategy to solve the task, if so, include that in the instruction as well.

Constraints:
- The new instruction replaces only the investigation policy shown first. The task, tools, and budgets stay the same.
- Every episode uses new fictional districts, places, people, and documents. Do not mention specific document ids, names, places, or districts from these examples.
- Scoring: each true outbreak alerted (right district and syndrome) within 3 days of its first accurate public report earns 1 point; each false alert costs {penalty} points, and retracting it does not refund the cost. Alerts are judged at the district and syndrome level.
- Keep it under 450 words.

Provide the new instructions within ``` blocks."""


def episode_score(row: dict) -> float:
    """Timely detections minus FA_PENALTY per false alert."""
    # Raising an alert that is real with probability p changes the expected score by p - 0.5 (1 - p), which is
    # positive when p > 1/3.
    hits = sum(1 for e in row["events"] if e["has_signal"] and e["timely"])
    return hits - FA_PENALTY * row["n_false_alerts"]


def trace_summary(ep, row: dict) -> str:
    """Compact, public-only account of what the agent did: tool use, alerts and retractions with confidence, rationale,
    and the cited documents' titles, plus the final ledger."""
    # Only public document fields (source type, day, title, start of the body) and the agent's own outputs appear here;
    # anything derived from hidden truth is in the separate feedback text.
    docs = {d.doc_id: d for d in ep.docs}
    # Count tool calls by name from the agent's per-day logs (steps without a "tool" key are the model's messages).
    tools = {}
    for day in row.get("day_logs", []):
        for st in day["steps"]:
            if "tool" in st:
                tools[st["tool"]] = tools.get(st["tool"], 0) + 1
    lines = [f"Tool calls over 14 days: {dict(sorted(tools.items()))}"]
    for a in row["actions"]:
        if a["type"] not in ("alert", "retract"):
            continue
        # Up to five cited documents per action, each body cut to 110 characters.
        ev = []
        for did in (a.get("evidence") or [])[:5]:
            d = docs.get(did)
            if d:
                ev.append(f"{did} [{d.source_type}, day {d.pub_day}] {d.title} :: {d.body[:110]}")
        lines.append(f"Day {a['day']} {a['type'].upper()} {a.get('district')}/{a.get('syndrome')}"
                     f"{' confidence=' + str(a.get('confidence')) if a['type'] == 'alert' else ''}: "
                     f"{(a.get('rationale') or '')[:300]}")
        lines += [f"    evidence {e}" for e in ev]
    if not any(a["type"] == "alert" for a in row["actions"]):
        lines.append("No alerts raised.")
    # The ledger agent's last snapshot holds its claim ledger; summarize each hypothesis by four counts.
    snaps = row.get("snapshots") or []
    if snaps and snaps[-1].get("ledger"):
        keys = ("independent_supporting_origins", "primary_support", "denial_clusters", "correction_clusters")
        lines.append("Final ledger view: " + json.dumps({k: {kk: v[kk] for kk in keys} for k, v in snaps[-1]["ledger"].items()}))
    return "\n".join(lines)


def main():
    """Parse arguments, set up the evaluation and reflection functions, run GEPA, and save the best policy."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/v1.0"))
    ap.add_argument("--budget", type=float, default=15.0, help="stop before spending more than this (USD, agent + reflection)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--minibatch", type=int, default=3)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--model", default=None, help="agent backbone (default: OPENROUTER_MODEL or claude-haiku-5.5)")
    ap.add_argument("--reflection-model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--out", default=str(ROOT / "results/gepa"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # Feedback set: the dev split (40 episodes in data/v1.0). Pareto (selection) set: the val split (20 episodes). The
    # test split is never loaded.
    dev = load_benchmark(a.data, "dev")
    val = load_benchmark(a.data, "val")
    # Spending is tracked across worker threads; optimize() reads it through spent() for the budget check.
    lock = threading.Lock()
    cost = {"agent": 0.0, "reflection": 0.0}

    def run_one(policy: str, ep) -> dict:
        """Run the ledger agent with this policy on one episode and return its score, metrics, and feedback."""
        # One client per episode, so client.usage is this episode's cost (only requests not already cached are paid).
        client = LLMClient(model=a.model)
        row = run_agent(lambda: LLMProvenanceAgent(client, policy=policy), ep, keep_trace=True)
        with lock:
            cost["agent"] += client.usage.get("cost_usd", 0.0)
        # "feedback" is written from hidden truth (outbreakreplay/feedback.py); "trace" is the public summary above.
        # Both are what the reflection model reads for minibatch runs.
        return {"episode_id": ep.episode_id, "score": episode_score(row), "n_false_alerts": row["n_false_alerts"],
                "events": [{k: e[k] for k in ("has_signal", "timely", "detected")} for e in row["events"]],
                "cost_usd": client.usage.get("cost_usd", 0.0),
                "feedback": trajectory_feedback(ep, row["actions"], row["usage"], row),
                "trace": trace_summary(ep, row)}

    def evaluate(policy: str, eps: list, phase: str) -> list[dict]:
        """Run the policy on episodes in parallel (results in input order)."""
        with ThreadPoolExecutor(max_workers=min(a.workers, len(eps))) as ex:
            res = list(ex.map(lambda ep: run_one(policy, ep), eps))
        s = sum(r["score"] for r in res)
        print(f"  [{phase}] {len(eps)} episodes, score {s:+.2f}, FA {sum(r['n_false_alerts'] for r in res)}, "
              f"spent ${cost['agent'] + cost['reflection']:.2f}", flush=True)
        return res

    def build_prompt(policy: str, results: list[dict]) -> str:
        """Fill the reflection prompt with the policy, the fixed context, and each minibatch episode's trace and feedback."""
        ex = []
        for i, r in enumerate(results, 1):
            ex.append(f"### Example {i}: episode score {r['score']:+.1f}\nAssistant's actions:\n{r['trace']}\n\nFeedback:\n{r['feedback']}")
        # Show the fixed system prompt with generic stand-ins for its per-episode placeholders (the district directory
        # and the region) and the agent's default step limit (12 model steps per day).
        fixed = SYSTEM_BASE.replace("{directory}", "(list of the three districts with their newspaper, forum, health office, clinic, and named schools, care homes, venues, and workplaces)")
        fixed = fixed.replace("{region}", "<region>").replace("{max_steps}", "12")
        tools = ", ".join(t["function"]["name"] for t in BASE_TOOLS + LEDGER_TOOLS)
        return REFLECTION_PROMPT.format(policy=policy, fixed=fixed, tools=tools, examples="\n\n".join(ex), penalty=FA_PENALTY)

    def reflect(policy: str, results: list[dict]) -> str:
        """Ask the reflection model for a revised policy and extract the text between ``` fences."""
        # A separate reflection model (--reflection-model, anthropic/claude-opus-5.5 by default) with a 4000-token
        # reasoning budget.
        client = LLMClient(model=a.reflection_model, temperature=1.0, max_tokens=12000, reasoning_tokens=4000)
        resp = client.chat([{"role": "user", "content": build_prompt(policy, results)}], tag="gepa-reflect")
        with lock:
            cost["reflection"] += client.usage.get("cost_usd", 0.0)
        text = resp["message"].get("content") or ""
        # The new policy is the longest ``` fenced block (an optional language tag after the opening fence is dropped);
        # with no fence, the whole reply; with an empty reply, the parent policy unchanged.
        blocks = re.findall(r"```(?:[a-zA-Z]*\n)?(.*?)```", text, flags=re.S)
        new = max(blocks, key=len).strip() if blocks else text.strip()
        return new or policy

    # --dry-run: print the reflection prompt for the seed policy with placeholder trace and feedback, then stop
    # (no model calls).
    if a.dry_run:
        fake = [{"score": 0.0, "trace": "(trace)", "feedback": "(feedback)"}]
        print(build_prompt(POLICY_PROVENANCE, fake))
        return

    # The seed is the handwritten ledger policy. optimize() also rewrites log.json after every iteration, so a run
    # stopped early keeps its log.
    log = optimize(POLICY_PROVENANCE, evaluate, reflect, dev, val,
                   spent=lambda: cost["agent"] + cost["reflection"], budget_usd=a.budget, max_iters=a.iters,
                   minibatch_size=a.minibatch, seed=a.seed, log_path=out / "log.json")
    log["cost_breakdown"] = cost
    (out / "log.json").write_text(json.dumps(log, indent=1, default=str))
    for c in log["candidates"]:
        (out / f"candidate_{c['cid']}.txt").write_text(c["text"])
    # The best candidate is the one with the highest mean score on the val episodes (ties to the earlier candidate).
    best = next(c for c in log["candidates"] if c["cid"] == log["best"])
    (out / "best_policy.txt").write_text(best["text"])
    print(f"best candidate {best['cid']} (pareto mean {best['mean']:.3f}; seed {log['candidates'][0]['mean']:.3f}); "
          f"spent ${cost['agent'] + cost['reflection']:.2f}")


if __name__ == "__main__":
    main()
