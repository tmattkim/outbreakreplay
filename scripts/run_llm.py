"""Run LLM agents (OpenRouter) on a split, in parallel, saving metrics and full traces.

  .venv/bin/python scripts/run_llm.py --split test --workers 10                        # all four LLM systems
  .venv/bin/python scripts/run_llm.py --split val --limit 10 --agents provenance
  .venv/bin/python scripts/run_llm.py --data data/v1.0-heldout-llm --tag heldout_llm   # the rewrite set
Agents: react (ReAct tool agent), provenance (claim-ledger agent, hand-written policy), gepa (claim-ledger agent with
the GEPA-optimized policy in results/gepa/best_policy.txt, or --policy FILE), fixed (LLM fixed workflow).
Requests are cached in .llm_cache/, so re-running is free.

Needs an OpenRouter key. Writes to results/llm_<tag>/ (results/llm/ without --tag):
  traces/<agent name>__<episode id>.json   the full run: score row, actions, tool trace, snapshots, the model's day
                                           logs, and token and cost usage
  summary_<split>.json                     per agent: metrics (stored under "test" whatever the split), cluster
                                           bootstrap CIs over worlds, false alerts by decoy type, and per-episode rows
--limit N runs only the first N episodes of the split in index order. An episode whose run raises an error is reported
and left out of the summary.
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outbreakreplay.agents.llm_agent import LLMProvenanceAgent, LLMReActAgent
from outbreakreplay.agents.llm_fixed import LLMFixedWorkflowAgent
from outbreakreplay.episode import load_benchmark
from outbreakreplay.llm import LLMClient
from outbreakreplay.runner import run_agent
from outbreakreplay.scoring import aggregate, bootstrap_ci


ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data/v1.0"))
ap.add_argument("--split", default="test")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--agents", default="react,provenance,gepa,fixed")
ap.add_argument("--policy", default=str(ROOT / "results/gepa/best_policy.txt"), help="policy file for the gepa agent")
ap.add_argument("--model", default=None)
ap.add_argument("--tag", default="")
ap.add_argument("--seed", type=int, default=0, help="request seed; OpenRouter does not forward it to the Claude models, but a new seed changes the cache key and so gives an independent repeat run (0 replays the saved runs)")
ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature sent with each request; OpenRouter does not forward it to the Claude models, so it only changes the cache key (the reported runs use 0)")
a = ap.parse_args()

# CLI key -> (agent name used in trace file names and summary keys, constructor taking an LLM client).
AGENTS = {"react": (LLMReActAgent.name, lambda c: LLMReActAgent(c)),
          "provenance": (LLMProvenanceAgent.name, lambda c: LLMProvenanceAgent(c)),
          "gepa": ("llm_provenance_gepa", lambda c: LLMProvenanceAgent(c, policy=Path(a.policy).read_text(), name="llm_provenance_gepa")),
          "fixed": (LLMFixedWorkflowAgent.name, lambda c: LLMFixedWorkflowAgent(c))}

eps = load_benchmark(a.data, a.split)
if a.limit:
    eps = eps[: a.limit]
out_dir = ROOT / "results" / f"llm{('_' + a.tag) if a.tag else ''}"
(out_dir / "traces").mkdir(parents=True, exist_ok=True)
summary_path = out_dir / f"summary_{a.split}.json"

for key in a.agents.split(","):
    agent_name, make = AGENTS[key]
    t0 = time.time()
    rows = []

    def job(ep):
        """Run one LLM agent on one episode with its own client, save the full trace, and return the score row."""
        # A client per episode keeps each episode's token and cost counts separate (only uncached requests cost money).
        client = LLMClient(model=a.model, seed=a.seed, temperature=a.temperature)
        row = run_agent(lambda: make(client), ep, keep_trace=True)
        row["llm_usage"] = dict(client.usage)
        row["model"] = client.model
        (out_dir / "traces" / f"{agent_name}__{ep.episode_id}.json").write_text(json.dumps(row, default=str))
        return row

    # Episodes run in parallel threads, so rows (and the summary's per-episode list) are in completion order. Recall
    # and false alert rate are ratios of summed counts, so they do not depend on that order.
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, ep): ep for ep in eps}
        for f in as_completed(futs):
            ep = futs[f]
            try:
                r = f.result()
            except Exception as e:  # keep going; report failures
                print(f"  FAILED {agent_name} {ep.episode_id}: {e}", flush=True)
                continue
            rows.append(r)
            cost = sum(x["llm_usage"].get("cost_usd", 0) for x in rows)
            print(f"  {agent_name} {len(rows)}/{len(eps)} {ep.episode_id} alerts={r['n_alerts']} FA={r['n_false_alerts']} "
                  f"timely={[e['timely'] for e in r['events']]} cum_cost=${cost:.2f} ({time.time() - t0:.0f}s)", flush=True)
    agg = aggregate(rows)
    # Cost, call, and token totals from the clients' usage counters (cached replays count zero).
    agg["llm_cost_usd"] = sum(x["llm_usage"].get("cost_usd", 0) for x in rows)
    agg["llm_calls"] = sum(x["llm_usage"].get("calls", 0) for x in rows)
    agg["prompt_tokens"] = sum(x["llm_usage"].get("prompt_tokens", 0) for x in rows)
    agg["completion_tokens"] = sum(x["llm_usage"].get("completion_tokens", 0) for x in rows)
    # Actions the environment rejected (unknown district, syndrome, or type); the scorer ignores them.
    agg["invalid_actions"] = sum(1 for x in rows for act in x["actions"] if not act.get("valid", True))
    # False alerts in decoy worlds, by decoy type (rumor, misdated, seasonal, distant).
    by_family = {}
    for r in rows:
        if r["label"] == "negative":
            by_family.setdefault(r["family_type"], 0)
            by_family[r["family_type"]] += r["n_false_alerts"]
    # re-read just before writing so that runs of other agents into the same folder are not overwritten
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    # This agent's entry replaces any earlier one; "model" is read from the first finished row.
    summary[agent_name] = {"split": a.split, "seed": a.seed, "temperature": a.temperature, "n_episodes": len(rows), "model": rows[0]["model"] if rows else None, "test": agg,
                         "ci95": {m: bootstrap_ci(rows, m) for m in ("timely_recall", "fa_per_100dd")},
                         "negatives_by_family": by_family,
                         "per_episode": [{k: r[k] for k in ("episode_id", "family_type", "variant", "label", "events", "n_alerts", "n_false_alerts", "n_retractions")} for r in rows]}
    summary_path.write_text(json.dumps(summary, indent=1, default=float))
    print(f"{agent_name}: recall@3={agg['timely_recall']:.2f} FA/100dd={agg['fa_per_100dd']:.2f} cost=${agg['llm_cost_usd']:.2f} "
          f"time={time.time() - t0:.0f}s", flush=True)
