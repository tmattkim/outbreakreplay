"""Run one agent on one episode and print what it did, day by day, then how it scored against the hidden truth.

  .venv/bin/python scripts/run_agent.py --list                                  # episode ids by split
  .venv/bin/python scripts/run_agent.py --agent provenance --episode F17-loud     # scripted agent, < 1 s
  .venv/bin/python scripts/run_agent.py --agent pipeline --episode F17-loud --steps
  .venv/bin/python scripts/run_agent.py --agent llm-gepa --episode F04-loud_uncited --steps     # saved LLM run, free
  .venv/bin/python scripts/run_agent.py --agent llm-gepa --episode F04-loud_uncited --data data/v1.0-heldout-llm
  .venv/bin/python scripts/run_agent.py --agent llm-react --episode F00-quiet --live            # needs an API key

Scripted agents use the alert threshold that was selected on the validation split and frozen (results/main_results.json);
override it with --threshold. LLM agents replay the saved run by default (free; test splits of data/v1.0, data/v1.0-heldout,
data/v1.0-heldout-llm, and the data/robust/* sets); --live calls the model through OpenRouter instead (needs
OPENROUTER_API_KEY, about $0.01-0.10 per episode).

Prints to the terminal only; --json also saves the full run (the score row with actions, tool trace, and snapshots).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.agents import FixedWorkflowAgent, KeywordCountAgent, PipelineAgent, ProvenanceAgent  # noqa: E402
from outbreakreplay.display import SYN_SHORT, action_line, district_names, result_lines, truth_lines  # noqa: E402
from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.feedback import trajectory_feedback  # noqa: E402
from outbreakreplay.runner import run_agent  # noqa: E402

# CLI name -> (key in results/main_results.json, constructor taking a threshold)
SCRIPTED = {
    "keyword": ("keyword_count", lambda t: KeywordCountAgent(t)),
    "pipeline": ("pipeline", lambda t: PipelineAgent(t)),
    "fixed": ("fixed_workflow", lambda t: FixedWorkflowAgent(t)),
    "provenance": ("provenance", lambda t: ProvenanceAgent(t)),
    "provenance-no-adaptive": ("provenance(-adaptive)", lambda t: ProvenanceAgent(t, adaptive=False)),
    "provenance-no-provenance": ("provenance(-provenance)", lambda t: ProvenanceAgent(t, provenance=False)),
    "provenance-no-corrections": ("provenance(-corrections)", lambda t: ProvenanceAgent(t, corrections=False)),
}
LLM = {"llm-fixed": "llm_fixed", "llm-react": "llm_react", "llm-ledger": "llm_provenance",
       "llm-gepa": "llm_provenance_gepa"}  # CLI name -> agent.name used in saved traces


def saved_runs_dir(data: Path) -> Path | None:
    """Folder of saved LLM runs for a benchmark directory (results/llm for data/v1.0, results/llm_<tag> for the held-out
    set, the rewrite set, and data/robust/<setting>), or None for any other benchmark. Episode ids repeat across seeds,
    so another benchmark must never fall back to the v1.0 runs."""
    # The mapping goes by folder name; "" means the untagged folder results/llm.
    name = data.resolve().name
    tag = {"v1.0": "", "v1.0-heldout": "heldout", "v1.0-heldout-llm": "heldout_llm"}.get(name)
    if tag is None and data.resolve().parent.name == "robust":
        tag = f"rob_{name}"
    if tag is None:
        return None
    return ROOT / "results" / (f"llm_{tag}" if tag else "llm") / "traces"


CRAWLERS = {"keyword", "pipeline"}  # read every new document through the crawler instead of calling tools


def list_episodes(data: Path) -> None:
    """Print episode ids grouped by split (labels are hidden on purpose)."""
    index = json.loads((data / "index.json").read_text())
    width = max(len(r["episode_id"]) for r in index)
    per_row = 5 if width <= 22 else max(1, 110 // (width + 2))  # five variants per family row in the main benchmark
    for split in ("dev", "val", "test"):
        ids = [r["episode_id"] for r in index if r["split"] == split]
        if not ids:
            continue
        print(f"{split} ({len(ids)} episodes):")
        for i in range(0, len(ids), per_row):
            print("   " + "  ".join(f"{x:{width}}" for x in ids[i:i + per_row]))
    if index[0]["episode_id"].startswith("S"):  # robustness settings (scripts/run_robustness.py --export)
        print("\nEpisode id = S<world seed> + family (F00-F23) + setting: c<min>-<max> aggregator copies per report, "
              "cite<chance a secondhand report cites its source>,\nch<chance each reporting channel is used>, n<background noise multiplier>, "
              "and an optional _x<extra decoy storyline> (rumor or exposure).")
    else:
        print("\nEpisode id = family (F00-F23: one hidden world each) + reporting variant (quiet, loud, loud_uncited, sparse, noisy).")
    runs = saved_runs_dir(data)
    print(f"Saved LLM runs for this benchmark's test split: {runs.relative_to(ROOT) if runs else 'none (use --live)'}")


def run_llm(cli_name: str, ep, live: bool, data: Path) -> dict:
    """Return a score row for an LLM agent: the saved trace by default, or a live OpenRouter run with --live."""
    runs = saved_runs_dir(data)
    # Saved runs are named <agent name>__<episode id>.json and hold a run_agent score row with its trace.
    saved = runs / f"{LLM[cli_name]}__{ep.episode_id}.json" if runs else None
    if not live:
        if runs is None:
            sys.exit(f"No saved LLM runs for {data} (they exist for data/v1.0, data/v1.0-heldout, data/v1.0-heldout-llm, "
                     "and data/robust/*). Add --live to call the model.")
        if not saved.exists():
            sys.exit(f"No saved run for {cli_name} on {ep.episode_id} (saved runs cover the test split; see --list). "
                     "Pick a test episode, or add --live to call the model.")
        print(f"(replaying the saved run {saved.relative_to(ROOT)}; add --live to call the model instead)\n")
        return json.loads(saved.read_text())
    from outbreakreplay.agents.llm_agent import LLMProvenanceAgent, LLMReActAgent
    from outbreakreplay.agents.llm_fixed import LLMFixedWorkflowAgent
    from outbreakreplay.llm import LLMClient, have_key
    if not have_key():
        sys.exit("--live needs an OpenRouter key: copy .env.example to .env and fill in OPENROUTER_API_KEY.")
    client = LLMClient()
    policy = ROOT / "results/gepa/best_policy.txt"
    make = {"llm-fixed": lambda: LLMFixedWorkflowAgent(client), "llm-react": lambda: LLMReActAgent(client),
            "llm-ledger": lambda: LLMProvenanceAgent(client),
            "llm-gepa": lambda: LLMProvenanceAgent(client, policy=policy.read_text(), name="llm_provenance_gepa")}[cli_name]
    print(f"(calling {client.model} through OpenRouter; responses are cached in .llm_cache/)\n")
    return run_agent(make, ep, keep_trace=True)


def print_day(day: int, ep, row: dict, cli_name: str, threshold, steps: bool, last: dict) -> None:
    """Print one day: what was published, what the agent looked at, its leading hypothesis (when it changes), and its
    actions. `last` carries the previously printed hypothesis between days."""
    names = district_names(ep)
    docs = {d.doc_id: d for d in ep.docs}
    today = [d for d in ep.docs if d.pub_day == day]
    print(f"Day {day:>2} ({ep.world.date(day).isoformat()})  {len(today)} published, {sum(d.in_feed for d in today)} in the feed")

    # Tool calls made today, from the environment's trace (the daily feed and submitted actions are trace entries too).
    calls = [t for t in row.get("trace", []) if t["day"] == day and t["tool"] not in ("feed", "submit")]
    # The crawler (env.new_documents) leaves no trace entry, so crawling systems get a fixed line instead.
    if cli_name in CRAWLERS:
        print(f"         crawled all {len(today)} new documents")
    elif calls:
        counts = Counter(t["tool"] for t in calls)
        print("         tools: " + ", ".join(f"{k} x{v}" for k, v in counts.most_common()))

    if steps:
        logs = next((lg for lg in row.get("day_logs", []) if lg["day"] == day), None)
        if logs:  # LLM agents: the model's own messages and tool calls, in order
            for s in logs["steps"]:
                if "thought" in s:
                    print(f"           think  {s['thought'][:150].replace(chr(10), ' ')}")
                else:
                    args = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in s["args"].items())
                    print(f"           call   {s['tool']}({args})")
        else:
            for t in calls:
                a = t["args"]
                if t["tool"] == "search":
                    print(f"           search \"{a['query']}\" -> {len(t['result_ids'])} results")
                elif t["tool"] == "open_document":
                    d = docs.get(a["doc_id"])
                    what = f"{d.source_name}: {d.title[:60]}" if d and t["result_ids"] else "not available yet"
                    print(f"           open   {a['doc_id']}  {what}")
                elif t["tool"] == "follow_citations":
                    print(f"           cites  {a['doc_id']} -> {len(t['result_ids'])} linked documents")
                elif t["tool"] == "source_history":
                    print(f"           source {a['source_id']} -> {len(t['result_ids'])} recent documents")

    # Scripted agents record a snapshot each day after deciding, with hypotheses sorted by score (highest first). LLM
    # agents' snapshots list alerts instead of hypotheses, so this line is skipped for them.
    snap = next((s for s in row.get("snapshots", []) if s["day"] == day), None)
    if snap and snap.get("hypotheses"):
        h = snap["hypotheses"][0]
        line = (f"leading hypothesis: {names[h['district']]} · {SYN_SHORT[h['syndrome']]}"
                f"{' · ' + h['setting'] if h.get('setting') else ''}  score {h['score']:.2f} / threshold {threshold}"
                + (f"  [{h['rationale']}]" if h.get("rationale") else ""))
        if line != last.get("hyp"):  # only print when the agent's belief changes
            print("         " + line)
            last["hyp"] = line
    for act in [a for a in row["actions"] if a["day"] == day]:
        print(f"      >> {action_line(act, names)}")


def main():
    """Parse arguments, run (or replay) the agent, and print the day-by-day log, truth, score, and optional feedback."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="provenance", choices=list(SCRIPTED) + list(LLM))
    ap.add_argument("--episode", default="F17-loud", help="episode id, e.g. F17-loud (see --list)")
    ap.add_argument("--data", default=str(ROOT / "data/v1.0"), help="benchmark directory: data/v1.0 (default), data/v1.0-fresh, data/v1.0-heldout, data/v1.0-heldout-llm, "
                         "or a set in data/robust/")
    ap.add_argument("--threshold", type=float, default=None, help="alert threshold for scripted agents (default: frozen)")
    ap.add_argument("--steps", action="store_true", help="print every tool call (and the LLM's messages)")
    ap.add_argument("--feedback", action="store_true", help="print the natural-language feedback written from hidden truth")
    ap.add_argument("--hide-truth", action="store_true", help="do not reveal the hidden truth or the score")
    ap.add_argument("--live", action="store_true", help="LLM agents: call the model instead of replaying the saved run")
    ap.add_argument("--json", default=None, help="also save the full run (actions, tool trace, score) to this file")
    ap.add_argument("--list", action="store_true", help="list episode ids and exit")
    a = ap.parse_args()

    data = Path(a.data)
    if a.list:
        return list_episodes(data)
    eps = {e.episode_id: e for e in load_benchmark(data)}
    if a.episode not in eps:
        sys.exit(f"Unknown episode {a.episode!r}. Use --list to see ids.")
    ep = eps[a.episode]

    if a.agent in SCRIPTED:
        key, make = SCRIPTED[a.agent]
        # The threshold chosen on validation for the prespecified budget (1.0 false alert per 100 district days).
        frozen = json.loads((ROOT / "results/main_results.json").read_text())["systems"][key]["chosen_threshold"]
        threshold = a.threshold if a.threshold is not None else frozen
        row = run_agent(lambda: make(threshold), ep, keep_trace=True)
    else:
        threshold = "set by the model"
        row = run_llm(a.agent, ep, a.live, data)

    names = district_names(ep)
    print(f"Episode {ep.episode_id} ({ep.split} split) · region {ep.world.region} · districts: "
          + ", ".join(f"{k} {v}" for k, v in names.items()))
    print(f"Agent {a.agent} · alert threshold {threshold}\n")
    last: dict = {}
    for day in range(ep.world.n_days):
        print_day(day, ep, row, a.agent, threshold, a.steps, last)

    if not a.hide_truth:
        print("\nHidden truth")
        print("\n".join("  " + x for x in truth_lines(ep)))
        print("Score")
        print("\n".join("  " + x for x in result_lines(ep, row)))
    if a.feedback:
        print("\nFeedback (what an optimizer such as GEPA would read)")
        print(trajectory_feedback(ep, row["actions"], row["usage"], row))
    if a.json:
        Path(a.json).write_text(json.dumps(row, indent=1, default=str))
        print(f"\nsaved full run to {a.json}")


if __name__ == "__main__":
    main()
