"""Collect LLM-agent traces for the dashboard's showcase episodes into results/llm_demo_traces.json (no API calls).

  .venv/bin/python scripts/collect_llm_demo_traces.py                 # the three showcase episodes
  .venv/bin/python scripts/collect_llm_demo_traces.py F17-loud ...    # other test episodes

Reads the saved runs in results/llm/traces (test split of data/v1.0) and copies every LLM agent's run on the requested
episodes into one JSON list. scripts/export_demo.py reads that file and attaches the runs to the dashboard.
"""
import argparse
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SHOWCASE = ["F17-loud", "F04-loud_uncited", "F03-loud"]  # chosen in scripts/export_demo.py
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("episodes", nargs="*", help="test episode ids (default: the showcase episodes)")
want = ap.parse_args().episodes or SHOWCASE
rows = []
# Trace files are named <agent name>__<episode id>.json (scripts/run_llm.py); each holds one run_agent score row with
# its actions, tool trace, snapshots, and the model's day logs.
for f in sorted((ROOT / "results/llm/traces").glob("*.json")):
    agent, ep = f.stem.split("__")
    if ep in want:
        r = json.loads(f.read_text())
        # Tag the row so export_demo.py can group runs by episode and label them by agent.
        r["episode_id"], r["agent"] = ep, agent
        rows.append(r)
# Refuse to write a partial file: an episode with no saved run (for example a dev or val episode) is an error.
missing = sorted(set(want) - {r["episode_id"] for r in rows})
if missing:
    ap.error(f"no saved LLM traces for {missing}; results/llm_demo_traces.json left unchanged")
# Output: a JSON list of run rows, one per (agent, episode).
(ROOT / "results/llm_demo_traces.json").write_text(json.dumps(rows, default=str))
print(f"wrote {len(rows)} LLM traces for episodes {want}")
