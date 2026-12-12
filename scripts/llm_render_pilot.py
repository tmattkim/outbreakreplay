"""Midway pilot (needs an API key): re-render every claim-bearing document of four dev episodes with the pilot LLM
renderer (outbreakreplay/llm_render.py) and validate it. Writes results/llm_render_pilot.json; the saved midway output
is in results/midway_v0.1/. The rewrite set was built later with scripts/build_llm_rendered.py.

  .venv/bin/python scripts/llm_render_pilot.py

The pilot renderer writes each document from its claims and source profile only (no template text), and the claim
validator (outbreakreplay/validate.py) checks the result. The output has pass counts per check, failures by (check,
document kind), the cost, and up to four example documents.
"""
import copy, json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outbreakreplay.episode import load_benchmark
from outbreakreplay.llm import LLMClient
from outbreakreplay.llm_render import render_doc_llm
from outbreakreplay.validate import check_doc

dev = load_benchmark(ROOT / "data/v1.0", "dev")
# The first four dev episodes of the quiet variant, in index order (on data/v1.0: F05, F06, F09, F11, one outbreak
# world and three decoy worlds).
pick = [e for e in dev if e.variant == "quiet"][:4]
client = LLMClient()
# Only documents that carry claims are re-rendered; ordinary background coverage has nothing to check.
jobs = [(ep, d) for ep in pick for d in ep.docs if d.claims]

def run(job):
    """Re-render one document with the LLM renderer and validate it; return (episode id, kind, rendered document,
    checks)."""
    ep, d = job
    # Render a copy so the loaded episode keeps its template text.
    d2 = copy.deepcopy(d)
    d2.title, d2.body = render_doc_llm(d, ep.world, client)
    return ep.episode_id, d.kind, d2, check_doc(d2, ep.world)

with ThreadPoolExecutor(8) as ex:
    out = list(ex.map(run, jobs))
# check_doc returns only the checks that apply to a document, so each check has its own denominator (<check>_checked).
tally, fails, examples = Counter(), Counter(), []
for eid, kind, d2, r in out:
    tally["docs"] += 1
    tally["all_pass"] += all(r.values())
    for k, ok in r.items():
        tally[f"{k}_checked"] += 1
        tally[f"{k}_pass"] += ok
        if not ok:
            fails[(k, kind)] += 1
    # Keep up to four examples from four kinds: a first-hand forum post, a news cluster report, a correction, and a
    # notice denial.
    if len(examples) < 4 and kind in ("forum_observation", "news_cluster_report", "news_correction", "notice_denial"):
        examples.append({"episode": eid, "kind": kind, "title": d2.title, "body": d2.body, "checks": r})
summary = {"episodes": [e.episode_id for e in pick], "docs": tally["docs"], "all_pass": tally["all_pass"],
           "all_pass_rate": tally["all_pass"] / max(tally["docs"], 1),
           "checks": {k: f"{tally[k + '_pass']}/{tally[k + '_checked']}" for k in ("location", "syndrome", "witness", "count", "polarity", "no_hidden_vocab")},
           "failures": {f"{k}|{kind}": v for (k, kind), v in fails.items()}, "cost_usd": client.usage["cost_usd"], "examples": examples}
(ROOT / "results" / "llm_render_pilot.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=1))
for ex_ in examples[:2]: print("\n", ex_["kind"], "|", ex_["title"], "|", ex_["body"][:300])
