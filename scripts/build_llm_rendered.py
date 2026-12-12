"""Build the rewrite set (data/v1.0-heldout-llm): every test episode of a benchmark, rewritten by the paraphrase renderer.

  .venv/bin/python scripts/build_llm_rendered.py                      # data/v1.0-heldout -> data/v1.0-heldout-llm (~5 min, ~$1)
  .venv/bin/python scripts/build_llm_rendered.py --limit 1 --show 6   # pilot one episode and print some documents

Hidden truth, publication days, sources, and citations are unchanged; only titles and bodies are rewritten
(outbreakreplay/llm_paraphrase.py). Writes <out>/episodes/<id>.json for every rewritten episode, an index.json that
lists only those episodes (the test split by default), and <out>/render_stats.json with document counts, rewrite
failures by reason, and cost. Needs an OpenRouter key. With --limit N it rewrites only the first N positive "loud"
episodes (a pilot) and does not write render_stats.json; it still writes those episodes and the index, so give a
different --out for a pilot.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.llm import LLMClient  # noqa: E402
from outbreakreplay.llm_paraphrase import paraphrase_episode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "data/v1.0-heldout"))
ap.add_argument("--out", default=str(ROOT / "data/v1.0-heldout-llm"))
ap.add_argument("--split", default="test")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--workers", type=int, default=60)
ap.add_argument("--model", default=None)
ap.add_argument("--show", type=int, default=0, help="print this many rewritten claim-bearing documents (pilot)")
a = ap.parse_args()

eps = load_benchmark(a.src, a.split)
if a.limit:
    # Pilot: only outbreak episodes of the loud variant (an outbreak storyline with many copies).
    eps = [e for e in eps if e.world.label == "positive" and e.variant == "loud"][: a.limit]
out = Path(a.out)
(out / "episodes").mkdir(parents=True, exist_ok=True)
t0 = time.time()


def job(ep):
    """Paraphrase one episode in place, save it to <out>/episodes, and return (episode, original (title, body) per
    document id, stats with cost)."""
    # Keep the template text so --show can print it next to the rewrite.
    before = {d.doc_id: (d.title, d.body) for d in ep.docs}
    # One client per episode so that client.usage is this episode's cost. Reasoning is off for the rewrites. The cost
    # counts only requests that were not already in .llm_cache/.
    client = LLMClient(model=a.model, temperature=0.7, max_tokens=900, reasoning_tokens=None)
    st = paraphrase_episode(ep, client)
    st["cost_usd"] = client.usage.get("cost_usd", 0.0)
    (out / "episodes" / f"{ep.episode_id}.json").write_text(json.dumps(ep.to_dict()))
    print(f"  {ep.episode_id}: rewritten {st['rewritten']}, reprints {st['reprints']}, fallback {st['fallback']}, "
          f"quotes {st['quotes']}, ${st['cost_usd']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return ep, before, st


with ThreadPoolExecutor(max_workers=a.workers) as ex:
    res = list(ex.map(job, eps))

# The new index copies the source index rows (so splits, labels, and families are unchanged) for the rewritten episodes
# only.
src_index = json.loads((Path(a.src) / "index.json").read_text())
keep = {e.episode_id for e, _, _ in res}
(out / "index.json").write_text(json.dumps([r for r in src_index if r["episode_id"] in keep], indent=1))
# Sum the per-episode counters from paraphrase_episode: documents, distinct quotes and quotes left unchanged
# (quote_fallback), documents rewritten, verbatim reprints rebuilt from a rewritten original, documents that kept their
# template text after two failed attempts (fallback), and documents whose first attempt failed a check (retried).
tot = {k: sum(s[k] for _, _, s in res) for k in ("docs", "quotes", "quote_fallback", "rewritten", "reprints", "fallback", "retried")}
reasons = {}
for _, _, s in res:
    for k, v in s["fail_reasons"].items():
        reasons[k] = reasons.get(k, 0) + v
summary = {"source": a.src, "episodes": len(res), **tot, "fail_reasons": reasons,
           "cost_usd": sum(s["cost_usd"] for _, _, s in res), "seconds": round(time.time() - t0)}
if not a.limit:
    (out / "render_stats.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))

# Pilot view: the first --show claim-bearing documents, template text before and rewritten text after.
if a.show:
    shown = 0
    for ep, before, _ in res:
        for d in ep.docs:
            if d.claims and shown < a.show:
                shown += 1
                print(f"\n[{d.doc_id}] {d.kind} ({d.template_id})\n  BEFORE: {before[d.doc_id][0]} | {before[d.doc_id][1][:300]}"
                      f"\n  AFTER:  {d.title} | {d.body[:300]}")
