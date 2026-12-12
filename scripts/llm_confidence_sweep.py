"""Approximate operating curves for the LLM agents from their saved test runs (no model calls, free).

The scripted agents expose an alert threshold, so their operating curves come from re-running them at many thresholds.
The LLM agents decide for themselves when to alert, so there is no threshold to turn. Every LLM alert does record a
self-reported confidence, though: keeping only the alerts at or above a cutoff and rescoring the run against the hidden
truth traces an approximate curve. This filters one run; it is not the same as re-running an agent told to be stricter
(such an agent might wait and alert later). With no cutoff it reproduces results/llm/summary_test.json exactly.

  .venv/bin/python scripts/llm_confidence_sweep.py          # writes results/llm/confidence_sweep.json
  .venv/bin/python scripts/llm_confidence_sweep.py --results results/llm_heldout_llm --data data/v1.0-heldout-llm

If the validation split was also run (scripts/run_llm.py --split val, traces in results/llm/traces), each budget's cutoff
is also chosen on validation with the scripted systems' rule (the most sensitive cutoff within the budget; ties go to
the higher cutoff) and applied unchanged to the evaluated set: "val_selected" in the output. That is the prespecified
counterpart of "best_within", which picks the best point on the evaluated set itself.

Options: --results is the folder whose traces/ hold the evaluated runs and where confidence_sweep.json is written;
--data is the benchmark whose test split they cover. --val-results and --val-data give the validation runs (default
results/llm and data/v1.0), so the rewrite set and the robustness sets reuse cutoffs chosen on v1.0 validation.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.scoring import aggregate, score_episode  # noqa: E402

BUDGETS = (0.1, 0.5, 1.0)  # false alerts per 100 district days: strict, middle, and prespecified


def rescore(runs: list, episodes: dict, cut: float) -> dict:
    """Aggregate metrics of saved runs after dropping alerts whose confidence is below `cut`."""
    # Only alerts are filtered: retractions and revisions stay. An alert with no confidence counts as 0.0, so it is kept
    # only at cutoff 0.0.
    rows = [score_episode(episodes[r["episode_id"]],
                          [a for a in r["actions"] if a["type"] != "alert" or (a.get("confidence") or 0.0) >= cut],
                          r["usage"]) for r in runs]
    return aggregate(rows)


def val_cutoffs(val_traces: Path, agent: str, val_eps: dict) -> dict:
    """Cutoff chosen on validation for each budget (most sensitive within budget, ties -> higher cutoff), or {} if the
    agent has no complete validation runs. Returns {str(budget): cutoff}."""
    # The validation folder (results/llm/traces by default) also holds test runs, so keep only validation episodes.
    runs = [json.loads(p.read_text()) for p in sorted(val_traces.glob(f"{agent}__*.json")) if p.stem.split("__")[1] in val_eps]
    if not val_eps or len(runs) < len(val_eps):
        return {}
    # Candidate cutoffs: 0.0 (keep every alert), each distinct positive confidence the agent reported, and 1.01 (above
    # any confidence on the requested 0-1 scale, so it drops every alert and gives 0 false alerts; every budget then has
    # at least one feasible cutoff).
    confs = sorted({a.get("confidence") or 0.0 for r in runs for a in r["actions"] if a["type"] == "alert"})
    pts = []
    for cut in [0.0] + [c for c in confs if c > 0] + [1.01]:
        g = rescore(runs, val_eps, cut)
        pts.append((cut, g["timely_recall"], g["fa_per_100dd"]))
    out = {}
    for b in BUDGETS:
        # The 1e-9 tolerance keeps a rate that equals the budget from failing on float rounding.
        ok = [p for p in pts if p[2] <= b + 1e-9]
        out[str(b)] = max(ok, key=lambda p: (p[1], p[0]))[0] if ok else 1.01
    return out


def sweep(traces: Path, agent: str, episodes: dict, val_traces: Path | None = None, val_eps: dict | None = None) -> dict:
    """Rescore every saved run of one agent at each distinct confidence cutoff and return the curve, the best timely
    recall within each false-alert budget, and (if validation runs exist) the point at each validation-chosen cutoff."""
    runs = [json.loads(p.read_text()) for p in sorted(traces.glob(f"{agent}__*.json")) if p.stem.split("__")[1] in episodes]
    # Same candidate cutoffs as val_cutoffs; points[0] is cutoff 0.0, the run as it was.
    confs = sorted({a.get("confidence") or 0.0 for r in runs for a in r["actions"] if a["type"] == "alert"})
    points = []
    for cut in [0.0] + [c for c in confs if c > 0] + [1.01]:
        rows = [score_episode(episodes[r["episode_id"]],
                              [a for a in r["actions"] if a["type"] != "alert" or (a.get("confidence") or 0.0) >= cut],
                              r["usage"]) for r in runs]
        g = aggregate(rows)
        # timely_events recovers the count from the rate. timely_recall's denominator leaves out events with no
        # informative signal while n_events includes them, so this count is exact only when every event has a signal.
        points.append({"cutoff": cut, "timely_recall": g["timely_recall"], "fa_per_100dd": g["fa_per_100dd"],
                       "false_alerts": g["false_alerts"], "timely_events": round(g["timely_recall"] * g["n_events"]),
                       "n_events": g["n_events"]})
    # best_within: the best point on this set itself (highest recall within the budget, ties to fewer false alerts).
    # The 1.01 point has no alerts (for confidences on the 0-1 scale), so `ok` is not empty.
    best = {}
    for b in BUDGETS:
        ok = [p for p in points if p["fa_per_100dd"] <= b + 1e-9]
        best[str(b)] = max(ok, key=lambda p: (p["timely_recall"], -p["fa_per_100dd"]))
    out = {"n_episodes": len(runs), "points": points, "best_within": best}
    # val_selected: apply each budget's validation-chosen cutoff unchanged to this set.
    cuts = val_cutoffs(val_traces, agent, val_eps or {}) if val_traces else {}
    if cuts:
        sel = {}
        for b, cut in cuts.items():
            g = rescore(runs, episodes, cut)
            sel[b] = {"cutoff": cut, "timely_recall": g["timely_recall"], "fa_per_100dd": g["fa_per_100dd"],
                      "false_alerts": g["false_alerts"], "timely_events": round(g["timely_recall"] * g["n_events"]),
                      "n_events": g["n_events"]}
        out["val_selected"] = sel
    return out


def _rel(path: str) -> str:
    """The path relative to the repository when it lies inside it (so saved results hold no local paths)."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else path


def main() -> None:
    """Sweep every LLM agent with saved traces over the test split and write the curves."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results/llm"), help="folder with traces/ (from run_llm.py)")
    ap.add_argument("--data", default=str(ROOT / "data/v1.0"))
    ap.add_argument("--val-results", default=str(ROOT / "results/llm"), help="folder whose traces/ hold validation runs")
    ap.add_argument("--val-data", default=str(ROOT / "data/v1.0"))
    a = ap.parse_args()
    traces, OUT = Path(a.results) / "traces", Path(a.results) / "confidence_sweep.json"
    episodes = {e.episode_id: e for e in load_benchmark(a.data, "test")}
    # Trace files are named <agent>__<episode id>.json; every agent with at least one test run is a candidate.
    agents = sorted({p.stem.split("__")[0] for p in traces.glob("*.json") if p.stem.split("__")[1] in episodes})
    out = {"note": "Approximate curves: alerts below a self-reported confidence cutoff are dropped from one saved run "
                   "and the run is rescored. Test split only.", "data": _rel(a.data),
           "agents": {}}
    val_eps = {e.episode_id: e for e in load_benchmark(a.val_data, "val")}
    val_traces = Path(a.val_results) / "traces"
    for ag in agents:
        n = sum(1 for p in traces.glob(f"{ag}__*.json") if p.stem.split("__")[1] in episodes)
        if n < len(episodes):  # a run still in progress: never write partial curves
            print(f"skipping {ag}: {n}/{len(episodes)} episodes saved")
            continue
        out["agents"][ag] = sweep(traces, ag, episodes, val_traces, val_eps)
    OUT.write_text(json.dumps(out, indent=1))
    for a, s in out["agents"].items():
        print(a, {b: (round(p["timely_recall"], 2), round(p["fa_per_100dd"], 2), p["cutoff"])
                  for b, p in s["best_within"].items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
