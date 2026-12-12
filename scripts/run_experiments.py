"""Main experiment: threshold selection on validation, frozen-threshold evaluation on test.

Protocol (prespecified in the proposal):
  * For each system, sweep its alert threshold on the validation split and select the most sensitive
    threshold whose false-alert rate is <= 1 per 100 district days (ties -> higher threshold).
  * Freeze thresholds; evaluate on test. Report timely recall (alert within 3 days of first
    informative public signal), realized false-alert rate, delay, workload, cost, evidence quality.
  * 95% CIs from a cluster bootstrap over scenario families.
  * Paired analyses: false alerts by reporting variant (same worlds, different repetition) and by
    negative family type.
LLM agents (if OPENROUTER_API_KEY is set and --llm is passed) are evaluated as-is (they decide
when to alert themselves). The reported LLM runs use scripts/run_llm.py instead.

  .venv/bin/python scripts/run_experiments.py --out /tmp/or_check          # scripted systems, ~6 min
  .venv/bin/python scripts/run_experiments.py --extra heldout=data/v1.0-heldout   # also the held-out set

--extra repeats; the saved results also pass --extra heldout_llm=data/v1.0-heldout-llm for the rewrite set (~11 min
for both).

Each system's threshold is also chosen for the strict budget (0.1 false alerts per 100 district days) by the same rule,
and its point on each evaluated set is stored under "strict". Writes to --out (default results/):
  main_results.json  per system: chosen threshold, validation sweep, test metrics with 95% CIs, false alerts by
                     reporting variant and by decoy type, metrics on the fresh set and each --extra set, and "strict"
  curves.json        threshold sweeps on test ("<system>") and on the other sets ("<system>@fresh", "<system>@<NAME>")
  per_episode.json   per-episode score rows (actions and traces dropped) on test, each --extra set, and any --llm runs
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.agents import FixedWorkflowAgent, KeywordCountAgent, PipelineAgent, ProvenanceAgent  # noqa: E402
from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.runner import run_agent  # noqa: E402
from outbreakreplay.scoring import aggregate, bootstrap_ci  # noqa: E402

FA_TARGET = 1.0  # prespecified budget: false alerts per 100 district days

# name -> (make, threshold grid). make(threshold) returns a zero-argument factory, because run_agent builds a fresh
# agent for every episode. Each grid spans the system's own score scale (a two-day document count for keyword
# counting, an EARS-like anomaly score for the pipeline, and so on). The three provenance(...) entries are ablations
# of the SCRIPTED agent.
SYSTEMS = {
    "keyword_count": (lambda t: (lambda: KeywordCountAgent(t)), list(range(1, 41))),
    "pipeline": (lambda t: (lambda: PipelineAgent(t)), [x / 2 for x in range(1, 31)]),
    "fixed_workflow": (lambda t: (lambda: FixedWorkflowAgent(t)), list(range(1, 21))),
    "provenance": (lambda t: (lambda: ProvenanceAgent(t)), [round(0.2 * x, 1) for x in range(2, 26)]),
    "provenance(-adaptive)": (lambda t: (lambda: ProvenanceAgent(t, adaptive=False)), [round(0.2 * x, 1) for x in range(2, 26)]),
    "provenance(-provenance)": (lambda t: (lambda: ProvenanceAgent(t, provenance=False)), [round(0.25 * x, 2) for x in range(2, 41)]),
    "provenance(-corrections)": (lambda t: (lambda: ProvenanceAgent(t, corrections=False)), [round(0.2 * x, 1) for x in range(2, 26)]),
}
MAIN = ["keyword_count", "pipeline", "fixed_workflow", "provenance"]


def run_many(factory, eps):
    """Run an agent factory on every episode and return the score rows."""
    return [run_agent(factory, ep) for ep in eps]


def slim(rows):
    """Keep only the summary fields of score rows (drop actions and traces) before saving."""
    keep = ("episode_id", "family_id", "family_type", "variant", "label", "events", "n_alerts", "n_false_alerts",
            "false_alert_days", "n_retractions", "revision_times", "unrevised_false_alerts", "evidence_support",
            "evidence_independent_origins", "usage", "agent", "budget_violations", "district_days", "invalid_evidence")
    return [{k: r[k] for k in keep if k in r} for r in rows]


STRICT_FA = 0.1  # strict budget: added at midway, fixed before the final evaluation


def add_strict(results: dict, curves: dict) -> None:
    """For each system, choose the strict-budget threshold on validation with the same rule as the prespecified one (most
    sensitive threshold within STRICT_FA; ties go to the higher threshold; if none fits, the highest threshold swept) and
    record its operating point on every evaluated set, read from that set's threshold sweep."""
    for name, s in results["systems"].items():
        sweep = s.get("val_sweep")
        if not sweep:
            continue
        ok = [p for p in sweep if p["fa_per_100dd"] <= STRICT_FA]
        th = max(ok, key=lambda p: (p["timely_recall"], p["threshold"]))["threshold"] if ok else max(p["threshold"] for p in sweep)
        strict = {"fa_budget_per_100dd": STRICT_FA, "threshold": th}
        # Curve keys are "<system>" (test) or "<system>@<set>". A curve point is a full rerun at that threshold, so it
        # equals a frozen-threshold evaluation; the result goes under "test" or "<set>_test".
        for key, curve in curves.items():
            base, _, set_name = key.partition("@")
            if base != name:
                continue
            pt = next(p for p in curve if abs(p["threshold"] - th) < 1e-9)
            strict[f"{set_name}_test" if set_name else "test"] = {"timely_recall": pt["timely_recall"], "fa_per_100dd": pt["fa_per_100dd"]}
        s["strict"] = strict


def main():
    """Select thresholds on validation, evaluate on test, the fresh test set, and every --extra set, compute CIs and
    paired breakdowns, optionally run LLM agents (--llm, legacy), and write the results files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/v1.0"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--fresh", default=str(ROOT / "data/v1.0-fresh"), help="fresh held-out benchmark (new seeds); its test split is evaluated with frozen thresholds")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=DIR",
                    help="more held-out benchmarks evaluated like --fresh (test split, frozen thresholds); "
                         "results go under '<NAME>_test', e.g. --extra heldout=data/v1.0-heldout")
    ap.add_argument("--llm", action="store_true", help="also run LLM agents (needs OPENROUTER_API_KEY)")
    ap.add_argument("--llm-split", default="val", help="split for LLM agents (val|test|dev)")
    ap.add_argument("--llm-limit", type=int, default=0, help="max episodes for LLM agents (0 = all in split)")
    ap.add_argument("--llm-model", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val = load_benchmark(a.data, "val")
    test = load_benchmark(a.data, "test")
    # Only the test split of the fresh set and of each --extra set is evaluated; their dev and val splits are unused.
    fresh = load_benchmark(a.fresh, "test") if Path(a.fresh).exists() else []
    extra = {k: load_benchmark(v, "test") for k, v in (x.split("=", 1) for x in a.extra)}
    results = {"protocol": {"fa_target_per_100dd": FA_TARGET, "timely_window_days": 3, "n_val": len(val), "n_test": len(test)},
               "systems": {}}
    curves = {}
    per_episode = {}
    for name, (mk, grid) in SYSTEMS.items():
        t0 = time.time()
        # 1) Sweep every threshold in the grid on the validation split.
        sweep = []
        for th in grid:
            agg = aggregate(run_many(mk(th), val))
            sweep.append({"threshold": th, **{k: agg[k] for k in ("timely_recall", "fa_per_100dd", "any_recall", "docs_opened_per_ep", "tool_calls_per_ep")}})
        # 2) Select: the highest validation timely recall within the budget, ties to the higher (more conservative)
        # threshold; if no threshold fits, the highest threshold in the grid.
        ok = [s for s in sweep if s["fa_per_100dd"] <= FA_TARGET]
        chosen = max(ok, key=lambda s: (s["timely_recall"], s["threshold"]))["threshold"] if ok else max(grid)
        # 3) Evaluate the frozen threshold on test, with 95% intervals from a cluster bootstrap over worlds (families).
        rows = run_many(mk(chosen), test)
        agg = aggregate(rows)
        ci = {m: bootstrap_ci(rows, m) for m in ("timely_recall", "fa_per_100dd")}
        # The full operating curve on test, for figures only; it plays no part in the selection.
        test_curve = []
        for th in grid:
            ta = aggregate(run_many(mk(th), test))
            test_curve.append({"threshold": th, "timely_recall": ta["timely_recall"], "fa_per_100dd": ta["fa_per_100dd"],
                               "docs_read_per_ep": ta["docs_opened_per_ep"] + ta["docs_crawled_per_ep"],
                               "tool_calls_per_ep": ta["tool_calls_per_ep"]})
        # Paired breakdowns on test: by reporting variant (each world appears once under every variant) and, for decoy
        # worlds, by decoy type.
        by_variant = defaultdict(lambda: {"fa": 0, "dd": 0, "timely": 0, "events": 0})
        by_family = defaultdict(lambda: {"fa": 0, "episodes": 0})
        for r in rows:
            v = by_variant[r["variant"]]
            v["fa"] += r["n_false_alerts"]
            v["dd"] += r["district_days"]
            for e in r["events"]:
                if e["has_signal"]:
                    v["events"] += 1
                    v["timely"] += e["timely"]
            if r["label"] == "negative":
                by_family[r["family_type"]]["fa"] += r["n_false_alerts"]
                by_family[r["family_type"]]["episodes"] += 1
        results["systems"][name] = {
            "chosen_threshold": chosen, "val_sweep": sweep, "test": agg, "test_ci95": ci,
            "by_variant": {k: {"fa_per_100dd": 100 * v["fa"] / v["dd"], "timely_recall": v["timely"] / max(v["events"], 1), "false_alerts": v["fa"]}
                           for k, v in by_variant.items()},
            "negatives_by_family": {k: {"false_alerts": v["fa"], "episodes": v["episodes"]} for k, v in by_family.items()},
        }
        # 4) The same frozen threshold on the fresh set and on every --extra set (no reselection), each with its own
        # curve. Per-episode rows are kept for the --extra sets but not for the fresh set.
        if fresh:
            frows = run_many(mk(chosen), fresh)
            fagg = aggregate(frows)
            results["systems"][name]["fresh_test"] = fagg
            results["systems"][name]["fresh_test_ci95"] = {m: bootstrap_ci(frows, m) for m in ("timely_recall", "fa_per_100dd")}
            fcurve = []
            for th in grid:
                ta = aggregate(run_many(mk(th), fresh))
                fcurve.append({"threshold": th, "timely_recall": ta["timely_recall"], "fa_per_100dd": ta["fa_per_100dd"]})
            curves[name + "@fresh"] = fcurve
            print(f"{'':26s} fresh-test recall@3={fagg['timely_recall']:.2f} FA/100dd={fagg['fa_per_100dd']:.2f}", flush=True)
        for key, eps_x in extra.items():
            xrows = run_many(mk(chosen), eps_x)
            xagg = aggregate(xrows)
            results["systems"][name][f"{key}_test"] = xagg
            results["systems"][name][f"{key}_test_ci95"] = {m: bootstrap_ci(xrows, m) for m in ("timely_recall", "fa_per_100dd")}
            xcurve = []
            for th in grid:
                ta = aggregate(run_many(mk(th), eps_x))
                xcurve.append({"threshold": th, "timely_recall": ta["timely_recall"], "fa_per_100dd": ta["fa_per_100dd"]})
            curves[f"{name}@{key}"] = xcurve
            per_episode[f"{name}@{key}"] = slim(xrows)
            print(f"{'':26s} {key}-test recall@3={xagg['timely_recall']:.2f} FA/100dd={xagg['fa_per_100dd']:.2f}", flush=True)
        curves[name] = test_curve
        per_episode[name] = slim(rows)
        print(f"{name:26s} th={chosen:<5} recall@3={agg['timely_recall']:.2f} [{ci['timely_recall'][0]:.2f},{ci['timely_recall'][1]:.2f}] "
              f"FA/100dd={agg['fa_per_100dd']:.2f} [{ci['fa_per_100dd'][0]:.2f},{ci['fa_per_100dd'][1]:.2f}] delay={agg['mean_delay']} "
              f"docs_opened={agg['docs_opened_per_ep']:.1f} crawled={agg['docs_crawled_per_ep']:.0f} ({time.time() - t0:.1f}s)", flush=True)

    if a.llm:
        from outbreakreplay.agents.llm_agent import LLMProvenanceAgent, LLMReActAgent
        from outbreakreplay.llm import LLMClient
        eps = load_benchmark(a.data, a.llm_split)
        if a.llm_limit:
            # Keep whole families (all their variants), in the order they first appear in the index, until the next
            # family would exceed --llm-limit. There is no explicit label balancing.
            fams = []
            for e in eps:
                if e.family_id not in fams:
                    fams.append(e.family_id)
            keep, n = [], 0
            for f in fams:
                fe = [e for e in eps if e.family_id == f]
                if n + len(fe) > a.llm_limit:
                    break
                keep += fe
                n += len(fe)
            eps = keep
        for cls in (LLMReActAgent, LLMProvenanceAgent):
            client = LLMClient(model=a.llm_model)
            t0 = time.time()
            rows = []
            for i, ep in enumerate(eps):
                rows.append(run_agent(lambda: cls(client), ep))
                print(f"  {cls.name} {i + 1}/{len(eps)} {ep.episode_id} alerts={rows[-1]['n_alerts']} FA={rows[-1]['n_false_alerts']} "
                      f"cost=${client.usage['cost_usd']:.3f}", flush=True)
            agg = aggregate(rows)
            agg["llm_cost_usd"] = client.usage["cost_usd"]
            agg["llm_calls"] = client.usage["calls"]
            results["systems"][cls.name] = {"split": a.llm_split, "n_episodes": len(eps), "model": client.model, "test": agg,
                                            "ci95": {m: bootstrap_ci(rows, m) for m in ("timely_recall", "fa_per_100dd")}}
            per_episode[cls.name] = slim(rows)
            print(f"{cls.name:26s} recall@3={agg['timely_recall']:.2f} FA/100dd={agg['fa_per_100dd']:.2f} cost=${client.usage['cost_usd']:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    add_strict(results, curves)
    # default=float: any value the json module cannot serialize is passed through float().
    (out / "main_results.json").write_text(json.dumps(results, indent=1, default=float))
    (out / "curves.json").write_text(json.dumps(curves, indent=1))
    (out / "per_episode.json").write_text(json.dumps(per_episode, default=float))
    print("wrote", out / "main_results.json")


if __name__ == "__main__":
    main()
