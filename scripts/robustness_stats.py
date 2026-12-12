"""Uncertainty for the robustness sweep (no API calls).

  .venv/bin/python scripts/robustness_stats.py      # ~6 min on 8 cores -> results/robustness_stats.json
  .venv/bin/python scripts/robustness_stats.py --power   # scripted systems only, 8 world seeds (192 worlds), the
                                                         # settings in CONTRASTS -> results/robustness_stats_power.json

Every setting replays the same 48 worlds, so settings are compared with a paired bootstrap over worlds. Scripted systems
are rerun at every threshold on every world; in each bootstrap resample each system's best timely recall within 0.1
false alerts per 100 district days is recomputed, and the gap is the SCRIPTED agent's best recall minus the best
baseline's. The GEPA agent is scored as run (its false alerts stay within 0.1 in most settings), from saved summaries.

The GEPA rows come from results/llm_rob_<setting>/summary_test.json (settings without a complete run are skipped).
The output has, per setting, the gap on all worlds with a 95% percentile interval and the best recalls behind it, and,
for each pair in CONTRASTS, the difference between the two settings' gaps with its interval and a two-sided bootstrap
p-value. --power skips the GEPA agent.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiments import MAIN, SYSTEMS, run_many  # noqa: E402
from run_robustness import STRESS, WORLD_SEEDS, all_settings, build_setting, llm_set_name  # noqa: E402

POWER_SEEDS = WORLD_SEEDS + [4303, 4404, 4505, 4606, 4707, 4808]  # six more seeds, never used elsewhere

BUDGET = 0.1  # the strict budget, false alerts per 100 district days
B = 2000  # bootstrap resamples
BASELINES = ["keyword_count", "pipeline", "fixed_workflow"]
# Paired contrasts: (label, setting with the larger expected gap, setting with the smaller one), by folder name.
CONTRASTS = [("copies 6-9 vs 0", "copies6-9", "copies0"), ("copies 3-5 vs 0", "copies3-5", "copies0"),
             ("all channels vs 40%", "base", "channel0.4"), ("citations 0.9 vs 0", "cite0.9", "cite0"),
             ("background 3x vs 0.5x", "noise3", "noise0.5")]


def per_world(args):
    """For one setting: per world, per system, per threshold -> (timely hits, events, false alerts, district days).
    Returns (setting name, world ids in order, {system: nested list of shape thresholds x worlds x 4})."""
    name, p, seeds = args
    # A setting has one episode per world, so episodes and worlds are the same list here.
    eps = build_setting(p, seeds)
    worlds = [ep.world.world_id for ep in eps]
    out = {}
    for sys_name in MAIN:
        mk, grid = SYSTEMS[sys_name]
        # Keep counts, not rates, so that any resample of worlds can be re-aggregated by summing rows.
        arr = np.zeros((len(grid), len(eps), 4))
        for i, th in enumerate(grid):
            for j, row in enumerate(run_many(mk(th), eps)):
                arr[i, j] = (sum(e["timely"] for e in row["events"]), len(row["events"]), row["n_false_alerts"],
                             row["district_days"])
        out[sys_name] = arr.tolist()
    return name, worlds, out


def best_within(arr, idx):
    """Best timely recall within BUDGET over thresholds for the worlds in idx (arr: thresholds x worlds x 4)."""
    # idx may repeat worlds (a bootstrap resample); each copy adds its counts again.
    s = arr[:, idx, :].sum(axis=1)
    recall = s[:, 0] / np.maximum(s[:, 1], 1)
    fa = 100 * s[:, 2] / s[:, 3]
    # The threshold is chosen again on each resample: the best operating point at the budget on those worlds, not a
    # threshold frozen on validation. A system with no threshold within the budget scores 0.
    ok = fa <= BUDGET + 1e-9
    return float(recall[ok].max()) if ok.any() else 0.0


def gepa_rows(folder, worlds):
    """Per world (hits, events, false alerts) for the GEPA agent as run, or None if the run is incomplete."""
    path = ROOT / f"results/llm_rob_{folder}/summary_test.json"
    # A missing file or a summary without the GEPA agent means no run for this setting.
    try:
        g = json.loads(path.read_text())["llm_provenance_gepa"]
    except Exception:
        return None
    if g["n_episodes"] < len(worlds):
        return None
    by_ep = {r["episode_id"]: r for r in g["per_episode"]}
    rows = []
    # Rows follow the scripted arrays' world order. Episode ids are "<world id>-<setting>", e.g. "S4101F10-c1-3_...".
    for w in worlds:
        r = next(v for k, v in by_ep.items() if k.startswith(w + "-"))
        rows.append((sum(e["timely"] for e in r["events"]), len(r["events"]), r["n_false_alerts"]))
    return np.array(rows, dtype=float)


def main():
    """Rerun the scripted systems per world, bootstrap each setting's lead and the contrasts, and write the results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", action="store_true", help="scripted systems on 192 worlds, contrast settings only")
    a = ap.parse_args()
    # The 22 swept settings plus the two stress settings, keyed by folder name (base, copies0, cite0.9, hard, ...).
    settings = {llm_set_name(p): p for p in all_settings().values()}
    settings.update(STRESS)
    seeds = POWER_SEEDS if a.power else WORLD_SEEDS
    if a.power:
        keep = {x for _, hi, lo in CONTRASTS for x in (hi, lo)}
        settings = {k: v for k, v in settings.items() if k in keep}
    with Pool(12 if a.power else 8) as pool:
        res = pool.map(per_world, [(k, v, seeds) for k, v in settings.items()])
    worlds = res[0][1]
    # Pairing across settings relies on world j being the same world in every setting.
    assert all(r[1] == worlds for r in res), "settings must replay the same worlds in the same order"
    arrs = {name: {k: np.array(v) for k, v in out.items()} for name, _, out in res}
    gepa = {name: (None if a.power else gepa_rows(name, worlds)) for name in settings}
    n = len(worlds)
    # Cluster bootstrap over worlds: each resample draws n world indices with replacement. The same B index vectors are
    # reused for every setting and system, which pairs the bootstrap across settings (a contrast compares two settings
    # on the same resampled worlds).
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, n, n) for _ in range(B)]
    full = np.arange(n)

    def gap(name, idx):
        """SCRIPTED agent's best recall within BUDGET minus the best baseline's, on the worlds in idx."""
        a = arrs[name]
        return best_within(a["provenance"], idx) - max(best_within(a[b], idx) for b in BASELINES)

    def gepa_gap(name, idx):
        """GEPA agent's recall as run minus the best baseline's best recall within BUDGET, on the worlds in idx."""
        # The GEPA agent has no threshold to tune, so its recall is not restricted to the budget; its false alert
        # count is reported next to the gap instead.
        g = gepa[name]
        rec = g[idx, 0].sum() / max(g[idx, 1].sum(), 1)
        return rec - max(best_within(arrs[name][b], idx) for b in BASELINES)

    out = {"n_worlds": n, "world_seeds": seeds, "n_bootstrap": B, "budget": BUDGET, "settings": {}, "contrasts": {}}
    # Bootstrap distribution of each setting's gap (one value per resample).
    boot = {name: np.array([gap(name, s) for s in samples]) for name in settings}
    gboot = {name: np.array([gepa_gap(name, s) for s in samples]) for name in settings if gepa[name] is not None}
    # Point estimates use all worlds; intervals are the 2.5th and 97.5th percentiles of the bootstrap distribution.
    for name in settings:
        d = {"prov_gap": gap(name, full), "prov_gap_ci": np.quantile(boot[name], [0.025, 0.975]).tolist()}
        if name in gboot:
            g = gepa[name]
            d.update({"gepa_recall": float(g[:, 0].sum() / g[:, 1].sum()), "gepa_fa_count": int(g[:, 2].sum()),
                      "gepa_gap": gepa_gap(name, full), "gepa_gap_ci": np.quantile(gboot[name], [0.025, 0.975]).tolist()})
        out["settings"][name] = d
    # Contrasts: the paired difference of two settings' gaps, resample by resample. The two-sided p-value is twice the
    # smaller share of resampled differences on either side of 0, capped at 1.
    for label, hi, lo in CONTRASTS:
        diff = boot[hi] - boot[lo]
        c = {"prov": {"diff": gap(hi, full) - gap(lo, full), "ci": np.quantile(diff, [0.025, 0.975]).tolist(),
                      "p_two_sided": float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))}}
        if hi in gboot and lo in gboot:
            gd = gboot[hi] - gboot[lo]
            c["gepa"] = {"diff": gepa_gap(hi, full) - gepa_gap(lo, full), "ci": np.quantile(gd, [0.025, 0.975]).tolist(),
                         "p_two_sided": float(min(1.0, 2 * min((gd <= 0).mean(), (gd >= 0).mean())))}
        out["contrasts"][label] = c
    # The two recalls behind each setting's gap, on all worlds.
    for name in settings:
        out["settings"][name]["best_baseline"] = max(best_within(arrs[name][b], full) for b in BASELINES)
        out["settings"][name]["prov_best"] = best_within(arrs[name]["provenance"], full)
    path = ROOT / ("results/robustness_stats_power.json" if a.power else "results/robustness_stats.json")
    path.write_text(json.dumps(out, indent=1))
    for name, d in out["settings"].items():
        line = f"{name:22s} SCRIPTED gap {d['prov_gap']:+.2f} [{d['prov_gap_ci'][0]:+.2f}, {d['prov_gap_ci'][1]:+.2f}]"
        if "gepa_gap" in d:
            line += f"   GEPA gap {d['gepa_gap']:+.2f} [{d['gepa_gap_ci'][0]:+.2f}, {d['gepa_gap_ci'][1]:+.2f}]"
        print(line)
    for label, c in out["contrasts"].items():
        line = f"{label:24s} SCRIPTED {c['prov']['diff']:+.2f} [{c['prov']['ci'][0]:+.2f}, {c['prov']['ci'][1]:+.2f}] p={c['prov']['p_two_sided']:.3f}"
        if "gepa" in c:
            line += f"   GEPA {c['gepa']['diff']:+.2f} [{c['gepa']['ci'][0]:+.2f}, {c['gepa']['ci'][1]:+.2f}] p={c['gepa']['p_two_sided']:.3f}"
        print(line)


if __name__ == "__main__":
    main()
