"""Run the benchmark audits (claim validator, temporal leakage, label leakage).

  .venv/bin/python scripts/run_audit.py                 # data/v1.0, all splits -> results/audit.json (~1 min)
  .venv/bin/python scripts/run_audit.py --heldout       # held-out test split, template and LLM text -> results/audit_heldout.json
  .venv/bin/python scripts/run_audit.py --robust        # every exported robustness and stress set -> results/audit_robust.json
  .venv/bin/python scripts/run_audit.py --power         # label leakage on 192 worlds for the settings with no copies, 6-9
                                                        # copies, and the base setting -> results/audit_power.json
  .venv/bin/python scripts/run_audit.py --power-features   # metadata feature means and single-feature AUCs on those
                                                           # 192 worlds -> results/audit_power_features.json
--out writes to another file instead.

What the audits measure (outbreakreplay/audit.py):
  factual_consistency  pass counts of the claim validator over every rendered document
  temporal_leakage     property test that no tool ever returns a document published after the current day
  label_leakage        leave-one-family-out logistic regression AUC for predicting whether an episode holds an outbreak
                       from metadata (volume, feed size, length, source mix, citation and reply rates), from the text of
                       ordinary documents, and, as a positive control that should succeed, from claim-bearing text
With --robust and --power, a permutation test (labels shuffled across families) also gives a p-value for the metadata
AUC; with --robust the p-values are Holm-corrected across sets.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outbreakreplay.audit import factual_consistency, label_leakage, leakage_permutation_test, temporal_leakage  # noqa: E402
from outbreakreplay.episode import load_benchmark  # noqa: E402


def audit(eps) -> dict:
    """All three audits on a list of episodes, with timings printed."""
    out = {}
    for name, fn in (("factual_consistency", factual_consistency), ("temporal_leakage", temporal_leakage),
                     ("label_leakage", label_leakage)):
        t = time.time()
        out[name] = fn(eps)
        print(f"  {name}: {time.time() - t:.1f} s", flush=True)
    return out


def _audit_dir(d: Path) -> dict:
    """All three audits on one exported set (test split), plus a 1000-permutation test for the metadata classifier."""
    # In a robustness set every episode is its own family (one world each), so "leave one family out" leaves out one
    # world.
    eps = load_benchmark(d, "test")
    out = audit(eps)
    out["metadata_permutation"] = leakage_permutation_test(eps, n_perm=1000)
    return out


def _power_one(name: str) -> dict:
    """Label leakage and a 500-permutation test for one robustness setting on 192 worlds (8 world seeds)."""
    # Add the scripts folder to the import path and import the robustness helpers inside the function, so this also
    # happens in each Pool worker process.
    sys.path.insert(0, str(ROOT / "scripts"))
    from robustness_stats import POWER_SEEDS
    from run_robustness import all_settings, build_setting, llm_set_name
    # Look the setting up by its folder name and rebuild its episodes on 8 x 24 worlds (nothing is read from disk).
    p = next(v for v in all_settings().values() if llm_set_name(v) == name)
    eps = build_setting(p, POWER_SEEDS)
    return {"n_episodes": len(eps), "label_leakage": label_leakage(eps),
            "metadata_permutation": leakage_permutation_test(eps, n_perm=500)}


def _power_features(name: str) -> dict:
    """Mean of each metadata feature by label, and its single-feature AUC, for one setting on 192 worlds."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from outbreakreplay.audit import SOURCE_TYPES, _metadata_features
    sys.path.insert(0, str(ROOT / "scripts"))
    from robustness_stats import POWER_SEEDS
    from run_robustness import all_settings, build_setting, llm_set_name
    p = next(v for v in all_settings().values() if llm_set_name(v) == name)
    eps = build_setting(p, POWER_SEEDS)
    # Names in the order audit._metadata_features returns the features.
    names = ["n_docs", "feed_per_day", "mean_length"] + [f"share_{s}" for s in SOURCE_TYPES] + ["cite_rate", "reply_rate"]
    X = np.array([_metadata_features(e) for e in eps])
    y = np.array([int(e.world.label == "positive") for e in eps])
    # Single-feature AUC uses the raw feature as the score: above 0.5 means larger in outbreak episodes, below 0.5
    # smaller. No model is fit here.
    return {"n_episodes": len(eps), "features": {
        n: {"mean_positive": float(X[y == 1, i].mean()), "mean_negative": float(X[y == 0, i].mean()),
            "auc": float(roc_auc_score(y, X[:, i]))} for i, n in enumerate(names)}}


def main():
    """Audit data/v1.0 (default), the held-out set and the rewrite set (--heldout), every robustness and stress set
    (--robust), or the 192-world rebuilds (--power, --power-features)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/v1.0"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--power", action="store_true",
                    help="label leakage on 192 worlds for copies0, copies6-9, and base -> results/audit_power.json")
    ap.add_argument("--robust", action="store_true",
                    help="audit every set in data/robust (test split) into results/audit_robust.json")
    ap.add_argument("--heldout", action="store_true",
                    help="audit data/v1.0-heldout and data/v1.0-heldout-llm (test split) into results/audit_heldout.json")
    ap.add_argument("--power-features", action="store_true",
                    help="metadata feature means by label on 192 worlds -> results/audit_power_features.json")
    a = ap.parse_args()
    if a.power_features:
        names = ["copies0", "copies6-9", "base"]
        with Pool(3) as pool:
            out = dict(zip(names, pool.map(_power_features, names)))
        Path(a.out or ROOT / "results/audit_power_features.json").write_text(json.dumps(out, indent=1))
        for k, v in out.items():
            # The three features farthest from AUC 0.5 in either direction.
            top = sorted(v["features"].items(), key=lambda kv: -abs(kv[1]["auc"] - 0.5))[:3]
            print(k, "  ".join(f"{n} AUC {f['auc']:.2f} ({f['mean_positive']:.3f} vs {f['mean_negative']:.3f})" for n, f in top))
        return
    if a.power:
        names = ["copies0", "copies6-9", "base"]
        with Pool(3) as pool:
            out = dict(zip(names, pool.map(_power_one, names)))
        Path(a.out or ROOT / "results/audit_power.json").write_text(json.dumps(out, indent=1))
        for k, v in out.items():
            print(f"{k:10s} n={v['n_episodes']} metadata AUC {v['label_leakage']['metadata']['auc']:.2f} "
                  f"(p {v['metadata_permutation']['p_value']:.3f})  ordinary text AUC {v['label_leakage']['ordinary_bow']['auc']:.2f}")
        return
    if a.robust:
        dirs = sorted(d for d in (ROOT / "data/robust").iterdir() if (d / "index.json").exists())
        with Pool(8) as pool:
            res = pool.map(_audit_dir, dirs)
        out = dict(zip([d.name for d in dirs], res))
        path = Path(a.out or ROOT / "results/audit_robust.json")
        path.write_text(json.dumps(out, indent=1))
        # Holm correction across sets for the metadata permutation tests.
        # Step-down adjusted p-values: sort ascending, multiply the i-th smallest (0-based) by m - i, cap at 1, and
        # carry the running maximum so adjusted values never decrease. The file is written again with p_holm added.
        ps = sorted((v["metadata_permutation"]["p_value"], k) for k, v in out.items())
        m, running = len(ps), 0.0
        for i, (pv, k) in enumerate(ps):
            running = max(running, min(1.0, (m - i) * pv))
            out[k]["metadata_permutation"]["p_holm"] = running
        path.write_text(json.dumps(out, indent=1))
        for k, v in out.items():
            ll, pt = v["label_leakage"], v["metadata_permutation"]
            print(f"{k:22s} metadata AUC {ll['metadata']['auc']:.2f} (p {pt['p_value']:.3f}, Holm {pt['p_holm']:.3f})  "
                  f"ordinary text AUC {ll['ordinary_bow']['auc']:.2f}  positive control {ll['claim_bow_positive_control']['auc']:.2f}")
        return
    if a.heldout:
        # "template" is the held-out set and "llm_rendered" the rewrite set (same worlds, rewritten text).
        out = {}
        for key, d in (("template", "data/v1.0-heldout"), ("llm_rendered", "data/v1.0-heldout-llm")):
            print(key, flush=True)
            out[key] = audit(load_benchmark(ROOT / d, "test"))
        path = Path(a.out or ROOT / "results/audit_heldout.json")
    else:
        # Default: every split of --data (dev, val, and test together).
        out = audit(load_benchmark(a.data))
        path = Path(a.out or ROOT / "results/audit.json")
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
