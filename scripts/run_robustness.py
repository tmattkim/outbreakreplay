"""Robustness sweep: how do changes in the reporting process change the gap between agents and baselines?

  .venv/bin/python scripts/run_robustness.py                 # ~5 min with 8 workers -> results/robustness.json
  .venv/bin/python scripts/run_robustness.py --export copies6-9=data/my-copies   # save one setting's episodes (split
                                                             # "test") for run_agent.py and run_llm.py --data

The same 48 new worlds (24 families from each of two new seeds, never used elsewhere) are replayed under reporting
processes that differ in one parameter at a time from a middle setting, plus a grid over repetition and citation:

  copies        aggregator reprints per original story (repetition)
  cite_prob     probability that a copy or story cites its source (provenance transparency)
  channel_prob  probability that each independent channel (second resident, notice, reporter, clinic) reports at all
  noise         multiplier on ordinary background coverage (volume of unrelated and routine illness documents)

Storyline volume is padded to label-independent per-source-type targets scaled with repetition, as in the benchmark.
Scripted systems keep the thresholds frozen on the v1.0 validation split (results/main_results.json); full threshold
sweeps also give each system's best timely recall at <= 0.1 and <= 1.0 false alerts per 100 district days.

The middle setting is BASE (1-3 copies, citation probability 0.6, every channel, normal background). Each axis has
four levels, one of which is BASE, and the copies x citation grid adds the remaining combinations: 22 settings in all.
The best recall at a budget is the best point on that setting's own threshold curve (the threshold is picked with
hindsight on the setting itself, not on validation). --stress evaluates only the two stress settings ("hard", the few
sources, many copies setting, and "exposure") into results/robustness_stress.json. results/robustness.json holds, per
setting, the parameters and, per scripted system, the frozen-threshold metrics, the best recall at 0.1, 0.5, and 1.0,
and the curve as [timely recall, false alerts per 100 district days] pairs in grid order.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.episode import build_episode, family_plan  # noqa: E402
from outbreakreplay.scoring import aggregate  # noqa: E402
from outbreakreplay.world import generate_world  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_experiments import MAIN, SYSTEMS, run_many  # noqa: E402

# copies is a (min, max) range of aggregator reprints per original; extra_distractor adds a storyline to every episode
# (True: a rumor; "exposure": the non-infectious cluster).
BASE = dict(copies=(1, 3), cite_prob=0.6, channel_prob=1.0, noise=1.0, extra_distractor=False)
AXES = {
    "copies": [(0, 0), (1, 3), (3, 5), (6, 9)],
    "cite_prob": [0.0, 0.3, 0.6, 0.9],
    "channel_prob": [0.4, 0.6, 0.8, 1.0],
    "noise": [0.5, 1.0, 2.0, 3.0],
}
GRID_COPIES = [(0, 0), (1, 3), (3, 5), (6, 9)]
GRID_CITE = [0.0, 0.3, 0.6, 0.9]
# Stress settings, fixed before any agent was run on them and kept out of the sweep above. "hard" combines the hardest
# level of each reporting axis with one extra rumor per episode; "exposure" keeps the base reporting and adds a
# non-infectious cluster (a chemical or carbon monoxide exposure at a named setting) to every episode.
STRESS = {
    "hard": dict(copies=(6, 9), cite_prob=0.0, channel_prob=0.4, noise=1.0, extra_distractor=True),
    "exposure": dict(copies=(1, 3), cite_prob=0.6, channel_prob=1.0, noise=1.0, extra_distractor="exposure"),
}
# Two new world seeds x 24 families = the 48 worlds every setting replays (robustness_stats.py adds six more for its
# 192-world check).
WORLD_SEEDS = [4101, 4202]


def attention_for(copies: tuple[int, int]) -> dict:
    """Per-source-type storyline targets at or above the natural maximum for this repetition level (label-independent)."""
    # Each value is a (low, high) range; the reporter draws a target in it and pads the storyline's documents of that
    # source type up to it with copies, recaps, and reactions, which add volume but no new independent evidence. The
    # aggregator target grows with the maximum number of copies, and h >= 3 uses the loud variant's forum and national
    # targets.
    h = copies[1]
    agg = (max(1, round(2.6 * h)), max(2, round(2.6 * h)) + 2)
    loud = h >= 3
    return {"news": (3, 4), "forum": (5, 6) if loud else (3, 4), "aggregator": agg, "national": (2, 3) if loud else (1, 2),
            "health_office": (1, 2), "notice": (1, 2)}


def setting_name(p: dict) -> str:
    """Short id for a parameter setting."""
    name = f"c{p['copies'][0]}-{p['copies'][1]}_cite{p['cite_prob']}_ch{p['channel_prob']}_n{p['noise']}"
    x = p.get("extra_distractor")
    return name + (f"_x{'rumor' if x is True else x}" if x else "")


def build_setting(p: dict, seeds: list[int] | None = None) -> list:
    """Episodes for one setting: every family of each world seed (WORLD_SEEDS unless given), replayed under parameters p."""
    eps = []
    for ws in seeds or WORLD_SEEDS:
        # The same balanced family plan as the benchmark (12 outbreak and 12 decoy families per seed).
        for fid, ftype, wseed in family_plan(24, ws):
            world = generate_world(f"S{ws}{fid}", ftype, wseed)
            # "quiet" only names the base variant: params overrides all of its reporting parameters, and attention its
            # padding targets. The reporting seed depends only on the world, so every setting replays the same worlds
            # with the same reporting seed.
            eps.append(build_episode(world, "quiet", "test", seed=wseed * 31 + 7, params=p,
                                     attention=attention_for(p["copies"]), tag=setting_name(p)))
    return eps


def all_settings() -> dict:
    """Every swept setting by name: one parameter at a time from BASE, then the copies x citation grid."""
    # Keying by setting_name drops duplicates: BASE appears on every axis, and grid points on the copies or citation
    # axis repeat. 13 one-at-a-time settings plus 9 new grid points = 22.
    settings = {}
    for axis, values in AXES.items():
        for v in values:
            p = {**BASE, axis: v}
            settings[setting_name(p)] = p
    for c in GRID_COPIES:
        for ci in GRID_CITE:
            p = {**BASE, "copies": c, "cite_prob": ci}
            settings[setting_name(p)] = p
    return settings


def llm_set_name(p: dict) -> str:
    """Short folder name of a setting's exported episodes (data/robust/NAME) and LLM runs (results/llm_rob_NAME)."""
    # A stress setting keeps its own name; any other setting is named by how it differs from BASE (e.g.
    # copies6-9_cite0), and BASE itself is "base". Copies are compared as tuples because JSON turns them into lists.
    for name, q in STRESS.items():
        if {**q, "copies": tuple(q["copies"])} == {**p, "copies": tuple(p["copies"])}:
            return name
    diff = []
    if tuple(p["copies"]) != tuple(BASE["copies"]):
        diff.append("copies" + ("0" if p["copies"][1] == 0 else f"{p['copies'][0]}-{p['copies'][1]}"))
    if p["cite_prob"] != BASE["cite_prob"]:
        diff.append(f"cite{p['cite_prob']:g}")
    if p["channel_prob"] != BASE["channel_prob"]:
        diff.append(f"channel{p['channel_prob']:g}")
    if p["noise"] != BASE["noise"]:
        diff.append(f"noise{p['noise']:g}")
    return "_".join(diff) or "base"


def export_setting(p: dict, out: Path) -> None:
    """Write one setting's episodes as a benchmark directory (index.json + episodes/), all in the test split."""
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    index = []
    for ep in build_setting(p):
        (out / "episodes" / f"{ep.episode_id}.json").write_text(json.dumps(ep.to_dict()))
        index.append({"episode_id": ep.episode_id, "family_id": ep.world.family_id, "family_type": ep.world.family_type,
                      "label": ep.world.label, "variant": ep.variant, "split": ep.split, "n_docs": len(ep.docs),
                      "params": {**p, "copies": list(p["copies"])}})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"wrote {len(index)} episodes -> {out}")


def evaluate_setting(args) -> dict:
    """Run every main scripted system on one setting: frozen-threshold metrics and the best recall at each budget."""
    # args is one tuple so that Pool.map can pass it: (setting parameters, frozen thresholds by system).
    p, frozen = args
    t0 = time.time()
    eps = build_setting(p)
    out = {"params": {**p, "copies": list(p["copies"])}, "n_episodes": len(eps),
           "n_events": sum(1 for e in eps for _ in e.world.events), "systems": {}}
    for name in MAIN:
        mk, grid = SYSTEMS[name]
        agg = aggregate(run_many(mk(frozen[name]), eps))
        curve = []
        for th in grid:
            ta = aggregate(run_many(mk(th), eps))
            curve.append((ta["timely_recall"], ta["fa_per_100dd"]))
        # Highest recall among thresholds within each budget, or 0.0 if none fits (no tolerance on the comparison).
        best = {str(b): max([r for r, f in curve if f <= b] or [0.0]) for b in (0.1, 0.5, 1.0)}
        out["systems"][name] = {"frozen": {"threshold": frozen[name], "timely_recall": agg["timely_recall"],
                                           "fa_per_100dd": agg["fa_per_100dd"]},
                                "best_recall_at_fa": best, "curve": curve}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    """Build every setting, evaluate them in parallel, and write results/robustness.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/robustness.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stress", action="store_true",
                    help="evaluate only the stress settings (STRESS) and write results/robustness_stress.json")
    ap.add_argument("--export", action="append", default=[], metavar="SETTING=DIR",
                    help="write one setting's episodes as a benchmark directory (all split 'test') and skip the sweep; "
                         "SETTING is a folder name in data/robust/ (e.g. copies6-9, hard) or a full id such as "
                         "c6-9_cite0.6_ch1.0_n1.0")
    a = ap.parse_args()
    if a.export:
        known = {**all_settings(), **STRESS}
        known.update({llm_set_name(p): p for p in list(known.values())})  # folder names in data/robust/ also work
        for item in a.export:
            name, _, out = item.partition("=")
            if name not in known or not out:
                ap.error(f"--export takes SETTING=DIR with SETTING one of: {', '.join(sorted(known))}")
            export_setting(known[name], Path(out))
        return
    # Thresholds selected on the v1.0 validation split for the prespecified budget; they are not reselected per setting.
    frozen = {k: v["chosen_threshold"] for k, v in json.loads((ROOT / "results/main_results.json").read_text())["systems"].items()}
    settings = STRESS if a.stress else all_settings()
    if a.stress and a.out == str(ROOT / "results/robustness.json"):
        a.out = str(ROOT / "results/robustness_stress.json")
    names = list(settings)
    print(f"{len(names)} settings x {2 * 24} episodes", flush=True)
    # Each setting is one task for the worker pool, which rebuilds its 48 episodes in memory (nothing is written to
    # data/).
    with Pool(a.workers) as pool:
        res = pool.map(evaluate_setting, [(settings[n], frozen) for n in names])
    results = {"base": {**BASE, "copies": list(BASE["copies"])}, "axes": {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in AXES.items()},
               "grid": {"copies": [list(c) for c in GRID_COPIES], "cite_prob": GRID_CITE}, "world_seeds": WORLD_SEEDS,
               "frozen_thresholds": {k: frozen[k] for k in MAIN}, "settings": dict(zip(names, res))}
    Path(a.out).write_text(json.dumps(results, indent=1))
    for n, r in zip(names, res):
        s = r["systems"]
        print(f"{n:34s} " + "  ".join(f"{k[:5]} {s[k]['frozen']['timely_recall']:.2f}/{s[k]['frozen']['fa_per_100dd']:.2f}"
                                       f" b.1={s[k]['best_recall_at_fa']['0.1']:.2f}" for k in MAIN), flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
