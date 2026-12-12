"""Which false alerts in the "exposure" stress setting fall on the non-infectious cluster? (no API calls)

  .venv/bin/python scripts/stress_attribution.py      # -> results/stress_attribution.json

Scripted systems are rerun at their thresholds frozen for the prespecified budget; LLM agents are read from their saved
traces (results/llm_rob_exposure/traces). An alert is on the cluster when its district and syndrome match the exposure
storyline and no outbreak in the episode has that district and syndrome.

Reads the exported setting in data/robust/exposure (48 episodes, test split). The output gives, per system, the false
alerts on the cluster, the false alerts elsewhere, and the number of episodes with at least one alert on the cluster.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.runner import run_agent  # noqa: E402
from run_experiments import MAIN, SYSTEMS  # noqa: E402

LLMS = ["llm_fixed", "llm_react", "llm_provenance", "llm_provenance_gepa"]


def attribute(actions, ep) -> tuple[int, int]:
    """(false alerts on the exposure cluster, false alerts elsewhere) for one episode's actions."""
    # In this setting every episode has exactly one extra storyline: the exposure cluster.
    x = ep.extra_distractors[0]
    events = {(e.district, e.syndrome) for e in ep.world.events}
    on = other = 0
    for a in actions:
        if a.get("type") != "alert" or not a.get("valid", True):
            continue
        # Alerts naming an outbreak's district and syndrome are skipped whatever their day. (The scorer counts such an
        # alert raised before onset as false, so these counts can be lower than the scorer's false alert total.)
        key = (a.get("district"), a.get("syndrome"))
        if key in events:
            continue
        if key == (x.district, x.syndrome):
            on += 1
        else:
            other += 1
    return on, other


def main():
    """Attribute every system's false alerts in the exposure stress setting and write results/stress_attribution.json."""
    eps = {e.episode_id: e for e in load_benchmark(ROOT / "data/robust/exposure", "test")}
    # Thresholds selected on the v1.0 validation split for the prespecified budget.
    frozen = {k: v["chosen_threshold"] for k, v in json.loads((ROOT / "results/main_results.json").read_text())["systems"].items()}
    out = {"n_episodes": len(eps), "systems": {}}
    # rows: system -> [(episode, that run's actions)].
    rows = {}
    for name in MAIN:
        mk, _ = SYSTEMS[name]
        rows[name] = [(ep, run_agent(mk(frozen[name]), ep, keep_trace=True)["actions"]) for ep in eps.values()]
    # Saved LLM runs; an agent with fewer than 48 saved runs is counted over the runs that exist (see n_episodes).
    for name in LLMS:
        rows[name] = []
        for f in sorted((ROOT / "results/llm_rob_exposure/traces").glob(f"{name}__*.json")):
            r = json.loads(f.read_text())
            rows[name].append((eps[r["episode_id"]], r["actions"]))
    for name, rs in rows.items():
        per = [attribute(actions, ep) for ep, actions in rs]
        out["systems"][name] = {"n_episodes": len(rs), "fa_on_cluster": sum(o for o, _ in per),
                                "fa_elsewhere": sum(x for _, x in per), "episodes_alerting_on_cluster": sum(o > 0 for o, _ in per)}
    (ROOT / "results/stress_attribution.json").write_text(json.dumps(out, indent=1))
    for name, d in out["systems"].items():
        print(f"{name:22s} episodes alerting on the cluster {d['episodes_alerting_on_cluster']}/{d['n_episodes']}, "
              f"false alerts on it {d['fa_on_cluster']}, elsewhere {d['fa_elsewhere']}")


if __name__ == "__main__":
    # No options; the parser only provides --help.
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
