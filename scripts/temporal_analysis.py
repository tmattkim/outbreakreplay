"""Timing analyses on saved results (no new runs, no API calls).

  .venv/bin/python scripts/temporal_analysis.py      # -> results/temporal.json

For every system on test and on the rewrite set (the held-out set rewritten by an LLM):
  * recall within 0, 1, 2, and 3 days of the first accurate public claim (the benchmark scores 3 days);
  * the "justified day" of each outbreak: the first day on which a primary source (the setting's own notice or a
    health-office document) or a second independent first-hand observation has been published, which is the earliest
    day a detector that respects provenance could alert; and each detection's delay from that day;
  * recall on slow-growing and fast-growing outbreaks;
  * retractions issued.
LLM agents are scored as run; scripted systems at their thresholds frozen for the prespecified budget.

Reads results/per_episode.json (scripted systems, from run_experiments.py) and each set's LLM summary_test.json, plus
the episodes for the hidden truth. results/temporal.json holds, per set, every event's justified day, the timing
summary of each system, and how many days the justified day falls after the first accurate claim.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outbreakreplay.episode import load_benchmark  # noqa: E402

# Set name -> (benchmark folder, LLM summary file, suffix of the scripted systems' keys in per_episode.json).
SETS = {"test": ("data/v1.0", "results/llm/summary_test.json", ""),
        "heldout_llm": ("data/v1.0-heldout-llm", "results/llm_heldout_llm/summary_test.json", "@heldout_llm")}
SCRIPTED = ["keyword_count", "pipeline", "fixed_workflow", "provenance"]
LLM = ["llm_fixed", "llm_react", "llm_provenance", "llm_provenance_gepa"]
# Source types that count as a primary source: the setting's own notices and the district health office.
PRIMARY = {"notice", "health_office"}


def justified_days(eps) -> dict:
    """(episode_id, event_id) -> justified day and slow flag. Event ids repeat across the variants of a world."""
    out = {}
    for ep in eps:
        for e in ep.world.events:
            # obs_day: for each independent observation (origin), the first day any document carrying it was published.
            obs_day, primary_day = {}, None
            for d in ep.docs:
                for c in d.claims:
                    # Only accurate, first-hand assertions about this outbreak count (not hearsay, denials, or
                    # retractions).
                    if c.about != e.event_id or c.polarity != "assert" or not c.accurate or c.hearsay:
                        continue
                    if d.source_type in PRIMARY:
                        primary_day = d.pub_day if primary_day is None else min(primary_day, d.pub_day)
                    if c.obs_id:
                        obs_day[c.obs_id] = min(obs_day.get(c.obs_id, d.pub_day), d.pub_day)
            # The day a second independent observation became public, then the earlier of that and the primary day.
            # An outbreak with neither has no justified day (None).
            days = sorted(obs_day.values())
            second = days[1] if len(days) > 1 else None
            cands = [x for x in (primary_day, second) if x is not None]
            out[(ep.episode_id, e.event_id)] = {"justified_day": min(cands) if cands else None, "slow": bool(e.slow)}
    return out


def summarize(rows: list[dict], just: dict) -> dict:
    """Timing summary for one system's per-episode rows."""
    evs = [{**ev, "key": (r["episode_id"], ev["event_id"])} for r in rows for ev in r["events"]]
    n = len(evs)
    # Recall within w days of the first accurate claim (delay = first alert day - first signal day; an alert before the
    # first signal has a negative delay and counts). The denominator is every event, while aggregate() leaves out events
    # with no informative signal; test and the rewrite set have none, so "within 3" equals timely recall here.
    within = {w: sum(1 for ev in evs if ev.get("detected") and ev.get("delay") is not None and ev["delay"] <= w) / n
              for w in (0, 1, 2, 3)}
    # Days from the justified day to the first matching alert, over detected outbreaks; a negative value is an alert
    # raised before the evidence justified it.
    from_just, before = [], 0
    for ev in evs:
        j = just[ev["key"]]["justified_day"]
        if ev.get("detected") and ev.get("first_alert_day") is not None and j is not None:
            dlt = ev["first_alert_day"] - j
            from_just.append(dlt)
            before += dlt < 0
    # Timely recall by outbreak growth: slow-burn outbreaks against the rest.
    by_speed = {}
    for speed, flag in (("slow", True), ("fast", False)):
        sel = [ev for ev in evs if just[ev["key"]]["slow"] == flag]
        by_speed[speed] = {"n": len(sel), "timely_recall": sum(ev["timely"] for ev in sel) / len(sel) if sel else None}
    return {"n_events": n, "recall_within_days": within,
            "median_days_after_justified": statistics.median(from_just) if from_just else None,
            "share_detections_before_justified": before / len(from_just) if from_just else None,
            "n_detections": len(from_just), "by_speed": by_speed,
            "n_retractions": sum(r.get("n_retractions", 0) for r in rows)}


def main():
    """Compute the timing summaries for every system on test and the rewrite set and write results/temporal.json."""
    per_episode = json.loads((ROOT / "results/per_episode.json").read_text())
    out = {}
    for key, (data, llm_path, suffix) in SETS.items():
        eps = load_benchmark(ROOT / data, "test")
        just = justified_days(eps)
        # JSON keys must be strings, so (episode id, event id) becomes "episode|event".
        res = {"events": {f"{a}|{b}": v for (a, b), v in just.items()}}
        llm = json.loads((ROOT / llm_path).read_text())
        systems = {}
        for name in SCRIPTED:
            systems[name] = summarize(per_episode[name + suffix], just)
        for name in LLM:
            if name in llm:
                systems[name] = summarize(llm[name]["per_episode"], just)
        res["systems"] = systems
        # How long after the first accurate claim does an alert become justified?
        # The first signal day is a property of the episode, not of the system, so it is read from whichever LLM
        # agents' rows exist (the saved summaries cover all 60 test episodes).
        first = {}
        for name in LLM:
            for r in llm.get(name, {}).get("per_episode", []):
                for ev in r["events"]:
                    first[(r["episode_id"], ev["event_id"])] = ev["first_signal_day"]
        gaps = [just[k]["justified_day"] - first[k] for k in first if just[k]["justified_day"] is not None]
        res["justified_minus_first_signal"] = {"median": statistics.median(gaps), "share_same_day": sum(g <= 0 for g in gaps) / len(gaps),
                                               "share_within_1": sum(g <= 1 for g in gaps) / len(gaps), "n": len(gaps)}
        out[key] = res
    (ROOT / "results/temporal.json").write_text(json.dumps(out, indent=1))
    for key, res in out.items():
        g = res["justified_minus_first_signal"]
        print(f"{key}: justified day minus first signal day: median {g['median']}, same day {g['share_same_day']:.2f}, "
              f"within 1 day {g['share_within_1']:.2f} (n={g['n']})")
        for name, s in res["systems"].items():
            w = s["recall_within_days"]
            print(f"  {name:22s} recall within 0/1/2/3 d: {w[0]:.2f} {w[1]:.2f} {w[2]:.2f} {w[3]:.2f} | median days after justified "
                  f"{s['median_days_after_justified']} | before justified {s['share_detections_before_justified']:.2f} | "
                  f"slow {s['by_speed']['slow']['timely_recall']:.2f} (n={s['by_speed']['slow']['n']}) fast "
                  f"{s['by_speed']['fast']['timely_recall']:.2f} | retractions {s['n_retractions']}")


if __name__ == "__main__":
    # No options; the parser only provides --help.
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
