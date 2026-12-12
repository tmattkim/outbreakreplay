"""Error analysis: what every false alert rested on, and why outbreaks were missed, for every system and evaluation set.

  .venv/bin/python scripts/error_analysis.py            # -> results/error_analysis.json (free: no model calls)

Scripted systems are re-run at their frozen thresholds (results/main_results.json); LLM agents are read from their saved
traces (results/llm*/traces). Each false alert gets one cause, checked in this order, from its cited documents and the
hidden truth:
  outbreak_mismatch   it cites the real outbreak's coverage but names the wrong syndrome or district, or alerts before onset
  decoy:<kind>        it cites coverage of a decoy storyline (rumor, misdated, seasonal, distant); the minor second decoy
                      in another district counts too. 'resolvable' marks decoy alerts raised after a denial or correction of
                      that storyline was already published
  background_bulletin it cites no storyline document and cites a routine weekly bulletin
  background_other    it cites no storyline document (sports reports of players out sick, posts about one sick child, ...)
  no_evidence         it cites nothing
Each missed or late outbreak is classified by whether the system ever saw the outbreak's coverage in time (in its feed,
in search results, or opened) and whether it alerted later.

Options: --sets test,heldout_llm limits the evaluation sets (names in SETS; a set whose data folder is missing is
skipped), and --out writes elsewhere. Only the test split of each set is used. An LLM agent is included on a set only
when its saved traces cover every episode. The output maps set -> system -> counts (false alerts by cause and by group,
decoy alerts that were resolvable, false alerts later retracted, and misses by reason).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.runner import run_agent  # noqa: E402
from run_experiments import MAIN, SYSTEMS  # noqa: E402

SETS = {  # name: (benchmark dir, LLM results dir)
    "test": ("data/v1.0", "results/llm"),
    "heldout": ("data/v1.0-heldout", "results/llm_heldout"),
    "heldout_llm": ("data/v1.0-heldout-llm", "results/llm_heldout_llm"),
    "rob_base": ("data/robust/base", "results/llm_rob_base"),
    "rob_copies0": ("data/robust/copies0", "results/llm_rob_copies0"),
    "rob_copies6-9": ("data/robust/copies6-9", "results/llm_rob_copies6-9"),
    "rob_channel0.4": ("data/robust/channel0.4", "results/llm_rob_channel0.4"),
}
# Substrings of document kinds that resolve a decoy storyline (news_denial, notice_denial, news_correction).
RESOLVING_KINDS = ("denial", "correction")


def classify_false_alert(ep, a: dict, docs: dict) -> tuple[str, bool]:
    """Return (cause, resolvable) for one false alert, using the first matching rule in the module docstring's order.
    `docs` maps document id -> DocSpec for the episode; `a` is the alert action (its evidence ids are documents the
    agent cited)."""
    ev = [docs[x] for x in (a.get("evidence") or []) if x in docs]
    # Storylines (hidden `about` ids) of the cited documents: an outbreak event id or a decoy (distractor) id.
    about = {d.about for d in ev if d.about}
    events = {e.event_id: e for e in ep.world.events}
    # Decoys: the world's main and minor distractors plus any stress-setting extra (a rumor or the exposure cluster).
    decoys = {x.distractor_id: x for x in ep.world.distractors + list(getattr(ep, "extra_distractors", []) or [])}
    # The alert is false yet cites real outbreak coverage, so it named the wrong district or syndrome or came before
    # onset.
    if about & set(events):
        return "outbreak_mismatch", False
    # The first decoy in the order the alert cites its evidence; iterating the set `about` would make the choice depend
    # on Python's hash seed when an alert cites documents about two decoys.
    hit = [decoys[d.about] for d in ev if d.about in decoys]
    if hit:
        x = hit[0]
        # Resolvable: a denial or correction of this decoy had already been published (archive or feed) by the alert
        # day.
        resolvable = any(d.about == x.distractor_id and d.pub_day <= a["day"] and any(k in d.kind for k in RESOLVING_KINDS)
                         for d in ep.docs)
        return f"decoy:{x.kind}", resolvable
    if not ev:
        return "no_evidence", False
    # No cited document belongs to a storyline, so the alert rested on ordinary background coverage.
    if any(d.kind == "bulletin_routine" for d in ev):
        return "background_bulletin", False
    return "background_other", False


def classify_miss(ep, row: dict, ev_row: dict, docs: dict) -> str:
    """Return why an outbreak was missed or detected late: never_seen, seen_not_alerted, or late (alerted after the
    window). `row` is the run's score row with its tool trace; `ev_row` is the event's entry in row["events"]."""
    e = next(x for x in ep.world.events if x.event_id == ev_row["event_id"])
    # The last day on which an alert would still have been timely (scoring.TIMELY_WINDOW is 3 days).
    deadline = ev_row["first_signal_day"] + 3
    # The outbreak's coverage published by the deadline (any document whose hidden storyline is this event).
    story = {d.doc_id for d in ep.docs if d.about == e.event_id and d.pub_day <= deadline}
    # Every document id the system was shown by the deadline: feed cards, search results, opened documents, citation
    # links, and source histories. Note that env.new_documents() (the crawler used by keyword counting and the
    # pipeline) writes no trace entry, so for those systems only feed cards count as seen.
    seen = set()
    for t in row.get("trace") or []:
        if t["day"] <= deadline and t["tool"] in ("feed", "search", "open_document", "follow_citations", "source_history",
                                                   "new_documents"):
            seen |= set(t.get("result_ids") or [])
    # A detected event that is not timely was alerted after the window.
    if ev_row["detected"]:
        return "late"
    return "seen_not_alerted" if story & seen else "never_seen"


def analyze(rows: list[dict], eps: dict) -> dict:
    """Aggregate false-alert causes and miss reasons over a system's runs. `rows` are score rows with actions (and a
    tool trace for the miss analysis); `eps` maps episode id -> Episode."""
    causes, resolvable, retracted, misses = Counter(), 0, 0, Counter()
    n_fa = 0
    for row in rows:
        ep = eps[row["episode_id"]]
        docs = {d.doc_id: d for d in ep.docs}
        events = ep.world.events
        retracts = {(a["district"], a["syndrome"]) for a in row["actions"] if a["type"] == "retract"}
        for a in row["actions"]:
            # Same rule as scoring.score_episode: a valid alert is false unless it names an outbreak's district and
            # syndrome on or after its onset day.
            if a["type"] != "alert" or not a.get("valid", True):
                continue
            if any(a["district"] == e.district and a["syndrome"] == e.syndrome and a["day"] >= e.onset_day for e in events):
                continue
            n_fa += 1
            c, r = classify_false_alert(ep, a, docs)
            causes[c] += 1
            resolvable += r
            # Counted as retracted if the run retracted that district and syndrome at any point in the episode.
            retracted += (a["district"], a["syndrome"]) in retracts
        # Misses: outbreaks with an informative public signal that were not alerted in time (the timely recall misses).
        for ev_row in row["events"]:
            if ev_row["has_signal"] and not ev_row["timely"]:
                misses[classify_miss(ep, row, ev_row, docs)] += 1
    # Collapse decoy:<kind> and background_* causes into "decoy" and "background" for the summary.
    by_group = Counter()
    for c, n in causes.items():
        by_group["decoy" if c.startswith("decoy") else "background" if c.startswith("background") else c] += n
    return {"n_false_alerts": n_fa, "causes": dict(causes), "by_group": dict(by_group), "decoy_resolvable": resolvable,
            "retracted": retracted, "misses": dict(misses), "n_episodes": len(rows)}


def main():
    """Analyze every available system on every available set and write results/error_analysis.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/error_analysis.json"))
    ap.add_argument("--sets", default=",".join(SETS))
    a = ap.parse_args()
    # Thresholds selected on validation for the prespecified budget (1.0 false alert per 100 district days).
    frozen = {k: v["chosen_threshold"] for k, v in json.loads((ROOT / "results/main_results.json").read_text())["systems"].items()}
    out = {}
    for name in a.sets.split(","):
        data, llm_dir = SETS[name]
        if not (ROOT / data / "index.json").exists():
            continue
        eps = {e.episode_id: e for e in load_benchmark(ROOT / data, "test")}
        res = {}
        # Scripted systems: rerun at the frozen threshold, keeping the tool trace for the miss analysis.
        for sysname in MAIN:
            rows = [run_agent(SYSTEMS[sysname][0](frozen[sysname]), ep, keep_trace=True) for ep in eps.values()]
            res[sysname] = analyze(rows, eps)
        # LLM agents: saved runs named <agent>__<episode>.json, used only if every episode of the set is present.
        traces = ROOT / llm_dir / "traces"
        if traces.exists():
            agents = sorted({p.stem.split("__")[0] for p in traces.glob("*.json")})
            for ag in agents:
                rows = [json.loads(p.read_text()) for p in sorted(traces.glob(f"{ag}__*.json"))]
                rows = [r for r in rows if r["episode_id"] in eps]
                if len(rows) == len(eps):
                    res[ag] = analyze(rows, eps)
        out[name] = res
        print(name, {k: (v["n_false_alerts"], v["by_group"], v["misses"]) for k, v in res.items()}, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
