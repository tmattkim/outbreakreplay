"""Export showcase episodes, agent traces, and results into demo/data.js for the replay dashboard.

Usage:
  .venv/bin/python scripts/export_demo.py                 # default showcase episodes
  .venv/bin/python scripts/export_demo.py --episodes F17-loud F04-loud_uncited F03-loud

Reads chosen thresholds from results/main_results.json; recomputes audits live on the benchmark so the
numbers shown always match data/v1.0. If results/llm_demo_traces.json exists (rows in run_agent(...,
keep_trace=True) format, optionally with 'day_logs'), LLM agent traces are attached to their episodes.

Episodes come from data/v1.0 (any split). Each showcase episode is rerun with the four main scripted systems at their
frozen thresholds. An episode that has saved LLM traces but is not in the showcase list is added to it. The script
also gathers, when the files exist: operating curves (results/curves.json and each LLM results folder's
confidence_sweep.json), LLM summaries, strict-budget points, the robustness sweep (results/robustness.json), the GEPA
log (results/gepa/log.json), the error analysis, and the audit history. It writes demo/data.js, a single
`window.DEMO = {...};` assignment that demo/index.html loads, so the dashboard works offline. --no-audit skips the
live audits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.agents import FixedWorkflowAgent, KeywordCountAgent, PipelineAgent, ProvenanceAgent  # noqa: E402
from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.runner import run_agent  # noqa: E402

# (episode id, title, blurb) for each default showcase episode, as shown in the dashboard's episode picker.
DEFAULT_EPISODES = [
    ("F17-loud", "Rumor, loud coverage", "A customer's false post about a bakery is echoed by aggregators and a news story, a second customer repeats the claim, and the bakery denies it the next day."),
    ("F04-loud_uncited", "True outbreak, loud & uncited copies", "A real foodborne cluster; copies rarely cite their source, so provenance must be inferred from witnesses and quotes."),
    ("F03-loud", "Misdated report + correction", "A paper reports an old cluster as current; aggregators copy it; the paper corrects it but the copies are never fixed."),
]
SYSTEM_LABELS = {"keyword_count": "Keyword count", "pipeline": "Extract-dedup-anomaly pipeline",
                 "fixed_workflow": "Fixed retrieve-verify workflow", "provenance": "Scripted provenance agent"}
MAKERS = {"keyword_count": KeywordCountAgent, "pipeline": PipelineAgent, "fixed_workflow": FixedWorkflowAgent,
          "provenance": ProvenanceAgent}


def storyline_id(ep) -> str:
    """Return the id of the episode's main storyline (its outbreak, or else its first distractor)."""
    return ep.world.events[0].event_id if ep.world.events else ep.world.distractors[0].distractor_id


def storyline_key(ep) -> tuple[str, str, str | None]:
    """Return (district, syndrome, setting) for the episode's main storyline."""
    if ep.world.events:
        e = ep.world.events[0]
        return e.district, e.syndrome, e.setting
    x = ep.world.distractors[0]
    return x.district, x.syndrome, x.setting


def export_episode(ep, thresholds: dict, llm_rows: list[dict], title: str, blurb: str) -> dict:
    """Build the dashboard payload for one episode: documents, hidden annotations, provenance graph, truth, and per-
    system traces."""
    sid = storyline_id(ep)
    dist, syn, setting = storyline_key(ep)
    truth = ep.truth()
    # docs: the public view of every document. ann: hidden annotations (storyline, copy and correction links, claims)
    # for documents that carry claims or belong to a storyline; agents never see these.
    docs, ann = [], {}
    for d in ep.docs:
        docs.append({"id": d.doc_id, "day": d.pub_day, "src": d.source_name, "sid": d.source_id, "type": d.source_type,
                     "title": d.title, "body": d.body, "cites": d.citations, "feed": d.in_feed})
        if d.claims or d.about:
            ann[d.doc_id] = {
                "about": d.about, "kind": d.kind, "copy_of": d.copy_of, "corrects": d.corrects,
                "storyline": d.about == sid,
                "claims": [{"pol": c.polarity, "acc": c.accurate, "obs": c.obs_id, "hearsay": c.hearsay,
                            "witness": c.witness, "role": c.witness_role, "kind": c.kind} for c in d.claims],
            }
    # provenance graph over the storyline
    # Nodes: the storyline's claim-bearing documents and the hidden observations they originate from. Edges point from
    # a document to its original ("copy", hidden), to documents it publicly cites ("cites", skipping a cite of its own
    # original, which is already drawn as "copy"), to the document it corrects ("corrects"), and, for documents that
    # are not copies, to the observations behind their claims ("origin").
    node_docs = [d for d in ep.docs if d.about == sid and d.claims]
    ids = {d.doc_id for d in node_docs}
    obs = {o.obs_id: o for o in ep.observations if o.about == sid}
    used_obs = set()
    edges = []
    for d in node_docs:
        if d.copy_of and d.copy_of in ids:
            edges.append({"from": d.doc_id, "to": d.copy_of, "rel": "copy"})
        for c in d.citations:
            if c in ids and c != d.copy_of:
                edges.append({"from": d.doc_id, "to": c, "rel": "cites"})
        if d.corrects and d.corrects in ids:
            edges.append({"from": d.doc_id, "to": d.corrects, "rel": "corrects"})
        if not d.copy_of:
            for c in d.claims:
                if c.obs_id in obs:
                    edges.append({"from": d.doc_id, "to": c.obs_id, "rel": "origin"})
                    used_obs.add(c.obs_id)
    # An observation is drawn as a denial if any storyline document carries a denying claim from it.
    stance = {c.obs_id: "denial" for d in node_docs for c in d.claims if c.obs_id in obs and c.polarity == "deny"}
    graph = {
        "docs": [{"id": d.doc_id, "day": d.pub_day, "type": d.source_type, "title": d.title, "src": d.source_name,
                  "copy": bool(d.copy_of), "feed": d.in_feed,
                  "pol": d.claims[0].polarity if d.claims else None} for d in node_docs],
        "obs": [{"id": o.obs_id, "day": o.day, "channel": o.channel, "witness": o.witness, "accurate": o.accurate,
                 "stale": o.stale, "count": o.count, "role": o.witness_role, "setting": o.setting,
                 "stance": stance.get(o.obs_id, "report")} for o in obs.values() if o.obs_id in used_obs],
        "edges": edges,
    }
    # Rerun each scripted system at its frozen threshold; LLM agents use their saved runs (no threshold).
    systems = {}
    for name, maker in MAKERS.items():
        th = thresholds[name]
        row = run_agent(lambda: maker(th), ep, keep_trace=True)
        systems[name] = _system_payload(name, SYSTEM_LABELS[name], th, row)
    for row in llm_rows:
        name = row.get("agent", "llm")
        systems[name] = _system_payload(name, f"LLM agent: {name}", None, row)
    # Daily background clinic visits for the storyline's district and syndrome; the dashboard's epidemic curve stacks
    # the outbreak's cases on top of them.
    bg = ep.world.background.get(f"{dist}|{syn}", [])
    return {
        "id": ep.episode_id, "title": title, "blurb": blurb, "family_type": ep.world.family_type, "variant": ep.variant,
        "label": ep.world.label, "n_days": ep.world.n_days, "start_date": ep.world.start_date, "region": ep.world.region,
        "directory": ep.directory(), "docs": docs, "ann": ann,
        "truth": {"label": truth["label"], "events": truth["events"], "distractors": truth["distractors"],
                  "storyline": {"id": sid, "district": dist, "syndrome": syn, "setting": setting},
                  "background": bg},
        "graph": graph, "systems": systems,
    }


def _system_payload(name: str, label: str, th, row: dict) -> dict:
    """Convert one system's run row into the dashboard format (actions, tool trace without feed events, snapshots).
    `th` is the scripted threshold, or None for an LLM agent."""
    trace = []
    for t in row.get("trace", []):
        # The feed is shown separately, so feed events are dropped; each call keeps at most 10 result ids to keep
        # data.js small.
        if t["tool"] == "feed":
            continue
        trace.append({"day": t["day"], "tool": t["tool"], "args": t["args"], "ids": t["result_ids"][:10], "note": t.get("note", "")})
    return {
        "name": name, "label": label, "threshold": th,
        "actions": [{k: a.get(k) for k in ("day", "type", "district", "syndrome", "setting", "confidence", "evidence", "rationale")}
                    for a in row.get("actions", [])],
        "trace": trace, "snapshots": row.get("snapshots", []), "day_logs": row.get("day_logs", []),
        "n_false_alerts": row.get("n_false_alerts"), "events": row.get("events", []),
        "usage": row.get("usage", {}),
    }


def live_audit(eps) -> dict:
    """Recompute the audit numbers on the benchmark so the dashboard always matches the data: validator pass counts,
    the time leak property test, label leak AUCs, and a 200-permutation test for the metadata classifier."""
    from outbreakreplay import audit as A
    out = {}
    t = time.time()
    fc = A.factual_consistency(eps)
    out["factual"] = {"docs_all_pass": fc["docs_all_pass"], "docs": fc["docs"], "docs_with_claims": fc["docs_with_claims"]}
    tl = A.temporal_leakage(eps)
    out["temporal"] = tl
    ll = A.label_leakage(eps)
    out["label_leakage"] = ll
    if hasattr(A, "leakage_permutation_test"):
        out["permutation"] = A.leakage_permutation_test(eps, n_perm=200)
    out["seconds"] = round(time.time() - t, 1)
    return out


def load_llm_rows() -> list[dict]:
    """Load optional LLM-agent traces from results/llm_demo_traces.json (an empty list if the file is absent)."""
    p = ROOT / "results" / "llm_demo_traces.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    rows = []
    # collect_llm_demo_traces.py writes a list of rows. A dict keyed by episode id (a list of rows or one row per key)
    # is also accepted; rows without an episode id are dropped.
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list):
                rows += [dict(r, episode_id=r.get("episode_id", k)) for r in v]
            elif isinstance(v, dict) and ("actions" in v or "trace" in v):
                rows.append(dict(v, episode_id=v.get("episode_id", k)))
    return [r for r in rows if isinstance(r, dict) and r.get("episode_id")]


def main():
    """Run the systems on the showcase episodes and write demo/data.js with episodes, results, curves, and audits."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="*", default=None)
    ap.add_argument("--no-audit", action="store_true")
    a = ap.parse_args()
    res = json.loads((ROOT / "results" / "main_results.json").read_text())
    # Thresholds selected on validation for the prespecified budget and frozen.
    thresholds = {k: res["systems"][k]["chosen_threshold"] for k in MAKERS}
    all_eps = load_benchmark(ROOT / "data" / "v1.0")
    by_id = {e.episode_id: e for e in all_eps}
    # Episodes given with --episodes use their id as the title and have no blurb.
    showcase = DEFAULT_EPISODES if not a.episodes else [(e, e, "") for e in a.episodes]
    llm_rows = load_llm_rows()
    # Episodes with saved LLM runs that are not in the showcase are appended once each, in file order.
    extra = [r["episode_id"] for r in llm_rows if r["episode_id"] not in {s[0] for s in showcase} and r["episode_id"] in by_id]
    for eid in dict.fromkeys(extra):
        showcase = list(showcase) + [(eid, f"{eid} (LLM run)", "Episode with an LLM agent trace.")]
    episodes = []
    for eid, title, blurb in showcase:
        ep = by_id[eid]
        rows = [r for r in llm_rows if r["episode_id"] == eid]
        episodes.append(export_episode(ep, thresholds, rows, title, blurb))
        print("exported", eid, "systems:", list(episodes[-1]["systems"]))
    # Results table: the parts of main_results.json the dashboard shows (val_sweep is used below, then dropped).
    slim_sys = {}
    for k, v in res["systems"].items():
        slim_sys[k] = {kk: v[kk] for kk in ("chosen_threshold", "test", "test_ci95", "by_variant", "negatives_by_family",
                                            "fresh_test", "fresh_test_ci95", "heldout_test", "heldout_llm_test",
                                            "val_sweep") if kk in v}
    # Curve keys follow curves.json: "<system>" for test and "<system>@<set>" for another set.
    curves = json.loads((ROOT / "results" / "curves.json").read_text())
    # LLM agents: metrics on test and on held-out LLM-rendered text, and approximate curves from a post hoc cutoff on
    # their self-reported alert confidence (scripts/llm_confidence_sweep.py).
    llm_sets = {"": "llm", "@heldout_llm": "llm_heldout_llm", "@heldout": "llm_heldout"}
    # strict_val: "<system>[@set]" -> the operating point at the strict budget (0.1) with the threshold or confidence
    # cutoff chosen on validation.
    strict_val = {}
    for suffix, folder in llm_sets.items():
        sp = ROOT / "results" / folder / "summary_test.json"
        if sp.exists():
            for k, v in json.loads(sp.read_text()).items():
                row = slim_sys.setdefault(k, {"split": "test", "n_episodes": v["n_episodes"], "model": v["model"]})
                # run_llm.py stores every set's aggregate under "test"; file it under the set's key here.
                key = {"": "test", "@heldout_llm": "heldout_llm_test", "@heldout": "heldout_test"}[suffix]
                row[key] = v["test"]
                if suffix == "":
                    row["test_ci95"] = v["ci95"]
                    row["negatives_by_family"] = v["negatives_by_family"]
        sw_p = ROOT / "results" / folder / "confidence_sweep.json"
        if sw_p.exists():
            for k, v in json.loads(sw_p.read_text())["agents"].items():
                # The dashboard's curve tooltip shows the "threshold" field, here the confidence cutoff as text.
                curves[k + suffix] = [{"fa_per_100dd": p["fa_per_100dd"], "timely_recall": p["timely_recall"],
                                       "threshold": f"confidence >= {p['cutoff']:.2f}"} for p in v["points"]]
                if "val_selected" in v:
                    strict_val[k + suffix] = v["val_selected"]["0.1"]
    # scripted systems at the strict budget with the threshold chosen on validation
    # (the same rule as run_experiments.add_strict: highest validation recall within 0.1, ties to the higher threshold,
    # the highest threshold swept if none fits; the point is then read from each set's curve at that threshold)
    for k, v in res["systems"].items():
        vs = v["val_sweep"]
        ok = [p for p in vs if p["fa_per_100dd"] <= 0.1]
        th = max(ok, key=lambda p: (p["timely_recall"], p["threshold"]))["threshold"] if ok else max(p["threshold"] for p in vs)
        for suffix in ("", "@fresh", "@heldout", "@heldout_llm"):
            pt = next((p for p in curves.get(k + suffix, []) if abs(p["threshold"] - th) < 1e-9), None)
            if pt:
                strict_val[k + suffix] = {"cutoff": th, "timely_recall": pt["timely_recall"], "fa_per_100dd": pt["fa_per_100dd"]}
    for k in slim_sys:
        slim_sys[k].pop("val_sweep", None)
    # robustness sweep: best recall at <= 0.1 FA for every system on every one-at-a-time setting (LLM agents from their
    # confidence-cutoff curves on the exported setting)
    # These are best points on each setting's own curve (not cutoffs chosen on validation). The copies x citation grid
    # settings are not exported.
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_robustness import llm_set_name
    robust = {}
    rob_p = ROOT / "results" / "robustness.json"
    if rob_p.exists():
        rob = json.loads(rob_p.read_text())
        base = rob["base"]
        for axis, vals in rob["axes"].items():
            pts = []
            for v in vals:
                p = {**base, axis: v}
                # The setting's key in robustness.json, built as run_robustness.setting_name does (no extra decoy here).
                name = f"c{p['copies'][0]}-{p['copies'][1]}_cite{p['cite_prob']}_ch{p['channel_prob']}_n{p['noise']}"
                st = rob["settings"][name]["systems"]
                label = f"{v[0]}-{v[1]}" if isinstance(v, list) else f"{v}"
                row = {"label": label, **{k: st[k]["best_recall_at_fa"]["0.1"] for k in st}}
                # JSON turned the copies tuple into a list; llm_set_name compares it with BASE's tuple, so convert back.
                sw_p = ROOT / "results" / f"llm_rob_{llm_set_name({**p, 'copies': tuple(p['copies'])})}" / "confidence_sweep.json"
                if sw_p.exists():
                    for k, sv in json.loads(sw_p.read_text())["agents"].items():
                        row[k] = sv["best_within"]["0.1"]["timely_recall"]
                pts.append(row)
            robust[axis] = pts
    # GEPA: every candidate's validation result and the seed and best policies
    # Per candidate: total validation score (timely detections minus 0.5 per false alert, summed over episodes), false
    # alerts, and timely detections. pareto_results is keyed by candidate id as a string after the JSON round trip.
    gepa = {}
    g_p = ROOT / "results" / "gepa" / "log.json"
    if g_p.exists():
        g = json.loads(g_p.read_text())
        pr = g["pareto_results"]
        cands = [{"cid": c["cid"], "parent": c["parent"], "iteration": c["iteration"], "score": sum(c["pareto_scores"]),
                  "false_alerts": sum(r["n_false_alerts"] for r in pr[str(c["cid"])]),
                  "hits": sum(1 for r in pr[str(c["cid"])] for e in r["events"] if e["has_signal"] and e["timely"])}
                 for c in g["candidates"]]
        gepa = {"candidates": cands, "best": g["best"], "spent_usd": g["spent_usd"], "iterations": len(g["iterations"]),
                "accepted": sum(1 for i in g["iterations"] if i["accepted"]),
                "seed_policy": g["candidates"][0]["text"],
                "best_policy": next(c["text"] for c in g["candidates"] if c["cid"] == g["best"]),
                "n_val_events": sum(1 for r in pr["0"] for e in r["events"] if e["has_signal"])}
    # False alert causes (grouped) and miss reasons on test and the rewrite set (scripts/error_analysis.py).
    ea_p = ROOT / "results" / "error_analysis.json"
    errors = json.loads(ea_p.read_text()) if ea_p.exists() else {}
    errors = {s: {k: {"by_group": v["by_group"], "n": v["n_false_alerts"], "misses": v["misses"]} for k, v in d.items()}
              for s, d in errors.items() if s in ("test", "heldout_llm")}
    hist_p = ROOT / "results" / "audit_history.json"
    audit_hist = json.loads(hist_p.read_text()) if hist_p.exists() else {}
    audit = {} if a.no_audit else live_audit(all_eps)
    if audit:
        print("audit:", {k: v for k, v in audit.items() if k != "temporal"}, audit.get("temporal"))
    # Benchmark facts for the Environment tab. fresh_name_overlap is [district names shared with the fresh set, district
    # names in the fresh set], a check that a new seed draws new names.
    bench = {"n_episodes": len(all_eps), "n_families": len({e.family_id for e in all_eps}),
             "n_variants": len({e.variant for e in all_eps}),
             "docs_per_episode": round(sum(len(e.docs) for e in all_eps) / len(all_eps), 1),
             "n_docs": sum(len(e.docs) for e in all_eps),
             "splits": {s: sum(1 for e in all_eps if e.split == s) for s in ("dev", "val", "test")}}
    fresh_dir = ROOT / "data" / "v1.0-fresh"
    if fresh_dir.exists():
        fresh_eps = load_benchmark(fresh_dir)
        a_names = {d.name for e in all_eps for d in e.world.districts}
        b_names = {d.name for e in fresh_eps for d in e.world.districts}
        bench["fresh_name_overlap"] = [len(a_names & b_names), len(b_names)]
        bench["n_place_names"] = len({p for e in all_eps for d in e.world.districts for ps in d.places().values() for p in ps})
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M"), "benchmark": bench, "episodes": episodes,
               "results": {"protocol": res.get("protocol", {}), "systems": slim_sys}, "curves": curves,
               "audit": audit, "audit_history": audit_hist, "has_llm": bool(llm_rows), "strict_val": strict_val,
               "robust": robust, "gepa": gepa, "errors": errors}
    # A script that assigns a global (rather than a .json file): index.html loads it with a plain <script src="data.js">
    # tag, which works when the page is opened from disk.
    out = ROOT / "demo" / "data.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("window.DEMO = " + json.dumps(payload, default=str) + ";\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
