"""Natural-language trajectory feedback for prompt optimization (GEPA reflection).

Given an episode, the actions an agent took, and the hidden annotations, produce concise textual
feedback on detection, false alerts, evidence errors, and cost. This is the "feedback" input GEPA
uses to propose revised investigation/revision instructions. It reads hidden ground truth, so it
is never shown to the agents. scripts/run_gepa.py computes it for every episode it runs, but only
the development (feedback set) episodes' feedback reaches the reflection model; run_agent.py
--feedback and explore.py print it for a person to read.
"""
from __future__ import annotations

from .episode import Episode


def _origins(ep: Episode, doc_ids: list[str]) -> dict[str, list[str]]:
    """Map each originating observation id to the given documents that carry claims from it."""
    docs = {d.doc_id: d for d in ep.docs}
    out: dict[str, list[str]] = {}
    # Copies, recaps, and hearsay replies carry the obs_id of the observation they repeat, so several cited documents
    # collapse onto one origin here. Documents without claims (background coverage) do not appear at all.
    for did in doc_ids:
        d = docs.get(did)
        if not d:
            continue
        for c in d.claims:
            if c.obs_id:
                out.setdefault(c.obs_id, []).append(did)
    return out


# Background (non-storyline) document kinds, described for feedback on false alerts that cite them.
BACKGROUND_KIND = {
    "routine_illness": "a sports report mentioning players out sick",
    "forum_minor_illness": "an ordinary post about one sick child (no setting named)",
    "sports": "an ordinary sports report",
    "bulletin_routine": "a routine weekly bulletin (levels within expected range)",
    "health_tip": "a general health tip",
    "school_event": "an ordinary school event story",
    "aggregator_ordinary": "a reprint of an ordinary story",
}


def _background_note(ep: Episode, doc_ids: list[str]) -> str:
    """Describe cited documents that carry no storyline claim (background coverage present in every district)."""
    docs = {d.doc_id: d for d in ep.docs}
    bg = [docs[x] for x in doc_ids if x in docs and not docs[x].claims]
    if not bg:
        return ""
    # Count the cited background documents by their plain-language description.
    kinds: dict[str, int] = {}
    for d in bg:
        k = BACKGROUND_KIND.get(d.kind, "an unrelated ordinary document")
        kinds[k] = kinds.get(k, 0) + 1
    desc = "; ".join(f"{n} x {k}" for k, n in kinds.items())
    return (f"  {len(bg)} of the cited documents are background coverage that appears in every district at a steady "
            f"rate and names no common setting ({desc}). Such documents are not evidence of a local cluster, however "
            f"many there are.")


def trajectory_feedback(ep: Episode, actions: list[dict], usage: dict, score_row: dict) -> str:
    """Return natural-language feedback on a trajectory: detections, misses with the independent evidence available in
    time, false alerts traced to their true origins, and cost.

    `actions` are the environment's recorded actions, `usage` its usage counters, and `score_row` the output of
    scoring.score_episode for the same actions (its per-event rows supply detection and timing)."""
    obs = {o.obs_id: o for o in ep.observations}
    truth = ep.truth()
    lines = [f"Episode {ep.episode_id} ({ep.world.label}, reporting variant '{ep.variant}')."]
    # Only valid alerts count, as in scoring; retractions are not used here.
    alerts = [a for a in actions if a["type"] == "alert" and a.get("valid", True)]
    # Part 1, one line per true outbreak. score_episode builds its event rows in the order of truth["events"], so the
    # two lists line up.
    for e, row in zip(truth["events"], score_row["events"]):
        place = f"{e['setting']} ({e['district']}, {e['syndrome']})"
        if not row["has_signal"]:
            lines.append(f"- Outbreak at {place} produced no informative public signal; not counted against you.")
            continue
        # Evidence the agent could have used: documents with an accurate claim asserting this outbreak, published by
        # the timely deadline (first signal day + 3), excluding documents marked as copies. Each entry is labeled with
        # the channel of the claim's observation and sorted by day. A non-copy document can still repeat another's
        # observation (a news story quoting a forum post), and a document whose claims come from different channels
        # appears once per channel.
        indep = sorted({(o.channel, d.pub_day, d.doc_id) for d in ep.docs for c in d.claims
                        if c.about == e["event_id"] and c.accurate and c.polarity == "assert" and c.obs_id
                        for o in [obs[c.obs_id]] if d.pub_day <= e["first_signal_day"] + 3 and d.doc_id not in
                        {x.doc_id for x in ep.docs if x.copy_of}}, key=lambda x: x[1])
        avail = ", ".join(f"{ch} report {did} (day {day})" for ch, day, did in indep[:5]) or "none"
        if row["timely"]:
            lines.append(f"- Detected the outbreak at {place} on day {row['first_alert_day']} "
                         f"(first signal day {row['first_signal_day']}). Good.")
        elif row["detected"]:
            lines.append(f"- Detected the outbreak at {place} late (day {row['first_alert_day']}; deadline day "
                         f"{row['first_signal_day'] + 3}). Independent evidence available in time: {avail}.")
        else:
            lines.append(f"- MISSED the outbreak at {place}. Independent evidence available by day "
                         f"{row['first_signal_day'] + 3}: {avail}.")
    # Part 2, one entry per false alert. The match rule is the scorer's: same district and syndrome as a true outbreak,
    # raised on or after its onset day.
    for a in alerts:
        matched = any(a["district"] == e["district"] and a["syndrome"] == e["syndrome"] and a["day"] >= e["onset_day"]
                      for e in truth["events"])
        if matched:
            continue
        # Trace the cited documents back to their original observations, and describe each origin by its channel and
        # whether it was inaccurate (a false story) or stale (old cases reported as new).
        org = _origins(ep, a.get("evidence", []))
        kinds = {}
        for oid in org:
            o = obs[oid]
            kinds[oid] = f"{o.channel}{' (inaccurate)' if not o.accurate else ''}{' (stale)' if o.stale else ''}"
        # Name the decoy storyline (rumor, misdated, seasonal, distant, or exposure) if one exists for this district and
        # syndrome; otherwise say there was no outbreak there. (An alert raised before a true outbreak's onset also
        # gets that wording.)
        distractor = next((x for x in truth["distractors"] if x["district"] == a["district"] and x["syndrome"] == a["syndrome"]), None)
        why = f"it was a {distractor['kind']} storyline" if distractor else "there was no outbreak there"
        lines.append(f"- FALSE ALERT on day {a['day']} for {a['district']}/{a['syndrome']}: {why}. Your {len(a.get('evidence', []))} "
                     f"cited documents trace to {len(org)} original observation(s): "
                     + "; ".join(f"{oid} = {k}, via {len(v)} doc(s)" for oid, k, v in ((o, kinds[o], org[o]) for o in org)) + ".")
        note = _background_note(ep, a.get("evidence", []))
        if note:
            lines.append(note)
        # Point to the earliest denial or correction for this district and syndrome, whether it appeared before or
        # after the alert, and say if it was archive-only (reachable only by search).
        fixes = [d for d in ep.docs if any(c.polarity in ("deny", "retract") and c.district == a["district"] and c.syndrome == a["syndrome"]
                                           for c in d.claims)]
        if fixes:
            f0 = min(fixes, key=lambda d: d.pub_day)
            lines.append(f"  A {'correction' if any(c.polarity == 'retract' for c in f0.claims) else 'denial'} was published on day "
                         f"{f0.pub_day} ({f0.doc_id}, {f0.source_type}{', archive-only' if not f0.in_feed else ''}).")
    # Part 3: evidence ids that were not yet published when cited (env.submit sets them aside; the count covers every
    # action, retractions included), then the run's tool use.
    bad_ev = score_row.get("invalid_evidence", 0)
    if bad_ev:
        lines.append(f"- {bad_ev} cited document(s) were unavailable at alert time (invalid citations).")
    lines.append(f"- Cost: {usage.get('tool_calls', 0)} tool calls, {usage.get('docs_opened', 0)} documents opened.")
    return "\n".join(lines)
