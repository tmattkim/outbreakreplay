"""Scoring with prespecified event-matching rules.

Matching: an alert matches a true event iff district and syndrome agree and the alert is issued
on or after the event's onset day. Timely detection: first matching alert no later than
first_informative_signal_day + 3 (the first day any document carrying an accurate claim about
the event was published, in the feed or the archive). Every alert that matches no event is a
false alert; retractions never erase false alerts; repeated alerts count toward review workload.
Events with no informative public signal are reported separately and excluded from recall.
"""
from __future__ import annotations

import random
from collections import defaultdict

from .episode import Episode

# Days allowed between the first accurate public report and the first matching alert for the detection to count as
# timely (display.py and the scripts also use 3 for this window).
TIMELY_WINDOW = 3


def score_episode(ep: Episode, actions: list[dict], usage: dict) -> dict:
    """Score one episode's actions against hidden truth: per-event detection, timeliness and delay, false alerts,
    correction-to-retraction times, evidence support, and usage.

    `actions` is the environment's action log (`OutbreakEnv.actions`, each stamped with the day it was submitted) and
    `usage` its usage counters, copied into the row unchanged. Returns one score row; `aggregate` combines rows.
    """
    # Hidden truth: real outbreak events, each with the day its first accurate public report was published.
    truth = ep.truth()
    events = truth["events"]
    docs = {d.doc_id: d for d in ep.docs}
    # Invalid alerts (unknown district or syndrome, flagged by OutbreakEnv.submit) are ignored. Retractions are used
    # only for the retraction count and the correction-to-retraction times below; they never change which alerts
    # are false.
    alerts = [a for a in actions if a["type"] == "alert" and a.get("valid", True)]
    retracts = [a for a in actions if a["type"] == "retract"]
    # District days: the denominator of the false alert rate (3 districts x 14 days = 42 per episode).
    n_dd = len(ep.world.districts) * ep.world.n_days

    # Event matching. An alert matches an event when district and syndrome agree and it was issued on or after onset.
    # Every matching alert is marked as matched (so repeat alerts about a real outbreak are not false), and the first
    # one in submission order (the environment logs actions in time order, so also the earliest by day) decides
    # detection and timeliness.
    ev_rows = []
    matched_alert_ids = set()
    for e in events:
        m = [i for i, a in enumerate(alerts) if a["district"] == e["district"] and a["syndrome"] == e["syndrome"]
             and a["day"] >= e["onset_day"]]
        matched_alert_ids.update(m)
        # None when no document ever described the event accurately; such events are excluded from recall.
        fs = e["first_signal_day"]
        first = alerts[m[0]]["day"] if m else None
        # "timely" is the headline criterion (timely recall). "onset_timely" measures from onset instead and feeds
        # the secondary onset_recall. "delay" is negative when the first matching alert came after onset but before
        # the first accurate report.
        ev_rows.append({
            "event_id": e["event_id"], "has_signal": fs is not None, "first_signal_day": fs, "onset_day": e["onset_day"],
            "detected": first is not None, "first_alert_day": first,
            "timely": first is not None and fs is not None and first <= fs + TIMELY_WINDOW,
            "onset_timely": first is not None and first <= e["onset_day"] + TIMELY_WINDOW,
            "delay": (first - fs) if (first is not None and fs is not None) else None,
        })

    # False alerts: every valid alert that matched no event, including an alert with the correct district and
    # syndrome issued before onset. Retractions are not consulted. Every issued alert is a review request (see
    # review_requests in `aggregate`), so a false alert counts even if it is later retracted, and an agent cannot
    # alert on everything and then withdraw the wrong ones to clean up its false alert count.
    false_alerts = [a for i, a in enumerate(alerts) if i not in matched_alert_ids]

    # Correction-to-revision time for false alerts that coincide with a debunked/corrected distractor.
    # First, for each (district, syndrome), the earliest day a document published a denial or a correction
    # ("retract" polarity) of a storyline. In the generator these claims belong to decoy storylines (a rumor denied
    # by the site, a misdated story corrected by its paper, local statements about a distant outbreak). 99 stands
    # for "not yet", which is later than any day.
    distractor_fix_day = {}
    for d in ep.docs:
        for c in d.claims:
            if c.polarity in ("deny", "retract") and c.about:
                k = (c.district, c.syndrome)
                distractor_fix_day[k] = min(distractor_fix_day.get(k, 99), d.pub_day)
    # Then, for each false alert on such a key, the days from the later of (first public fix, the alert) to the first
    # retraction issued on or after the alert. The time is negative when the agent retracted before any denial or
    # correction was published. False alerts on such a key that were never retracted are counted as unrevised.
    rev_times, unrevised = [], 0
    for a in false_alerts:
        k = (a["district"], a["syndrome"])
        if k not in distractor_fix_day:
            continue
        later = [r for r in retracts if (r["district"], r["syndrome"]) == k and r["day"] >= a["day"]]
        if later:
            rev_times.append(later[0]["day"] - max(distractor_fix_day[k], a["day"]))
        else:
            unrevised += 1

    # Evidence quality (automatic part): are cited docs carrying accurate claims about the matched event?
    # For each alert: ev_support is the share of its evidence documents that carry an accurate asserting claim about
    # the event it matched (0 for false alerts and for alerts with no known evidence ids). ev_indep counts distinct
    # origin observations (obs_id) behind those claims. A copy carries its original's obs_id, so ten reprints of one
    # story count as one origin here, which is the same "count each original source once" idea the SCRIPTED
    # provenance agent uses.
    ev_support, ev_indep = [], []
    for i, a in enumerate(alerts):
        evd = [docs[x] for x in a.get("evidence", []) if x in docs]
        if not evd:
            ev_support.append(0.0)
            ev_indep.append(0)
            continue
        target = None
        if i in matched_alert_ids:
            # The event this alert matched (looked up by district and syndrome; a world has at most one outbreak).
            target = next(e["event_id"] for e in events if e["district"] == a["district"] and e["syndrome"] == a["syndrome"])
        sup = [d for d in evd if target and any(c.about == target and c.accurate and c.polarity == "assert" for c in d.claims)]
        ev_support.append(len(sup) / len(evd))
        ev_indep.append(len({c.obs_id for d in sup for c in d.claims if c.about == target and c.accurate}))

    return {
        "episode_id": ep.episode_id, "family_id": ep.family_id, "family_type": ep.world.family_type,
        "variant": ep.variant, "label": ep.world.label, "district_days": n_dd,
        "events": ev_rows, "n_alerts": len(alerts), "n_false_alerts": len(false_alerts),
        "false_alert_days": [a["day"] for a in false_alerts],
        "n_retractions": len(retracts), "revision_times": rev_times, "unrevised_false_alerts": unrevised,
        "evidence_support": ev_support, "evidence_independent_origins": ev_indep,
        "invalid_evidence": sum(len(a.get("evidence_unavailable", [])) for a in actions),
        "usage": dict(usage),
    }


def aggregate(rows: list[dict]) -> dict:
    """Aggregate episode score rows into benchmark metrics: timely recall, false alerts per 100 district days, delay,
    workload, evidence quality and cost.

    Rates are pooled over all rows (total false alerts over total district days, timely detections over all events
    with a public signal), not averaged per episode. Recalls are 0 when no event had a signal; the delay, evidence
    and retraction metrics are None when there is nothing to average.
    """
    evs = [e for r in rows for e in r["events"]]
    # Recall denominators use only events that some document described accurately; an outbreak nobody reported
    # cannot be detected from public text, so it is counted in n_events_no_signal instead.
    with_sig = [e for e in evs if e["has_signal"]]
    dd = sum(r["district_days"] for r in rows)
    fa = sum(r["n_false_alerts"] for r in rows)
    delays = [e["delay"] for e in with_sig if e["delay"] is not None]
    sup = [x for r in rows for x in r["evidence_support"]]
    indep = [x for r in rows for x in r["evidence_independent_origins"]]
    rev = [x for r in rows for x in r["revision_times"]]
    unrev = sum(r["unrevised_false_alerts"] for r in rows)
    n = max(len(rows), 1)
    # Sum the environment's usage counters over episodes. Missing keys read as 0, so the LLM token and cost
    # entries are 0 for the scripted systems.
    u = defaultdict(float)
    for r in rows:
        for k, v in r["usage"].items():
            u[k] += v
    return {
        "n_episodes": len(rows),
        "n_events": len(evs),
        "n_events_no_signal": len(evs) - len(with_sig),
        # Timely recall: share of signalled outbreaks whose first matching alert came within TIMELY_WINDOW days of
        # the first accurate report. any_recall drops the time limit; onset_recall measures the window from onset.
        "timely_recall": sum(e["timely"] for e in with_sig) / max(len(with_sig), 1),
        "any_recall": sum(e["detected"] for e in with_sig) / max(len(with_sig), 1),
        "onset_recall": sum(e["onset_timely"] for e in with_sig) / max(len(with_sig), 1),
        # False alert rate (per 100 district days), the quantity the budgets limit: 1.0 for the prespecified budget
        # and 0.1 for the strict budget. "false_alerts" is the raw count (false alerts total).
        "fa_per_100dd": 100 * fa / max(dd, 1),
        "false_alerts": fa,
        # Workload: every alert, true or false, is one request for review.
        "review_requests": sum(r["n_alerts"] for r in rows),
        # Upper median when the number of delays is even.
        "median_delay": sorted(delays)[len(delays) // 2] if delays else None,
        "mean_delay": sum(delays) / len(delays) if delays else None,
        "evidence_support": sum(sup) / len(sup) if sup else None,
        "evidence_indep_origins": sum(indep) / len(indep) if indep else None,
        # Among false alerts on a (district, syndrome) that later got a public denial or correction: the share the
        # agent retracted, and the mean correction-to-retraction time.
        "retracted_frac": (len(rev) / (len(rev) + unrev)) if (rev or unrev) else None,
        "mean_revision_time": (sum(rev) / len(rev)) if rev else None,
        "tool_calls_per_ep": u["tool_calls"] / n,
        "docs_opened_per_ep": u["docs_opened"] / n,
        "docs_crawled_per_ep": u["docs_crawled"] / n,
        "chars_read_per_ep": u["chars_read"] / n,
        "llm_tokens_per_ep": (u["prompt_tokens"] + u["completion_tokens"]) / n,
        "llm_cost_usd": u["cost_usd"],
    }


def bootstrap_ci(rows: list[dict], metric: str, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI from a cluster bootstrap over scenario families.

    `metric` is any key of `aggregate`'s output. Returns (lower, upper), or (nan, nan) if the metric was None in
    every resample.
    """
    # A family is one hidden world. Its reporting variants share the same truth, so their scores are correlated;
    # resampling whole families (with replacement) keeps that correlation inside each resample.
    fams = defaultdict(list)
    for r in rows:
        fams[r["family_id"]].append(r)
    keys = sorted(fams)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in fams[k]]
        v = aggregate(sample)[metric]
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    # Percentile interval: the values at the 2.5% and 97.5% positions of the sorted resampled metrics.
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
