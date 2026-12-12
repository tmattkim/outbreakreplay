"""Plain-text views shared by the command-line tools (scripts/run_agent.py, scripts/explore.py).

Everything here is for humans reading a terminal; agents never see it. Functions that reveal hidden truth say so in
their name (`truth_lines`, `result_lines`).
"""
from __future__ import annotations

import textwrap

from .episode import Episode

# Display labels for the three syndromes.
SYN_SHORT = {"gastrointestinal": "GI", "respiratory": "respiratory", "rash_fever": "rash/fever"}
# Spellings a person may type for a syndrome in scripts/explore.py (e.g. "alert D1 gi ..."), mapped to the
# canonical names the environment accepts.
SYN_ALIASES = {"gi": "gastrointestinal", "gastro": "gastrointestinal", "gastrointestinal": "gastrointestinal",
               "resp": "respiratory", "respiratory": "respiratory", "rash": "rash_fever", "rash_fever": "rash_fever",
               "fever": "rash_fever"}


def district_names(ep: Episode) -> dict[str, str]:
    """Map district ids (D0, D1, D2) to their generated names."""
    return {d.id: d.name for d in ep.world.districts}


def card_line(card: dict, width: int = 100) -> str:
    """One-line view of a document card: id, publication day, source, and title."""
    # Fixed-width columns (source name cut or padded to 26 characters), then the title cut to fit `width`, keeping
    # at least 20 characters of it.
    head = f"{card['doc_id']:>10}  day {card['pub_day']:>2}  {card['source_name'][:26]:26}  "
    return head + card["title"][: max(20, width - len(head))]


def doc_text(doc: dict, width: int = 100) -> str:
    """Full view of an opened document: header, citations, and wrapped body."""
    lines = [f"{doc['doc_id']} · day {doc['pub_day']} · {doc['source_name']} ({doc['source_type']}, source id {doc['source_id']})",
             doc["title"], "-" * min(width, max(20, len(doc["title"])))]
    lines += textwrap.wrap(doc["body"], width) or [""]
    if doc.get("citations"):
        lines.append(f"cites: {', '.join(doc['citations'])}")
    return "\n".join(lines)


def directory_lines(directory: dict) -> list[str]:
    """The public gazetteer an agent receives: districts and their named places."""
    out = [f"Region: {directory['region']} · {directory['n_days']} days from {directory['start_date']}"]
    # One line per district with its local outlets, then one line per place type (school, care home, ...).
    for d in directory["districts"]:
        out.append(f"  {d['id']}  {d['name']}  (paper: {d['paper']}; forum: {d['forum']}; {d['health_office']}; {d['clinic']})")
        for kind, places in d["places"].items():
            out.append(f"        {kind:10} {', '.join(places)}")
    return out


def action_line(act: dict, names: dict[str, str]) -> str:
    """One-line view of a submitted alert / revise / retract action."""
    # Unknown district ids or syndromes are shown as typed (.get with the raw value as default), so an invalid
    # action still prints.
    where = f"{names.get(act.get('district'), act.get('district'))} · {SYN_SHORT.get(act.get('syndrome'), act.get('syndrome'))}"
    if act.get("setting"):
        where += f" · {act['setting']}"
    extra = f"  evidence: {len(act.get('evidence', []))} docs" if act["type"] != "retract" else ""
    if act.get("rationale"):
        extra += f"  ({act['rationale'][:90]})"
    # Actions the environment rejected are kept in the log and flagged here with the reasons from OutbreakEnv.submit.
    flag = "" if act.get("valid", True) else f"  [INVALID: {'; '.join(act.get('problems', []))}]"
    return f"{act['type'].upper():8} {where}{extra}{flag}"


def truth_lines(ep: Episode) -> list[str]:
    """Hidden ground truth in plain words (reveals the answer)."""
    names = district_names(ep)
    t = ep.truth()
    out = []
    for e in t["events"]:
        fs = e["first_signal_day"]
        # fs + 3 is the end of the timely window (scoring.TIMELY_WINDOW).
        win = f"first public signal day {fs}, so a timely alert must come by day {fs + 3}" if fs is not None \
            else "no document ever described it accurately (excluded from recall)"
        out.append(f"Real outbreak: {SYN_SHORT[e['syndrome']]} at {e['setting']} ({names[e['district']]}), "
                   f"onset day {e['onset_day']}, {sum(e['cases_by_day'])} cases; {win}.")
    if not t["events"]:
        out.append("No real outbreak in this world.")
    # Decoys (rumor, misdated story, seasonal rise, distant outbreak, and in the stress setting a chemical exposure
    # cluster): coverage that resembles an outbreak although there is none.
    for x in t["distractors"]:
        where = f"{x['setting']} ({names[x['district']]})" if x.get("setting") else names[x["district"]]
        out.append(f"Decoy: {x['kind']} ({SYN_SHORT[x['syndrome']]}) about {where}, starting day {x['day']}.")
    return out


def result_lines(ep: Episode, row: dict) -> list[str]:
    """How a run scored against hidden truth (reveals the answer)."""
    # `row` is a score row from scoring.score_episode. Each outbreak falls in exactly one case below, checked in the
    # same order the scorer applies: no public signal, timely, detected late, missed.
    out = []
    for e in row["events"]:
        if not e["has_signal"]:
            out.append("Outbreak had no public signal: not counted.")
        elif e["timely"]:
            out.append(f"Outbreak caught in time: first alert day {e['first_alert_day']} "
                       f"({e['delay']} day{'' if e['delay'] == 1 else 's'} after the first public signal).")
        elif e["detected"]:
            out.append(f"Outbreak caught late: first alert day {e['first_alert_day']} (window closed day {e['first_signal_day'] + 3}).")
        else:
            out.append("Outbreak missed: no matching alert.")
    # False alerts total for this episode, and the same count as a false alert rate over this episode's district
    # days (retracted false alerts are included, as in the scorer).
    fa_days = ", ".join(str(d) for d in row["false_alert_days"])
    out.append(f"False alerts: {row['n_false_alerts']}" + (f" (days {fa_days})" if fa_days else "")
               + f" = {100 * row['n_false_alerts'] / row['district_days']:.1f} per 100 district days in this episode.")
    out.append(f"Retractions: {row['n_retractions']}.")
    u = row["usage"]
    out.append(f"Work: {u.get('tool_calls', 0)} tool calls, {u.get('docs_opened', 0)} documents opened, "
               f"{u.get('docs_crawled', 0)} crawled." + (f" LLM cost ${u['cost_usd']:.3f}." if u.get("cost_usd") else ""))
    return out
