"""Midway pilot LLM renderer (same interface as the template renderer): claims in, text out.

Used only by scripts/llm_render_pilot.py (results/midway_v0.1/llm_render_pilot.json). The rewrite set was built with
llm_paraphrase.py instead, which rewrites finished template text and keeps quotes and reprints shared.

The model receives only the source's profile, the publication date, and the claims assigned to
that document, stated neutrally (never whether a claim is accurate, stale, or part of an outbreak).
Output is checked by validate.check_doc exactly like template output.
"""
from __future__ import annotations

import json
import re

from .reporting import DocSpec
from .world import World

# What kind of document to write, per source type (unknown types fall back to "a short public document").
STYLE = {"news": "a short local news article", "forum": "a community forum post written by the witness in first person",
         "notice": "a short notice posted by the institution on its notice board", "health_office": "a public-health office bulletin",
         "aggregator": "a brief regional news-aggregator item summarizing another outlet's report", "national": "a national news brief"}


def describe_claim(c, world: World) -> str:
    """Describe a claim neutrally (stance, syndrome, place, count, source) without revealing whether it is accurate."""
    # Only what the document itself states goes in. The hidden fields (accurate, about, obs_id, day_ref) are never
    # read, so nothing in the prompt tells a true report from a rumor or a stale story. The stance (assert, deny,
    # retract, normal) is part of what the document says, not a verdict on it.
    # The place is the setting if there is one, else the district; claims about the distant region use its name.
    where = c.setting or ("" if c.district == "EXTERNAL" else world.district(c.district).name)
    if c.district == "EXTERNAL":
        where = world.distant_region
    parts = [f"stance={c.polarity}", f"syndrome={c.syndrome}", f"place={where}"]
    if c.district != "EXTERNAL":
        parts.append(f"district={world.district(c.district).name}")
    if c.count:
        parts.append(f"count={c.count}")
    if c.witness:
        parts.append(f"source_of_claim={c.witness} ({c.witness_role})")
    if c.hearsay:
        parts.append("second-hand (the writer heard it from someone else)")
    if c.kind == "retraction":
        parts.append("this is a correction: the earlier article had the dates wrong; the illnesses happened months ago and are over")
    if c.polarity == "deny":
        parts.append("the source says there are no reports of unusual illness / no cases")
    return "; ".join(parts)


def render_doc_llm(doc: DocSpec, world: World, client) -> tuple[str, str]:
    """Ask the LLM to write the document from its claims and source profile only; return (title, body), empty on a parse
    failure."""
    # One bullet per claim; the prompt also gives the source and the date, and asks for 50 to 110 words.
    claims = "\n".join(f"- {describe_claim(c, world)}" for c in doc.claims)
    prompt = (f"Write {STYLE.get(doc.source_type, 'a short public document')} published by \"{doc.source_name}\" on "
              f"{world.date(doc.pub_day).strftime('%A, %B %d')}.\n"
              f"Express exactly these claims and nothing else (no new facts, numbers, names or places):\n{claims}\n"
              "Rules: use every place name and person name exactly as given; mention the symptoms in plain words; state "
              "counts as given; do not say whether the claims are true or false; 50-110 words.\n"
              'Return JSON only: {"title": "...", "body": "..."}')
    r = client.chat([{"role": "user", "content": prompt}])
    txt = r["message"].get("content") or ""
    # Take the span from the first "{" to the last "}" (across lines), which skips any text around the JSON.
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    # Empty strings on a parse failure, which then fail the claim checks in validate.check_doc.
    return d.get("title", ""), d.get("body", "")
