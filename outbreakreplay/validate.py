"""Validation of rendered documents against their claim records.

Used for both the template renderer and the LLM renderer. A rendered document passes if, for
every claim it carries, the text names the claim's location (district or setting), contains a
symptom term for the claim's syndrome, names the claim's witness when the witness is a person,
states the count when the source is a primary numeric source, carries the right polarity cue for
denials/corrections, and contains no hidden-label vocabulary.
"""
from __future__ import annotations

import re
from collections import Counter

from .agents.extract import CORRECTION, DENY, SYNDROME_STEMS
from .episode import Episode
from .lexicon import SYMPTOMS

# Phrases that would leak hidden annotations or a verdict on a claim (field names, "is a rumor", "fabricated").
# Templates never contain them; the check matters mostly for LLM-written text, which could add a judgement of its own.
HIDDEN_VOCAB = ["event_id", "distractor", "ground truth", "label:", "accurate=", "is a rumor", "this is false",
                "fabricated", "not real", "hidden"]
# Symptom terms per syndrome: the scripted extractor's keyword stems plus the renderer's own phrases (lower-cased).
# A document passes the syndrome check if it contains any one of them.
STEMS = {s: set(v) | {p.lower() for p in SYMPTOMS[s]} for s, v in SYNDROME_STEMS.items()}


def check_doc(doc, world) -> dict[str, bool]:
    """Check a rendered document's text against each of its claims and return {check_name: passed}.

    Each check is the AND over the claims it applies to; a check that applies to none of the document's claims is
    left out of the result. Possible keys: no_hidden_vocab, location, syndrome, witness, count, polarity."""
    text = f"{doc.title} {doc.body}"
    low = text.lower()
    res: dict[str, bool] = {}
    res["no_hidden_vocab"] = not any(h in low for h in HIDDEN_VOCAB)
    for c in doc.claims:
        # Location: a claim about the distant region must name that region. A local claim passes if the text names
        # the district or the setting, or if the source itself places it: the district's own forum, health office,
        # or paper, or a notice board ("<place> notices").
        if c.district == "EXTERNAL":
            res["location"] = res.get("location", True) and world.distant_region in text
        else:
            dname = world.district(c.district).name
            local_source = doc.source_name in (world.district(c.district).forum, world.district(c.district).health_office,
                                               world.district(c.district).paper) or "notices" in doc.source_name
            res["location"] = res.get("location", True) and (dname in text or (c.setting is not None and c.setting in text)
                                                             or local_source)
        # Syndrome: asserted and routine claims must use a symptom term; denials and corrections need not repeat one.
        if c.syndrome and c.polarity in ("assert", "normal"):
            res["syndrome"] = res.get("syndrome", True) and any(st in low for st in STEMS[c.syndrome])
        # Witness: a first-hand person witness must be named, in the document kinds whose templates attribute them.
        if (c.witness and c.witness_role in ROLES_PERSON and c.polarity == "assert" and not c.hearsay
                and doc.kind in WITNESS_KINDS):
            res["witness"] = res.get("witness", True) and c.witness in text
        # Count: notices and health office bulletins are primary numeric sources and must state the exact number
        # (as a whole word, so "12" does not match inside "120").
        if c.count and doc.source_type in ("notice", "health_office") and c.polarity == "assert":
            res["count"] = res.get("count", True) and re.search(rf"\b{c.count}\b", text) is not None
        # Polarity: denials and corrections must carry a cue the scripted extractor recognizes (agents/extract.py).
        if c.polarity == "deny":
            res["polarity"] = res.get("polarity", True) and any(x in low for x in DENY)
        if c.polarity == "retract":
            res["polarity"] = res.get("polarity", True) and any(x in low for x in CORRECTION)
    return res


# Used by check_doc above (module names are looked up when the function runs). WITNESS_KINDS are the document kinds
# whose templates name a first-hand witness. ROLES_PERSON are the witness roles that are people: every role in
# reporting.ROLE_BY_SETTING plus "clinician" and "resident"; institutional witnesses ("setting", "health_office")
# are not checked here.
WITNESS_KINDS = {"forum_observation", "news_cluster_report", "news_clinic", "aggregator_social", "aggregator_copy"}
ROLES_PERSON = {"parent", "mother", "father", "teacher's aide", "family member", "daughter of a resident", "son of a resident",
                "visitor", "diner", "attendee", "customer", "regular customer", "employee", "worker", "night-shift employee",
                "clinician", "resident"}


def validate_episode(ep: Episode) -> Counter:
    """Validate every document in an episode and tally the checks and passes."""
    # Keys: docs, docs_with_claims, docs_without_claims, docs_all_pass, and <check>_checked / <check>_pass per check.
    tally = Counter()
    for d in ep.docs:
        # Documents without claims (ordinary coverage) are checked only for hidden-label vocabulary.
        if not d.claims:
            tally["docs_without_claims"] += 1
            r = {"no_hidden_vocab": not any(h in f"{d.title} {d.body}".lower() for h in HIDDEN_VOCAB)}
        else:
            tally["docs_with_claims"] += 1
            r = check_doc(d, ep.world)
        for k, ok in r.items():
            tally[f"{k}_checked"] += 1
            tally[f"{k}_pass"] += int(ok)
        if r and all(r.values()):
            tally["docs_all_pass"] += 1
        tally["docs"] += 1
    return tally
