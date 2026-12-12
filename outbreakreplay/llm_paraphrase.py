"""LLM paraphrase renderer: a held-out rendering style for a finished (template-rendered) episode.

The template renderer's wording is what the scripted agents' word lists were written for. This module rewrites every
document of an episode with an LLM while keeping the reporting process intact:

  1. Quotes. Each distinct first-hand quote (one per observation, reused verbatim by every story and copy that
     quotes it) is rewritten once and substituted everywhere, so shared quotations stay shared.
  2. Originals. Every document that is not a verbatim reprint is rewritten in a new style. The model sees only the
     document's own public text and source type: never labels, accuracy, or copy links. Text inside quotation marks,
     names, places, numbers, voice (first hand vs. heard from someone), and stance (denial, correction) are kept.
  3. Reprints. Documents that reprint an original verbatim are rebuilt from the rewritten original (same wrapper text),
     so reprints stay word-for-word copies, as aggregators really publish them.

Every rewritten document is checked: the claim validator (validate.check_doc), no new numbers, all names and quoted
passages kept, and voice (first-hand posts gain no hearsay cue; second-hand posts keep one). A failed rewrite is
retried once with the reason; if it fails again, the document keeps its template text (counted in the stats).
"""
from __future__ import annotations

import copy
import json
import re

from .episode import Episode
from .render import TemplateRenderer
from .validate import check_doc
from .world import VARIANTS

# How each source type is named in the rewrite prompt.
SOURCE_DESC = {"news": "local news article", "forum": "community forum post", "notice": "notice-board posting by an institution",
               "health_office": "public health office bulletin", "aggregator": "regional news-aggregator item",
               "national": "national news brief"}

# Cues of a second-hand voice. If the template text of a document with a hearsay claim has one, the rewrite must
# keep at least one (any of them).
HEARSAY_ANY = ["heard", "told me", "was told", "apparently", "supposedly", "haven't seen", "have not seen", "not seen it",
               "second-hand", "secondhand", "can anyone confirm", "according to", "word is", "rumor", "rumour", "someone said",
               "neighbor said", "neighbour said", "same thing", "passing along", "passing this along", "haven't witnessed"]
# Cues a rewritten first-hand post (forum_observation) may not gain: the post's hidden claim is first hand, and the
# text must not make it read as hearsay. This list is narrower than HEARSAY_ANY.
FIRSTHAND_FORBIDDEN = ["heard", "was told", "told me", "apparently", "supposedly", "passing along", "passing this along",
                       "according to", "rumor", "rumour", "second-hand", "secondhand", "haven't seen", "have not seen"]

# Prompts are filled with str.format, so literal braces in the JSON examples are doubled.
QUOTE_PROMPT = """Paraphrase this first-hand statement with clearly different wording, as the same person might say it in conversation. Do not reuse the original phrasing.
Rules: keep it in the first person; keep every name, place, number, quantity word (such as "several" or "about 10"), and time reference; describe the same symptoms in plain everyday words; add no new facts; one or two sentences; no quotation marks.
Statement: {q}
Return JSON only: {{"text": "..."}}"""

DOC_PROMPT = """Rewrite this {desc} in a different natural writing style, as a different writer for the same source might write it.
Rules:
- Keep every fact: the same people, places, organizations, numbers, quantity words, dates, and time references. Add nothing new, and do not judge whether anything is true.
- Keep the writer's point of view: a first-hand account stays first hand; if the writer heard it from someone else or has not seen it, the rewrite must say so too.
- Keep denials as denials and corrections as corrections.
- Copy any text inside double quotation marks exactly, character for character.
- If the body ends with a signature line starting with "— ", keep that line exactly.
- Similar length.

Title: {title}
Body: {body}

Return JSON only: {{"title": "...", "body": "..."}}"""


def _json(text: str) -> dict:
    """Parse the first JSON object in a reply."""
    # Greedy match from the first "{" to the last "}" across lines; {} when there is none or it does not parse, so
    # callers see an empty rewrite and reject it.
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def _numbers(s: str) -> set[str]:
    """Digit tokens in a text."""
    return set(re.findall(r"\d+", s))


def _quoted(s: str) -> list[str]:
    """Passages inside straight double quotes."""
    # At least 3 characters, so stray or empty quote pairs are ignored. The templates write quotes with straight
    # double quotes.
    return re.findall(r'"([^"]{3,})"', s)


def _names(ep: Episode) -> list[str]:
    """Every public proper name in the episode (districts, places, outlets) plus the world's people."""
    out = set(ep.world.people) | {ep.world.region, ep.world.distant_region}
    for d in ep.world.districts:
        out |= {d.name, d.paper, d.forum, d.health_office, d.clinic}
        for ps in d.places().values():
            out |= set(ps)
    # Set order changes between runs (str hashing is salted), so sort for a fixed order, longest first. The order
    # shows up in error messages, which are sent back to the model on a retry.
    return sorted(out, key=len, reverse=True)


def _problems(old_title: str, old_body: str, new_title: str, new_body: str, doc, ep: Episode, names: list[str]) -> list[str]:
    """Reasons a rewrite is unacceptable (empty if it passes every check)."""
    probs = []
    if not new_body.strip() or not new_title.strip():
        return ["empty title or body"]
    old, new = f"{old_title} {old_body}", f"{new_title} {new_body}"
    # No number may appear that the original did not have (dropped numbers are caught by check_doc's count check
    # where a count is required).
    extra = _numbers(new) - _numbers(old)
    if extra:
        probs.append(f"new numbers {sorted(extra)}")
    # Every public name in the original (people, places, outlets, districts, regions) must survive.
    missing = [n for n in names if n in old and n not in new]
    if missing:
        probs.append(f"missing names {missing[:4]}")
    # Quoted passages must be copied exactly, so documents that share a quotation still share it after rewriting.
    lost = [q for q in _quoted(old_body) if q not in new_body]
    if lost:
        probs.append("changed quoted text")
    low_old, low_new = old.lower(), new.lower()
    if doc.claims:
        # Run the claim validator on a shallow copy carrying the new text; the real document is not touched.
        d2 = copy.copy(doc)
        d2.title, d2.body = new_title, new_body
        bad = [k for k, ok in check_doc(d2, ep.world).items() if not ok]
        if bad:
            probs.append(f"failed claim checks {bad}")
        # Voice: a second-hand document must keep a hearsay cue if its template text had one, and a first-hand post
        # must not gain one.
        hearsay = any(c.hearsay for c in doc.claims)
        if hearsay and any(h in low_old for h in HEARSAY_ANY) and not any(h in low_new for h in HEARSAY_ANY):
            probs.append("lost second-hand voice")
        if doc.kind == "forum_observation" and any(h in low_new and h not in low_old for h in FIRSTHAND_FORBIDDEN):
            probs.append("first-hand post became second-hand")
    return probs


def render_seed(ep: Episode) -> int:
    """The template renderer's seed for an episode built by episode.build_benchmark."""
    # Mirrors build_benchmark's `seed=wseed * 31 + vi`. Robustness episodes use another seed and a setting tag as
    # their variant name, so this does not apply to them (list.index would raise ValueError).
    return ep.world.seed * 31 + list(VARIANTS).index(ep.variant)


def paraphrase_episode(ep: Episode, client) -> dict:
    """Rewrite every document of `ep` in place (titles and bodies) and return per-episode stats.

    Only titles, bodies, and template_id change; hidden truth, publication days, sources, and citations stay as they
    are. `client` is an llm.LLMClient (anything whose chat(messages) returns {"message": {"content": ...}} works).
    Stats keys: docs; quotes (distinct quotes) and quote_fallback; rewritten, reprints, and fallback (documents that
    kept their template wording); retried (documents whose first attempt failed); fail_reasons (count per reason)."""
    r = TemplateRenderer(ep.world, render_seed(ep))
    by_id = {d.doc_id: d for d in ep.docs}
    # Re-render to recover quotes and raw bodies (rendering is deterministic per document id).
    # The re-render runs on deep copies (ep.docs is untouched) in the same order and with the same dependency loop as
    # render.render_all, so the renderer's quote, title, and raw body caches come out exactly as when the episode was
    # built. Unlike render_all, the loop has no cycle check; it relies on render_all having rendered this episode.
    order = sorted(ep.docs, key=lambda d: (d.pub_day, d.copy_of is not None, d.corrects is not None, d.doc_id))
    shadow = {d.doc_id: copy.deepcopy(d) for d in ep.docs}
    sby = {k: v for k, v in shadow.items()}
    pending, done = list(order), set()
    while pending:
        for d in list(pending):
            if all(x in done for x in (d.copy_of, d.corrects) if x):
                r.render(sby[d.doc_id], sby)
                done.add(d.doc_id)
                pending.remove(d)
    names = _names(ep)
    stats = {"docs": len(ep.docs), "quotes": 0, "quote_fallback": 0, "rewritten": 0, "reprints": 0, "fallback": 0,
             "retried": 0, "fail_reasons": {}}

    # 1) quotes
    # qmap: template quote -> rewritten quote. Longest first, so subq() below replaces a quote before any shorter
    # quote contained in it.
    qmap = {}
    for q in sorted(set(r.quotes.values()), key=len, reverse=True):
        stats["quotes"] += 1
        new = ""
        for attempt in range(2):
            # The "(Attempt 2)" suffix changes the request, so the retry is not served the cached first reply.
            out = _json(client.chat([{"role": "user", "content": QUOTE_PROMPT.format(q=q) + (f"\n(Attempt {attempt + 1})" if attempt else "")}])["message"].get("content"))
            # Quotation marks are stripped: templates that put the quote in quotation marks supply their own.
            cand = str(out.get("text", "")).strip().replace('"', "")
            # Accept only a real change (ignoring case and a final period) that adds no number and keeps every
            # name the quote contains.
            if (cand and cand.lower().rstrip(".") != q.lower().rstrip(".") and not (_numbers(cand) - _numbers(q))
                    and all(n in cand for n in names if n in q)):
                new = cand
                break
        if not new:
            # Both attempts failed: keep the template quote.
            stats["quote_fallback"] += 1
            new = q
        qmap[q] = new

    def subq(s: str) -> str:
        """Substitute every rewritten quote into a text."""
        for q, n in qmap.items():
            s = s.replace(q, n)
        return s

    # From here on every text carries the rewritten quotes: the cached raw bodies (no dateline), the template titles,
    # and the documents themselves.
    raw = {k: subq(r.raw_body[k]) for k in by_id}
    tmpl_title = {k: subq(r.titles.get(k, by_id[k].title)) for k in by_id}
    for d in ep.docs:
        d.title, d.body = subq(d.title), subq(d.body)

    # which documents reprint an original verbatim (body contains the original's raw body)?
    def lc(t: str) -> str:
        """The renderer's lower-casing of a reprinted first word."""
        return TemplateRenderer._lc(t)

    # reprint: doc id -> id of the original it reprints. Aggregator reprints, national pickups, and ordinary
    # aggregator copies contain the original's raw body, after a lead that may lower-case its first letter.
    reprint = {}
    for d in ep.docs:
        if d.copy_of and d.copy_of in raw and raw[d.copy_of] and (raw[d.copy_of] in d.body or lc(raw[d.copy_of]) in d.body):
            reprint[d.doc_id] = d.copy_of

    # 2) originals (everything that is not a verbatim reprint), in publication order
    new_raw, new_title = {}, {}
    for d in order:
        if d.doc_id in reprint:
            continue
        # dl: the news dateline in front of the raw body (empty when there is none). The model never sees it, and it
        # is put back unchanged after the rewrite.
        dl = d.body[: len(d.body) - len(raw[d.doc_id])] if d.body.endswith(raw[d.doc_id]) else ""
        old_t, old_b = d.title, raw[d.doc_id]
        # A first-hand post starts with the poster's own words, which stories later quote verbatim: keep them fixed.
        head = next((q for q in qmap.values() if old_b.startswith(q)), "")
        shown = old_b[len(head):].lstrip() if head else old_b
        prompt = DOC_PROMPT.format(desc=SOURCE_DESC.get(d.source_type, "public document"), title=old_t, body=shown)
        # Tell the model about the fixed opening; the "Title:" marker is where the instruction is spliced in.
        if head:
            prompt = prompt.replace("Title:", f"The post begins with the poster's own first-hand words, which are fixed and not shown here: {head}\nRewrite only the title and the rest of the body below.\n\nTitle:", 1)
        msgs = [{"role": "user", "content": prompt}]
        ok = False
        # Two attempts. After a rejected reply, the conversation continues with that reply and the reasons it failed.
        for attempt in range(2):
            reply = client.chat(msgs)["message"].get("content") or ""
            out = _json(reply)
            nt, nb = str(out.get("title", "")).strip(), str(out.get("body", "")).strip()
            if head and nb:
                nb = f"{head} {nb}"
            probs = _problems(old_t, old_b, nt, nb, d, ep, names)
            if not probs:
                ok = True
                break
            # Counted once per document whose first attempt failed.
            stats["retried"] += attempt == 0
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": f"That rewrite is not acceptable: {'; '.join(probs)}. Fix it and return JSON only."}]
        if ok:
            new_raw[d.doc_id], new_title[d.doc_id] = nb, nt
            d.title, d.body = nt, (dl + nb).strip()
            d.template_id = f"{d.kind}+llm_paraphrase"
            stats["rewritten"] += 1
        else:
            # Strip the specifics ("new numbers ['12']" -> "new numbers") so reasons can be tallied across documents.
            for p in probs:
                key = p.split(" [")[0].split(" {")[0]
                stats["fail_reasons"][key] = stats["fail_reasons"].get(key, 0) + 1
            # Keep the template wording (which already carries the rewritten quotes from step 1).
            new_raw[d.doc_id], new_title[d.doc_id] = old_b, old_t
            d.template_id = f"{d.kind}+template_fallback"
            stats["fallback"] += 1

    # 3) verbatim reprints rebuilt from the rewritten original; reused titles follow the original's new title
    for d in order:
        if d.doc_id not in reprint:
            continue
        o = reprint[d.doc_id]
        # Swap the original's old raw body for its new one, in whichever form the reprint used (as is, or with the
        # first letter lower-cased after a lead). If the original fell back to template text, dst == src.
        src, dst = raw[o], new_raw.get(o, raw[o])
        if src in d.body:
            d.body = d.body.replace(src, dst)
        else:
            d.body = d.body.replace(lc(src), lc(dst))
        # Reprint titles embed the original's title ("ROUNDUP: ...", "Regional briefing: ...", or the same title).
        if tmpl_title.get(o) and tmpl_title[o] in d.title:
            d.title = d.title.replace(tmpl_title[o], new_title.get(o, tmpl_title[o]))
        # Record the new body too, in case a later reprint copies this one.
        new_raw[d.doc_id] = d.body
        d.template_id = f"{d.kind}+reprint_of_paraphrase"
        stats["reprints"] += 1
    # titles of non-reprints that quote an original's title ("Re: ...", "Correction: ..."); reprint titles such as
    # "Regional briefing: ..." were already updated in step 3. Titles of 12 characters or fewer are skipped, since a
    # short title could also occur inside an unrelated one.
    for d in ep.docs:
        for o, t in tmpl_title.items():
            if o != d.doc_id and t and len(t) > 12 and t in d.title and o in new_title and new_title[o] != t:
                d.title = d.title.replace(t, new_title[o])
    return stats
