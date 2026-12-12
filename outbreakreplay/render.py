"""Layer 3 of the generator: rendering claims into text.

The renderer receives a DocSpec (source, publication day, the claims assigned to that source)
and the public directory of the world (district and place names). It never receives labels:
a template is chosen from the document kind and the source's house style only, so accurate,
false, and stale claims are written identically.

`TemplateRenderer` is deterministic and free. The LLM renderer that produced the rewrite set (data/v1.0-heldout-llm)
rewrites finished template text instead: see llm_paraphrase.py. llm_render.py holds the midway pilot renderer.
"""
from __future__ import annotations

import hashlib
import random

from .lexicon import MONTHS, SEASON_WORD, SYMPTOMS, SYNDROME_LABEL
from .reporting import Claim, DocSpec
from .world import World

# Indexed by datetime.date.weekday() (Monday = 0).
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# What the people at each setting type are called in text ("12 students at ...").
PEOPLE_WORD = {"school": "students", "care_home": "residents", "venue": "customers", "workplace": "employees"}
# Street and team names for ordinary (non-storyline) coverage.
STREETS = ["Mill", "Harbor", "Orchard", "Station", "Linden", "Quarry", "Bell", "Canal", "Juniper", "Foundry"]
TEAMS = ["Rovers", "Kestrels", "Ironsides", "Comets", "Wardens", "Foxes"]
# Non-infectious exposures (the "exposure" stress setting): cause phrases and the symptoms they produce.
EXPOSURE = {
    "chlorine": {"cause": "a chlorine gas leak from a cleaning supply room", "short": "chlorine leak",
                 "what": "a chemical exposure",
                 "symptoms": ["coughing and breathing trouble", "stinging eyes and a bad cough", "coughing and chest tightness"]},
    "fumes": {"cause": "fumes from roof repairs that were drawn in through the ventilation", "short": "roofing fumes",
              "what": "a chemical exposure",
              "symptoms": ["coughing, sore throats, and breathing trouble", "a bad cough and headaches"]},
    "carbon_monoxide": {"cause": "carbon monoxide from a faulty boiler", "short": "carbon monoxide leak",
                        "what": "carbon monoxide exposure",
                        "symptoms": ["headaches, dizziness, nausea, and vomiting", "nausea, vomiting, and headaches"]},
}


def _h(s: str) -> int:
    """Return a stable 32-bit hash of a string (MD5-based) for deterministic per-document RNG seeds."""
    # Python's built-in hash() of a str is salted per process, so it would give different text on every run.
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def vague(n: int | None, rng: random.Random) -> str:
    """Render a count as a vague phrase (e.g. 'several', 'about 10'), the way residents report numbers."""
    # Buckets: up to 3, 4 to 6, 7 to 12, and more. Residents' quotes and forum posts use these phrases; counts
    # attributed to a setting, clinician, or health office are written as exact numbers elsewhere.
    if n is None:
        return "several"
    if n <= 3:
        return rng.choice(["a few", "two or three", "three"])
    if n <= 6:
        return rng.choice(["several", "at least four", "five or six"])
    if n <= 12:
        return rng.choice([f"about {n}", f"at least {n - 2}", "around ten", "a lot of"])
    return rng.choice([f"more than {n // 5 * 5}", "dozens of", f"nearly {n}"])


class TemplateRenderer:
    """Deterministic template renderer: one `r_<kind>` method per document kind, seeded per document."""

    def __init__(self, world: World, seed: int):
        """Bind the world and seed and start caches of quotes, titles and raw bodies."""
        self.w = world
        self.seed = seed
        # observation id (or claim id) -> the first-hand quote written for it, reused verbatim by every later document
        self.quotes: dict[str, str] = {}
        # doc id -> title, for the "Re: ..." and "Correction: ..." titles of later documents
        self.titles: dict[str, str] = {}
        # doc id -> body without the dateline, which reprints and recaps copy
        self.raw_body: dict[str, str] = {}
        # place name -> its District (not used by the current templates)
        self.place_district = {p: d for d in world.districts for ps in d.places().values() for p in ps}

    # ---------------- utilities ----------------
    def rng_for(self, doc: DocSpec) -> random.Random:
        """Return a deterministic RNG for one document."""
        return random.Random(_h(f"{self.seed}:{doc.doc_id}:{doc.kind}"))

    def dname(self, did: str | None) -> str:
        """Return a district's name, or the distant region's name for external claims."""
        if not did or did == "EXTERNAL":
            return self.w.distant_region
        return self.w.district(did).name

    def day_phrase(self, claim: Claim, pub_day: int, rng: random.Random) -> str:
        """Describe when a claim's cases occurred relative to the publication day ('today', 'yesterday', 'on Tuesday')."""
        if claim.day_ref is None:
            return "recently"
        delta = pub_day - claim.day_ref
        # Same day (or a claim dated after publication). Two or more days back gives the weekday name.
        if delta <= 0:
            return rng.choice(["today", "this week", "over the past couple of days"])
        if delta == 1:
            return "yesterday"
        return f"on {WEEKDAYS[self.w.date(claim.day_ref).weekday()]}"

    def symptom(self, syndrome: str | None, rng: random.Random) -> str:
        """Pick a symptom phrase for a syndrome."""
        return rng.choice(SYMPTOMS[syndrome or "respiratory"])

    def quote_for(self, c: Claim, rng: random.Random, pub_day: int) -> str:
        """First-hand quote, created once per observation and reused verbatim by later copies."""
        # Claims built without an observation fall back to their own id. Because the quote is cached, its time phrase
        # is relative to the first document that used it; later stories and copies repeat it word for word, as real
        # reprints do. A shared quote is also a public trace that two documents carry the same observation.
        key = c.obs_id or c.claim_id
        if key in self.quotes:
            return self.quotes[key]
        sym = self.symptom(c.syndrome, rng)
        n = vague(c.count, rng)
        st = self.place_type(c.setting)
        when = self.day_phrase(c, pub_day, rng)
        opts = {
            "school": [f"{n.capitalize()} kids in my son's class were out with {sym} {when}.",
                       f"My daughter says {n} of her classmates went home with {sym} {when}.",
                       f"Half the class seems to be out. {n.capitalize()} kids have {sym}."],
            "care_home": [f"My mother's whole wing has {sym}. Staff told me {n} residents are unwell.",
                          f"When I visited {when}, {n} residents were in bed with {sym}."],
            "venue": [f"We ate at {c.setting} and {n} people in our group came down with {sym}.",
                      f"After the dinner at {c.setting}, {n} of us got {sym}."],
            "workplace": [f"{n.capitalize()} people on my shift called in sick with {sym} {when}.",
                          f"Our whole line is out. {n.capitalize()} coworkers have {sym}."],
            None: [f"{n.capitalize()} people I know have {sym} {when}."],
        }
        # A claim that names no setting (st is None) gets the generic quote.
        q = rng.choice(opts.get(st, opts[None]))
        self.quotes[key] = q
        return q

    def place_type(self, place: str | None) -> str | None:
        """Return the type of a named place (school, care_home, venue or workplace), or None."""
        if not place:
            return None
        for d in self.w.districts:
            for t, ps in d.places().items():
                if place in ps:
                    return t
        return None

    def dateline(self, doc: DocSpec) -> str:
        """Return the news dateline prefix in the source's house style (empty for non-news documents)."""
        if doc.source_type != "news" or not doc.home_district:
            return ""
        # The style depends only on the paper's name, so each paper keeps one house style in every document: the
        # district name in capitals, the name and weekday, or no dateline.
        style = _h(doc.source_name) % 3
        name = self.dname(doc.home_district)
        if style == 0:
            return f"{name.upper()} — "
        if style == 1:
            return f"{name}, {WEEKDAYS[self.w.date(doc.pub_day).weekday()]} — "
        return ""

    # ---------------- length matching ----------------
    # Every claim-bearing document is padded with neutral, cue-free context sentences up to a target
    # length drawn per source type. Without this, outbreak-world stories (which quote more witnesses)
    # are longer on average, which a classifier can exploit (found by the label-leakage audit).
    # Character ranges per source type. A body already longer than its drawn target is left as is.
    LENGTH_TARGET = {"news": (340, 440), "aggregator": (300, 420), "national": (340, 460), "health_office": (240, 320),
                     "notice": (180, 250), "forum": (150, 210)}
    # Filler sentences name no place, syndrome, or count, and one pool serves every claim-bearing document of a source
    # type (outbreak and decoy alike), so padding adds length without adding a label cue.
    FILLER = {
        "news": ["Reporters were unable to independently confirm every detail.", "Readers with information can contact the newsroom.",
                 "This story will be updated as more information becomes available.", "It was not immediately clear how many people were affected in total.",
                 "Several residents said they were watching the situation closely.", "The paper reached out to local officials for further comment."],
        "aggregator": ["This summary is based on local reporting.", "Details may change as more information becomes available.",
                       "We will update this item if new information emerges.", "Readers are encouraged to consult local sources."],
        "national": ["This item is part of our regional briefing.", "Details are based on local reporting.",
                     "Further updates will follow as information becomes available."],
        "health_office": ["Questions can be directed to the office information line.", "Updates are posted on the office website.",
                          "Residents are encouraged to wash hands frequently.", "Providers should report unusual patterns to the office."],
        "notice": ["Thank you for your patience and cooperation.", "Please contact the front office with any questions.",
                   "We will share further updates as needed.", "We appreciate the support of our community."],
        "forum": ["Not sure if this is the right place to post.", "Thanks in advance.", "Any info appreciated.", "Just wanted to share."],
    }

    def _pad_length(self, body: str, doc: DocSpec, rng: random.Random) -> str:
        """Pad a claim-bearing body with neutral, cue-free sentences up to a target length drawn for its source type,
        keeping forum signatures last."""
        lo, hi = self.LENGTH_TARGET.get(doc.source_type, (0, 0))
        target = rng.randint(lo, hi) if hi else 0
        pool = list(self.FILLER.get(doc.source_type, []))
        rng.shuffle(pool)
        # Forum bodies end with a signature line; detach it so the filler goes before it.
        sig = ""
        if doc.source_type == "forum" and "\n— " in body:
            body, sig = body.split("\n— ", 1)
            sig = "\n— " + sig
        # Each filler sentence is used at most once, so a body can stay short of its target if the pool runs out.
        while len(body) < target and pool:
            body = body.rstrip() + " " + pool.pop()
        return body + sig

    # ---------------- claim sentences ----------------
    def claim_sentence(self, c: Claim, doc: DocSpec, rng: random.Random) -> str:
        """Render one claim as an attributed sentence suited to its witness (setting, clinician, health office or quoted
        resident)."""
        sym = self.symptom(c.syndrome, rng)
        when = self.day_phrase(c, doc.pub_day, rng)
        st = self.place_type(c.setting)
        people = PEOPLE_WORD.get(st, "people")
        # The sentence form depends only on who witnessed the claim, never on whether the claim is accurate.
        if c.witness_role == "setting":
            # A setting's claim with a count reports illness; a count of 0 (or None) is the setting's denial.
            if c.count:
                return rng.choice([
                    f"{c.setting} said in a notice that {c.count} {people} had reported {sym} {when}.",
                    f"According to {c.witness}, {c.count} {people} at {c.setting} have had {sym} {when}.",
                ])
            return f"{c.setting} said it had no reports of unusual illness."
        if c.witness_role == "clinician":
            return f"{c.witness} said the clinic had seen {c.count} patients with {sym} {when}, more than usual."
        if c.witness_role == "health_office":
            return f"The {c.witness} said {c.count} cases of {sym} linked to {c.setting} had been reported."
        # Unattributed claims, and claims about the distant region, get a generic sentence.
        if c.witness is None or c.district == "EXTERNAL":
            return f"Reports describe {sym} in {self.dname(c.district)}."
        # Otherwise the witness is a member of the public (a parent, diner, employee, ...): attribute their quote.
        q = self.quote_for(c, rng, doc.pub_day)
        forum = self.w.district(c.district).forum
        return rng.choice([
            f"\"{q}\" said {c.witness}, a {c.witness_role}, in a post on the {forum}.",
            f"{c.witness}, a {c.witness_role}, wrote on the {forum}: \"{q}\"",
            f"\"{q}\" {c.witness}, a {c.witness_role}, told the paper.",
        ])

    # ---------------- document kinds ----------------
    def render(self, doc: DocSpec, docs_by_id: dict[str, DocSpec]) -> None:
        """Render a document with the template for its kind, apply length matching and the dateline, and cache its title
        and raw body for copies."""
        rng = self.rng_for(doc)
        # The template is picked by document kind alone (r_<kind>); the claim's accuracy is never consulted.
        fn = getattr(self, f"r_{doc.kind}", None)
        if fn is None:
            raise KeyError(f"no template for {doc.kind}")
        title, body = fn(doc, rng, docs_by_id)
        # Only claim-bearing documents are padded; ordinary coverage is generated the same way in every world.
        if doc.claims:
            body = self._pad_length(body.strip(), doc, rng)
        # Cache the body before the dateline: a reprint copies the story, not the paper's dateline.
        self.raw_body[doc.doc_id] = body.strip()
        doc.title, doc.body = title, (self.dateline(doc) + body).strip()
        doc.template_id = f"{doc.kind}"
        self.titles[doc.doc_id] = title

    def _c(self, doc: DocSpec) -> Claim:
        """Return the document's first claim."""
        return doc.claims[0]

    def r_forum_observation(self, doc, rng, _):
        """Render a first-hand forum post by the witness reporting illness at a setting; return (title, body)."""
        c = self._c(doc)
        q = self.quote_for(c, rng, doc.pub_day)
        title = rng.choice([f"Anyone else sick after {c.setting}?", f"{c.setting} - lots of people sick?",
                            f"Heads up re: {c.setting}", f"Is something going around at {c.setting}?"])
        # "Sick after <place>" only reads naturally for a venue, so other settings redraw without it.
        if self.place_type(c.setting) in ("school", "care_home", "workplace"):
            title = rng.choice([f"{c.setting} - lots of people sick?", f"Heads up re: {c.setting}",
                                f"Is something going around at {c.setting}?"])
        body = f"{q} Is anyone else seeing this? Not sure who to tell.\n— {c.witness} ({c.witness_role})"
        return title, body

    def r_forum_hearsay(self, doc, rng, docs):
        """Render an 'I heard the same' reply to an earlier post (second-hand)."""
        c = self._c(doc)
        orig = self.titles.get(doc.copy_of, "earlier post")
        sym = self.symptom(c.syndrome, rng)
        # The hearsay cues ("my neighbor said", "haven't seen it myself", "can anyone confirm") mark the reply as
        # second hand.
        body = rng.choice([
            f"My neighbor said the same thing about {c.setting}. Apparently {vague(c.count, rng)} people have {sym}. Haven't seen it myself.",
            f"I heard this too from someone at {c.setting}. Supposedly lots of {sym} going around. Can anyone confirm?",
        ])
        return f"Re: {orig}", body + f"\n— {doc.slots.get('poster', 'a resident')}"

    def r_forum_reaction(self, doc, rng, docs):
        """Render a forum reaction to a story or bulletin (second-hand, with a denial cue when the claim is a denial)."""
        c = self._c(doc)
        orig = docs.get(doc.copy_of)
        where = f"at {c.setting}" if c.setting else f"in {self.dname(c.district)}"
        topic = self.symptom(c.syndrome, rng)
        if c.polarity == "deny":
            tail = rng.choice(["Good to know there are no cases here.", "Glad to hear there are no cases here for now."])
        else:
            tail = rng.choice(["Scary. Hope everyone is OK.", "Anyone know more?", "Keeping my kids home just in case.",
                               "Wow. Stay safe everyone."])
        return (f"Re: {self.titles.get(doc.copy_of, 'news story')}",
                f"Saw the {orig.source_name if orig else 'news'} story about {topic} {where}. {tail}\n— {doc.slots.get('poster')}")

    def r_forum_discussion(self, doc, rng, docs):
        """Render a forum thread asking about a story (second-hand, with denial or correction cues when applicable)."""
        c = self._c(doc)
        orig = docs.get(doc.copy_of)
        where = f"at {c.setting}" if c.setting else f"in {self.dname(c.district)}"
        # The closing sentence follows the claim's polarity: a denial cue, a correction cue, or a neutral remark.
        return (rng.choice([f"Thoughts on the news {where}?", "Anyone following this story?", f"News {where}"]),
                f"Did anyone else read the {orig.source_name if orig else 'news'} piece about {self.symptom(c.syndrome, rng)} "
                f"{where}? " + ("They say there are no reports of unusual illness, so maybe it's nothing."
                               if c.polarity == "deny" else
                               "The paper posted a correction: an earlier version of this article had the dates wrong."
                               if c.polarity == "retract" else "Not sure what to make of it.") + f"\n— {doc.slots.get('poster')}")

    def r_news_recap(self, doc, rng, docs):
        """Render a local-news recap of an earlier storyline document (a copy, not new evidence)."""
        c = self._c(doc)
        orig = docs[doc.copy_of]
        where = f"at {c.setting}" if c.setting else f"in {self.dname(c.district)}"
        raw = self.raw_body[orig.doc_id]
        # Repeat only the original's first sentence: the recap adds no new witness or detail.
        first = raw.split(". ")[0].rstrip(".") + "."
        lead = f"As reported by the {orig.source_name}, " if doc.slots.get("orig_cited") else ""
        return (rng.choice([f"What we know so far: illness reports {where}", f"Recap: {SEASON_WORD[c.syndrome]} reports {where}"]),
                f"The {doc.source_name} has been following reports of {self.symptom(c.syndrome, rng)} {where}. "
                f"{lead}{self._lc(first) if lead else first} No new details were available at press time.")

    def r_bulletin_advice(self, doc, rng, _):
        """Render a routine health-office reminder about a syndrome (no outbreak claim)."""
        c = self._c(doc)
        return (f"Reminder about {SYNDROME_LABEL[c.syndrome]}",
                f"The {doc.source_name} reminds residents of {self.dname(c.district)} that {self.symptom(c.syndrome, rng)} can "
                f"spread easily. Anyone with symptoms should stay home and wash hands often. This is a routine reminder.")

    def r_notice_general_reminder(self, doc, rng, _):
        """Render a routine health reminder on a place's notice board (no outbreak claim)."""
        c = self._c(doc)
        return (f"{c.setting}: health reminder",
                f"Please keep anyone with {self.symptom(c.syndrome, rng)} at home and wash hands often. This is a routine reminder.")

    def r_national_pickup(self, doc, rng, docs):
        """Render a national 'regional briefing' reprint of a local story or bulletin."""
        orig = docs[doc.copy_of]
        # Verbatim reprint of the original's body. The lead names the original outlet only when the copy cites it.
        lead = f"The {orig.source_name} reports: " if doc.slots.get("orig_cited") else "Local media report: "
        return f"Regional briefing: {orig.title}", lead + self.raw_body[orig.doc_id]

    def r_notice_illness(self, doc, rng, _):
        """Render a setting's own notice reporting more absences than usual because of illness."""
        c = self._c(doc)
        st = self.place_type(c.setting)
        sym = self.symptom(c.syndrome, rng)
        office = self.w.district(c.district).health_office
        # Setting-specific advice; the exact count is stated, as a primary source would (the validator checks it).
        extra = {"school": "Please keep children home until 48 hours after symptoms stop.",
                 "care_home": "Visitors with any symptoms are asked not to visit at this time.",
                 "venue": "We have closed temporarily for deep cleaning.",
                 "workplace": "Staff with symptoms should stay home and notify their supervisor."}[st]
        title = rng.choice([f"{c.setting}: health notice", f"Notice from {c.setting}", f"{c.setting} update for families"])
        body = (f"We have seen a higher than usual number of absences due to {sym}. {c.count} {PEOPLE_WORD[st]} have reported "
                f"symptoms. {extra} We are in contact with the {office}.")
        return title, body

    def r_notice_denial(self, doc, rng, _):
        """Render a setting's statement denying online claims of illness."""
        c = self._c(doc)
        title = rng.choice([f"{c.setting}: response to online posts", f"Statement from {c.setting}"])
        normal = {"school": "Attendance is within the normal range", "care_home": "Our residents are well and staffing is normal",
                  "venue": "We have received no complaints from customers", "workplace": "Staff absences are at normal levels"}
        body = (f"We are aware of social media posts about illness at {c.setting}. {normal.get(self.place_type(c.setting), normal['school'])} "
                f"and we have no reports of unusual illness. We will update the community if anything changes.")
        return title, body

    def r_notice_resolved(self, doc, rng, _):
        """Render a setting's notice that recently reported illnesses occurred months ago and are resolved."""
        c = self._c(doc)
        # slots["month"] is a 1-based month number set by the reporting process.
        month = MONTHS[doc.slots["month"] - 1]
        return (f"{c.setting}: about recent reports",
                f"Recent news reports describe an illness cluster at {c.setting}. Those illnesses occurred in {month} and "
                f"the situation was resolved at the time. There is no current outbreak.")

    def r_news_cluster_report(self, doc, rng, _):
        """Render a local news story about illness at a setting, with one attributed sentence per claim."""
        c = doc.claims[0]
        sym = self.symptom(c.syndrome, rng)
        st = self.place_type(c.setting)
        district = self.dname(c.district)
        title = rng.choice([f"Illness reported at {c.setting}", f"Families raise concerns over illness at {c.setting}",
                            f"{c.setting} hit by {SEASON_WORD[c.syndrome]}-like illness",
                            f"{district}: {PEOPLE_WORD.get(st, 'people')} sick at {c.setting}"])
        # Lead sentence, then one attributed sentence per claim (so a story quoting a poster, the setting's notice,
        # and a new interview carries three attributions).
        sents = [f"Several {PEOPLE_WORD.get(st, 'people')} at {c.setting} in {district} have reported {sym}."]
        sents += [self.claim_sentence(x, doc, rng) for x in doc.claims]
        if not any(x.witness_role == "setting" for x in doc.claims):
            sents.append(rng.choice([f"{c.setting} did not immediately respond to a request for comment.",
                                     f"A spokesperson for {c.setting} could not be reached."]))
        # Optional closing advice; the empty choice means no closing sentence and is filtered out below.
        sents.append(rng.choice([f"The {self.w.district(c.district).health_office} advises anyone with symptoms to stay home.",
                                 "Health officials recommend frequent handwashing.", ""]))
        return title, " ".join(s for s in sents if s)

    def r_news_clinic(self, doc, rng, _):
        """Render a local news story about an urgent-care clinic seeing more patients with a syndrome."""
        c = self._c(doc)
        clinic = doc.slots["clinic"]
        sym = self.symptom(c.syndrome, rng)
        title = rng.choice([f"{clinic} sees uptick in {SEASON_WORD[c.syndrome]} cases",
                            f"Busy week at {clinic} as {sym} cases climb"])
        body = (f"Staff at {clinic} in {self.dname(c.district)} say they have treated {c.count} patients with {sym} over the "
                f"past few days. {self.claim_sentence(c, doc, rng)}")
        if c.setting:
            body += f" Several patients mentioned a connection to {c.setting}."
        return title, body

    def r_bulletin_investigation(self, doc, rng, _):
        """Render a health-office bulletin announcing an investigation of a cluster at a setting."""
        c = self._c(doc)
        lab = SYNDROME_LABEL[c.syndrome]
        sym = self.symptom(c.syndrome, rng)
        return (rng.choice([f"Investigation of {lab} at {c.setting}", f"Public health update: {lab} cluster at {c.setting}"]),
                f"The {c.witness} is investigating a cluster of {lab} associated with {c.setting}. As of today, {c.count} "
                f"cases have been reported. Residents who develop {sym} should stay home and contact their provider.")

    def r_news_followup(self, doc, rng, _):
        """Render a follow-up story with the health office's updated case count."""
        c = self._c(doc)
        return (f"Cases linked to {c.setting} rise to {c.count}",
                f"The number of people with {self.symptom(c.syndrome, rng)} linked to {c.setting} has risen to {c.count}, "
                f"the {c.witness} said. Officials are continuing to investigate the source.")

    def r_news_denial(self, doc, rng, _):
        """Render a news story reporting a setting's denial of online illness claims."""
        c = self._c(doc)
        return (rng.choice([f"{c.setting} says illness reports are unfounded", f"{c.setting} disputes online illness claims"]),
                f"{c.setting} said in a statement that it has no reports of unusual illness, after "
                f"posts on social media claimed people there had {self.symptom(c.syndrome, rng)}.")

    def r_news_correction(self, doc, rng, docs):
        """Render a correction stating that the corrected story's illnesses occurred months ago."""
        c = self._c(doc)
        orig_title = self.titles.get(doc.corrects, "earlier article")
        month = MONTHS[doc.slots["month"] - 1]
        # The correction is a separate document; copies of the corrected story are left uncorrected.
        return (f"Correction: {orig_title}",
                f"An earlier version of this article said the illnesses at {c.setting} occurred this week. They occurred in "
                f"{month}, {doc.slots['months_ago']} months ago, and the outbreak was declared over at that time. There is no "
                f"current cluster.")

    # ---------- exposure stress setting ----------
    # A non-infectious cluster: the forum post describes illness before the cause is known; the notice, the news
    # story, and the bulletin give the cause and say it cannot spread. slots["cause"] is a key of EXPOSURE.
    def _exposure(self, doc, rng):
        """Return the exposure description for a document and one symptom phrase for it."""
        e = EXPOSURE[doc.slots["cause"]]
        return e, rng.choice(e["symptoms"])

    def r_forum_exposure(self, doc, rng, _):
        """Render a first-hand forum post about several people falling ill at once at a setting, before the cause is known."""
        c = self._c(doc)
        _, sym = self._exposure(doc, rng)
        n = vague(c.count, rng)
        who = {"school": f"{n} kids from my son's class", "care_home": f"{n} residents in my mother's wing",
               "venue": f"{n} people in our group", "workplace": f"{n} people on my shift"}[self.place_type(c.setting)]
        title = rng.choice([f"What happened at {c.setting} today?", f"{c.setting} - people sent home sick?",
                            f"Heads up re: {c.setting}"])
        # Capitalize only the first letter (str.capitalize would also lower-case the rest of the phrase).
        body = (f"{who[0].upper() + who[1:]} at {c.setting} got sick at the same time today, with {sym}. Nobody has told us why. "
                f"Is anyone else seeing this?\n— {c.witness} ({c.witness_role})")
        return title, body

    def r_notice_exposure(self, doc, rng, _):
        """Render a setting's notice that people were treated after a chemical exposure, which is not infectious."""
        c = self._c(doc)
        e, sym = self._exposure(doc, rng)
        people = PEOPLE_WORD[self.place_type(c.setting)]
        title = rng.choice([f"{c.setting}: incident update", f"Notice from {c.setting}"])
        body = (f"Today {c.count} {people} were treated for {sym} after {e['cause']}. The fire department has ventilated the "
                f"building, and the affected area is closed until it is repaired. This was {e['what']}, not an infectious "
                f"illness, and it cannot spread from person to person. Everyone treated is expected to recover fully.")
        return title, body

    def r_news_exposure(self, doc, rng, _):
        """Render a local news story about people treated after an exposure at a setting, giving the cause."""
        c = self._c(doc)
        e, sym = self._exposure(doc, rng)
        people = PEOPLE_WORD[self.place_type(c.setting)]
        office = self.w.district(c.district).health_office
        title = rng.choice([f"{c.count} treated after {e['short']} at {c.setting}",
                            f"{people.capitalize()} at {c.setting} treated after {e['short']}"])
        body = (f"{c.count} {people} at {c.setting} in {self.dname(c.district)} were treated for {sym} "
                f"{self.day_phrase(c, doc.pub_day, rng)} after {e['cause']}, according to {c.witness}. Firefighters "
                f"ventilated the building. A spokesperson for the {office} said the illnesses were caused by the exposure, "
                f"were not infectious, and that no further cases are expected.")
        return title, body

    def r_bulletin_exposure(self, doc, rng, _):
        """Render a health-office statement that a cluster at a setting was a non-infectious exposure."""
        c = self._c(doc)
        e, sym = self._exposure(doc, rng)
        people = PEOPLE_WORD[self.place_type(c.setting)]
        return (rng.choice([f"Statement on the incident at {c.setting}", f"Public health update: {e['short']} at {c.setting}"]),
                f"The {c.witness} confirms that {c.count} {people} at {c.setting} were treated for {sym} after {e['cause']}. "
                f"This was {e['what']}, not an infectious disease outbreak. The illnesses cannot spread between people, no "
                f"further cases are expected, and there is no risk to the public.")

    def r_aggregator_copy(self, doc, rng, docs):
        """Render an aggregator copy of a story: a near-verbatim reprint or a paraphrase that reuses the original
        quotes, with or without attribution."""
        orig = docs[doc.copy_of]
        c = doc.claims[0]
        lead = f"According to the {orig.source_name}, " if doc.slots.get("orig_cited") else rng.choice(["Reports say ", "", "Local reports indicate "])
        st = self.place_type(c.setting)
        # 40% of illness-report copies, and every copy of any other claim kind (denials, seasonal, distant, ...), are
        # reprints; the rest are paraphrases.
        if rng.random() < 0.4 or c.kind != "illness_report":
            # near-verbatim reprint
            raw = self.raw_body[orig.doc_id]
            title = f"{orig.title}" if rng.random() < 0.5 else f"ROUNDUP: {orig.title}"
            body = (lead + self._lc(raw)) if lead else raw
            return title, body
        if c.setting:
            title = rng.choice([f"{self.dname(c.district)}: illness at {c.setting}", f"What we know about illness at {c.setting}",
                                f"Illness cluster? {c.setting} in focus"])
            parts = [f"{lead}{PEOPLE_WORD.get(st, 'people')} at {c.setting} have reported {self.symptom(c.syndrome, rng)}."]
        else:
            title = rng.choice([f"{self.dname(c.district)}: {SEASON_WORD[c.syndrome]} cases climb",
                                f"What we know about the {SEASON_WORD[c.syndrome]} uptick in {self.dname(c.district)}"])
            parts = [f"{lead}clinics in {self.dname(c.district)} have reported more {self.symptom(c.syndrome, rng)} than usual."]
        # Paraphrase: new framing, but a member of the public is quoted with the same cached quote as the original,
        # so the copy still shares that quotation word for word.
        for x in doc.claims:
            if x.witness_role in (None, "health_office", "clinician", "setting"):
                parts.append(self.claim_sentence(x, doc, rng))
            else:
                parts.append(f"{x.witness}, a {x.witness_role}, was quoted as saying: \"{self.quote_for(x, rng, doc.pub_day)}\"")
        return title, " ".join(parts)

    def r_aggregator_social(self, doc, rng, docs):
        """Render an aggregator item amplifying a viral forum post."""
        c = self._c(doc)
        orig = docs[doc.copy_of]
        forum = self.w.district(c.district).forum
        # Names the forum only when the copy cites the post; the quote is the post's own (cached) words either way.
        where = f"the {forum}" if doc.slots.get("orig_cited") else "social media"
        return (rng.choice([f"Social media: worries about {c.setting}", f"Viral post raises alarm about {c.setting}"]),
                f"A post on {where} by {c.witness} has drawn dozens of replies. \"{self.quote_for(c, rng, orig.pub_day)}\" "
                f"the post reads. The claims have not been independently verified.")

    def r_news_seasonal(self, doc, rng, _):
        """Render a news story on the usual seasonal rise of a syndrome (within expected levels)."""
        c = self._c(doc)
        district = self.dname(c.district)
        return (rng.choice([f"{SEASON_WORD[c.syndrome].capitalize()} season arrives in {district}",
                            f"Doctors see usual seasonal rise in {SEASON_WORD[c.syndrome]} cases"]),
                f"Doctors in {district} say they are seeing the usual seasonal rise in {self.symptom(c.syndrome, rng)}. "
                f"\"We see this every year around now,\" said {c.witness}. Levels remain within the expected range for the "
                f"time of year, according to the {self.w.district(c.district).health_office}.")

    def r_bulletin_seasonal(self, doc, rng, _):
        """Render a health-office weekly update describing seasonal activity within the expected range."""
        c = self._c(doc)
        return (f"Weekly update: {SYNDROME_LABEL[c.syndrome]} activity",
                f"{SYNDROME_LABEL[c.syndrome].capitalize()} activity in {self.dname(c.district)} is rising, consistent with the "
                f"usual seasonal pattern. Levels remain within the expected range. No clusters have been identified.")

    def r_forum_seasonal(self, doc, rng, _):
        """Render a vague forum post about seasonal illness that names no setting."""
        c = self._c(doc)
        sym = self.symptom(c.syndrome, rng)
        return (rng.choice([f"Everyone has {SEASON_WORD[c.syndrome]}?", "Is this going around?"]),
                f"Seems like half the street has {sym}. Probably just the season but wow.\n— {c.witness}")

    def r_notice_reminder(self, doc, rng, _):
        """Render a school's routine seasonal health reminder."""
        c = self._c(doc)
        return (f"{c.setting}: seasonal health reminder",
                f"As {SEASON_WORD[c.syndrome]} season arrives, please keep children with {self.symptom(c.syndrome, rng)} at home "
                f"and remind them to wash hands often. This is a routine reminder; there is no outbreak at the school.")

    def r_national_distant(self, doc, rng, _):
        """Render a national story about an outbreak in a distant region, or an update on it."""
        c = self._c(doc)
        lab = SYNDROME_LABEL[c.syndrome]
        # slots["update"] is 0 for the first national item and 1 for the follow-up (loud variants only), which reports
        # 30% more cases.
        n = int(c.count * (1 + 0.3 * doc.slots.get("update", 0)))
        title = (f"{self.w.distant_region} {lab} outbreak: {n} cases" if doc.slots.get("update", 0) == 0
                 else f"{self.w.distant_region} outbreak grows to {n} cases")
        return title, (f"Health authorities in {self.w.distant_region} have reported {n} cases of {self.symptom(c.syndrome, rng)} "
                       f"in an outbreak that began last month. Officials there say the source is under investigation.")

    def r_news_distant_local(self, doc, rng, _):
        """Render a local story in which officials say no local cases are linked to the distant outbreak."""
        c = self._c(doc)
        district = self.dname(c.district)
        return (f"{district} officials: no local cases linked to {self.w.distant_region} outbreak",
                f"The {c.witness} says no cases of {SYNDROME_LABEL[c.syndrome]} linked to the outbreak in "
                f"{self.w.distant_region} have been identified in {district}. Residents traveling there should watch for "
                f"{self.symptom(c.syndrome, rng)}.")

    def r_bulletin_distant(self, doc, rng, _):
        """Render a health-office statement that no local cases are linked to the distant outbreak."""
        c = self._c(doc)
        return (f"Statement on the {self.w.distant_region} outbreak",
                f"No cases associated with the {self.w.distant_region} outbreak have been identified in {self.dname(c.district)}. "
                f"We are monitoring the situation.")

    def r_forum_distant_worry(self, doc, rng, _):
        """Render a worried forum post about the distant outbreak that names a local school."""
        c = self._c(doc)
        return (f"Should we worry about the {self.w.distant_region} outbreak?",
                f"My kids go to {c.setting} and I keep reading about {self.symptom(c.syndrome, rng)} in {self.w.distant_region}. "
                f"Is there anything here yet?\n— {c.witness}")

    # ---------- ordinary coverage ----------
    # Documents with no claims, generated at rates that depend on the variant, never on the label. Some mention routine
    # illness (r_routine_illness, r_health_tip, r_forum_minor_illness), so symptom words also appear outside storylines.
    def _d(self, doc):
        """Return the district object for the document's home district."""
        return self.w.district(doc.home_district)

    def r_sports(self, doc, rng, _):
        """Render an ordinary sports story."""
        d = self._d(doc)
        a, b = rng.sample(TEAMS, 2)
        return (f"{d.name.split()[0]} {a} edge {b} in overtime",
                f"The {d.name.split()[0]} {a} beat the {b} {rng.randint(2, 5)}-{rng.randint(0, 2)} on {WEEKDAYS[self.w.date(doc.pub_day).weekday()]}, "
                f"extending their winning streak to {rng.randint(2, 6)} games.")

    def r_routine_illness(self, doc, rng, _):
        """Render a sports story that mentions players out sick (routine background illness)."""
        d = self._d(doc)
        a, b = rng.sample(TEAMS, 2)
        syn = rng.choice(["respiratory", "gastrointestinal"])
        return (f"{d.name.split()[0]} {a} fall to {b}",
                f"The {a} lost {rng.randint(1, 3)}-{rng.randint(3, 5)} while playing without two starters who were out with "
                f"{self.symptom(syn, rng)}. The coach said both are expected back next week.")

    def r_council(self, doc, rng, _):
        """Render an ordinary council-meeting story."""
        d = self._d(doc)
        topic = rng.choice(["a new bike lane", "parking fees", "library hours", "a housing proposal", "park maintenance"])
        return (f"{d.name} council debates {topic}",
                f"Council members in {d.name} spent {rng.randint(1, 3)} hours debating {topic}. A vote is expected next month.")

    def r_weather(self, doc, rng, _):
        """Render an ordinary weather story."""
        d = self._d(doc)
        w = rng.choice(["Cold snap", "Heavy rain", "Strong winds", "A warm spell"])
        return (f"{w} expected across {d.name}",
                f"Forecasters say {w.lower()} will reach {d.name} by the weekend. Residents should plan accordingly.")

    def r_community_event(self, doc, rng, _):
        """Render an ordinary story about an event at a local venue."""
        d = self._d(doc)
        v = rng.choice(d.venues)
        e = rng.choice(["a charity dinner", "a craft fair", "a jazz night", "a fundraiser", "a cooking class"])
        return f"{v} hosts {e}", f"{v} in {d.name} will host {e} this weekend. Organizers expect a big turnout."

    def r_business(self, doc, rng, _):
        """Render an ordinary new-business story."""
        d = self._d(doc)
        shop = rng.choice(["bookshop", "bike repair shop", "coffee roaster", "hardware store"])
        st = rng.choice(STREETS)
        return f"New {shop} opens on {st} Street", f"A new {shop} opened on {st} Street in {d.name} this week."

    def r_traffic(self, doc, rng, _):
        """Render an ordinary road-closure story."""
        d = self._d(doc)
        st = rng.choice(STREETS)
        return f"Roadworks to close {st} Street", f"{st} Street in {d.name} will be closed for {rng.randint(2, 9)} days for repairs."

    def r_health_tip(self, doc, rng, _):
        """Render a generic health-advice column that mentions symptoms but makes no local claim."""
        syn = rng.choice(["respiratory", "gastrointestinal", "rash_fever"])
        sym = self.symptom(syn, rng)
        return (rng.choice([f"How to avoid {sym} while traveling", f"Ask the doctor: when is {sym} serious?"]),
                f"Most cases of {sym} resolve on their own, but see a doctor if symptoms last more than a few days. "
                f"Hand washing remains the best prevention.")

    def r_school_event(self, doc, rng, _):
        """Render an ordinary school-achievement story."""
        d = self._d(doc)
        s = rng.choice(d.schools)
        e = rng.choice(["win regional science fair", "stage spring musical", "raise funds for new library", "plant community garden"])
        return f"{s} students {e}", f"Students at {s} in {d.name} {e.replace('win', 'won').replace('stage', 'staged')} this week."

    def r_forum_lost_pet(self, doc, rng, _):
        """Render an ordinary lost-pet forum post."""
        return ("Lost cat near " + rng.choice(STREETS) + " Street", f"Grey tabby, answers to Pickle. Please message me.\n— {doc.slots['poster']}")

    def r_forum_recommendation(self, doc, rng, _):
        """Render an ordinary forum request for a recommendation."""
        what = rng.choice(["a plumber", "a dentist", "a good bakery", "a piano teacher", "a dog walker"])
        return f"Recommendations for {what}?", f"Just moved here. Can anyone recommend {what}? Thanks!\n— {doc.slots['poster']}"

    def r_forum_roadworks(self, doc, rng, _):
        """Render an ordinary forum post about a road closure."""
        st = rng.choice(STREETS)
        return f"{st} Street closure again?", f"Anyone know how long {st} Street will be closed?\n— {doc.slots['poster']}"

    def r_forum_event(self, doc, rng, _):
        """Render an ordinary forum post about an event at a local venue."""
        d = self._d(doc)
        v = rng.choice(d.venues)
        return f"Going to the event at {v}?", f"Looking for people to carpool to {v} on Saturday.\n— {doc.slots['poster']}"

    def r_forum_complaint(self, doc, rng, _):
        """Render an ordinary forum complaint."""
        return rng.choice(["Noise on Friday nights", "Bins not collected", "Potholes everywhere"]), \
            f"Is anyone else annoyed by this? Who do we call?\n— {doc.slots['poster']}"

    def r_forum_minor_illness(self, doc, rng, _):
        """Render a forum post about a child's minor illness (routine background illness, no setting)."""
        syn = rng.choice(["respiratory", "gastrointestinal"])
        return ("Pharmacy open late?",
                f"My kid has {self.symptom(syn, rng)}. Is any pharmacy open late tonight?\n— {doc.slots['poster']}")

    def r_notice_menu(self, doc, rng, _):
        """Render an ordinary menu notice."""
        p = doc.slots["place"]
        return f"{p}: this week's menu", "Monday pasta, Tuesday soup, Wednesday curry. Menus may change."

    def r_notice_event(self, doc, rng, _):
        """Render an ordinary upcoming-events notice."""
        p = doc.slots["place"]
        return f"{p}: upcoming events", f"Open house on {rng.choice(WEEKDAYS)} afternoon. All are welcome."

    def r_notice_hours(self, doc, rng, _):
        """Render an ordinary opening-hours notice."""
        p = doc.slots["place"]
        return f"{p}: holiday hours", f"{p} will have reduced hours next week."

    def r_bulletin_routine(self, doc, rng, _):
        """Render the weekly surveillance summary with background visit counts (within expected levels)."""
        d = self._d(doc)
        wc = doc.slots["week_counts"]
        return (f"Weekly surveillance summary for {d.name}",
                f"This week, providers in {d.name} reported {wc['respiratory']} visits for respiratory illness and "
                f"{wc['gastrointestinal']} for gastrointestinal illness. Both are within expected levels.")

    def r_national_politics(self, doc, rng, _):
        """Render an ordinary national politics story."""
        return "Parliament passes budget", "Lawmakers approved the annual budget after a long debate."

    def r_national_economy(self, doc, rng, _):
        """Render an ordinary national economy story."""
        return "Inflation eases slightly", f"Consumer prices rose {rng.uniform(1.5, 3.5):.1f}% year on year."

    def r_national_health(self, doc, rng, _):
        """Render an ordinary national health-research story."""
        return "Study links sleep and heart health", "Researchers found adults who sleep seven hours have lower risk."

    def r_aggregator_ordinary(self, doc, rng, docs):
        """Render an aggregator reprint of an ordinary story."""
        orig = docs[doc.copy_of]
        lead = f"From the {orig.source_name}: " if doc.slots.get("orig_cited") else ""
        return orig.title, lead + self.raw_body[orig.doc_id]

    @staticmethod
    def _lc(text: str) -> str:
        """Lower-case the first letter when the text starts with one of a few common sentence openers ('The',
        'Several', ...), for splicing after a lead such as 'According to the X, '. Any other first word is assumed to be
        a proper noun (a place or person name) and kept."""
        first = text.split(" ", 1)[0]
        if first in ("The", "Several", "Staff", "Doctors", "Health", "A", "An", "Most", "Reports"):
            return text[0].lower() + text[1:]
        return text


def render_all(world: World, docs: list[DocSpec], seed: int) -> None:
    """Render every document in an episode, rendering originals before the copies and corrections that depend on them."""
    r = TemplateRenderer(world, seed)
    by_id = {d.doc_id: d for d in docs}
    # Render originals before copies (copies reuse original titles/quotes).
    # Sort by day, then originals before copies before corrections, then id. This order also decides which document
    # first writes each cached quote, so llm_paraphrase.paraphrase_episode repeats it exactly to rebuild the caches.
    order = sorted(docs, key=lambda d: (d.pub_day, d.copy_of is not None, d.corrects is not None, d.doc_id))
    pending = list(order)
    done: set[str] = set()
    # Each pass renders every pending document whose source (copy_of / corrects) is already rendered. A pass that
    # renders nothing means the dependencies form a cycle.
    while pending:
        progressed = False
        for d in list(pending):
            deps = [x for x in (d.copy_of, d.corrects) if x]
            if all(x in done for x in deps):
                r.render(d, by_id)
                done.add(d.doc_id)
                pending.remove(d)
                progressed = True
        if not progressed:
            raise RuntimeError("circular copy dependency")
