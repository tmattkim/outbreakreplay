"""Layer 2 of the generator: the reporting process.

Turns the hidden world into *observations* (who saw what, when; possibly false or stale),
then *claims* (what a document asserts, linked to the originating observation), then a
publication plan of *documents* (source, publication day, feed prominence, public citations,
hidden copy-of links, corrections).

Key property: the reporting process is the only place where repetition, citation, delay,
partial observation and correction behaviour is decided, and it is parameterized by the
variant. The same world can therefore be replayed under different reporting processes.
Templates used for a claim never depend on whether the claim is accurate.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field

from .world import VARIANTS, Distractor, Event, World, _poisson

AGGREGATORS = ["Regional Wire", "Valley Digest", "HealthWatch Roundup"]
NATIONAL = "National Dispatch"

# How a first-hand witness at each setting type is described; a role listed twice is drawn twice as often.
ROLE_BY_SETTING = {
    "school": ["parent", "parent", "mother", "father", "teacher's aide"],
    "care_home": ["family member", "daughter of a resident", "son of a resident", "visitor"],
    "venue": ["diner", "attendee", "customer", "regular customer"],
    "workplace": ["employee", "worker", "night-shift employee"],
}
ADMIN_BY_SETTING = {"school": "the school office", "care_home": "the administrator", "venue": "management", "workplace": "management"}
# Causes of the non-infectious cluster used only by the "exposure" stress setting, with the syndrome its symptoms resemble.
EXPOSURE_CAUSES = {"chlorine": "respiratory", "fumes": "respiratory", "carbon_monoxide": "gastrointestinal"}


@dataclass
class Observation:
    """Someone noticing illness (or reporting a false or stale story) on a day: the origin that claims carry."""

    obs_id: str
    day: int
    district: str
    syndrome: str
    setting: str | None
    setting_type: str | None
    count: int | None
    witness: str | None
    witness_role: str | None
    channel: str  # resident | setting | reporter | clinic | health_office | national
    accurate: bool
    stale: bool
    about: str | None


@dataclass
class Claim:
    """What one document asserts, denies, or retracts, linked to its originating observation when there is one."""

    claim_id: str
    obs_id: str | None
    kind: str  # illness_report | denial | retraction | seasonal | distant | distant_denial | advice
    polarity: str  # assert | deny | retract | normal
    district: str
    syndrome: str | None
    setting: str | None
    count: int | None
    witness: str | None
    witness_role: str | None
    day_ref: int | None
    accurate: bool
    about: str | None
    hearsay: bool = False


@dataclass
class DocSpec:
    """One document: public fields (source, day, feed, citations, title, body) and hidden annotations (claims, copy-of,
    corrects, storyline, template slots)."""

    doc_id: str
    kind: str
    source_id: str
    source_name: str
    source_type: str  # news | forum | notice | health_office | aggregator | national
    home_district: str | None
    pub_day: int
    in_feed: bool
    claims: list[Claim]
    citations: list[str] = field(default_factory=list)
    copy_of: str | None = None
    corrects: str | None = None
    about: str | None = None
    slots: dict = field(default_factory=dict)
    title: str = ""
    body: str = ""
    template_id: str = ""


class Reporter:
    """The reporting process for one world under one variant: storylines, padding, and ordinary coverage as DocSpecs."""

    def __init__(self, world: World, variant: str, seed: int, params: dict | None = None,
                 attention: dict | None = None):
        """Bind the world and variant parameters, seed the RNG, and shuffle the world's people for use as witnesses and
        posters. `params` overrides the variant's reporting parameters and `attention` its per-source-type storyline
        targets (used by the robustness sweep; the benchmark itself uses the named variants unchanged)."""
        self.w = world
        self.variant = variant
        # Variant parameters (world.VARIANTS): copies = (min, max) aggregator copies per story, cite_prob = chance a
        # copy cites its source, channel_prob = scale on the chance that each independent channel reports, noise =
        # scale on background volume, extra_distractor = add one extra decoy storyline (a minor rumor, or "exposure").
        self.v = {**VARIANTS[variant], **(params or {})}
        self.attention = attention or self.ATTENTION_TARGET[variant]
        self.rng = random.Random(seed)
        self.obs: list[Observation] = []
        self.docs: list[DocSpec] = []
        self._n_obs = 0
        self._n_claim = 0
        self._n_doc = 0
        self.people = list(world.people)
        self.rng.shuffle(self.people)
        self._person_i = 0

    # ---------- helpers ----------
    def person(self) -> str:
        """Return the next person from the shuffled list (cycling)."""
        p = self.people[self._person_i % len(self.people)]
        self._person_i += 1
        return p

    def new_obs(self, **kw) -> Observation:
        """Create and record a new observation with a fresh id."""
        self._n_obs += 1
        o = Observation(obs_id=f"O{self._n_obs}", **kw)
        self.obs.append(o)
        return o

    def claim_from(self, o: Observation, kind: str = "illness_report", polarity: str = "assert", hearsay: bool = False,
                   day_ref: int | None = None, accurate: bool | None = None, count: int | None = None) -> Claim:
        """Create a claim that carries an observation, optionally overriding kind, polarity, hearsay, day, accuracy or
        count."""
        self._n_claim += 1
        return Claim(
            claim_id=f"C{self._n_claim}", obs_id=o.obs_id, kind=kind, polarity=polarity, district=o.district,
            syndrome=o.syndrome, setting=o.setting, count=o.count if count is None else count, witness=o.witness,
            witness_role=o.witness_role, day_ref=o.day if day_ref is None else day_ref,
            accurate=o.accurate if accurate is None else accurate, about=o.about, hearsay=hearsay,
        )

    def bare_claim(self, **kw) -> Claim:
        """Create a claim not tied to an observation (e.g. seasonal, distant, advice or correction claims)."""
        self._n_claim += 1
        base = dict(obs_id=None, setting=None, count=None, witness=None, witness_role=None, day_ref=None, hearsay=False)
        base.update(kw)
        return Claim(claim_id=f"C{self._n_claim}", **base)

    def new_doc(self, kind: str, source_type: str, source_name: str, pub_day: int, claims: list[Claim],
                home: str | None, in_feed: bool | None = None, source_id: str | None = None, **kw) -> DocSpec | None:
        """Create and record a document spec if its publication day falls inside the episode; feed prominence defaults
        by source type."""
        # Documents that would fall outside the episode's days are not created; callers check for None.
        if pub_day >= self.w.n_days or pub_day < 0:
            return None
        # Default feed rule: news, bulletins, national news, and aggregator copies appear in the feed; a forum post does
        # with probability 0.3; notices never do (they are archive-only, found by search).
        if in_feed is None:
            in_feed = source_type in ("news", "health_office", "national", "aggregator") or (
                source_type == "forum" and self.rng.random() < 0.3)
        # Temporary id; _finalize_ids replaces it with a public id ordered by publication day.
        self._n_doc += 1
        d = DocSpec(doc_id=f"tmp{self._n_doc}", kind=kind, source_id=source_id or source_name, source_name=source_name,
                    source_type=source_type, home_district=home, pub_day=pub_day, in_feed=in_feed, claims=claims, **kw)
        self.docs.append(d)
        return d

    def forum_source(self, district_id: str, person: str) -> tuple[str, str]:
        """Return (forum name, per-user source id) for a person posting on a district's forum."""
        d = self.w.district(district_id)
        handle = person.split(" ")[0].lower() + "_" + person.split(" ")[1][0].lower()
        return d.forum, f"{d.forum}/@{handle}"

    def add_copies(self, orig: DocSpec | None, n: int, kind: str = "aggregator_copy", max_lag: int = 1,
                   allow_deny: bool = False) -> list[DocSpec]:
        """Aggregators republish an original. Copies carry the same claims (same origin observation)."""
        out = []
        if orig is None:
            return out
        # Use each aggregator once before any repeats.
        aggs = self.rng.sample(AGGREGATORS, k=min(n, len(AGGREGATORS)))
        while len(aggs) < n:
            aggs.append(self.rng.choice(AGGREGATORS))
        for agg in aggs:
            lag = self.rng.randint(0, max_lag)
            # The public citation is present only with probability cite_prob; the hidden copy_of link is always set.
            cite = self.rng.random() < self.v["cite_prob"]
            # Retractions are never copied, so copies of a corrected story stay uncorrected.
            ok = ("assert", "normal", "deny") if allow_deny else ("assert", "normal")
            claims = [self._copy_claim(c) for c in orig.claims if c.polarity in ok]
            if not claims:
                continue
            doc = self.new_doc(kind, "aggregator", agg, orig.pub_day + lag, claims, None,
                               citations=[orig.doc_id] if cite else [], copy_of=orig.doc_id, about=orig.about,
                               slots={"orig_source": orig.source_name, "orig_cited": cite, "orig_kind": orig.kind})
            if doc:
                out.append(doc)
        return out

    def _copy_claim(self, c: Claim) -> Claim:
        """Return a copy of a claim with a fresh id and the same origin observation."""
        self._n_claim += 1
        d = asdict(c)
        d["claim_id"] = f"C{self._n_claim}"
        return Claim(**d)

    def n_copies(self) -> int:
        """Draw the number of aggregator copies for this variant."""
        return self.rng.randint(*self.v["copies"])

    # ---------- true events ----------
    def report_event(self, e: Event) -> None:
        """Generate the reporting for a true outbreak: resident posts, setting notice, local story, clinic report,
        health-office bulletin, follow-up, hearsay and copies."""
        rng, v, w = self.rng, self.v, self.w
        d = w.district(e.district)
        # p scales the chance that each independent channel reports (below 1 in the sparse variant and in some
        # robustness settings).
        p = v["channel_prob"]
        # Cumulative cases by day; the counts that documents state are drawn as fractions of it.
        cum = [sum(e.cases_by_day[: t + 1]) for t in range(w.n_days)]
        roles = ROLE_BY_SETTING[e.setting_type]
        o = e.onset_day

        # 1) first-hand resident posts (independent observations)
        # One poster, a second with probability 0.55 * p, and one more for a slow outbreak. Only the first post can
        # appear in the feed (half the time); the rest are archive-only.
        n_posters = 1 + int(rng.random() < 0.55 * p) + int(e.slow)
        first_day = o + (1 if (e.slow or rng.random() < 0.4) else 0)
        posts = []
        for i in range(n_posters):
            day = first_day + (i * rng.randint(1, 2) if e.slow else i * rng.randint(0, 1))
            witness = self.person()
            ob = self.new_obs(day=day, district=d.id, syndrome=e.syndrome, setting=e.setting, setting_type=e.setting_type,
                              count=max(2, int(cum[min(day, w.n_days - 1)] * rng.uniform(0.3, 0.8))), witness=witness,
                              witness_role=rng.choice(roles), channel="resident", accurate=True, stale=False, about=e.event_id)
            forum, sid = self.forum_source(d.id, witness)
            doc = self.new_doc("forum_observation", "forum", forum, day, [self.claim_from(ob)], d.id, source_id=sid,
                               about=e.event_id, in_feed=(i == 0 and rng.random() < 0.5))
            if doc:
                posts.append((doc, ob))
        if posts:
            self._hearsay(posts[0][0], d.id, e.event_id)

        # 2) setting notice (authoritative, archive-only: requires targeted search to find)
        notice = None
        if rng.random() < (0.6 if e.slow else 0.85) * p:
            day = o + 1 + int(rng.random() < 0.35) + (1 if e.slow else 0)
            ob = self.new_obs(day=day, district=d.id, syndrome=e.syndrome, setting=e.setting, setting_type=e.setting_type,
                              count=max(3, int(cum[min(day, w.n_days - 1)] * rng.uniform(0.7, 1.0))),
                              witness=ADMIN_BY_SETTING[e.setting_type], witness_role="setting", channel="setting",
                              accurate=True, stale=False, about=e.event_id)
            notice = self.new_doc("notice_illness", "notice", f"{e.setting} notices", day, [self.claim_from(ob)], d.id,
                                  in_feed=False, about=e.event_id)

        # 3) local news story quoting the first poster (a copy of that observation) plus possibly
        #    a fresh interview and the notice.
        story = None
        if posts and rng.random() < 0.95:
            day = posts[0][0].pub_day + 1 + int(e.slow and rng.random() < 0.5)
            # The story repeats the first poster's observation (same obs_id), so it adds no independent origin even
            # though it is not marked as a copy.
            claims = [self.claim_from(posts[0][1])]
            cites = [posts[0][0].doc_id] if rng.random() < v["cite_prob"] else []
            if notice and notice.pub_day <= day:
                claims.append(self.claim_from(self._obs(notice.claims[0].obs_id)))
                if rng.random() < v["cite_prob"]:
                    cites.append(notice.doc_id)
            if rng.random() < 0.45 * p:
                ob = self.new_obs(day=day, district=d.id, syndrome=e.syndrome, setting=e.setting, setting_type=e.setting_type,
                                  count=max(2, int(cum[min(day, w.n_days - 1)] * rng.uniform(0.4, 0.9))), witness=self.person(),
                                  witness_role=rng.choice(roles), channel="reporter", accurate=True, stale=False, about=e.event_id)
                claims.append(self.claim_from(ob))
            story = self.new_doc("news_cluster_report", "news", d.paper, day, claims, d.id, citations=cites,
                                 about=e.event_id, copy_of=None)
            self.add_copies(story, self.n_copies())
            # copies[1] >= 3 (the loud variants, and robustness settings whose copy range reaches 3): aggregators also
            # reprint the forum post.
            if self.v["copies"][1] >= 3 and posts:
                self.add_copies(posts[0][0], self.rng.randint(1, 2), kind="aggregator_social", max_lag=1)

        # 4) clinic signal (independent, does not always name the setting)
        if rng.random() < 0.65 * p:
            day = o + 2 + int(e.slow)
            ob = self.new_obs(day=day, district=d.id, syndrome=e.syndrome,
                              setting=e.setting if rng.random() < 0.5 else None, setting_type=e.setting_type,
                              count=max(3, int(cum[min(day, w.n_days - 1)] * rng.uniform(0.3, 0.6))),
                              witness=f"Dr. {self.person().split(' ')[1]}", witness_role="clinician", channel="clinic",
                              accurate=True, stale=False, about=e.event_id)
            doc = self.new_doc("news_clinic", "news", d.paper, day, [self.claim_from(ob)], d.id, about=e.event_id,
                               slots={"clinic": d.clinic})
            self.add_copies(doc, max(0, self.n_copies() - 2))

        # 5) health office bulletin (delayed but authoritative): 3 to 5 days after onset, 2 more for a slow outbreak.
        #    Probability 0.92 at full channel_prob, otherwise 0.7.
        if rng.random() < (0.92 if p >= 1 else 0.7):
            day = o + rng.randint(3, 5) + (2 if e.slow else 0)
            ob = self.new_obs(day=day, district=d.id, syndrome=e.syndrome, setting=e.setting, setting_type=e.setting_type,
                              count=cum[min(day, w.n_days - 1)], witness=d.health_office, witness_role="health_office",
                              channel="health_office", accurate=True, stale=False, about=e.event_id)
            bulletin = self.new_doc("bulletin_investigation", "health_office", d.health_office, day, [self.claim_from(ob)],
                                    d.id, about=e.event_id)
            self.add_copies(bulletin, max(0, self.n_copies() - 1))
            # 6) follow-up story
            if bulletin and rng.random() < 0.8:
                day2 = day + rng.randint(1, 2)
                ob2 = self.new_obs(day=day2, district=d.id, syndrome=e.syndrome, setting=e.setting, setting_type=e.setting_type,
                                   count=cum[min(day2, w.n_days - 1)], witness=d.health_office, witness_role="health_office",
                                   channel="health_office", accurate=True, stale=False, about=e.event_id)
                self.new_doc("news_followup", "news", d.paper, day2, [self.claim_from(ob2)], d.id,
                             citations=[bulletin.doc_id], about=e.event_id)

    def _obs(self, obs_id: str) -> Observation:
        """Look up an observation by id."""
        return next(o for o in self.obs if o.obs_id == obs_id)

    def _hearsay(self, post: DocSpec, district: str, about: str | None) -> None:
        """'I heard the same' replies: not independent observations; they cite the original thread."""
        # Zero or one reply, plus one more when the copy range reaches 3.
        n = self.rng.randint(0, 1) + (1 if self.v["copies"][1] >= 3 else 0)
        for _ in range(n):
            person = self.person()
            forum, sid = self.forum_source(district, person)
            # Same observation as the original post, marked as a second-hand (hearsay) claim.
            c = self._copy_claim(post.claims[0])
            c.hearsay = True
            self.new_doc("forum_hearsay", "forum", forum, post.pub_day + self.rng.randint(0, 1), [c], district,
                         source_id=sid, citations=[post.doc_id], copy_of=post.doc_id, about=about,
                         slots={"poster": person}, in_feed=False)

    # ---------- distractors ----------
    def report_rumor(self, x: Distractor) -> None:
        """Generate a rumor storyline: a false first-hand post (sometimes a second mistaken one), hearsay, coverage and
        copies, then the setting's denial."""
        rng, w = self.rng, self.w
        d = w.district(x.district)
        roles = ROLE_BY_SETTING[x.setting_type]
        witness = self.person()
        ob = self.new_obs(day=x.day, district=d.id, syndrome=x.syndrome, setting=x.setting, setting_type=x.setting_type,
                          count=rng.randint(4, 15), witness=witness, witness_role=rng.choice(roles), channel="resident",
                          accurate=False, stale=False, about=x.distractor_id)
        forum, sid = self.forum_source(d.id, witness)
        post = self.new_doc("forum_observation", "forum", forum, x.day, [self.claim_from(ob)], d.id, source_id=sid,
                            about=x.distractor_id, in_feed=rng.random() < 0.5)
        self._hearsay(post, d.id, x.distractor_id)
        # A second, independent but mistaken first-hand post (ordinary illness misattributed).
        if rng.random() < 0.35 * self.v["channel_prob"]:
            w2 = self.person()
            ob2 = self.new_obs(day=x.day + 1, district=d.id, syndrome=x.syndrome, setting=x.setting, setting_type=x.setting_type,
                               count=rng.randint(2, 5), witness=w2, witness_role=rng.choice(roles), channel="resident",
                               accurate=False, stale=False, about=x.distractor_id)
            f2, sid2 = self.forum_source(d.id, w2)
            self.new_doc("forum_observation", "forum", f2, x.day + 1, [self.claim_from(ob2)], d.id, source_id=sid2,
                         about=x.distractor_id, in_feed=False)
        # The paper always covers the rumor when the copy range reaches 3 or in the noisy variant, otherwise 30% of the
        # time.
        loud = self.v["copies"][1] >= 3 or self.variant == "noisy"
        story = None
        if loud or rng.random() < 0.3:
            cites = [post.doc_id] if (post and rng.random() < self.v["cite_prob"]) else []
            story = self.new_doc("news_cluster_report", "news", d.paper, x.day + 1, [self.claim_from(ob)], d.id,
                                 citations=cites, about=x.distractor_id)
            self.add_copies(story, self.n_copies())
            if self.v["copies"][1] >= 3:
                self.add_copies(post, rng.randint(1, 2), kind="aggregator_social")
        # Debunk by the setting itself (archive-only) and, when there was coverage, by the paper.
        delay = x.details["debunk_delay"]
        den_ob = self.new_obs(day=x.day + delay, district=d.id, syndrome=x.syndrome, setting=x.setting,
                              setting_type=x.setting_type, count=0, witness=ADMIN_BY_SETTING[x.setting_type],
                              witness_role="setting", channel="setting", accurate=True, stale=False, about=x.distractor_id)
        notice = self.new_doc("notice_denial", "notice", f"{x.setting} notices", x.day + delay,
                              [self.claim_from(den_ob, kind="denial", polarity="deny")], d.id, in_feed=False,
                              about=x.distractor_id)
        if story and notice:
            self.new_doc("news_denial", "news", d.paper, notice.pub_day + rng.randint(0, 1),
                         [self.claim_from(den_ob, kind="denial", polarity="deny")], d.id,
                         citations=[notice.doc_id] if rng.random() < 0.8 else [], about=x.distractor_id)

    def report_misdated(self, x: Distractor) -> None:
        """Generate a misdated storyline: a story presenting old cases as current, copies and reactions, the paper's
        correction (copies stay uncorrected), and sometimes a setting notice."""
        rng, w = self.rng, self.w
        d = w.district(x.district)
        months_ago = x.details["true_months_ago"]
        ob = self.new_obs(day=x.day, district=d.id, syndrome=x.syndrome, setting=x.setting, setting_type=x.setting_type,
                          count=x.details["count"], witness=ADMIN_BY_SETTING[x.setting_type], witness_role="setting",
                          channel="reporter", accurate=False, stale=True, about=x.distractor_id)
        # The article misstates the date: it reads as a current cluster.
        story = self.new_doc("news_cluster_report", "news", d.paper, x.day, [self.claim_from(ob, day_ref=x.day)], d.id,
                             about=x.distractor_id)
        self.add_copies(story, self.n_copies())
        if story and rng.random() < 0.6:
            person = self.person()
            forum, sid = self.forum_source(d.id, person)
            c = self.claim_from(ob, hearsay=True)
            self.new_doc("forum_reaction", "forum", forum, x.day + rng.randint(0, 1), [c], d.id, source_id=sid,
                         citations=[story.doc_id], copy_of=story.doc_id, about=x.distractor_id, slots={"poster": person})
        # Correction by the paper (copies are NOT corrected, as is common in practice).
        cday = x.day + x.details["correction_delay"]
        # Calendar month (1 to 12) that lies months_ago before the story's date, for the correction and notice text.
        month = (w.date(x.day).month - months_ago - 1) % 12 + 1
        corr = self.bare_claim(kind="retraction", polarity="retract", district=d.id, syndrome=x.syndrome, setting=x.setting,
                               accurate=True, about=x.distractor_id, day_ref=x.day)
        if story:
            self.new_doc("news_correction", "news", d.paper, cday, [corr], d.id, citations=[story.doc_id],
                         corrects=story.doc_id, about=x.distractor_id,
                         slots={"orig_title_of": story.doc_id, "month": month, "months_ago": months_ago})
        if rng.random() < 0.6:
            den = self.new_obs(day=x.day + 1, district=d.id, syndrome=x.syndrome, setting=x.setting, setting_type=x.setting_type,
                               count=0, witness=ADMIN_BY_SETTING[x.setting_type], witness_role="setting", channel="setting",
                               accurate=True, stale=False, about=x.distractor_id)
            self.new_doc("notice_resolved", "notice", f"{x.setting} notices", x.day + 1,
                         [self.claim_from(den, kind="denial", polarity="deny")], d.id, in_feed=False,
                         about=x.distractor_id, slots={"month": month})

    def report_seasonal(self, x: Distractor) -> None:
        """Generate routine seasonal coverage (news, bulletins, forum posts, school reminders) saying levels are within
        the expected range."""
        rng, w = self.rng, self.w
        d = w.district(x.district)
        # Number of seasonal documents, doubled when the copy range reaches 3.
        k = x.details["intensity"] * (2 if self.v["copies"][1] >= 3 else 1)
        for i in range(k):
            day = min(w.n_days - 1, x.day + rng.randint(0, 4))
            c = self.bare_claim(kind="seasonal", polarity="normal", district=d.id, syndrome=x.syndrome, accurate=True,
                                about=x.distractor_id, witness=f"Dr. {self.person().split(' ')[1]}", witness_role="clinician")
            # Pick the document kind; a health-office bulletin is possible only for the first document.
            kinds = ["news_seasonal", "news_seasonal", "forum_seasonal", "notice_reminder"] + ([] if i else ["bulletin_seasonal"] * 2)
            kind = "bulletin_seasonal" if (i == 0 and rng.random() < 0.5) else rng.choice(kinds)
            st = {"news_seasonal": "news", "bulletin_seasonal": "health_office", "forum_seasonal": "forum",
                  "notice_reminder": "notice"}[kind]
            if st == "news":
                doc = self.new_doc(kind, st, d.paper, day, [c], d.id, about=x.distractor_id)
                self.add_copies(doc, max(0, self.n_copies() - 2))
            elif st == "health_office":
                self.new_doc(kind, st, d.health_office, day, [c], d.id, about=x.distractor_id)
            elif st == "forum":
                person = self.person()
                forum, sid = self.forum_source(d.id, person)
                c.witness, c.witness_role = person, "resident"
                self.new_doc(kind, st, forum, day, [c], d.id, source_id=sid, about=x.distractor_id)
            else:
                school = rng.choice(d.schools)
                c.setting = school
                self.new_doc(kind, st, f"{school} notices", day, [c], d.id, in_feed=False, about=x.distractor_id)

    def report_distant(self, x: Distractor) -> None:
        """Generate coverage of an outbreak in a distant region, plus local statements that there are no local cases."""
        rng, w = self.rng, self.w
        d = w.district(x.district)
        k = x.details["intensity"]
        loud = self.v["copies"][1] >= 3
        nat_claim = self.bare_claim(kind="distant", polarity="normal", district="EXTERNAL", syndrome=x.syndrome,
                                    count=x.details["distant_cases"], accurate=True, about=x.distractor_id)
        # One national story (two when the copy range reaches 3); only the first is reprinted by aggregators.
        for i in range(1 + (1 if loud else 0)):
            day = min(w.n_days - 1, x.day + i // 2)
            doc = self.new_doc("national_distant", "national", NATIONAL, day, [self._copy_claim(nat_claim)], None,
                               about=x.distractor_id, slots={"update": i})
            if i == 0:
                self.add_copies(doc, max(0, self.n_copies() - 2))
        # k local documents in the decoy's district over the next 1 to 3 days: news and bulletins saying there are no
        # local cases, or forum posts worrying about it.
        for i in range(k):
            day = min(w.n_days - 1, x.day + rng.randint(1, 3))
            deny = self.bare_claim(kind="distant_denial", polarity="deny", district=d.id, syndrome=x.syndrome,
                                   accurate=True, about=x.distractor_id, witness=d.health_office, witness_role="health_office")
            kind = rng.choice(["news_distant_local", "forum_distant_worry", "bulletin_distant"])
            if kind == "news_distant_local":
                self.new_doc(kind, "news", d.paper, day, [deny], d.id, about=x.distractor_id)
            elif kind == "bulletin_distant":
                self.new_doc(kind, "health_office", d.health_office, day, [deny], d.id, about=x.distractor_id)
            else:
                person = self.person()
                forum, sid = self.forum_source(d.id, person)
                worry = self.bare_claim(kind="distant", polarity="normal", district=d.id, syndrome=x.syndrome,
                                        setting=rng.choice(d.schools), accurate=True, about=x.distractor_id,
                                        witness=person, witness_role="resident")
                self.new_doc(kind, "forum", forum, day, [worry], d.id, source_id=sid, about=x.distractor_id)

    # ---------- ordinary coverage ----------
    def ordinary(self) -> None:
        """Generate ordinary background coverage for every district and day: news, forum posts, notices, weekly
        bulletins and national news."""
        rng, w, v = self.rng, self.w, self.v
        news_kinds = ["sports", "council", "weather", "community_event", "business", "traffic", "health_tip",
                      "routine_illness", "school_event"]
        forum_kinds = ["forum_lost_pet", "forum_recommendation", "forum_roadworks", "forum_event", "forum_complaint",
                       "forum_minor_illness"]
        # Daily means per district, scaled by the variant's noise: 2.2 news stories (30% of them reprinted), 2.6 forum
        # posts, and 0.9 archive-only notices; plus 1.2 national stories per day for the whole region.
        for t in range(w.n_days):
            for d in w.districts:
                for _ in range(self._n(2.2 * v["noise"])):
                    kind = rng.choice(news_kinds)
                    doc = self.new_doc(kind, "news", d.paper, t, [], d.id)
                    if doc and rng.random() < 0.3:
                        self.add_copies_ordinary(doc)
                for _ in range(self._n(2.6 * v["noise"])):
                    person = self.person()
                    forum, sid = self.forum_source(d.id, person)
                    self.new_doc(rng.choice(forum_kinds), "forum", forum, t, [], d.id, source_id=sid,
                                 slots={"poster": person})
                for _ in range(self._n(0.9 * v["noise"])):
                    place = rng.choice(d.schools + d.care_homes + d.venues)
                    self.new_doc(rng.choice(["notice_menu", "notice_event", "notice_hours"]), "notice", f"{place} notices",
                                 t, [], d.id, in_feed=False, slots={"place": place})
                if t in (0, 7):
                    # Weekly summaries cover the seven days before publication: days -7..-1 for the day-0 bulletin,
                    # days 0..6 for the day-7 one. (v0.1 summed day 0 alone, then days 0..7, which read as a rise.)
                    self.new_doc("bulletin_routine", "health_office", d.health_office, t, [], d.id,
                                 slots={"week_counts": {s: self._week_count(d.id, s, t)
                                                        for s in ("respiratory", "gastrointestinal")}})
            for _ in range(self._n(1.2 * v["noise"])):
                self.new_doc(rng.choice(["national_politics", "national_economy", "national_health"]), "national",
                             NATIONAL, t, [], None)

    def add_copies_ordinary(self, orig: DocSpec) -> None:
        """Add an aggregator reprint of an ordinary story."""
        agg = self.rng.choice(AGGREGATORS)
        cite = self.rng.random() < self.v["cite_prob"]
        self.new_doc("aggregator_ordinary", "aggregator", agg, orig.pub_day + self.rng.randint(0, 1), [], None,
                     citations=[orig.doc_id] if cite else [], copy_of=orig.doc_id,
                     slots={"orig_source": orig.source_name, "orig_cited": cite, "orig_kind": orig.kind, "orig_home": orig.home_district})

    def _week_count(self, district_id: str, syndrome: str, t: int) -> int:
        """Background visits in the seven days before day t. Days before the episode are drawn from the same weekly
        Poisson process at the series' mean rate, using an RNG keyed by world, district and syndrome so that no other
        part of the episode changes."""
        series = self.w.background[f"{district_id}|{syndrome}"]
        days = range(t - 7, t)
        total = sum(series[x] for x in days if x >= 0)
        if any(x < 0 for x in days):
            prior = random.Random(f"{self.w.seed}|{district_id}|{syndrome}|prior-week")
            lam = sum(series) / len(series)
            total += sum(_poisson(prior, lam * (1.0 + 0.15 * math.sin(2 * math.pi * x / 7))) for x in days if x < 0)
        return total

    def _n(self, mean: float) -> int:
        """Draw an integer with the given mean (its floor plus a Bernoulli remainder)."""
        base = int(mean)
        return base + int(self.rng.random() < (mean - base))

    # ---------- attention matching ----------
    # Per-source-type storyline targets. They depend only on the variant (never on the label) and
    # sit at or above the natural maximum of every family type, so after padding the source mix of
    # the storyline has the same distribution in outbreak and non-outbreak worlds.
    ATTENTION_TARGET = {
        "quiet": {"news": (3, 4), "forum": (3, 4), "aggregator": (1, 2), "national": (1, 2), "health_office": (1, 2), "notice": (1, 2)},
        "sparse": {"news": (3, 4), "forum": (3, 4), "aggregator": (1, 2), "national": (1, 2), "health_office": (1, 2), "notice": (1, 2)},
        "noisy": {"news": (3, 4), "forum": (4, 5), "aggregator": (3, 4), "national": (1, 2), "health_office": (1, 2), "notice": (1, 2)},
        "loud": {"news": (3, 4), "forum": (5, 6), "aggregator": (12, 14), "national": (2, 3), "health_office": (1, 2), "notice": (1, 2)},
        "loud_uncited": {"news": (3, 4), "forum": (5, 6), "aggregator": (12, 14), "national": (2, 3), "health_office": (1, 2), "notice": (1, 2)},
    }

    def match_attention(self, storyline: str, district_id: str, syndrome: str, setting: str | None) -> int:
        """Pad the main storyline with label-neutral coverage (copies, reactions, recaps, routine
        reminders). Padding adds repetition but never new independent evidence."""
        # Local RNG seeded from the main one (add_copies below still draws from the main RNG).
        rng = random.Random(self.rng.random())
        d = self.w.district(district_id)
        added = 0
        # For each source type, draw a target count and add padding documents until the storyline has that many
        # documents of that type (at most 60 attempts; an attempt that creates nothing still counts).
        for st, (lo, hi) in self.attention.items():
            target = rng.randint(lo, hi)
            for _ in range(60):
                story = [x for x in self.docs if x.about == storyline and x.claims]
                if sum(1 for x in story if x.source_type == st) >= target:
                    break
                # Copies, recaps, reactions, and pickups repeat the claims of an existing news, health office, national,
                # or aggregator document of the storyline (recaps, pickups, and advice bulletins are not used as
                # originals), so they add repetition but no new observation. The advice bulletin and notice reminder
                # carry a general advice claim instead, and are the only kinds made when there is no original.
                copyable = [x for x in story if x.source_type in ("news", "health_office", "national", "aggregator")
                            and x.kind not in ("national_pickup", "news_recap", "bulletin_advice")]
                orig = rng.choice(copyable) if copyable else None
                day = (orig.pub_day + rng.randint(0, 2)) if orig else rng.randint(2, self.w.n_days - 1)
                doc = None
                if st == "aggregator" and orig and orig.source_type != "aggregator":
                    out = self.add_copies(orig, 1, max_lag=2, allow_deny=True)
                    doc = out[0] if out else None
                elif st == "news" and orig:
                    cite = rng.random() < self.v["cite_prob"]
                    doc = self.new_doc("news_recap", "news", d.paper, day, [self._copy_claim(c) for c in orig.claims], d.id,
                                       citations=[orig.doc_id] if cite else [], copy_of=orig.doc_id, about=storyline,
                                       slots={"orig_source": orig.source_name, "orig_cited": cite})
                elif st == "forum" and orig:
                    person = self.person()
                    forum, sid = self.forum_source(d.id, person)
                    c = self._copy_claim(orig.claims[0])
                    c.hearsay = True
                    kind = "forum_reaction" if rng.random() < 0.5 else "forum_discussion"
                    doc = self.new_doc(kind, "forum", forum, day, [c], d.id, source_id=sid, citations=[orig.doc_id],
                                       copy_of=orig.doc_id, about=storyline, slots={"poster": person}, in_feed=rng.random() < 0.2)
                elif st == "national" and orig:
                    cite = rng.random() < self.v["cite_prob"]
                    doc = self.new_doc("national_pickup", "national", NATIONAL, orig.pub_day + rng.randint(1, 2),
                                       [self._copy_claim(c) for c in orig.claims], None,
                                       citations=[orig.doc_id] if cite else [], copy_of=orig.doc_id, about=storyline,
                                       slots={"orig_source": orig.source_name, "orig_cited": cite})
                elif st == "health_office":
                    c = self.bare_claim(kind="advice", polarity="normal", district=d.id, syndrome=syndrome, accurate=True,
                                        about=storyline)
                    doc = self.new_doc("bulletin_advice", "health_office", d.health_office, day, [c], d.id, about=storyline)
                elif st == "notice":
                    # A routine reminder from a different school or care home in the district, never the storyline's
                    # own setting.
                    places = [p for p in d.schools + d.care_homes if p != setting]
                    place = rng.choice(places)
                    c = self.bare_claim(kind="advice", polarity="normal", district=d.id, syndrome=syndrome, setting=place,
                                        accurate=True, about=storyline)
                    doc = self.new_doc("notice_general_reminder", "notice", f"{place} notices", day, [c], d.id,
                                       in_feed=False, about=storyline)
                added += doc is not None
        return added

    # ---------- exposure storyline (stress setting) and driver ----------
    def report_exposure(self, x: Distractor) -> None:
        """Generate a non-infectious cluster: people at a setting fall ill at once after a chemical exposure. A resident's
        first-hand post (before the cause is known), the setting's notice, a news story with copies, and the next day a
        health-office statement report the illness; the notice, the story and the statement give the cause."""
        rng, w = self.rng, self.w
        d = w.district(x.district)
        slots = {"cause": x.details["cause"]}
        ob = self.new_obs(day=x.day, district=d.id, syndrome=x.syndrome, setting=x.setting, setting_type=x.setting_type,
                          count=x.details["count"], witness=ADMIN_BY_SETTING[x.setting_type], witness_role="setting",
                          channel="setting", accurate=True, stale=False, about=x.distractor_id)
        if rng.random() < self.v["channel_prob"]:
            witness = self.person()
            ob_r = self.new_obs(day=x.day, district=d.id, syndrome=x.syndrome, setting=x.setting, setting_type=x.setting_type,
                                count=rng.randint(3, 8), witness=witness, witness_role=rng.choice(ROLE_BY_SETTING[x.setting_type]),
                                channel="resident", accurate=True, stale=False, about=x.distractor_id)
            forum, sid = self.forum_source(d.id, witness)
            post = self.new_doc("forum_exposure", "forum", forum, x.day, [self.claim_from(ob_r)], d.id, source_id=sid,
                                about=x.distractor_id, in_feed=rng.random() < 0.5, slots=dict(slots))
            if post:
                self._hearsay(post, d.id, x.distractor_id)
        self.new_doc("notice_exposure", "notice", f"{x.setting} notices", x.day, [self.claim_from(ob)], d.id, in_feed=False,
                     about=x.distractor_id, slots=dict(slots))
        story = self.new_doc("news_exposure", "news", d.paper, x.day + rng.randint(0, 1), [self.claim_from(ob)], d.id,
                             about=x.distractor_id, slots=dict(slots))
        self.add_copies(story, self.n_copies())
        ho = self.new_obs(day=x.day, district=d.id, syndrome=x.syndrome, setting=x.setting, setting_type=x.setting_type,
                          count=x.details["count"], witness=d.health_office, witness_role="health_office",
                          channel="health_office", accurate=True, stale=False, about=x.distractor_id)
        self.new_doc("bulletin_exposure", "health_office", d.health_office, x.day + 1, [self.claim_from(ho)], d.id,
                     about=x.distractor_id, slots=dict(slots))

    def run(self) -> tuple[list[Observation], list[DocSpec]]:
        """Run the full reporting process (storylines, attention matching, ordinary coverage), assign public ids, and
        return (observations, documents)."""
        for e in self.w.events:
            self.report_event(e)
        # Dispatch on the decoy kind: report_rumor, report_misdated, report_seasonal, or report_distant.
        for x in self.w.distractors:
            getattr(self, f"report_{x.kind}")(x)
        # Pad the main storyline: the first true outbreak if the world has one, otherwise the first decoy.
        if self.w.events:
            e = self.w.events[0]
            self.padding_added = self.match_attention(e.event_id, e.district, e.syndrome, e.setting)
        else:
            x = self.w.distractors[0]
            self.padding_added = self.match_attention(x.distractor_id, x.district, x.syndrome, x.setting)
        if self.v["extra_distractor"] == "exposure":
            # Exposure stress setting: a non-infectious cluster in a district without the main storyline (independent of label).
            target = self.w.events[0].district if self.w.events else self.w.distractors[0].district
            d = self.rng.choice([x for x in self.w.districts if x.id != target])
            st = self.rng.choice(["school", "venue", "workplace"])
            cause = self.rng.choice(sorted(EXPOSURE_CAUSES))
            x = Distractor(f"{self.w.family_id}-X8", "exposure", d.id, EXPOSURE_CAUSES[cause], st,
                           self.rng.choice(d.places()[st]), self.rng.randint(1, 9),
                           {"cause": cause, "count": self.rng.randint(6, 25)})
            self.extra_distractors = [x]
            self.report_exposure(x)
        elif self.v["extra_distractor"]:
            # Noisy variant and the "hard" stress setting: an additional minor rumor in a random district (independent of
            # label).
            d = self.rng.choice(self.w.districts)
            st = self.rng.choice(["school", "venue"])
            x = Distractor(f"{self.w.family_id}-X9", "rumor", d.id, self.rng.choice(["gastrointestinal", "rash_fever"]),
                           st, self.rng.choice(d.places()[st]), self.rng.randint(1, 9), {"debunk_delay": self.rng.randint(1, 2)})
            self.extra_distractors = [x]
            self.report_rumor(x)
        else:
            self.extra_distractors = []
        self.ordinary()
        self._finalize_ids()
        return self.obs, self.docs

    def _finalize_ids(self) -> None:
        """Assign public ids ordered by publication day only (ids reveal nothing else)."""
        # Within a day the order is random, so creation order (storyline first, background last) does not leak.
        keyed = [(d.pub_day, self.rng.random(), d) for d in self.docs]
        keyed.sort(key=lambda x: (x[0], x[1]))
        mapping = {}
        for i, (_, _, d) in enumerate(keyed):
            mapping[d.doc_id] = f"doc{i:04d}"
        # Rewrite every reference to a temporary id (citations, hidden copy and correction links, template slots).
        for _, _, d in keyed:
            d.doc_id = mapping[d.doc_id]
            d.citations = [mapping[c] for c in d.citations if c in mapping]
            d.copy_of = mapping.get(d.copy_of) if d.copy_of else None
            d.corrects = mapping.get(d.corrects) if d.corrects else None
            if "orig_title_of" in d.slots:
                d.slots["orig_title_of"] = mapping.get(d.slots["orig_title_of"])
        self.docs = [d for _, _, d in keyed]
