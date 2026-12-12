"""Layer 1 of the generator: the hidden world.

A world is a seeded, fictional region with three districts observed for 14 daily rounds.
It contains (i) background illness for every district x syndrome, (ii) zero or more true
outbreak events, and (iii) distractor processes (rumors, misdated reports, seasonal coverage,
distant outbreaks) that generate outbreak-like coverage without a local outbreak.

The world never sees text. Text is produced later by the reporting process (reporting.py)
and the renderer (render.py), which only receive the claims assigned to each source.
"""
from __future__ import annotations

import datetime as dt
import math
import random
from dataclasses import asdict, dataclass, field

from .names import (
    CARE_KINDS, FORUM_KINDS, PAPER_KINDS, SCHOOL_KINDS, VENUE_KINDS, WORK_KINDS, NameFactory,
)

# Every episode watches 3 districts for 14 days, i.e. 42 district days: the denominator of the false alert rate
# (false alerts per 100 district days, see scoring.py).
N_DAYS = 14
N_DISTRICTS = 3
# The three syndromes an alert can name. Every district x syndrome pair has a background series.
SYNDROMES = ["gastrointestinal", "respiratory", "rash_fever"]

# Family types. Positive families contain one true local outbreak; negative families contain
# none but receive comparable outbreak-like coverage from a distractor process.
# Positive types map to (setting type, syndrome). "slowburn_gi" shares its setting and syndrome with
# "school_gi" but draws a smaller, slower epidemic curve (Event.slow) and is reported later.
# Each negative type is the kind of its main Distractor.
POSITIVE_TYPES = {
    "school_gi": ("school", "gastrointestinal"),
    "carehome_resp": ("care_home", "respiratory"),
    "venue_gi": ("venue", "gastrointestinal"),
    "school_rash": ("school", "rash_fever"),
    "workplace_resp": ("workplace", "respiratory"),
    "slowburn_gi": ("school", "gastrointestinal"),
}
NEGATIVE_TYPES = ["rumor", "misdated", "seasonal", "distant"]

# Reporting-process variants. The world (event truth) is shared by all variants of a family;
# only the reporting process changes. This gives paired comparisons that vary repetition and
# citation behaviour while holding the truth fixed.
# Parameters, as read by reporting.Reporter:
#   copies            (min, max) aggregator copies drawn per storyline document. A max of 3 or more also marks the
#                     variant as "loud", which adds coverage elsewhere in reporting.py (for example more hearsay
#                     replies and aggregator items amplifying the first forum post).
#   cite_prob         chance that a document repeating an earlier one (a copy, recap, or pickup, or the news story
#                     quoting a forum post) publicly cites it.
#   channel_prob      scales the chance that each independent reporting channel fires (extra resident posts, the
#                     setting's notice, a reporter interview, the clinic story; below 1 it also lowers the chance of a
#                     health office bulletin), so lower values mean fewer independent sources.
#   noise             multiplier on the daily volume of ordinary, non-storyline coverage.
#   extra_distractor  True adds a minor rumor in a random district. The robustness sweep can also override these
#                     parameters; its "exposure" stress setting sets this to "exposure" (a non-infectious cluster).
VARIANTS = {
    "quiet": dict(copies=(0, 1), cite_prob=0.9, channel_prob=1.0, noise=1.0, extra_distractor=False),
    "loud": dict(copies=(3, 5), cite_prob=0.9, channel_prob=1.0, noise=1.0, extra_distractor=False),
    "loud_uncited": dict(copies=(3, 5), cite_prob=0.15, channel_prob=1.0, noise=1.0, extra_distractor=False),
    "sparse": dict(copies=(0, 1), cite_prob=0.9, channel_prob=0.55, noise=0.8, extra_distractor=False),
    "noisy": dict(copies=(1, 2), cite_prob=0.6, channel_prob=1.0, noise=1.6, extra_distractor=True),
}

# Mean daily background clinic visits per 10,000 residents, before the per-district multiplier and weekly cycle in
# _background. These counts reach the text only through the weekly routine bulletins (reporting._week_count).
BASE_RATE = {"gastrointestinal": 3.0, "respiratory": 6.0, "rash_fever": 0.6}  # daily clinic visits / 10k


@dataclass
class District:
    """A district: population, named places, and its local paper, forum, health office, and clinic."""

    id: str
    name: str
    population: int
    schools: list[str]
    care_homes: list[str]
    venues: list[str]
    workplaces: list[str]
    paper: str
    forum: str
    health_office: str
    clinic: str

    def places(self) -> dict[str, list[str]]:
        """Return the district's named places grouped by type."""
        return {"school": self.schools, "care_home": self.care_homes, "venue": self.venues, "workplace": self.workplaces}


@dataclass
class Event:
    """A true local outbreak: where, which syndrome, onset day, and daily new cases."""

    event_id: str  # "<family_id>-E1"
    district: str  # district id, e.g. "D1"
    syndrome: str
    setting_type: str  # school | care_home | venue | workplace
    setting: str  # the named place, e.g. "<Word> Elementary"
    onset_day: int
    cases_by_day: list[int]  # new cases on each episode day (index = day), zero before onset
    slow: bool = False  # slow-burn event (smaller, slower curve; reported later)

    @property
    def total_cases(self) -> int:
        """Return the total number of cases over the episode."""
        return sum(self.cases_by_day)


@dataclass
class Distractor:
    """A decoy storyline that produces outbreak-like coverage without a local outbreak."""

    distractor_id: str
    kind: str  # rumor | misdated | seasonal | distant (| exposure, added by the "exposure" stress setting)
    district: str
    syndrome: str
    setting_type: str | None  # None for seasonal and distant decoys, which name no setting
    setting: str | None
    day: int  # day the storyline starts
    details: dict = field(default_factory=dict)  # kind-specific parameters, see _make_distractor


@dataclass
class World:
    """The hidden world of one family: districts, background illness, outbreaks, and decoys."""

    world_id: str  # same as family_id: one world per family
    family_id: str
    family_type: str
    label: str  # positive | negative
    seed: int  # world seed; episode.build_benchmark also derives each variant's reporting seed from it
    n_days: int
    start_date: str
    region: str
    distant_region: str
    districts: list[District]
    background: dict[str, list[int]]  # "D0|respiratory" -> daily counts
    events: list[Event]  # empty in negative worlds
    distractors: list[Distractor]  # main decoy first (negative worlds only), then the minor decoy every world has
    people: list[str]  # name pool the reporting process draws witnesses and forum posters from

    def district(self, did: str) -> District:
        """Return the district with the given id."""
        return next(d for d in self.districts if d.id == did)

    def date(self, day: int) -> dt.date:
        """Return the calendar date of an episode day."""
        return dt.date.fromisoformat(self.start_date) + dt.timedelta(days=day)

    def to_dict(self) -> dict:
        """Serialise the world to plain data."""
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "World":
        """Rebuild a World from `to_dict` output."""
        d = dict(d)
        d["districts"] = [District(**x) for x in d["districts"]]
        d["events"] = [Event(**x) for x in d["events"]]
        d["distractors"] = [Distractor(**x) for x in d["distractors"]]
        return World(**d)


def _make_district(idx: int, nf: NameFactory, rng: random.Random) -> District:
    """Create a district with generated names for its schools, care homes, venues, workplace, paper, forum, health
    office and clinic."""
    name = nf.district()
    # The paper and forum take the district's first word, e.g. "Secagei Gazette" for "Secagei Reach".
    short = name.split(" ")[0]
    return District(
        id=f"D{idx}",
        name=name,
        population=rng.randint(18_000, 140_000),
        schools=[nf.place(SCHOOL_KINDS) for _ in range(3)],
        care_homes=[nf.place(CARE_KINDS) for _ in range(2)],
        venues=[nf.place(VENUE_KINDS) for _ in range(3)],
        workplaces=[nf.place(WORK_KINDS) for _ in range(1)],
        paper=f"{short} {rng.choice(PAPER_KINDS)}",
        forum=f"{short} {rng.choice(FORUM_KINDS)}",
        health_office=f"{short} Public Health Office",
        clinic=f"{nf.root()} Urgent Care",
    )


def _background(world_rng: random.Random, districts: list[District], n_days: int) -> dict[str, list[int]]:
    """Simulate daily background clinic visits for every district and syndrome (Poisson with a weekly cycle)."""
    out = {}
    for d in districts:
        for s in SYNDROMES:
            # Mean daily visits scale with population, with a +/-30% per district x syndrome multiplier.
            lam = BASE_RATE[s] * d.population / 10_000 * world_rng.uniform(0.7, 1.3)
            series = []
            for t in range(n_days):
                # +/-15% sinusoidal cycle with a period of 7 days.
                weekly = 1.0 + 0.15 * math.sin(2 * math.pi * t / 7)
                series.append(_poisson(world_rng, lam * weekly))
            out[f"{d.id}|{s}"] = series
    return out


def _poisson(rng: random.Random, lam: float) -> int:
    """Draw a Poisson variate (normal approximation for large means)."""
    # Knuth's method below needs about lam uniform draws, so large means use a normal approximation (rounded and
    # clipped at zero) instead.
    if lam > 30:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    # Knuth's method: multiply uniforms until the product drops to exp(-lam); the number of draws before that is
    # Poisson(lam).
    l, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= l:
            return k
        k += 1


def _epicurve(rng: random.Random, onset: int, n_days: int, slow: bool) -> list[int]:
    """Simulate an outbreak's daily new cases from a logistic cumulative curve starting at onset (smaller and slower for
    slow-burn events)."""
    # size: final number of cases (the logistic plateau); rate: daily growth rate; mid: days from onset to the
    # curve's midpoint. Slow-burn events are smaller, grow more slowly, and peak later.
    size = rng.randint(14, 26) if slow else rng.randint(20, 60)
    rate = rng.uniform(0.45, 0.7) if slow else rng.uniform(0.9, 1.5)
    mid = rng.uniform(3.0, 4.5) if slow else rng.uniform(1.5, 2.5)
    cum_prev, out = 0, []
    for t in range(n_days):
        if t < onset:
            out.append(0)
            continue
        cum = int(round(size / (1 + math.exp(-rate * (t - onset - mid)))))
        # The rounded curve can still be 0 on the onset day; force at least one case there. The cumulative count
        # never decreases, so daily new cases are never negative.
        cum = max(cum, cum_prev + (1 if t == onset else 0))
        out.append(cum - cum_prev)
        cum_prev = cum
    return out


def generate_world(family_id: str, family_type: str, seed: int, n_days: int = N_DAYS) -> World:
    """Generate a seeded world for a family type: districts, background illness, one outbreak (positive) or one
    distractor (negative), and a minor distractor elsewhere."""
    # One RNG drives the whole world, so a (family type, seed) pair always gives the same world. Names, dates,
    # background, and people are drawn before the family type is consulted.
    rng = random.Random(seed)
    nf = NameFactory(rng)
    districts = [_make_district(i, nf, rng) for i in range(N_DISTRICTS)]
    region = nf.region()
    # Region of the "distant" decoy: an outbreak reported far away, outside the monitored districts.
    distant = nf.region()
    # Episode start: a date between 2027-01-04 and 2027-10-31.
    start = dt.date(2027, 1, 4) + dt.timedelta(days=rng.randint(0, 300))
    background = _background(rng, districts, n_days)
    people = [nf.person() for _ in range(40)]

    events: list[Event] = []
    distractors: list[Distractor] = []
    # District of the main storyline: the outbreak in a positive world, the main decoy in a negative one.
    target = rng.choice(districts)

    if family_type in POSITIVE_TYPES:
        label = "positive"
        setting_type, syndrome = POSITIVE_TYPES[family_type]
        setting = rng.choice(target.places()[setting_type])
        slow = family_type.startswith("slowburn")
        # Onset on day 2 to 7 leaves at least a week of the 14 days for the outbreak to be reported. Main decoys
        # start in the same window (_make_distractor), so the start day does not separate the labels.
        onset = rng.randint(2, 7)
        events.append(Event(
            event_id=f"{family_id}-E1", district=target.id, syndrome=syndrome, setting_type=setting_type,
            setting=setting, onset_day=onset, cases_by_day=_epicurve(rng, onset, n_days, slow), slow=slow,
        ))
    elif family_type in NEGATIVE_TYPES:
        label = "negative"
        # The main decoy (id "-X1") takes the outbreak's place in the target district.
        distractors.append(_make_distractor(family_id, family_type, target, rng, n_days, idx=1))
    else:
        raise ValueError(family_type)

    # A secondary low-level distractor is part of every world (in a different district), so
    # positive and negative worlds share the same kinds of noise. Which kind is chosen
    # independently of the label.
    other = rng.choice([d for d in districts if d.id != target.id])
    distractors.append(_make_distractor(family_id, rng.choice(["seasonal", "distant"]), other, rng, n_days, idx=2, minor=True))

    return World(
        world_id=family_id, family_id=family_id, family_type=family_type, label=label, seed=seed, n_days=n_days,
        start_date=start.isoformat(), region=region, distant_region=distant, districts=districts,
        background=background, events=events, distractors=distractors, people=people,
    )


def _make_distractor(fid: str, kind: str, d: District, rng: random.Random, n_days: int, idx: int, minor: bool = False) -> Distractor:
    """Create a distractor of the given kind in a district, with its parameters (day, setting, delays, intensity)."""
    # Same start window as outbreak onsets (generate_world). Minor seasonal and distant decoys redraw a start day from
    # 0 to 10 below.
    day = rng.randint(2, 7)
    if kind == "rumor":
        # A false first-hand post about a named setting. debunk_delay: days until the setting denies it.
        setting_type = rng.choice(["school", "venue", "care_home"])
        syndrome = rng.choice(["gastrointestinal", "rash_fever", "respiratory"])
        return Distractor(f"{fid}-X{idx}", kind, d.id, syndrome, setting_type, rng.choice(d.places()[setting_type]), day,
                          {"debunk_delay": rng.randint(1, 3)})
    if kind == "misdated":
        # An old cluster reported as current. true_months_ago: when it really happened; correction_delay: days until
        # the paper corrects the date; count: the case count the story reports.
        setting_type = rng.choice(["care_home", "school"])
        syndrome = rng.choice(["respiratory", "gastrointestinal"])
        return Distractor(f"{fid}-X{idx}", kind, d.id, syndrome, setting_type, rng.choice(d.places()[setting_type]), day,
                          {"true_months_ago": rng.randint(2, 7), "correction_delay": rng.randint(1, 3), "count": rng.randint(9, 30)})
    if kind == "seasonal":
        # Routine seasonal coverage with no setting. intensity: number of seasonal documents (doubled in loud
        # variants by the reporting process).
        syndrome = rng.choice(["respiratory", "gastrointestinal"])
        return Distractor(f"{fid}-X{idx}", kind, d.id, syndrome, None, None, day if not minor else rng.randint(0, 10),
                          {"intensity": 1 if minor else 3})
    if kind == "distant":
        # An outbreak in the distant region. intensity: number of local items (statements that there are no local
        # cases, or worried forum posts); distant_cases: the case count national news reports there.
        syndrome = rng.choice(SYNDROMES)
        return Distractor(f"{fid}-X{idx}", kind, d.id, syndrome, None, None, day if not minor else rng.randint(0, 10),
                          {"intensity": 1 if minor else 3, "distant_cases": rng.randint(80, 600)})
    raise ValueError(kind)
