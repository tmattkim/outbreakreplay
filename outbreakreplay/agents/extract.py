"""Public-text extraction used by the scripted agents.

Operates only on what an agent can see: title, body, source metadata, public citations, and
the public directory. Uses its own keyword stems (broader than the renderer's phrase table).
Documents are split into *claim units*: attributed sentences (a quoted resident, a notice,
a clinician, an official) so that one news story quoting three witnesses yields three units.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..textutil import sentences, shingles

# The word lists and patterns below were written against the template renderer's wording (render.py). Documents in
# the rewrite set say the same things in other words, which is why the SCRIPTED provenance agent does much worse
# there (see README).
#
# Syndrome stems, matched as lowercase substrings, so a stem matches any word that contains it.
SYNDROME_STEMS = {
    "gastrointestinal": ["vomit", "diarrh", "stomach", "gastro", "nausea", "norovirus", "food poisoning"],
    "respiratory": ["cough", "flu", "influenza", "respiratory", "breathing", "chest infection", "pneumonia"],
    "rash_fever": ["rash", "spots", "blister", "measles", "chickenpox"],
}
# Cue phrases for polarity_of, one list per polarity:
#   DENY: statements that there is no outbreak, no local cases, or no link.  CORRECTION: a paper's correction.
#   STALE: the illness is over or happened long ago (the answers to misdated stories).
#   HEARSAY: second-hand talk and reactions to a story.  SEASONAL: routine seasonal coverage.
#   GENERIC: health items unrelated to a local cluster.
DENY = ["no reports of unusual illness", "no unusual illness", "within the normal range", "no cases", "no local cases",
        "not linked", "unfounded", "disputes", "no current outbreak", "no current cluster", "no outbreak",
        "no clusters have been identified", "residents are well", "normal levels", "no complaints"]
CORRECTION = ["correction:", "an earlier version of this article"]
STALE = ["declared over", "months ago", "was resolved at the time", "occurred in january", "occurred in february",
         "occurred in march", "occurred in april", "occurred in may", "occurred in june", "occurred in july",
         "occurred in august", "occurred in september", "occurred in october", "occurred in november",
         "occurred in december"]
HEARSAY = ["i heard", "my neighbor said", "apparently", "supposedly", "haven't seen it myself", "can anyone confirm",
           "saw the", "story about", "hope everyone is ok"]
SEASONAL = ["usual seasonal", "every year", "seasonal pattern", "season arrives", "routine reminder",
            "probably just the season", "within the expected range", "within expected levels"]
GENERIC = ["while traveling", "ask the doctor", "most cases of", "expected back next week", "pharmacy open late"]

# A person's name as the templates write it: "Dr. Surname" or "First Last".
NAME = r"(?:Dr\. [A-Z][a-z]+|[A-Z][a-z]+ [A-Z][a-z]+)"
# Sentence-level attributions in news, aggregator and national text ('"..." said Ann Lee, a parent',
# 'Ann Lee, a parent, wrote ...', 'A post ... by Ann Lee has drawn ...', 'Dr. Okafor said the clinic ...').
# Group 1 is the witness name.
WITNESS_PATTERNS = [
    re.compile(rf"said ({NAME}), an? "),
    re.compile(rf"({NAME}), an? [a-z' -]+?, (?:wrote|was quoted|told)"),
    re.compile(rf"by ({NAME}) has drawn"),
    re.compile(rf"\" ({NAME}), an? [a-z' -]+?, told"),
    re.compile(rf"({NAME}) said the clinic"),
    re.compile(rf"said ({NAME})\."),
]
# Signature line of a firsthand forum post: a dash, then "Name (role)". Replies and reactions sign with a name only.
SIGNATURE = re.compile(rf"— ({NAME}) \(([a-z' -]+)\)")
# A quotation of at least 20 characters; reused quotes link copies to their original (see _qkey).
QUOTE = re.compile(r"\"([^\"]{20,})\"")
# A stated case count such as "12 students".
COUNT = re.compile(r"\b(\d{1,3})\s+(?:students|residents|customers|employees|patients|cases|people)")


@dataclass
class Unit:
    """One attributed assertion inside a document."""
    doc_id: str
    kind: str  # resident | setting | clinic | official | unattributed
    polarity: str  # assert | deny | correction | stale | hearsay | seasonal | generic | external
    witness: str | None  # who it is attributed to: a person's name, a setting name, or the health office
    quote_key: str | None  # normalised quotation (see _qkey), shared by documents that reuse the same quote
    setting: str | None
    count: int | None
    sentence: str
    primary: bool  # True if the doc *is* the primary source for this unit (notice doc, bulletin, first-hand post)


@dataclass
class DocInfo:
    """What the extractor reads from one public document: places, districts, syndromes, polarity, claim units, shingles,
    and attribution."""
    doc_id: str
    source_id: str
    source_type: str
    source_name: str
    pub_day: int
    title: str
    body: str
    citations: list[str]
    districts: set[str] = field(default_factory=set)
    settings: set[str] = field(default_factory=set)  # named places from the directory (schools, care homes, ...)
    syndromes: set[str] = field(default_factory=set)
    polarity: str = "assert"  # document-level polarity: a polarity_of label, or "external"
    units: list[Unit] = field(default_factory=list)
    shingles: set = field(default_factory=set)  # 4-word shingles of the body, for near-duplicate detection
    mentions_external: bool = False  # names a province other than the episode's region
    according_to: str | None = None  # X in "According to the X," (how aggregator copies credit their source)


class Extractor:
    """Keyword and pattern extractor over public text, indexed by the episode's public directory."""

    def __init__(self, directory: dict):
        """Index the public directory: district names, place-to-district and place-type maps, and district-specific
        sources."""
        self.dir = directory
        # district name -> district id
        self.district_names = {d["name"]: d["id"] for d in directory["districts"]}
        # place name -> district id, and place name -> place type
        self.place_to_district = {}
        self.place_type = {}
        for d in directory["districts"]:
            for t, ps in d["places"].items():
                for p in ps:
                    self.place_to_district[p] = d["id"]
                    self.place_type[p] = t
        # name of a district's own paper, forum, health office or clinic -> district id
        self.source_to_district = {}
        for d in directory["districts"]:
            for k in ("paper", "forum", "health_office", "clinic"):
                self.source_to_district[d[k]] = d["id"]
        self.region = directory["region"]
        # Any "<Name> Province" that is not the episode's own region marks coverage from elsewhere.
        self._province = re.compile(r"\b([A-Z][a-z]+ Province)\b")

    @staticmethod
    def syndromes_in(text: str) -> set[str]:
        """Return the syndromes whose keyword stems occur in the text."""
        t = text.lower()
        return {s for s, stems in SYNDROME_STEMS.items() if any(st in t for st in stems)}

    @staticmethod
    def polarity_of(text: str) -> str:
        """Classify text by cue phrases, in priority order: correction, stale, deny, seasonal, generic, hearsay, else
        assert."""
        # First match wins, so when a text carries cues of several kinds the earlier check decides. For example, a
        # correction also says the illnesses occurred months ago (a STALE cue) and is still labelled a correction.
        t = text.lower()
        if any(c in t for c in CORRECTION):
            return "correction"
        if any(c in t for c in STALE):
            return "stale"
        if any(c in t for c in DENY):
            return "deny"
        if any(c in t for c in SEASONAL):
            return "seasonal"
        if any(c in t for c in GENERIC):
            return "generic"
        if any(c in t for c in HEARSAY):
            return "hearsay"
        return "assert"

    def analyze(self, d: dict) -> DocInfo:
        """Analyse one public document: places, districts, syndromes, polarity, out-of-area mentions, shingles,
        attribution and claim units."""
        text = f"{d['title']}. {d['body']}"
        info = DocInfo(d["doc_id"], d["source_id"], d["source_type"], d["source_name"], d["pub_day"], d["title"],
                       d["body"], list(d.get("citations", [])))
        # Places and districts are found by exact substring match of directory names in the title and body.
        info.settings = {p for p in self.place_to_district if p in text}
        info.districts = {did for n, did in self.district_names.items() if n in text}
        info.districts |= {self.place_to_district[p] for p in info.settings}
        # If the text names no district, fall back to the home district of the source (a district's own paper,
        # forum, health office or clinic).
        src_home = self.source_to_district.get(d["source_name"])
        if not info.districts and src_home:
            info.districts = {src_home}
        # A notice is published by its place ("<place> notices"), so the source name gives the setting even when the
        # text does not repeat it.
        if d["source_type"] == "notice":
            place = d["source_name"].replace(" notices", "")
            if place in self.place_to_district:
                info.settings.add(place)
                info.districts.add(self.place_to_district[place])
        info.syndromes = self.syndromes_in(text)
        info.polarity = self.polarity_of(text)
        # An asserting document that names another province is treated as coverage of a distant outbreak, not a
        # local report.
        provs = {p for p in self._province.findall(text) if p != self.region}
        info.mentions_external = bool(provs)
        if info.mentions_external and info.polarity == "assert":
            info.polarity = "external"
        info.shingles = shingles(d["body"])
        m = re.search(r"According to the ([A-Z][\w ]+?),", d["body"])
        info.according_to = m.group(1) if m else None
        info.units = self._units(info)
        return info

    def _units(self, info: DocInfo) -> list[Unit]:
        """Split a document into attributed claim units (resident, setting, clinic, official or unattributed) based on
        its source type."""
        units: list[Unit] = []
        # If several places are named, the alphabetically first one is used for every unit.
        setting = sorted(info.settings)[0] if info.settings else None
        body = info.body
        st = info.source_type
        pol = info.polarity
        # Forum post: one resident unit. A signed asserting post is a firsthand report and the primary source (its
        # quote key comes from the text before the template's "Is anyone else ..." question). Anything else (a
        # reply, a reaction to a story, an unsigned post) is a non-primary unit with no witness, and an asserting one
        # is downgraded to hearsay.
        if st == "forum":
            sig = SIGNATURE.search(body)
            first = body.split(" Is anyone else")[0].strip()
            if sig and pol == "assert":
                units.append(Unit(info.doc_id, "resident", "assert", sig.group(1), _qkey(first), setting, _count(body),
                                  first, primary=True))
            else:
                units.append(Unit(info.doc_id, "resident", pol if pol != "assert" else "hearsay", None, None, setting,
                                  _count(body), body[:200], primary=False))
            return units
        # A notice is the setting speaking for itself: one primary setting unit.
        if st == "notice":
            units.append(Unit(info.doc_id, "setting", pol, setting, None, setting, _count(body), body[:200], primary=True))
            return units
        # A health office bulletin is the office speaking for itself: one primary official unit.
        if st == "health_office":
            units.append(Unit(info.doc_id, "official", pol, info.source_name, None, setting, _count(body), body[:200],
                              primary=True))
            return units
        # News, aggregator and national text: one unit per attributed sentence, so a story quoting three witnesses
        # yields three units. These units are second-hand (not primary), except a clinician quoted in a local news
        # story, which is how clinic reports reach the public.
        for s in sentences(body):
            low = s.lower()
            q = QUOTE.search(s)
            wit = None
            for pat in WITNESS_PATTERNS:
                m = pat.search(s)
                if m:
                    wit = m.group(1)
                    break
            # A sentence's own cue (e.g. a denial) overrides the document polarity; otherwise it inherits it.
            spol = self.polarity_of(s) if self.polarity_of(s) != "assert" else pol
            # The branches below are checked in order: report of a setting's notice or office, report of the health
            # office, a clinician ("Dr."), then any other named witness or quotation (treated as a resident).
            if "said in a notice" in low or (setting and low.startswith(f"according to {ADMIN_WORDS}")):
                units.append(Unit(info.doc_id, "setting", spol, setting, None, setting, _count(s), s, primary=False))
            elif "according to the school office" in low or "according to the administrator" in low or "according to management" in low:
                units.append(Unit(info.doc_id, "setting", spol, setting, None, setting, _count(s), s, primary=False))
            elif "public health office said" in low or "is investigating a cluster" in low or ("public health office" in low and "cases" in low):
                units.append(Unit(info.doc_id, "official", spol, "health_office", None, setting, _count(s), s, primary=False))
            elif wit and wit.startswith("Dr."):
                units.append(Unit(info.doc_id, "clinic", spol, wit, _qkey(q.group(1)) if q else None, setting, _count(s), s,
                                  primary=st == "news"))
            elif wit or q:
                units.append(Unit(info.doc_id, "resident", spol, wit, _qkey(q.group(1)) if q else None, setting, _count(s), s,
                                  primary=False))
        # A story that reports the setting's own denial adds a setting denial unit.
        if "statement that it has no reports" in body:
            units.append(Unit(info.doc_id, "setting", "deny", setting, None, setting, None, body[:200], primary=False))
        # Nothing attributed: the whole document becomes one weak unattributed unit.
        if not units:
            units.append(Unit(info.doc_id, "unattributed", pol, None, None, setting, _count(body), body[:200], primary=False))
        return units


# How the templates refer to a school's administration ("According to the school office, ..."). Used in _units at
# call time, so defining it after the class is fine.
ADMIN_WORDS = "the school office"


def _qkey(q: str | None) -> str | None:
    """Normalise a quotation to a lowercase key of its first 12 words (None if too short) so reused quotes can be
    matched."""
    if not q:
        return None
    # Letters only, so punctuation and numbers do not break the match; quotes under 4 words are too generic to link.
    toks = re.findall(r"[a-z]+", q.lower())
    return " ".join(toks[:12]) if len(toks) >= 4 else None


def _count(s: str) -> int | None:
    """Return the first case or person count stated in the text, if any."""
    m = COUNT.search(s)
    return int(m.group(1)) if m else None
