"""Procedural fictional names.

District, region, place, and clinic names are built from random consonant-vowel syllables plus
a suffix (a geographic word such as "Reach", or a kind word such as "Elementary"), so every
world is populated with novel, non-real places. Combined with seeded generation, this means
no world (and therefore no outcome) can have been memorized from pre-training data, and a
fresh held-out test set can be regenerated at any time. Person names are random pairings of
common first and last names.
"""
from __future__ import annotations

import random

# Syllable parts for pseudo-words: each syllable is onset + vowel, and the word ends with an optional coda (the two
# empty codas make about one word in five end on a vowel).
_ONSETS = ["b", "br", "c", "d", "dr", "f", "g", "h", "k", "l", "m", "n", "p", "qu", "r", "s", "t", "th", "v", "w", "z"]
_VOWELS = ["a", "e", "i", "o", "u", "ae", "ei", "ou"]
_CODAS = ["", "", "n", "r", "l", "s", "th", "v", "m", "x"]
# Second word of a district name.
_PLACE_SUFFIX = ["Vale", "Reach", "Hollow", "Flats", "Crossing", "Heights", "Basin", "Ridge"]

# 36 first names x 29 surnames gives 1,044 possible people; a world draws 40 of them (world.generate_world).
FIRST_NAMES = [
    "Mara", "Jonah", "Priya", "Lena", "Tomas", "Aisha", "Grace", "Dev", "Nadia", "Owen", "Rosa", "Felix",
    "Hana", "Malik", "Ines", "Caleb", "Yara", "Simon", "Leila", "Arjun", "Clara", "Mateo", "Noor", "Evan",
    "Talia", "Ruben", "June", "Kofi", "Elise", "Ravi", "Sofia", "Brandon", "Mei", "Isaac", "Daria", "Luis",
]
SURNAMES = [
    "Ellison", "Okafor", "Brandt", "Vasquez", "Lindqvist", "Halloran", "Desai", "Moreau", "Kowalski", "Nakamura",
    "Achebe", "Fairweather", "Castellano", "Dunmore", "Iversen", "Pryce", "Tallis", "Quintero", "Abernathy",
    "Sorensen", "Whitlock", "Marchetti", "Osei", "Pemberton", "Ruiz", "Strand", "Ventura", "Ashdown", "Calder",
]
# Words for NameFactory.handle.
_HANDLE_WORDS = ["owl", "fern", "maple", "river", "sparrow", "stone", "pine", "cedar", "lark", "brook", "finch"]

# Kind words that follow a pseudo-word in place names ("<Word> Elementary"). The paper and forum kinds instead
# follow the district's first word ("<Word> Gazette"), see world._make_district.
SCHOOL_KINDS = ["Elementary", "Middle School", "Primary Academy"]
CARE_KINDS = ["House", "Senior Living", "Care Centre"]
VENUE_KINDS = ["Diner", "Community Hall", "Street Market", "Noodle Bar", "Bakery"]
WORK_KINDS = ["Packaging Plant", "Distribution Center", "Call Center"]
PAPER_KINDS = ["Courier", "Ledger", "Herald", "Gazette", "Tribune"]
FORUM_KINDS = ["Neighbors Board", "Community Forum", "Residents Exchange"]


def _word(rng: random.Random, syllables: tuple[int, int] = (2, 3)) -> str:
    """Build a random capitalised pseudo-word from consonant-vowel syllables."""
    # `syllables` is an inclusive (min, max) range for the number of onset + vowel syllables.
    n = rng.randint(*syllables)
    w = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(n)) + rng.choice(_CODAS)
    return w.capitalize()


class NameFactory:
    """Seeded generator that never repeats a name within one world."""

    def __init__(self, rng: random.Random):
        """Bind the seeded RNG and start an empty set of used names."""
        self.rng = rng
        # Every full name returned so far, across all name types. Uniqueness is checked on the full string, so the
        # same pseudo-word can still appear inside two different names.
        self.used: set[str] = set()

    def _unique(self, fn) -> str:
        """Call fn until it returns a name not yet used in this world."""
        # A world asks for 75 names in all (33 district, place, and clinic names, 2 regions, 40 people), so 200 tries
        # per name run out only if a name space is nearly exhausted.
        for _ in range(200):
            name = fn()
            if name not in self.used:
                self.used.add(name)
                return name
        raise RuntimeError("name space exhausted")

    def root(self) -> str:
        """Return a unique pseudo-word (used for clinic names)."""
        return self._unique(lambda: _word(self.rng))

    def district(self) -> str:
        """Return a unique district name such as '<Word> Reach'."""
        return self._unique(lambda: f"{_word(self.rng)} {self.rng.choice(_PLACE_SUFFIX)}")

    def region(self) -> str:
        """Return a unique region name of the form '<Word> Province'."""
        return self._unique(lambda: f"{_word(self.rng, (2, 3))} Province")

    def person(self) -> str:
        """Return a unique 'First Last' person name."""
        return self._unique(lambda: f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(SURNAMES)}")

    def handle(self, person: str) -> str:
        """Derive a forum handle from a person's name."""
        # Not called by the current generator: reporting.Reporter.forum_source builds handles as "first_l".
        first, last = person.split(" ", 1)
        style = self.rng.randint(0, 2)
        if style == 0:
            return f"{first.lower()}_{last[0].lower()}"
        if style == 1:
            return f"{first.lower()}{self.rng.randint(10, 99)}"
        return f"{self.rng.choice(_HANDLE_WORDS)}_{first.lower()}"

    def place(self, kinds: list[str]) -> str:
        """Return a unique place name of one of the given kinds (e.g. '<Word> Elementary')."""
        return self._unique(lambda: f"{_word(self.rng, (2, 2))} {self.rng.choice(kinds)}")
