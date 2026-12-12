"""Episode construction, serialization, and benchmark splits.

An episode = one world replayed under one reporting variant. One episode file holds everything,
and the Episode class gives two views of it:
  * `public`  - what agents may ever see (documents with publication day, source, text,
                public citations; the district/place directory): public_docs() and directory().
  * `hidden`  - ground truth (events, distractors, observations, claim-level annotations,
                copy-of links): truth() and the hidden DocSpec fields. Only the scorer, the audits,
                the feedback generator, and the display tools that reveal the answer read it.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .render import render_all
from .reporting import DocSpec, Reporter
from .world import NEGATIVE_TYPES, POSITIVE_TYPES, VARIANTS, World, generate_world

# The only DocSpec fields agents can see (OutbreakEnv serves documents through public_docs). Everything else on a
# DocSpec (kind, claims, copy_of, corrects, about, slots, template_id, home_district) is hidden; tests/test_core.py
# checks that opened documents carry no other field.
PUBLIC_DOC_FIELDS = ("doc_id", "source_id", "source_name", "source_type", "pub_day", "title", "body", "citations", "in_feed")


@dataclass
class Episode:
    """One world under one reporting variant: the rendered documents plus the hidden world and observations behind them."""

    episode_id: str  # "<family_id>-<variant>", e.g. "F17-loud"
    family_id: str
    variant: str  # a VARIANTS name, or a robustness setting's tag
    split: str  # dev | val | test
    world: World
    docs: list[DocSpec]
    observations: list  # reporting.Observation records behind the claims
    # Decoys added by the reporting process rather than the world (the noisy variant's extra rumor, the exposure
    # stress setting's cluster). They depend on the variant, so they live here and not in the shared World.
    extra_distractors: list

    # ---- public view ----
    def public_docs(self) -> list[dict]:
        """Return the public projection of every document (only the fields agents may see)."""
        return [{k: getattr(d, k) for k in PUBLIC_DOC_FIELDS} for d in self.docs]

    def directory(self) -> dict:
        """Public gazetteer: monitored districts and their named places, plus known sources."""
        return {
            "region": self.world.region,
            "n_days": self.world.n_days,
            "start_date": self.world.start_date,
            "districts": [
                {"id": d.id, "name": d.name, "places": {t: list(p) for t, p in d.places().items()},
                 "paper": d.paper, "forum": d.forum, "health_office": d.health_office, "clinic": d.clinic}
                for d in self.world.districts
            ],
        }

    # ---- hidden view ----
    def truth(self) -> dict:
        """Return hidden ground truth: label, family type, events (with first informative signal day) and distractors."""
        # First informative signal: the earliest publication day of any document (feed or archive) that carries an
        # accurate claim asserting this event. Timely recall counts an alert within 3 days of it (scoring.py); None
        # means no accurate report was ever published, and the scorer leaves such events out of recall.
        first_signal = {}
        for e in self.world.events:
            days = [d.pub_day for d in self.docs if any(c.about == e.event_id and c.accurate and c.polarity == "assert"
                                                        for c in d.claims)]
            first_signal[e.event_id] = min(days) if days else None
        return {
            "label": self.world.label,
            "family_type": self.world.family_type,
            "events": [dict(asdict(e), first_signal_day=first_signal[e.event_id]) for e in self.world.events],
            "distractors": [asdict(x) for x in self.world.distractors + self.extra_distractors],
        }

    def to_dict(self) -> dict:
        """Serialise the episode, including hidden annotations, to JSON-compatible data."""
        return {
            "episode_id": self.episode_id, "family_id": self.family_id, "variant": self.variant, "split": self.split,
            "world": self.world.to_dict(), "docs": [asdict(d) for d in self.docs],
            "observations": [asdict(o) for o in self.observations],
            "extra_distractors": [asdict(x) for x in self.extra_distractors],
        }

    @staticmethod
    def from_dict(d: dict) -> "Episode":
        """Rebuild an Episode from `to_dict` output."""
        from .reporting import Claim, Observation
        from .world import Distractor
        docs = []
        for x in d["docs"]:
            x = dict(x)
            x["claims"] = [Claim(**c) for c in x["claims"]]
            docs.append(DocSpec(**x))
        return Episode(
            episode_id=d["episode_id"], family_id=d["family_id"], variant=d["variant"], split=d["split"],
            world=World.from_dict(d["world"]), docs=docs, observations=[Observation(**o) for o in d["observations"]],
            extra_distractors=[Distractor(**x) for x in d["extra_distractors"]],
        )


def build_episode(world: World, variant: str, split: str, seed: int, params: dict | None = None,
                  attention: dict | None = None, tag: str | None = None) -> Episode:
    """Run the reporting process and renderer for one world under one variant and return the episode. `params`,
    `attention`, and `tag` are only used by the robustness sweep (overridden reporting parameters; `tag` names the
    setting in the episode id)."""
    # The world's outbreaks and decoys are fixed; `variant` and `seed` change only the reporting process (including
    # any extra decoy it adds) and the wording. The renderer gets the same seed as the reporter
    # (llm_paraphrase.render_seed relies on this).
    rep = Reporter(world, variant, seed, params=params, attention=attention)
    obs, docs = rep.run()
    render_all(world, docs, seed)
    vname = tag or variant
    return Episode(f"{world.family_id}-{vname}", world.family_id, vname, split, world, docs, obs, rep.extra_distractors)


def family_plan(n_families: int = 24, seed: int = 329) -> list[tuple[str, str, int]]:
    """Balanced plan: half positive families (cycling positive types), half negative."""
    # Returns (family id, family type, world seed) rows. Positive and negative families alternate, so even family
    # numbers (F00, F02, ...) are positive. Family ids appear in episode ids and file names, which the environment's
    # tools never return to agents. With 24 families, each positive type appears twice and each negative type three
    # times.
    rng = random.Random(seed)
    pos_types = list(POSITIVE_TYPES)
    neg_types = list(NEGATIVE_TYPES)
    plan = []
    for i in range(n_families // 2):
        plan.append((f"F{len(plan):02d}", pos_types[i % len(pos_types)], rng.randint(0, 10**9)))
        plan.append((f"F{len(plan):02d}", neg_types[i % len(neg_types)], rng.randint(0, 10**9)))
    return plan


def split_families(plan: list[tuple[str, str, int]], seed: int = 7) -> dict[str, str]:
    """Split by family (all variants of a world stay together): 8 dev / 4 val / 12 test, label-balanced."""
    # Splitting by family keeps every variant of a world in one split, so no world's truth is seen in two splits.
    # Within each label: the first 4 shuffled families go to dev, the next 2 to val, and the rest to test (6 when
    # n_families is 24). The split seed is separate from the plan seed.
    rng = random.Random(seed)
    pos = [f for f, t, _ in plan if t in POSITIVE_TYPES]
    neg = [f for f, t, _ in plan if t in NEGATIVE_TYPES]
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = {}
    for group in (pos, neg):
        for i, f in enumerate(group):
            out[f] = "dev" if i < 4 else ("val" if i < 6 else "test")
    return out


def build_benchmark(out_dir: str | Path, n_families: int = 24, seed: int = 329) -> list[Episode]:
    """Generate every family x variant, write the episode JSON files and an index, and return the episodes."""
    out_dir = Path(out_dir)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    plan = family_plan(n_families, seed)
    splits = split_families(plan)
    episodes = []
    index = []
    for fid, ftype, wseed in plan:
        # One world per family, replayed under all five variants with a distinct reporting seed each. Keep this
        # formula in sync with llm_paraphrase.render_seed.
        world = generate_world(fid, ftype, wseed)
        for vi, variant in enumerate(VARIANTS):
            ep = build_episode(world, variant, splits[fid], seed=wseed * 31 + vi)
            episodes.append(ep)
            (out_dir / "episodes" / f"{ep.episode_id}.json").write_text(json.dumps(ep.to_dict()))
            index.append({"episode_id": ep.episode_id, "family_id": fid, "family_type": ftype, "label": world.label,
                          "variant": variant, "split": ep.split, "n_docs": len(ep.docs)})
    # The index carries each episode's label and family type. Like the episode files, it is read by load_benchmark
    # and the scripts, never by agents.
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    return episodes


def load_benchmark(data_dir: str | Path, split: str | None = None) -> list[Episode]:
    """Load episodes (optionally a single split) from a benchmark directory."""
    data_dir = Path(data_dir)
    index = json.loads((data_dir / "index.json").read_text())
    eps = []
    for row in index:
        if split and row["split"] != split:
            continue
        eps.append(Episode.from_dict(json.loads((data_dir / "episodes" / f"{row['episode_id']}.json").read_text())))
    return eps
