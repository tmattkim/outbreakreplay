"""Tests for the components added after the midway: GEPA's search loop, the LLM paraphrase renderer's checks, the bulletin
fix, and the robustness sweep's episodes. None of them calls a model."""
import random
import sys
from pathlib import Path

import pytest

from outbreakreplay.episode import build_episode
from outbreakreplay.gepa import Candidate, optimize, pareto_front, select_parent
from outbreakreplay.llm_paraphrase import _problems
from outbreakreplay.reporting import Reporter
from outbreakreplay.world import generate_world

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pos_ep():
    """A positive episode (school GI outbreak) under quiet coverage."""
    return build_episode(generate_world("T3", "school_gi", 2468), "quiet", "dev", seed=11)


def test_pareto_front_keeps_only_undominated_leaders():
    """The Pareto front drops dominated candidates, and parents are sampled only from it."""
    # Candidate(cid, text, parent, iteration, scores on three Pareto-set episodes).
    a = Candidate(0, "a", None, 0, [1.0, 0.0, 0.0])
    b = Candidate(1, "b", 0, 1, [1.0, 1.0, 0.0])   # dominates a
    c = Candidate(2, "c", 0, 1, [0.0, 0.0, 2.0])   # leads on the third episode only
    # a ties b for the lead on the first episode but is dominated, so it is dropped; b leads on two episodes, c on one.
    front = pareto_front([a, b, c])
    assert set(front) == {1, 2}
    assert front[1] == 2 and front[2] == 1
    # Over 50 seeds the weighted draw picks both front members and never a.
    picks = {select_parent([a, b, c], random.Random(s)).cid for s in range(50)}
    assert picks == {1, 2}


def test_optimize_accepts_only_minibatch_improvements_and_returns_best():
    """With a fake task whose score is the number of 'x' characters, GEPA should accept children that add an 'x' and
    return the candidate with the best validation mean."""
    def evaluate(text, eps, phase):
        """Score every episode by the number of 'x' characters in the text."""
        return [{"episode_id": e, "score": text.count("x")} for e in eps]

    calls = []

    def reflect(text, results):
        """Alternately append an improving 'x' and a neutral 'y'."""
        calls.append(text)
        return text + ("x" if len(calls) % 2 else "y")   # alternate an improving and a neutral edit

    # Spending stays at 0, so only max_iters (4) stops the loop. "Episodes" are plain integers.
    spent = {"usd": 0.0}
    log = optimize("seed", evaluate, reflect, feedback_set=list(range(6)), pareto_set=list(range(4)),
                   spent=lambda: spent["usd"], budget_usd=1.0, max_iters=4, minibatch_size=2, seed=0)
    # Acceptance requires a strictly higher minibatch score than the parent's; a tie (the neutral 'y') is rejected.
    accepted = [i for i in log["iterations"] if i["accepted"]]
    assert all(i["child_minibatch_score"] > i["parent_minibatch_score"] for i in accepted)
    assert all(i["child_minibatch_score"] <= i["parent_minibatch_score"] for i in log["iterations"] if not i["accepted"])
    # The returned best has the highest Pareto-set mean, and at least one improving edit was kept.
    best = next(c for c in log["candidates"] if c["cid"] == log["best"])
    assert best["mean"] == max(c["mean"] for c in log["candidates"]) and best["text"].count("x") >= 1


def test_paraphrase_checks_catch_new_facts_and_voice_changes(pos_ep):
    """The rewrite checks accept an unchanged post and flag a new number or a hearsay cue added to a firsthand post."""
    # The named places of the world's districts (a subset of the names paraphrase_episode passes); a rewrite must keep
    # every one its original mentions.
    names = [p for d in pos_ep.world.districts for ps in d.places().values() for p in ps]
    # A first-hand forum post about the outbreak.
    doc = next(d for d in pos_ep.docs if d.kind == "forum_observation" and d.claims)
    # _problems(old title, old body, new title, new body, ...) returns the reasons a rewrite fails (empty = accepted).
    ok = _problems(doc.title, doc.body, doc.title, doc.body, doc, pos_ep, names)
    assert ok == []
    # Adding a count that the original does not contain is a new fact.
    assert any("new numbers" in p for p in _problems(doc.title, doc.body, doc.title, doc.body + " About 37 were sick.",
                                                     doc, pos_ep, names))
    # "I heard that" turns a first-hand report into hearsay, which changes the claim's voice.
    assert any("second-hand" in p for p in _problems(doc.title, doc.body, doc.title, "I heard that " + doc.body,
                                                     doc, pos_ep, names))


def test_first_weekly_bulletin_covers_a_full_week():
    """v1.0 fix: the day-0 'weekly' bulletin used to sum one day, so the next bulletin looked like a rise."""
    world = generate_world("T4", "rumor", 1357)
    rep = Reporter(world, "quiet", seed=5)
    for d in world.districts:
        for s in ("gastrointestinal", "respiratory"):
            series = world.background[f"{d.id}|{s}"]
            daily = sum(series) / len(series)
            # On day 0 all seven days of the "past week" fall before the episode and are simulated at the series' mean
            # rate, so the count should be near 7 x daily. The bug gave about 1 x daily; 3 x is a loose lower bound.
            assert rep._week_count(d.id, s, 0) > 3 * daily


def test_robustness_setting_is_deterministic_and_balanced():
    """A robustness setting rebuilds identically and has as many outbreak worlds as worlds without one."""
    # run_robustness lives in scripts/, which is not a package.
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_robustness import BASE, build_setting
    # Build the copies6-9 setting (48 worlds) twice in memory; same ids and document counts means the same episodes.
    a, b = build_setting({**BASE, "copies": (6, 9)}), build_setting({**BASE, "copies": (6, 9)})
    assert [e.episode_id for e in a] == [e.episode_id for e in b]
    assert [len(e.docs) for e in a] == [len(e.docs) for e in b]
    labels = [e.world.label for e in a]
    assert labels.count("positive") == labels.count("negative") == len(a) // 2
