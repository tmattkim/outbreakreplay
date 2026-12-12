"""Core guarantees of the OutbreakReplay environment: deterministic generation, shared truth across reporting variants,
validator passes, no access to future documents or hidden fields, budget enforcement, and the scoring rules. The
episodes are generated in memory from fixed seeds; no files are read."""
import json

import pytest

from outbreakreplay.env import BudgetExceeded, Budget, OutbreakEnv
from outbreakreplay.episode import PUBLIC_DOC_FIELDS, build_episode
from outbreakreplay.scoring import score_episode
from outbreakreplay.validate import validate_episode
from outbreakreplay.world import generate_world


@pytest.fixture(scope="module")
def pos_ep():
    """A positive episode (school GI outbreak) under loud coverage."""
    return build_episode(generate_world("T1", "school_gi", 1234), "loud", "dev", seed=99)


@pytest.fixture(scope="module")
def neg_ep():
    """A negative episode (rumor) under loud coverage."""
    return build_episode(generate_world("T2", "rumor", 4321), "loud", "dev", seed=77)


def test_generation_is_deterministic():
    """The same world seed and variant seed produce identical episodes."""
    a = build_episode(generate_world("T1", "school_gi", 1234), "loud", "dev", seed=99)
    b = build_episode(generate_world("T1", "school_gi", 1234), "loud", "dev", seed=99)
    assert json.dumps(a.to_dict(), sort_keys=True) == json.dumps(b.to_dict(), sort_keys=True)


def test_variants_share_world_truth():
    """Different reporting variants of one world keep the same event truth."""
    w = generate_world("T3", "carehome_resp", 555)
    # Three variants with different reporting seeds; the hidden epidemic curve must not change.
    eps = [build_episode(w, v, "dev", seed=i) for i, v in enumerate(["quiet", "loud", "sparse"])]
    truths = [json.dumps(e.truth()["events"][0]["cases_by_day"]) for e in eps]
    assert len(set(truths)) == 1


def test_validator_passes(pos_ep, neg_ep):
    """Every rendered document passes the factual-consistency validator."""
    for ep in (pos_ep, neg_ep):
        t = validate_episode(ep)
        # Every document passes every check that applies to it.
        assert t["docs_all_pass"] == t["docs"]


def test_tools_never_return_future_documents(pos_ep):
    """Feed, search and open never expose documents published after the current day."""
    # A huge budget so that the daily limits never interrupt the checks.
    env = OutbreakEnv(pos_ep, Budget(10**6, 10**6))
    # The last-published document, which must stay unreachable until its day.
    future = max(pos_ep.docs, key=lambda d: d.pub_day)
    while not env.done():
        feed = env.advance()
        # The feed holds only documents published today.
        assert all(f["pub_day"] == env.day for f in feed)
        # A broad query with a large top_k, so that any leaked future document would likely appear.
        for r in env.search("illness school stomach notice correction", top_k=50):
            assert r["pub_day"] <= env.day
        if future.pub_day > env.day:
            assert env.open_document(future.doc_id) is None


def test_public_view_has_no_hidden_fields(pos_ep):
    """Opened documents contain only public fields."""
    env = OutbreakEnv(pos_ep)
    feed = env.advance()
    doc = env.open_document(feed[0]["doc_id"])
    # Only fields from the public list, and in particular none of the hidden annotations used by the scorer.
    assert set(doc) <= set(PUBLIC_DOC_FIELDS)
    assert not {"claims", "copy_of", "about", "accurate"} & set(doc)


def test_budget_is_enforced(pos_ep):
    """Exceeding the daily tool-call budget raises BudgetExceeded."""
    # Two calls per day: the third search on the same day must fail.
    env = OutbreakEnv(pos_ep, Budget(tool_calls_per_day=2, docs_opened_per_day=5))
    env.advance()
    env.search("a")
    env.search("b")
    with pytest.raises(BudgetExceeded):
        env.search("c")


def test_scoring_timely_and_false_alerts(pos_ep, neg_ep):
    """Timely and late alerts are scored correctly, and retractions do not erase false alerts."""
    # Hand-built actions scored directly (no agent). The timely window is 3 days after the first signal day, so an
    # alert on day fs + 1 is timely and one on day fs + 4 is late.
    e = pos_ep.truth()["events"][0]
    fs = e["first_signal_day"]
    good = [{"type": "alert", "district": e["district"], "syndrome": e["syndrome"], "day": fs + 1, "evidence": [], "valid": True}]
    late = [{"type": "alert", "district": e["district"], "syndrome": e["syndrome"], "day": fs + 4, "evidence": [], "valid": True}]
    assert score_episode(pos_ep, good, {})["events"][0]["timely"]
    assert not score_episode(pos_ep, late, {})["events"][0]["timely"]
    # In a decoy world nothing is real, so an alert on the decoy's district and syndrome is false, even after it is
    # retracted two days later.
    x = neg_ep.truth()["distractors"][0]
    fa = [{"type": "alert", "district": x["district"], "syndrome": x["syndrome"], "day": 5, "evidence": [], "valid": True},
          {"type": "retract", "district": x["district"], "syndrome": x["syndrome"], "day": 7, "evidence": [], "valid": True}]
    r = score_episode(neg_ep, fa, {})
    assert r["n_false_alerts"] == 1  # retractions never erase false alerts
