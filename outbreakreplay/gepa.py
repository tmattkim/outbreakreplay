"""GEPA: reflective prompt evolution with Pareto-based candidate selection (Agrawal et al., ICLR 2026).

A compact implementation for a system with one text component (here, the LLM ledger agent's investigation
policy). The task-specific parts (running the agent, scoring, writing feedback, calling the reflection model) are
passed in as functions, so this module contains only the search algorithm:

  1. Evaluate the seed text on the Pareto set (validation episodes): one score per episode.
  2. Until the budget is spent:
     a. Select a parent from the Pareto front: candidates that are best on at least one Pareto-set episode, with
        dominated candidates removed, sampled in proportion to the number of episodes they lead on.
     b. Run the parent on a minibatch of feedback (development) episodes, keeping traces and feedback.
     c. A reflection model reads the parent text, the traces, and the feedback, and proposes a new text.
     d. Run the child on the same minibatch. If its minibatch score beats the parent's, evaluate it on the Pareto
        set and add it to the candidate pool.
  3. Return the candidate with the best mean score on the Pareto set.

GEPA's merge step (combining components from different lineages) is omitted because there is one component.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Candidate:
    """A candidate policy text, its parent and iteration, and its scores on the Pareto-set episodes."""

    cid: int
    text: str
    parent: int | None
    iteration: int
    pareto_scores: list[float] = field(default_factory=list)  # one per Pareto-set episode

    @property
    def mean(self) -> float:
        """Mean score on the Pareto set."""
        return sum(self.pareto_scores) / max(len(self.pareto_scores), 1)


def dominates(a: list[float], b: list[float]) -> bool:
    """True if score vector a is at least as good as b everywhere and strictly better somewhere."""
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_front(cands: list[Candidate]) -> dict[int, int]:
    """Return {candidate id: number of Pareto-set episodes it leads on} for the non-dominated instance leaders."""
    n = len(cands[0].pareto_scores)
    # For each Pareto-set episode, credit every candidate that ties for the best score on it.
    lead = {}
    for i in range(n):
        best = max(c.pareto_scores[i] for c in cands)
        for c in cands:
            if c.pareto_scores[i] == best:
                lead[c.cid] = lead.get(c.cid, 0) + 1
    # Among those leaders, drop any whose whole score vector is dominated by another leader's.
    leaders = [c for c in cands if c.cid in lead]
    keep = {c.cid: lead[c.cid] for c in leaders
            if not any(dominates(o.pareto_scores, c.pareto_scores) for o in leaders if o.cid != c.cid)}
    return keep


def select_parent(cands: list[Candidate], rng: random.Random) -> Candidate:
    """Sample a parent from the Pareto front, weighted by how many episodes each front member leads on."""
    front = pareto_front(cands)
    # Sorted ids make the draw depend only on the seeded RNG, not on dict order.
    ids = sorted(front)
    pick = rng.choices(ids, weights=[front[i] for i in ids], k=1)[0]
    return next(c for c in cands if c.cid == pick)


class MinibatchSampler:
    """Draw minibatches from the feedback set without repeats until every item has been used (then reshuffle)."""

    def __init__(self, items: list, size: int, rng: random.Random):
        """Store the items, minibatch size, and RNG."""
        self.items, self.size, self.rng, self.queue = list(items), size, rng, []

    def next(self) -> list:
        """Return the next minibatch."""
        # When too few items are left for a full batch, append a reshuffled pass over all items, minus the ones still
        # queued, so the leftovers are used first and no batch contains the same item twice.
        if len(self.queue) < self.size:
            extra = list(self.items)
            self.rng.shuffle(extra)
            self.queue += [x for x in extra if x not in self.queue]
        batch, self.queue = self.queue[: self.size], self.queue[self.size:]
        return batch


def optimize(seed_text: str,
             evaluate: Callable[[str, list, str], list[dict]],
             reflect: Callable[[str, list[dict]], str],
             feedback_set: list, pareto_set: list,
             spent: Callable[[], float], budget_usd: float, max_iters: int,
             minibatch_size: int = 3, seed: int = 0, log_path: Path | None = None) -> dict:
    """Run GEPA and return the log (all candidates, iterations, and the best candidate).

    evaluate(text, episodes, phase) -> one dict per episode with at least "score" (higher is better); the dicts
    returned for minibatch runs are what `reflect` sees. `phase` is a label such as "iter3:child" for progress output.
    reflect(text, results) -> new text. spent() -> dollars used so far. The loop stops after max_iters iterations or
    when the budget would be exceeded. The log is also written to log_path after the seed and after every iteration.
    """
    # One RNG drives both parent selection and minibatch order, so a run is determined by `seed` (and the task's
    # evaluate and reflect functions).
    rng = random.Random(seed)
    sampler = MinibatchSampler(feedback_set, minibatch_size, rng)
    t0 = time.time()
    # Step 1: score the seed text on every Pareto-set episode. This cost is not checked against the budget.
    seed_res = evaluate(seed_text, pareto_set, "pareto:seed")
    cands = [Candidate(0, seed_text, None, 0, [r["score"] for r in seed_res])]
    log = {"config": {"budget_usd": budget_usd, "max_iters": max_iters, "minibatch_size": minibatch_size, "seed": seed,
                      "n_feedback": len(feedback_set), "n_pareto": len(pareto_set)},
           "candidates": [], "iterations": [], "pareto_results": {0: seed_res}}

    def save():
        """Write the log so far (candidates, iterations, best) to log_path."""
        # Best = highest mean Pareto-set score; ties go to the earliest candidate (lowest id).
        best = max(cands, key=lambda c: (c.mean, -c.cid))
        log["candidates"] = [asdict(c) | {"mean": c.mean} for c in cands]
        log["best"] = best.cid
        log["spent_usd"] = spent()
        log["elapsed_s"] = round(time.time() - t0)
        if log_path:
            log_path.write_text(json.dumps(log, indent=1, default=str))

    save()
    per_iter_cost = None
    for it in range(1, max_iters + 1):
        # Budget check: stop if the most expensive iteration so far would push spending past the budget. The first
        # iteration always runs, since there is no estimate yet.
        if per_iter_cost and spent() + per_iter_cost > budget_usd:
            log["stopped"] = f"budget: spent ${spent():.2f}, next iteration ~${per_iter_cost:.2f}"
            break
        c0 = spent()
        # Step 2a-b: pick a parent from the Pareto front and run it on the next minibatch of feedback episodes. The
        # parent is re-run on each new minibatch; its results (traces and feedback) are what the reflection reads.
        parent = select_parent(cands, rng)
        batch = sampler.next()
        p_res = evaluate(parent.text, batch, f"iter{it}:parent{parent.cid}")
        # Step 2c: the reflection model proposes a child text from the parent text and those results.
        child_text = reflect(parent.text, p_res)
        # Step 2d: run the child on the same minibatch and compare summed scores. Acceptance needs a strict
        # improvement; a tie is rejected.
        c_res = evaluate(child_text, batch, f"iter{it}:child")
        p_score, c_score = sum(r["score"] for r in p_res), sum(r["score"] for r in c_res)
        entry = {"iteration": it, "parent": parent.cid, "minibatch": [r.get("episode_id") for r in p_res],
                 "parent_minibatch_score": p_score, "child_minibatch_score": c_score, "accepted": c_score > p_score,
                 "child_text": child_text, "parent_results": p_res, "child_results": c_res}
        # Only an accepted child is scored on the full Pareto set and joins the candidate pool; rejected children are
        # kept in the log but can never be selected as parents.
        if c_score > p_score:
            res = evaluate(child_text, pareto_set, f"iter{it}:pareto")
            child = Candidate(len(cands), child_text, parent.cid, it, [r["score"] for r in res])
            cands.append(child)
            log["pareto_results"][child.cid] = res
            entry["child_id"] = child.cid
            entry["child_pareto_mean"] = child.mean
        # The iteration's cost includes the Pareto-set evaluation when the child was accepted.
        entry["cost_usd"] = spent() - c0
        per_iter_cost = max(per_iter_cost or 0, entry["cost_usd"])
        log["iterations"].append(entry)
        save()
        print(f"[gepa] iter {it}: parent {parent.cid} minibatch {p_score:+.2f} -> child {c_score:+.2f} "
              f"{'ACCEPT (pareto mean %.3f)' % cands[-1].mean if entry['accepted'] else 'reject'} "
              f"| spent ${spent():.2f} | {time.time() - t0:.0f}s", flush=True)
    save()
    return log
