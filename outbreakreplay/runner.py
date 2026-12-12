"""Run agents over episodes and score them."""
from __future__ import annotations

from .env import Budget, OutbreakEnv
from .episode import Episode
from .scoring import score_episode


def run_agent(agent_factory, ep: Episode, budget: Budget | None = None, keep_trace: bool = False) -> dict:
    """Run one agent on one episode in a fresh environment and return its score row, with actions (and trace, snapshots
    and LLM day logs when keep_trace is set).

    `agent_factory` is a zero-argument callable that returns a new agent, so no state carries over between episodes
    (scripts pass e.g. `lambda: ProvenanceAgent(threshold)`). `budget` defaults to the standard daily budget.
    """
    # The agent only ever touches the environment; the scorer reads the hidden truth afterwards from the episode.
    env = OutbreakEnv(ep, budget)
    agent = agent_factory()
    agent.run(env)
    row = score_episode(ep, env.actions, dict(env.usage))
    row["agent"] = agent.name
    # Number of tool calls refused for exceeding the daily budget.
    row["budget_violations"] = env.violations
    row["actions"] = env.actions
    # Full traces are only kept on request (the dashboard export, run_agent.py, the LLM runs, and error analysis
    # use them); threshold sweeps run many episodes and skip them.
    if keep_trace:
        row["trace"] = [t.__dict__ for t in env.trace]
        row["snapshots"] = agent.snapshots
        # Only the LLM agents keep per-day logs of their model calls.
        if hasattr(agent, "day_logs"):
            row["day_logs"] = agent.day_logs
    return row
