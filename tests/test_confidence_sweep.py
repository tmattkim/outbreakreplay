"""The post-hoc confidence sweep must reproduce the saved LLM results when no alert is dropped.

Reads the saved files in results/llm/ (written by scripts/run_llm.py and scripts/llm_confidence_sweep.py) and is
skipped when they are absent. No model calls."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "results/llm/confidence_sweep.json"
SUMMARY = ROOT / "results/llm/summary_test.json"


@pytest.mark.skipif(not (SWEEP.exists() and SUMMARY.exists()), reason="LLM results not present")
def test_zero_cutoff_matches_summary():
    """At cutoff 0 every alert is kept, so recall and false-alert rate equal the reported LLM results. Also checks that
    each agent's best point under the strict budget is within that budget."""
    sweep, summary = json.loads(SWEEP.read_text())["agents"], json.loads(SUMMARY.read_text())
    for agent, s in sweep.items():
        # points[0] is the 0.0 cutoff: the rescored run with every alert kept.
        p0, t = s["points"][0], summary[agent]["test"]
        assert p0["cutoff"] == 0.0
        # Rescoring the saved actions must give the same aggregate that run_llm.py computed when the run was made.
        assert abs(p0["timely_recall"] - t["timely_recall"]) < 1e-9
        assert abs(p0["fa_per_100dd"] - t["fa_per_100dd"]) < 1e-9
        assert s["best_within"]["0.1"]["fa_per_100dd"] <= 0.1
