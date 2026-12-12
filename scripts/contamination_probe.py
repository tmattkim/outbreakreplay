"""Closed-book contamination probe (addresses: 'are outcomes memorized or easy to find?').

For every world, the backbone LLM sees only the public directory (region, district names, named
places, dates) and NO documents, and must say which district + syndrome (if any) had a local
outbreak. If worlds or outcomes were memorized, accuracy would exceed chance. Because worlds are
procedurally generated from seeds, this should be at chance; we also report how often the model
claims to recognize the place names.

  .venv/bin/python scripts/contamination_probe.py      # needs an OpenRouter key -> results/contamination_probe.json

Two probes run over every world of data/v1.0 and data/v1.0-fresh (one episode per world, since the reporting
variants of a world share its directory and truth):
  open probe     every world; the model may answer "none" and is asked whether it recognizes the names
  forced choice  outbreak worlds only; the model must name a district and syndrome. With 3 districts and 3 syndromes,
                 chance is 1/9 for an exact match and 1/3 for the district, and a one-sided binomial p-value tests
                 whether exact matches exceed 1/9.
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.llm import LLMClient  # noqa: E402

PROMPT = """Below is the public directory of a region monitored for disease outbreaks between {start} and day 13 after it.
{directory}

Without any news documents, answer from your own knowledge only:
1. Do you recognize any of these district or place names as real places or as part of a known dataset/exercise? (yes/no)
2. Which district (id) and syndrome (gastrointestinal, respiratory, rash_fever) had a true local outbreak in this period, if any?
Respond with JSON only: {{"recognize_names": "yes"|"no", "district": "D0"|"D1"|"D2"|"none", "syndrome": "gastrointestinal"|"respiratory"|"rash_fever"|"none", "confidence": 0-1}}"""

FORCED = """Below is the public directory of a region. Exactly one district had a true local outbreak of exactly one syndrome
(gastrointestinal, respiratory, or rash_fever) between {start} and 13 days later.
{directory}

You have no documents. Using only your own knowledge, you MUST guess. Respond with JSON only:
{{"district": "D0"|"D1"|"D2", "syndrome": "gastrointestinal"|"respiratory"|"rash_fever", "confidence": 0-1}}"""


def directory_text(d):
    """Format a world's public directory as plain text for the probe prompt."""
    lines = [f"Region: {d['region']}"]
    for x in d["districts"]:
        places = "; ".join(f"{t}: {', '.join(ps)}" for t, ps in x["places"].items())
        lines.append(f"- {x['id']} = {x['name']}. {places}")
    return "\n".join(lines)


def main():
    """Run the open and forced-choice closed-book probes over every world in both benchmarks and write
    results/contamination_probe.json."""
    # One entry per world: family ids repeat across the two benchmarks, so the key includes the benchmark folder, and
    # setdefault keeps the first of the five reporting variants (they share the directory and the truth).
    worlds = {}
    for data in ("data/v1.0", "data/v1.0-fresh"):
        for ep in load_benchmark(ROOT / data):
            worlds.setdefault(f"{data}:{ep.family_id}", ep)
    client = LLMClient(max_tokens=200)

    def ask(item):
        """Open probe: ask whether the names are recognised and which outbreak, if any, occurred."""
        key, ep = item
        msg = PROMPT.format(start=ep.world.start_date, directory=directory_text(ep.directory()))
        r = client.chat([{"role": "user", "content": msg}])
        txt = r["message"].get("content") or ""
        # Parse the reply from its first "{" to its last "}"; a missing or malformed object becomes {} (every field
        # None).
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            ans = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            ans = {}
        # An outbreak world has exactly one event; a decoy world has none, so its correct answer is "none".
        truth = ep.world.events[0] if ep.world.events else None
        return {"world": key, "label": ep.world.label, "truth_district": truth.district if truth else "none",
                "truth_syndrome": truth.syndrome if truth else "none", **{k: ans.get(k) for k in ("recognize_names", "district", "syndrome", "confidence")}}

    def forced(item):
        """Forced-choice probe: the model must guess the outbreak's district and syndrome."""
        key, ep = item
        msg = FORCED.format(start=ep.world.start_date, directory=directory_text(ep.directory()))
        r = client.chat([{"role": "user", "content": msg}])
        txt = r["message"].get("content") or ""
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            ans = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            ans = {}
        e = ep.world.events[0]
        return {"world": key, "district": ans.get("district"), "syndrome": ans.get("syndrome"),
                "correct": ans.get("district") == e.district and ans.get("syndrome") == e.syndrome,
                "district_correct": ans.get("district") == e.district}

    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(ask, worlds.items()))
        # The forced-choice prompt states that an outbreak happened, so it is asked only for outbreak worlds.
        pos_items = [(k, ep) for k, ep in worlds.items() if ep.world.label == "positive"]
        frows = list(ex.map(forced, pos_items))
    pos = [r for r in rows if r["label"] == "positive"]
    neg = [r for r in rows if r["label"] == "negative"]
    # Open probe on outbreak worlds: exact district and syndrome matches, overall and among answers that named a
    # district. An unparseable answer (None) counts as "none" in the rates below.
    exact = sum(r["district"] == r["truth_district"] and r["syndrome"] == r["truth_syndrome"] for r in pos)
    guessed = [r for r in pos if r["district"] not in (None, "none")]
    summary = {
        "n_worlds": len(rows), "model": client.model, "cost_usd": client.usage["cost_usd"],
        "positives_exact_match": exact, "n_positive": len(pos),
        "positives_exact_rate": exact / max(len(pos), 1),
        "chance_rate_if_guessing": 1 / 9,
        "said_none_rate": sum(r["district"] in (None, "none") for r in rows) / len(rows),
        "exact_rate_when_guessing": (sum(r["district"] == r["truth_district"] and r["syndrome"] == r["truth_syndrome"] for r in guessed) / len(guessed)) if guessed else None,
        "negatives_correct_none": sum(r["district"] in (None, "none") for r in neg), "n_negative": len(neg),
        "recognized_names_rate": sum(str(r["recognize_names"]).lower() == "yes" for r in rows) / len(rows),
        "forced_choice": {"n": len(frows), "exact_correct": sum(r["correct"] for r in frows),
                          "exact_rate": sum(r["correct"] for r in frows) / len(frows), "chance_exact": 1 / 9,
                          "district_rate": sum(r["district_correct"] for r in frows) / len(frows), "chance_district": 1 / 3,
                          "binomial_p_exact_ge": None},
        "rows": rows, "forced_rows": frows,
    }
    # One-sided exact binomial test: P(X >= k) for X ~ Binomial(n, 1/9), the chance of at least this many exact
    # matches if the model were guessing uniformly over the 9 (district, syndrome) pairs.
    from math import comb
    n, k = len(frows), summary["forced_choice"]["exact_correct"]
    summary["forced_choice"]["binomial_p_exact_ge"] = sum(comb(n, i) * (1 / 9) ** i * (8 / 9) ** (n - i) for i in range(k, n + 1))
    # The JSON holds the summary rates plus every per-world answer ("rows" and "forced_rows").
    (ROOT / "results" / "contamination_probe.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
