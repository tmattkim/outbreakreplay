"""Alert precision and F1 for every system as run, on test and on the rewrite set (no model calls, free).

  .venv/bin/python scripts/precision_f1.py

Reads saved results only: scripted systems at the threshold frozen on validation for the prespecified budget
(results/main_results.json), and LLM agents as run, with no confidence cutoff (results/llm/summary_test.json and
results/llm_heldout_llm/summary_test.json). Precision is the share of alerts that match an outbreak in district and
syndrome, late matches included; F1 combines it with timely recall. Rows print in the report's order.
"""
import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Result keys -> row labels, in the report's order.
SCRIPTED = {"keyword_count": "Keyword counting", "pipeline": "Pipeline", "fixed_workflow": "Fixed workflow",
            "provenance": "SCRIPTED provenance"}
LLMS = {"llm_fixed": "LLM fixed workflow", "llm_react": "LLM ReAct", "llm_provenance": "LLM + claim ledger",
        "llm_provenance_gepa": "LLM + ledger + GEPA"}
# Set name -> (key of the scripted systems' frozen-threshold aggregate in main_results.json, LLM results folder).
SETS = {"test": ("test", "results/llm"), "rewrite set": ("heldout_llm_test", "results/llm_heldout_llm")}


def prec_f1(t: dict) -> tuple[float, float]:
    """Return (alert precision, F1 of precision and timely recall) for one aggregate from outbreakreplay.scoring."""
    # review_requests counts every valid alert (repeats included) and false_alerts those matching no outbreak, so the
    # difference is the alerts that match an outbreak, timely or late. A system with no alerts gets precision 0.
    a, fa, r = t["review_requests"], t["false_alerts"], t["timely_recall"]
    p = (a - fa) / a if a else 0.0
    # F1 is the harmonic mean of alert precision and timely recall.
    return p, (2 * p * r / (p + r) if p + r else 0.0)


def r2(x: float) -> str:
    """Two decimals, rounded half up from the value's repr, as in the report's tables (0.125 -> 0.13)."""
    # Built-in round() rounds exact halves to even and works on the binary value (round(0.125, 2) == 0.12,
    # round(2.675, 2) == 2.67); quantizing the Decimal of str(x) rounds the printed decimal half up instead.
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def main() -> None:
    """Print recall, false alert rate, alert count, precision, and F1 for every system on both sets."""
    res = json.loads((ROOT / "results/main_results.json").read_text())["systems"]
    for set_name, (key, llm_dir) in SETS.items():
        llm = json.loads((ROOT / llm_dir / "summary_test.json").read_text())
        print(f"\n{set_name}")
        print(f"  {'system':22s} {'recall':>6s} {'FA/100dd':>8s} {'alerts':>6s} {'precision':>9s} {'F1':>5s}")
        # run_llm.py stores each set's aggregate under "test", whichever set was run.
        rows = [(SCRIPTED[n], res[n][key]) for n in SCRIPTED] + [(LLMS[n], llm[n]["test"]) for n in LLMS]
        for label, t in rows:
            p, f = prec_f1(t)
            print(f"  {label:22s} {r2(t['timely_recall']):>6s} {r2(t['fa_per_100dd']):>8s} {t['review_requests']:6d} "
                  f"{r2(p):>9s} {r2(f):>5s}")


if __name__ == "__main__":
    # No options; the parser only provides --help.
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
