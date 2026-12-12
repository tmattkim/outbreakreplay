# OutbreakReplay

OutbreakReplay is a time-gated, procedurally generated benchmark for agents that must spot local disease outbreaks early
from public text (news, forum posts, school notices, health office bulletins, aggregator reprints) without raising false
alarms. Each episode is a fictional region observed for 14 days. A hidden world decides what really happened, a reporting
process decides who writes about it (with copies, hearsay, delays, corrections, and denials), and a renderer turns that into
text. Agents only ever see documents published up to the current day, through a small set of tools with daily budgets.

This folder contains the generator, the tool environment, the scorer, the audits, eight systems, a GEPA implementation that
optimizes the LLM agent's policy, the generated benchmark (with a held-out set of new seeds and the rewrite set, an
LLM-rewritten copy of it), every saved result and LLM run, and an offline dashboard.

**Which systems are AI agents.** Four systems are *scripted* (fixed rules, no language model): keyword counting, a
HealthMap-style pipeline, a fixed workflow, and the SCRIPTED provenance agent. The SCRIPTED provenance agent implements the
project's design (count each original source once, search adaptively) with a word list written for the generator's
templates, so it shows what the design can reach on template text, not what an AI agent does. Four systems use Claude
Haiku 5.5: an LLM fixed workflow, a ReAct agent, a claim ledger agent with a handwritten policy, and the same ledger agent
with a policy optimized by GEPA (the proposed agent).

**Headline results.** The test split has 60 episodes and 30 outbreaks. Timely recall is the share of outbreaks alerted within 3
days of the first accurate public report, FA is false alerts per 100 district days, and the prespecified budget is FA at most 1.0. The
rewrite set holds the 60 test episodes of the held-out set (new world seeds) with its documents rewritten by an LLM (all but 48): same
hidden truth, new wording.

| System | Test: recall / FA | Rewrite set: recall / FA | $ per episode |
|---|---|---|---|
| Pipeline (HealthMap-style) | 0.90 / 0.71 | 0.87 / 1.59 | free |
| SCRIPTED provenance | 0.97 / 0.36 | 0.30 / 14.25 | free |
| LLM fixed workflow | 0.93 / 4.48 | 1.00 / 3.13 | 0.013 |
| LLM + claim ledger, handwritten policy | 0.80 / 3.02 | 0.90 / 2.14 | 0.090 |
| **LLM + claim ledger, GEPA policy** | **0.87 / 0.16** | **0.73 / 0.08** | 0.033 |

GEPA (about $6.40, one run) reduced the ledger agent's false alerts on test from 76 to 4. The SCRIPTED agent's word list fails
on the rewrite set, and the GEPA agent does not. All numbers come from `results/`. The report's tables and figures are made
from those files by typesetting scripts that are not part of this repository, and
[where each result in the report comes from](#where-each-result-in-the-report-comes-from) lists the file and command behind
each one.

**Robustness and stress tests.** Across 22 reporting settings (48 episodes each, the same worlds replayed in every setting),
the SCRIPTED and GEPA agents, at their best operating points within 0.1 false alerts per 100 district days, lead the best
scripted baseline in every setting, and in a paired bootstrap over worlds only fewer reporting channels significantly narrow
the lead. Two stress settings were fixed before any agent ran
on them. In one, every episode adds a chemical exposure cluster that officials call not infectious: the SCRIPTED agent and the
pipeline alert on it in all 48 episodes, the GEPA agent in 1. In the other, few independent sources report and many uncited
copies circulate, and no system exceeds 0.63 recall within the strict budget.

**Contents**
- [Quick start (no API key, about 10 minutes)](#quick-start-no-api-key-about-10-minutes)
- [Setup and API key](#setup-and-api-key)
- [Things you can do](#things-you-can-do)
  1. [Open the dashboard](#1-open-the-dashboard-no-install-needed) (no install)
  2. [Run an agent on one episode](#2-run-an-agent-on-one-episode)
  3. [Be the agent yourself](#3-be-the-agent-yourself)
  4. [Reproduce the evaluation](#4-reproduce-the-evaluation) (free), with [where each result in the report comes from](#where-each-result-in-the-report-comes-from)
  5. [Run the LLM agents and GEPA](#5-run-the-llm-agents-and-gepa-needs-an-openrouter-key)
  6. [Generate a new benchmark and test on it](#6-generate-a-new-benchmark-and-test-on-it)
  7. [Write your own agent](#7-write-your-own-agent)
- [How scoring works](#how-scoring-works)
- [What's where](#whats-where)
- [Data format](#data-format)
- [Results files](#results-files)
- [AI-use disclosure](#ai-use-disclosure)

## Quick start (no API key, about 10 minutes)

Use Python 3.12 or newer, which reproduces the saved results exactly (3.10 and 3.11 also work, with the small
differences listed in step 4). Clone the repository, then run every command from its root:

```bash
git clone https://github.com/tmattkim/outbreakreplay.git && cd outbreakreplay
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt                   # or python3.12 -m venv .venv
.venv/bin/python -m pytest -q tests/                                                  # 13 tests, about a second
.venv/bin/python scripts/run_agent.py --agent pipeline   --episode F17-loud            # a rumor fools the baseline
.venv/bin/python scripts/run_agent.py --agent provenance --episode F17-loud            # the SCRIPTED agent is not fooled
.venv/bin/python scripts/run_agent.py --agent llm-gepa   --episode F17-loud            # replay the GEPA agent's saved run
.venv/bin/python scripts/precision_f1.py                                               # every system on test and the rewrite set
.venv/bin/python scripts/run_experiments.py --out /tmp/or_check                        # scripted results, about 6 min
open demo/index.html                                                                   # the dashboard (any browser)
```

The `run_experiments.py` command re-runs threshold selection on validation and the frozen-threshold evaluation for every
scripted system on test and the fresh set, and writes `main_results.json`, `curves.json`, and `per_episode.json` to
`/tmp/or_check`. Its numbers match `results/main_results.json`, which also holds the held-out set and the rewrite set (step 4
adds them). Saved LLM runs replay for free, so nothing above needs an API key. On Linux, replace `open` with `xdg-open`, or
open the file from your browser. On Windows, write `.venv\Scripts\python` in place of `.venv/bin/python`, and run the loop in
step 4 from Git Bash or WSL.

## Setup and API key

Python 3.12 or newer (tested on 3.13). Python 3.10 and 3.11 also run, with the small differences step 4 lists. Run every
command from the repository root. Nothing needs a GPU.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt        # numpy, scikit-learn, pytest
.venv/bin/python -m pytest -q tests/
```

(With [uv](https://docs.astral.sh/uv/): `uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt`.)

**API key.** Only `run_llm.py`, `run_gepa.py` (except `--dry-run`), `run_agent.py --live`, `run_experiments.py --llm`,
`build_llm_rendered.py`, `contamination_probe.py`, and `llm_render_pilot.py` call a model, through
[OpenRouter](https://openrouter.ai).
Everything else, including the quick start, every command in steps 1 to 4, 6, and 7, and replaying saved LLM runs, needs no
key. To use the scripts that call a model, get an OpenRouter key and put it in a `.env` file in the repository root:

```bash
cp .env.example .env        # then edit .env:  OPENROUTER_API_KEY=<your key>
```

`.env` is read by `outbreakreplay/llm.py` and is listed in `.gitignore`, so it is never committed. An `OPENROUTER_API_KEY` already set
in your shell takes precedence. Optionally set `OPENROUTER_MODEL` there to try another backbone (default
`anthropic/claude-haiku-5.5`).

## Things you can do

### 1. Open the dashboard (no install needed)

Open `demo/index.html` in a browser (double-click it, or `open demo/index.html` on macOS). It runs offline from
`demo/data.js`. The episode picker in the top bar switches between showcase episodes. **Reveal ground truth**
shows the hidden annotations agents never see.

| Tab | What it shows | Try this |
|---|---|---|
| **1 · Environment** | The four layers, the benchmark audits, the selected episode's hidden epidemic curve, and the provenance graph of its storyline (originals vs. copies). | Hover a node in the provenance graph to trace who copied whom. Click a node to read the document. |
| **2 · Replay** | Day-by-day replay: what was published, what the selected system looked at and concluded, and every system's alerts on one timeline. | Press **Play**, or step with ◀ ▶ or the arrow keys. Switch systems with the pills on the right, including all four LLM agents. Click any document to read it. |
| **3 · Results** | Operating curves on test and on the rewrite set, the robustness sweep, what false alerts rested on, the handwritten and GEPA-optimized policies side by side, and a table of every system on every set. | Hover chart points for exact values. |

The showcase episodes are a loud rumor (`F17-loud`), a real outbreak whose copies don't cite their source
(`F04-loud_uncited`), and a misdated report that is later corrected (`F03-loud`). To show other test episodes:

```bash
.venv/bin/python scripts/collect_llm_demo_traces.py F00-loud F17-loud   # attach saved LLM runs (test split)
.venv/bin/python scripts/export_demo.py --episodes F00-loud F17-loud    # rewrites demo/data.js (about 10 seconds)
```

Run both scripts again without arguments to restore the default showcase.

### 2. Run an agent on one episode

`scripts/run_agent.py` runs one system on one episode and prints, day by day, how much was published, which tools it
called, its leading hypothesis whenever its belief changes, and every alert or retraction. At the end it reveals the hidden
truth and scores the run.

```bash
.venv/bin/python scripts/run_agent.py --list                                        # episode ids by split
.venv/bin/python scripts/run_agent.py --agent provenance --episode F04-loud_uncited --steps --feedback
.venv/bin/python scripts/run_agent.py --agent llm-gepa   --episode F04-loud_uncited --steps            # saved run, free
.venv/bin/python scripts/run_agent.py --agent provenance --episode F10-quiet --data data/v1.0-heldout-llm   # rewrite set
```

| Flag | Meaning |
|---|---|
| `--agent` | Scripted: `keyword`, `pipeline`, `fixed`, `provenance`, `provenance-no-adaptive`, `provenance-no-provenance`, `provenance-no-corrections`. LLM: `llm-fixed`, `llm-react`, `llm-ledger`, `llm-gepa`. |
| `--episode` | Episode id such as `F17-loud`: family `F00`–`F23` (one hidden world each) plus reporting variant `quiet`, `loud`, `loud_uncited`, `sparse`, or `noisy`. The five variants of a family share the same hidden truth. |
| `--data` | Benchmark folder: `data/v1.0` (default), `data/v1.0-fresh`, `data/v1.0-heldout` (the held-out set), `data/v1.0-heldout-llm` (the rewrite set), or a robustness set in `data/robust/`. Saved LLM runs exist for the test split of each except `data/v1.0-fresh` (`--list` says where). |
| `--steps` | Print every tool call. For LLM agents, print the model's own calls and messages. |
| `--feedback` | Print the natural-language feedback written from hidden truth (what GEPA's reflection model reads). |
| `--threshold` | Override a scripted system's alert threshold (default: selected on validation and frozen). |
| `--live` | LLM agents only: call the model instead of replaying the saved run (needs a key; about $0.01–0.10 per episode). |
| `--json out.json` | Save the full run (actions, tool trace, score) as JSON. |
| `--hide-truth` | Don't reveal the answer at the end. |

### 3. Be the agent yourself

`scripts/explore.py` gives you the same tools, the same daily budgets (40 tool calls, 25 opened documents), and the
same time limit as the agents. Nothing published after the current day is reachable.

```bash
.venv/bin/python scripts/explore.py --episode F04-loud_uncited
.venv/bin/python scripts/explore.py --episode F04-loud_uncited --script "next 5; search sick Peiquae; open doc0115; end"
```

| Command | Effect |
|---|---|
| `next [n]` | Move forward one day (or n days) and show the new feed. |
| `feed` | Show today's feed again. |
| `search <words>` | BM25 search over everything published so far. |
| `open <doc_id>` | Read a document in full. |
| `cites <doc_id>` | What it cites, and which published documents cite it. |
| `source <source_id>` | A source's recent documents and how many corrections it has issued. The id is shown when you open a document, e.g. `Secagei Gazette`, or `Secagei Community Forum/@grace_h` for one forum user. A unique prefix works. |
| `places` | Districts, named places, and local outlets. |
| `alert <district> <syndrome> [setting] [--evidence id,id]` | Raise an alert, e.g. `alert D1 gi Peiquae Community Hall --evidence doc0115`. Syndromes: `gi`, `resp`, `rash`. |
| `retract <district> <syndrome>` | Withdraw an alert. A retracted false alert still counts. |
| `alerts`, `budget` | What you've submitted, and what's left today. |
| `end` | Skip to the last day, reveal the truth, and score you with the agents' scorer. |

### 4. Reproduce the evaluation

Everything below is free (no model calls) and seeded. The LLM agents' parts of the evaluation are computed from their saved
runs in `results/llm*/`. These commands overwrite the saved files in `data/` and `results/` with what they compute, which on
Python 3.12 or newer is the same content apart from recorded run times (see the notes below). `run_experiments.py`, `run_robustness.py`, `run_audit.py`, and
`error_analysis.py` take `--out` to write elsewhere instead. Times are on a 16-core laptop, and the whole step takes
about 45 minutes.

```bash
.venv/bin/python scripts/build_benchmark.py                                   # data/v1.0 byte for byte (seed 329, < 1 s)
.venv/bin/python scripts/build_benchmark.py --out data/v1.0-fresh --seed 2026
.venv/bin/python scripts/build_benchmark.py --out data/v1.0-heldout --seed 1209  # the held-out set
.venv/bin/python scripts/run_audit.py                                         # validator, time leak, label leak -> results/audit.json
.venv/bin/python scripts/run_audit.py --heldout                               # same on the held-out set and the rewrite set
.venv/bin/python scripts/run_experiments.py --extra heldout=data/v1.0-heldout --extra heldout_llm=data/v1.0-heldout-llm   # ~11 min
.venv/bin/python scripts/run_robustness.py                                    # 22 reporting settings x 48 worlds, ~5 min
.venv/bin/python scripts/run_robustness.py --stress                           # the two stress settings, ~2 min -> results/robustness_stress.json
.venv/bin/python scripts/llm_confidence_sweep.py                              # LLM curves from saved runs (test)
.venv/bin/python scripts/llm_confidence_sweep.py --results results/llm_heldout_llm --data data/v1.0-heldout-llm
.venv/bin/python scripts/llm_confidence_sweep.py --results results/llm_heldout --data data/v1.0-heldout
for d in data/robust/*/; do s=$(basename $d)
  .venv/bin/python scripts/llm_confidence_sweep.py --results results/llm_rob_$s --data data/robust/$s
done
.venv/bin/python scripts/robustness_stats.py                                  # paired bootstrap over worlds, ~6 min -> results/robustness_stats.json
.venv/bin/python scripts/robustness_stats.py --power                          # scripted systems on 192 worlds, ~12 min -> robustness_stats_power.json
.venv/bin/python scripts/run_audit.py --robust                                # audits and permutation tests on every data/robust set, ~4 min
.venv/bin/python scripts/run_audit.py --power                                 # label leak on 192 worlds (base and the copy extremes), ~2 min
.venv/bin/python scripts/run_audit.py --power-features                        # which metadata features leak there
.venv/bin/python scripts/temporal_analysis.py                                 # detection day against the day an alert is justified
.venv/bin/python scripts/stress_attribution.py                                # which systems alerted on the chemical exposure decoy
.venv/bin/python scripts/error_analysis.py                                    # what every false alert rested on
.venv/bin/python scripts/precision_f1.py                                      # alert precision and F1 (prints the table)
```

`run_experiments.py` sweeps each scripted system's threshold on the validation split, picks the most sensitive threshold
with at most 1 false alert per 100 district days (and, separately, at most 0.1), freezes it, and evaluates on the test split,
the fresh set, and every `--extra` set, with cluster bootstrap confidence intervals over worlds.

**Python versions.** On Python 3.12 or newer, `main_results.json` and `curves.json` match the saved files byte for byte,
as do the files written by `temporal_analysis.py`, `stress_attribution.py`, and `error_analysis.py`.
(In `per_episode.json`, one rewrite set row lists two same-day alerts of the fixed workflow in another order. The saved
run iterated a set, which the code now sorts, and no metric changes.) Python 3.12 changed how `sum()` adds floating-point numbers,
so on 3.10 and 3.11 a hypothesis score that lands exactly on a threshold can round the other way. The benchmark data, the
selected thresholds, and every frozen-threshold recall and false alert rate still match, but 22 of the 804 points on the
operating curves differ (mostly the SCRIPTED agent's at high thresholds on the rewrite set), as do a few secondary metrics such
as tool calls per episode.

`data/v1.0-heldout-llm`, the rewrite set, was made by `scripts/build_llm_rendered.py` (about $1 with an API key). It is saved
in the repository, so you do not need to rebuild it.

#### Where each result in the report comes from

All paths are under `results/` unless shown otherwise.

| Report part | Results files | Made by |
|---|---|---|
| Main results table, operating curves on test | `main_results.json`, `curves.json`, `llm/summary_test.json`, `llm/confidence_sweep.json` | `run_experiments.py`, `run_llm.py`, `llm_confidence_sweep.py` |
| Held-out set and rewrite set table, curves on the rewrite set | `main_results.json` (`heldout_test`, `heldout_llm_test`), `curves.json` (`@heldout`, `@heldout_llm`), `llm_heldout/`, `llm_heldout_llm/` | `run_experiments.py --extra ...`, `run_llm.py --data ...`, `llm_confidence_sweep.py` |
| Ablations | `main_results.json` (`provenance(-adaptive)`, `provenance(-provenance)`, `provenance(-corrections)`) | `run_experiments.py` |
| GEPA iterations, policies, and reflection prompt | `gepa/log.json`, `gepa/best_policy.txt`, `gepa/candidate_<k>.txt` | `run_gepa.py` (`--dry-run` prints the prompt) |
| Repeatability | `llm_seed1/`, `llm_t1_seed1/`, `llm_t1_seed2/`, `gepa_seed1/`, `gepa_seed2/`, `llm_gepa_seed1/`, `llm_gepa_seed2/`, and their `llm_heldout_llm_*` twins | `run_llm.py`, `run_gepa.py --seed N`, `llm_confidence_sweep.py` (step 5) |
| Robustness sweep figure and table, check on 192 worlds | `robustness.json`, `robustness_stats.json`, `robustness_stats_power.json`, `llm_rob_<setting>/` | `run_robustness.py`, `robustness_stats.py`, `run_llm.py --data data/robust/<setting>` |
| Stress settings | `robustness_stress.json`, `stress_attribution.json`, `llm_rob_hard/`, `llm_rob_exposure/` | `run_robustness.py --stress`, `stress_attribution.py`, `run_llm.py` |
| Audits | `audit.json`, `audit_heldout.json`, `audit_robust.json`, `audit_power.json`, `audit_power_features.json`; `audit_history.json` records the label leak audit across earlier generator versions | `run_audit.py` |
| LLM renderer statistics and example | `data/v1.0-heldout-llm/render_stats.json`, `data/v1.0-heldout/` and `data/v1.0-heldout-llm/` episodes | `build_llm_rendered.py` |
| Timing | `temporal.json` | `temporal_analysis.py` |
| False alerts by source | `error_analysis.json` | `error_analysis.py` |
| Alert precision and F1 | (printed) | `precision_f1.py` |
| Contamination probe | `contamination_probe.json` | `contamination_probe.py` (needs a key) |

### 5. Run the LLM agents and GEPA (needs an OpenRouter key)

All four LLM agents use the same tools and budgets through function calling, with `anthropic/claude-haiku-5.5` by default.
Saved runs are in `results/llm*/traces/` and replay for free with `run_agent.py`. Responses are cached in a local
`.llm_cache/` folder, so repeating a run you already made is free, although the key must still be set. The cache is not
part of the repository, so your first run of any command below calls the model and costs about what the comments say.

```bash
.venv/bin/python scripts/run_agent.py --agent llm-gepa --episode F04-loud_uncited --live          # one episode, ~$0.05
.venv/bin/python scripts/run_llm.py --split test --agents fixed,react,provenance,gepa --tag mine   # 60 episodes, ~$10
.venv/bin/python scripts/run_llm.py --data data/v1.0-heldout-llm --tag heldout_llm_mine            # the rewrite set, ~$10
.venv/bin/python scripts/run_gepa.py --dry-run                         # print the reflection prompt, free
.venv/bin/python scripts/run_gepa.py --budget 15 --iters 10            # the GEPA run in the report, ~1 h, ~$6
.venv/bin/python scripts/contamination_probe.py                        # can the model name outbreaks from place names alone?
```

`run_llm.py` writes `results/llm_<tag>/` (`results/llm/` without `--tag`): `summary_<split>.json` and `traces/`. Its agents are `fixed` (LLM fixed
workflow), `react`, `provenance` (claim ledger, handwritten policy), and `gepa` (claim ledger with
`results/gepa/best_policy.txt`, or `--policy FILE`). The reported runs use the defaults, `--temperature 0 --seed 0`. OpenRouter does not forward
temperature or seed to the Claude models used here, so both only change the cache key, and a new seed gives an independent
repeat run. With `--split val`,
the script writes the 20 validation episodes to `results/llm/`, from which `llm_confidence_sweep.py` picks each agent's confidence cutoffs. The three reruns in the report used `--seed 1`
(`results/llm_seed1/`) and `--temperature 1` with `--seed 1` and `--seed 2` (`results/llm_t1_seed1/`, `llm_t1_seed2/`), each also on the rewrite set
(`results/llm_heldout_llm_seed1/` and so on). `run_gepa.py --seed N --out results/gepa_seedN` repeats the whole search with
another seed (`results/gepa_seed1/`, `gepa_seed2/`), and the policies it selects were run with
`run_llm.py --agents gepa --policy results/gepa_seedN/best_policy.txt --tag gepa_seedN` (`results/llm_gepa_seed1/` and so
on). The robustness runs use `run_llm.py --data data/robust/<setting> --tag rob_<setting> --agents gepa,fixed` (all four
agents on `hard` and `exposure`), about $1.60 per setting for the GEPA agent and $0.60 for the LLM fixed workflow.
`run_gepa.py` optimizes only the ledger agent's investigation policy: it uses development episodes for feedback and
validation episodes to select candidates, never test. Its reflection step uses `anthropic/claude-opus-5.5`
(`--reflection-model`).

### 6. Generate a new benchmark and test on it

The benchmark is a generator, not a fixed dataset, so you can draw unseen episodes at any time. District, place, and
outlet names are built from random syllables, and person names are random pairings of first and last names.

```bash
.venv/bin/python scripts/build_benchmark.py --out data/my-seed --seed 12345
.venv/bin/python scripts/run_agent.py --data data/my-seed --episode F00-loud --agent provenance
.venv/bin/python scripts/run_experiments.py --extra mine=data/my-seed --out /tmp/or_myseed   # frozen thresholds on its test split
.venv/bin/python scripts/run_robustness.py --export copies6-9=data/my-copies    # one robustness setting, new folder
.venv/bin/python scripts/run_agent.py --data data/my-copies --list
```

`--export` takes any folder name in `data/robust/` (such as `copies6-9`, `cite0`, `channel0.4`, or `hard`) and writes that
setting's 48 episodes, all in the test split. Write them outside `data/robust/`, which the loops in step 4 and
`run_audit.py --robust` read. Robustness episode ids name the world seed, family, and setting, for example
`S4101F10-c6-9_cite0.0_ch0.4_n1.0_xrumor`, and `run_agent.py --list` explains each part.

### 7. Write your own agent

An agent is a loop over days: read the feed, call tools, submit actions. The environment enforces publication time and
budgets, and the scorer compares your actions with the hidden truth.

```python
import sys; sys.path.insert(0, ".")
from outbreakreplay.episode import load_benchmark
from outbreakreplay.env import OutbreakEnv
from outbreakreplay.scoring import score_episode

ep = next(e for e in load_benchmark("data/v1.0", "val") if e.episode_id == "F08-loud")
env = OutbreakEnv(ep)
print(env.directory["districts"][0]["name"])            # the public gazetteer: districts, places, outlets
while not env.done():
    feed = env.advance()                                 # today's cards: doc_id, source, title, snippet
    for card in feed:
        if "sick" in card["title"].lower():
            doc = env.open_document(card["doc_id"])      # full text; also search(), follow_citations(), source_history()
            # env.submit({"type": "alert", "district": "D1", "syndrome": "gastrointestinal", "evidence": [doc["doc_id"]]})
row = score_episode(ep, env.actions, dict(env.usage))
print(row["events"], row["n_false_alerts"])
```

An action is a dict with `type` (`alert`, `revise`, or `retract`), `district` (a district id such as `D1`), `syndrome`
(`gastrointestinal`, `respiratory`, or `rash_fever`), and optionally `setting`, `confidence`, and `evidence` (published
document ids). `env.submit` returns the problems with an invalid action, which the scorer ignores.

To reuse the alert and retract logic and the threshold sweep, subclass `outbreakreplay.agents.base.Agent` and implement
`step` and `scores`, as `agents/baselines.py` and `agents/provenance.py` do, then add it to `SYSTEMS` in
`scripts/run_experiments.py`.

## How scoring works

- **Match:** an alert matches a real outbreak if it names the right district and syndrome and comes on or after onset.
- **Timely:** the first matching alert comes within 3 days of the *first informative public signal*, the first day any
  document accurately describing the outbreak was published.
- **Timely recall:** the share of real outbreaks caught in time.
- **False alert:** any alert that matches no outbreak. Retracting it does not erase it.
- **False alerts per 100 district days:** a district day is one district watched for one day; an episode has 3 × 14 = 42.
- **Budgets:** 1.0 false alert per 100 district days (prespecified in the proposal) and a strict 0.1 (added at midway and
  fixed before the final evaluation). Scripted thresholds are chosen on validation for each budget. LLM agents run as is under 1.0, with a confidence cutoff
  chosen on validation under 0.1.
- **Alert precision** (reported alongside): the share of alerts that match an outbreak, late matches included.

The code is in `outbreakreplay/scoring.py`.

## What's where

```
outbreakreplay/            the Python package
  world.py                 layer 1: hidden world (districts, background illness, outbreaks, decoy stories)
  reporting.py             layer 2: observations -> claims -> documents (delays, copies, hearsay, corrections, denials,
                           feed vs. archive only, coverage matching so volume doesn't give away the label)
  render.py                layer 3: label-blind text templates, length matching
  names.py, lexicon.py     procedural names; the renderer's symptom phrases
  llm_paraphrase.py        LLM renderer that built the rewrite set: keeps names, numbers, quotes, stance, and voice
  llm_render.py            midway pilot LLM renderer (claims in, text out), used only by scripts/llm_render_pilot.py
  episode.py               episodes, public vs. hidden fields, benchmark build, family-level splits
  env.py                   time-gated tool environment and budgets
  textutil.py              tokenizer, shingles, and the BM25 index behind search
  runner.py, scoring.py    run an agent on an episode; event matching, timely recall, false alerts, bootstrap CIs
  validate.py, audit.py    claim validator; time leak, hidden field, and label leak audits
  feedback.py              natural-language feedback on a run, written from hidden truth (GEPA reads it)
  gepa.py                  GEPA: reflective mutation and Pareto candidate selection
  llm.py                   OpenRouter client (tool calling, retries, cost tracking, disk cache)
  display.py               terminal views used by run_agent.py and explore.py
  agents/                  base.py (shared loop), extract.py (the scripted agents' text extractor), baselines.py
                           (keyword counting, pipeline, fixed workflow), provenance.py (SCRIPTED agent and ablations),
                           llm_agent.py (ReAct and claim ledger agents), llm_fixed.py (LLM fixed workflow)
scripts/                   run_agent, explore, build_benchmark, build_llm_rendered, run_audit, run_experiments,
                           run_robustness, robustness_stats, temporal_analysis, stress_attribution, error_analysis,
                           precision_f1, run_llm, run_gepa, llm_confidence_sweep, contamination_probe, export_demo,
                           collect_llm_demo_traces, llm_render_pilot (midway)
demo/                      index.html + data.js: the offline dashboard
data/v1.0/                 120 episodes: 24 worlds x 5 reporting variants, split by world 40 / 20 / 60
data/v1.0-fresh/           new seed (2026); its test split is the fresh set
data/v1.0-heldout/         new seed (1209), generated for the final evaluation; its test split is the held-out set
data/v1.0-heldout-llm/     the rewrite set: the held-out set rewritten by an LLM (same truth, new wording)
data/robust/               the 22 robustness settings and the two stress settings (hard, exposure), 48 episodes each
data/v0.1/, v0.1-fresh/    the midway benchmark, kept for reference (results in results/midway_v0.1/)
results/                   metrics, curves, audits, robustness, GEPA logs, error analysis, LLM summaries and traces
tests/                     environment guarantees (test_core.py), GEPA, renderer checks, bulletin fix, robustness sets,
                           and the LLM confidence sweep
```

## Data format

`data/v1.0/index.json` lists every episode with its split. Each `data/v1.0/episodes/<id>.json` holds the hidden world
(districts, background counts, outbreak events, decoy stories), the documents, and the observations behind them.
Agents never read these files directly. `OutbreakEnv` exposes only each document's public fields: id, source, source
type, publication day, title, body, citations, and whether it appeared in the feed. The hidden annotations (which claim a
document carries, whether it is accurate, whether it is a copy and of what) are used only by the scorer, the audits, and
the feedback generator. `tests/test_core.py` checks that no hidden field is reachable.

## Results files

| File | Contents |
|---|---|
| `results/main_results.json` | Per scripted system: frozen threshold, validation sweep, and metrics with 95% CIs on test, the fresh set, the held-out set, and the rewrite set; false alerts by variant and decoy type |
| `results/curves.json` | Threshold sweeps (operating curves) on every set |
| `results/per_episode.json` | Per-episode score rows |
| `results/audit.json`, `audit_heldout.json`, `audit_history.json` | Benchmark audits, and label leak AUC across generator versions |
| `results/contamination_probe.json` | Closed-book probe: does the model recognize any world? |
| `results/robustness.json` | Robustness sweep: every setting, scripted systems' frozen and best-at-budget results and curves |
| `results/robustness_stress.json` | The two stress settings, scripted systems |
| `results/robustness_stats.json`, `robustness_stats_power.json` | Paired bootstrap over worlds: each setting's lead over the best baseline and the contrasts between settings, on 48 and 192 worlds |
| `results/audit_robust.json`, `audit_power.json`, `audit_power_features.json` | Audits of every robustness and stress set with Holm-corrected permutation tests, the 192-world label leak check, and the leaking features |
| `results/temporal.json` | Recall within 0 to 3 days, and the share of detections made before an alert was justified |
| `results/stress_attribution.json` | Episodes in which each system alerted on the chemical exposure decoy |
| `results/gepa/` | GEPA log (every candidate, minibatch, reflection, and validation score), `best_policy.txt`, `candidate_<k>.txt`; `gepa_seed1/` and `gepa_seed2/` repeat the search with new seeds |
| `results/llm*/summary_test.json` | LLM agents on a set: metrics, cost, per-episode rows (`llm` = test, `llm_heldout` = the held-out set, `llm_heldout_llm` = the rewrite set, `llm_rob_*`, repeats in `llm_seed1`, `llm_t1_seed*`, and `llm_gepa_seed*`); `summary_val.json` where validation runs exist |
| `results/llm*/traces/` | Full saved run per agent and episode (tool calls, model messages, ledger, actions) |
| `results/llm*/confidence_sweep.json` | LLM operating curves from a confidence cutoff, with cutoffs chosen on validation |
| `results/llm_demo_traces.json` | The saved LLM runs shown in the dashboard |
| `results/error_analysis.json` | Every system's false alerts classified by what they rested on, and why outbreaks were missed |
| `results/midway_v0.1/` | Midway results on benchmark v0.1, kept for reference |

## Known limitations

These behaviors are part of the code that produced the reported results. Changing them would change the saved runs,
so they are documented here rather than fixed. None of them changes a number in the report.

- **Daily budget lockout.** `OutbreakEnv._charge` (`outbreakreplay/env.py`) raises today's counters before checking the
  limits and does not roll them back after a refusal. Once an agent goes over either daily limit (40 tool calls or 25
  opened documents), every later tool call that day is refused, including calls the other limit would still allow.
  Refused calls are not counted as usage, and no run used more than its budget.
- **Turn cap of the LLM agents.** The system prompt in `agents/llm_agent.py` says "at most 12 tool calls per day", but
  `step()` caps model turns: up to 12 turns that may use any tool, then 2 more in which only alerts, retractions,
  ledger writes, and `end_day` run. One turn can request several tool calls, so the environment budget is the limit
  that binds on lookups. The report describes the turn cap.
- **Episode ids encode the label.** `family_plan` (`outbreakreplay/episode.py`) alternates positive and negative
  families, so an even family number (F00, F02, ...) means the world has an outbreak. The environment's tools never
  return episode ids, and the cache tag is never sent to the model, so no agent can use this. The dashboard and
  `scripts/explore.py` do show episode ids.
- **Notes of the claim ledger agent.** The claim ledger agent and the GEPA agent write notes with `end_day`, but each
  day's message shows them only their ledger summary, so the notes are kept only in the saved snapshots. The ReAct
  agent is shown its notes.

## AI-use disclosure

- **Development.** Claude Code (Claude Opus 5.5, Anthropic) implemented most of this codebase under my direction: the
  generator, tool environment, scorer, audits, agents, GEPA loop, command-line tools, dashboard, tests, docstrings,
  comments, and this README. It also ran the experiments as I specified. I take responsibility for the code and results.
- **AI inside the system.** The LLM agents (`agents/llm_agent.py`, `agents/llm_fixed.py`), the LLM renderer
  (`llm_paraphrase.py`), and the contamination probe call Claude Haiku 5.5 through OpenRouter. GEPA's reflection step calls
  Claude Opus 5.5. Their saved outputs are in `results/`. The generator, environment, scorer, audits, and scripted systems
  make no model calls.
- **Proposal stage.** ChatGPT (GPT-6.1 Sol and GPT-6-Astra) helped with brainstorming and feedback on my writing.
