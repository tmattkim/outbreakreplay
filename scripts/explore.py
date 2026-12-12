"""Play an episode yourself: you are the agent, with exactly the tools and budgets the agents get.

  .venv/bin/python scripts/explore.py --episode F04-loud_uncited
  .venv/bin/python scripts/explore.py --episode F17-loud --script "search sick bakery; next; next; next; feed"

You start on day 0 and only ever see documents published on or before the current day. Type `help` for commands.
`end` fast-forwards to the last day, then reveals the hidden truth and scores your alerts with the same scorer the
agents use. --script runs a semicolon-separated list of commands and exits (handy for a quick look). --data picks
another benchmark folder (default data/v1.0). Nothing is written to disk.
"""
from __future__ import annotations

import argparse
import cmd
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreakreplay.display import (  # noqa: E402
    SYN_ALIASES, action_line, card_line, directory_lines, district_names, doc_text, result_lines, truth_lines,
)
from outbreakreplay.env import BudgetExceeded, OutbreakEnv  # noqa: E402
from outbreakreplay.episode import load_benchmark  # noqa: E402
from outbreakreplay.feedback import trajectory_feedback  # noqa: E402
from outbreakreplay.scoring import score_episode  # noqa: E402


class Explorer(cmd.Cmd):
    """Interactive shell over one OutbreakEnv. Each command maps to one environment tool (or the clock).

    cmd.Cmd sends a line `word args` to the method do_word(args), and `help word` prints that method's docstring, so
    the do_* docstrings are the user-facing help text. A do_* method returns True to stop the shell."""

    def __init__(self, ep):
        """Create the environment for the episode and advance to day 0."""
        super().__init__()
        self.ep = ep
        self.env = OutbreakEnv(ep)
        self.names = district_names(ep)
        self.finished = False
        print(f"Episode {ep.episode_id} · region {ep.world.region} · {ep.world.n_days} days · "
              f"budget per day: {self.env.budget.tool_calls_per_day} tool calls, {self.env.budget.docs_opened_per_day} opens")
        print("Districts: " + ", ".join(f"{k} {v}" for k, v in self.names.items()) + "   (type `places` for named places)")
        print("Type `help` for commands, `end` to finish and see the answer.\n")
        self._advance()

    # ----- helpers -----
    @property
    def prompt(self) -> str:
        """Show the current day and remaining budget in the prompt."""
        r = self.env.remaining()
        return f"[day {self.env.day} · {r['tool_calls']} calls · {r['docs_opened']} opens left] > "

    def _advance(self) -> None:
        """Move to the next day and print its feed."""
        self.feed = self.env.advance()
        print(f"== Day {self.env.day} ({self.ep.world.date(self.env.day).isoformat()}): {len(self.feed)} new feed items ==")
        for c in self.feed:
            print("  " + card_line(c))

    def _tool(self, fn, *args):
        """Call an environment tool, turning budget exhaustion into a message instead of an exception (returns None
        then)."""
        try:
            return fn(*args)
        except BudgetExceeded:
            print("Out of budget for today. Type `next` to move on.")
            return None

    def _district(self, word: str) -> str | None:
        """Resolve a district id (D0) or a name prefix (case-insensitive)."""
        for did, name in self.names.items():
            if word.upper() == did or name.lower().startswith(word.lower()):
                return did
        print(f"Unknown district {word!r}; use one of {', '.join(self.names)} or a name.")
        return None

    def _syndrome(self, word: str) -> str | None:
        """Resolve a syndrome alias (gi, resp, rash)."""
        s = SYN_ALIASES.get(word.lower())
        if not s:
            print("Syndrome must be one of: gi, resp, rash.")
        return s

    def emptyline(self) -> bool:
        """Do nothing on an empty line (instead of repeating the last command)."""
        return False

    def default(self, line: str) -> bool:
        """Handle unknown commands."""
        print(f"Unknown command {line.split()[0]!r}. Type `help`.")
        return False

    # ----- clock -----
    def do_next(self, arg: str) -> bool:
        """next [n]: move forward one day (or n days) and show the new feed."""
        for _ in range(int(arg) if arg.strip().isdigit() else 1):
            if self.env.done():
                print("This is the last day. Type `end` to score.")
                break
            self._advance()
        return False

    def do_feed(self, arg: str) -> bool:
        """feed: show today's feed again (free)."""
        for c in self.feed:
            print("  " + card_line(c))
        return False

    # ----- tools -----
    def do_search(self, arg: str) -> bool:
        """search <words>: BM25 search over everything published so far (1 call)."""
        res = self._tool(self.env.search, arg, 10)
        for c in res or []:
            print("  " + card_line(c))
        # res is None when the budget ran out (already reported) and [] when nothing matched.
        if res == []:
            print("  no results")
        return False

    def do_open(self, arg: str) -> bool:
        """open <doc_id>: read a published document in full (1 call, 1 open)."""
        # Handled here rather than through _tool so that "out of budget" and "not available" print different messages.
        # An unknown or unpublished id still costs a tool call (but no open).
        try:
            doc = self.env.open_document(arg.strip())
        except BudgetExceeded:
            print("Out of budget for today. Type `next` to move on.")
            return False
        print(doc_text(doc) if doc else "Not available (unknown id, or not published yet).")
        return False

    def _resolve_source(self, text: str) -> str | None:
        """Expand a prefix of a source name (the feed shortens long names) to the one published source it matches.
        Returns None (after a message) if several sources match, and the text unchanged if none does."""
        # Only sources with at least one document published so far, so the lookup leaks nothing about later days.
        known = sorted({d["source_id"] for d in self.env._docs.values() if self.env.published(d["doc_id"])})
        if text in known:
            return text
        hits = [s for s in known if s.lower().startswith(text.lower())]
        if len(hits) > 1:
            print("  Several sources match: " + "; ".join(hits) + ". Type more of the name.")
            return None
        # With no match, pass the text through; source_history then reports 0 published documents.
        return hits[0] if hits else text

    def do_source(self, arg: str) -> bool:
        """source <name>: a source's recent documents and how many corrections it has published (1 call). The name is
        the outlet as shown in the feed, e.g. `source Secagei Gazette`; a unique prefix such as `source Secagei Pub` works."""
        name = self._resolve_source(arg.strip())
        if name is None:
            return False
        prof = self._tool(self.env.source_history, name)
        if prof:
            print(f"  {prof['source_id']} ({prof['source_type']}): {prof['n_published']} published, {prof['n_corrections']} corrections")
            for c in prof["recent"]:
                print("    " + card_line(c))
        return False

    def do_cites(self, arg: str) -> bool:
        """cites <doc_id>: documents this one cites, and published documents that cite it (1 call)."""
        res = self._tool(self.env.follow_citations, arg.strip())
        if res is not None:
            print(f"  cites ({len(res['cites'])}):")
            for c in res["cites"]:
                print("    " + card_line(c))
            print(f"  cited by ({len(res['cited_by'])}):")
            for c in res["cited_by"]:
                print("    " + card_line(c))
        return False

    def do_places(self, arg: str) -> bool:
        """places: the public directory of districts, places, and outlets (free)."""
        print("\n".join(directory_lines(self.env.directory)))
        return False

    def do_budget(self, arg: str) -> bool:
        """budget: remaining tool calls and document opens today (free)."""
        print(self.env.remaining())
        return False

    # ----- actions -----
    def _submit(self, kind: str, arg: str) -> None:
        """Parse `<district> <syndrome> [setting words] [--evidence id,id]` and submit an action."""
        parts = shlex.split(arg)
        evidence = []
        # Everything after --evidence is a list of document ids, separated by commas and/or spaces.
        if "--evidence" in parts:
            i = parts.index("--evidence")
            evidence = [x for x in ",".join(parts[i + 1:]).split(",") if x]
            parts = parts[:i]
        if len(parts) < 2:
            print(f"usage: {kind} <district> <syndrome> [setting] [--evidence doc1,doc2]")
            return
        did, syn = self._district(parts[0]), self._syndrome(parts[1])
        if not did or not syn:
            return
        # The remaining words name the setting. A human's alerts get a fixed confidence of 0.7, which neither the
        # scorer nor the feedback reads.
        act = {"type": kind, "district": did, "syndrome": syn, "setting": " ".join(parts[2:]) or None,
               "confidence": 0.7 if kind == "alert" else 0.0, "evidence": evidence}
        # submit() records the action with today's day, drops evidence ids that are not yet published, and marks it
        # invalid (ignored by the scorer) if the district or syndrome is unknown.
        res = self.env.submit(act)
        print(("submitted: " if res["ok"] else "rejected: ") + action_line(self.env.actions[-1], self.names))

    def do_alert(self, arg: str) -> bool:
        """alert <district> <syndrome> [setting] [--evidence doc1,doc2]: raise an alert, e.g. `alert D1 gi Peiquae Community Hall --evidence doc0115`."""
        self._submit("alert", arg)
        return False

    def do_retract(self, arg: str) -> bool:
        """retract <district> <syndrome>: withdraw an alert (the false alert still counts)."""
        self._submit("retract", arg)
        return False

    def do_alerts(self, arg: str) -> bool:
        """alerts: list what you have submitted so far (free)."""
        for a in self.env.actions:
            print(f"  day {a['day']:>2}  " + action_line(a, self.names))
        if not self.env.actions:
            print("  none yet")
        return False

    # ----- finish -----
    def do_end(self, arg: str) -> bool:
        """end: skip to the last day, reveal the hidden truth, and score your alerts."""
        # Advance without printing the remaining feeds; no further actions can be taken after `end`.
        while not self.env.done():
            self.env.advance()
        row = score_episode(self.ep, self.env.actions, dict(self.env.usage))
        print("\nHidden truth")
        print("\n".join("  " + x for x in truth_lines(self.ep)))
        print("Your score")
        print("\n".join("  " + x for x in result_lines(self.ep, row)))
        print("\nFeedback\n" + trajectory_feedback(self.ep, self.env.actions, dict(self.env.usage), row))
        self.finished = True
        return True

    def do_quit(self, arg: str) -> bool:
        """quit: leave without scoring."""
        return True

    do_exit = do_quit
    do_EOF = do_quit  # Ctrl-D


def main():
    """Load the episode and start the shell (or run --script commands)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", default="F04-loud_uncited", help="episode id (see scripts/run_agent.py --list)")
    ap.add_argument("--data", default=str(ROOT / "data/v1.0"))
    ap.add_argument("--script", default=None, help='semicolon-separated commands, e.g. "search fever; next; end"')
    a = ap.parse_args()
    eps = {e.episode_id: e for e in load_benchmark(a.data)}
    if a.episode not in eps:
        sys.exit(f"Unknown episode {a.episode!r}. Use scripts/run_agent.py --list to see ids.")
    shell = Explorer(eps[a.episode])
    if a.script:
        # Echo each scripted command after the prompt, as if typed, and stop at `end` or `quit`.
        for line in [x.strip() for x in a.script.split(";") if x.strip()]:
            print(shell.prompt + line)
            if shell.onecmd(line):
                break
    else:
        shell.cmdloop()


if __name__ == "__main__":
    main()
