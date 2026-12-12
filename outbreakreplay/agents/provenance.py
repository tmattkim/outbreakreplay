"""Provenance-aware investigator: a scripted reference policy (fixed rules, no LLM) for the proposed agent.

Claim ledger
  Every opened document is split into claim units (extract.py). Units are filed under a
  hypothesis (district, syndrome). Within a hypothesis, units are grouped into *origin clusters*
  with a union-find over public provenance signals: shared named witness, shared quotation,
  public citation, "according to <source>" attribution, near-verbatim text reuse, and shared
  institutional source (same setting / same health office). Each cluster contributes once, with
  a weight reflecting the kind of origin (official > setting notice > clinician > resident), and
  second-hand reports of an institution count less until the primary document is found.
  Corrections invalidate the corrected document's whole cluster (including uncorrected copies);
  denials from the setting or health office subtract evidence.

Adaptive investigation
  Each day the agent screens the feed, traces citations back to origins, and for each open
  hypothesis chooses follow-up searches that resolve its specific uncertainty: look for the
  primary notice from the named setting; look for independent corroboration when all support
  shares one origin; check for corrections of news-sourced support; monitor alerted hypotheses.

Ablations: adaptive=False (fixed search only), provenance=False (every document independent),
corrections=False (ignore corrections, staleness and denials).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from ..textutil import jaccard
from .base import SYN_QUERY, Agent
from .extract import DocInfo, Unit

# Evidence weight of one origin cluster, by the kind of unit that anchors it: (weight when the unit comes from the
# primary document itself, weight when it is a second-hand report of it). Only official and setting units have a
# lower second-hand weight: a news story reporting what a school said in a notice counts 0.8 until the school's
# own notice is found, which lifts the cluster to 1.5. A hypothesis's score is the sum over its valid clusters,
# so with the default threshold of 2.0 a setting notice plus one independent resident (1.5 + 0.7) is enough to
# alert, while reprints linked to one resident's post add nothing to its 0.7. The evaluated thresholds are
# chosen on validation by scripts/run_experiments.py.
WEIGHTS = {"official": (2.0, 1.0), "setting": (1.5, 0.8), "clinic": (1.0, 1.0), "resident": (0.7, 0.7),
           "unattributed": (0.4, 0.4)}
# Subtracted from a hypothesis's score once for each of its settings with a denial on file, and once if a health
# office denial was filed under the hypothesis.
DENY_PENALTY = {"setting": 1.5, "official": 2.0}


class _UF:
    """Union-find over item indices, used to group claim units into origin clusters."""

    def __init__(self, n):
        """Create n singleton sets."""
        self.p = list(range(n))

    def find(self, x):
        """Return the representative of x's set (with path halving)."""
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        """Merge the sets containing a and b; the smaller index becomes the root."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


class ProvenanceAgent(Agent):
    """SCRIPTED provenance agent: fixed rules and a word list, no LLM (see the module docstring)."""

    name = "provenance"

    def __init__(self, threshold: float = 2.0, adaptive: bool = True, provenance: bool = True, corrections: bool = True,
                 max_hyp_per_day: int = 4):
        """Configure the threshold, which components are enabled (for ablations), and how many hypotheses to investigate
        per day."""
        super().__init__(threshold)
        self.adaptive, self.provenance, self.corrections = adaptive, provenance, corrections
        # Only the top-scoring hypotheses get follow-up searches each day (see step).
        self.max_hyp = max_hyp_per_day
        # Ablated variants are named after the removed component, e.g. "provenance(-adaptive)", the names used in
        # results/main_results.json.
        suffix = "".join(["" if adaptive else "-adaptive", "" if provenance else "-provenance", "" if corrections else "-corrections"])
        self.name = "provenance" + (f"({suffix})" if suffix else "")

    def reset(self):
        """Initialise the claim ledger, denial indexes, invalidated documents, query log and notes."""
        # The claim ledger: (district, syndrome) -> (unit, document) pairs for every asserting or hearsay unit.
        self.ledger: dict[tuple, list[tuple[Unit, DocInfo]]] = defaultdict(list)
        # Denials, stale reports and corrections, indexed by setting name (setting units) or by hypothesis
        # (official units). They feed the denial penalty in hyp_state.
        self.setting_denials: dict[str, list[tuple[Unit, DocInfo]]] = defaultdict(list)
        self.official_denials: dict[tuple, list[tuple[Unit, DocInfo]]] = defaultdict(list)
        # Ids of documents cited by a correction; any origin cluster containing one is invalid (unless corrections
        # are ablated).
        self.invalid_docs: set[str] = set()
        # Documents whose citations were already traced, and (query, day) pairs already searched.
        self.followed: set[str] = set()
        self.queries: set[tuple[str, int]] = set()
        # Investigation notes, saved in each day's snapshot (the dashboard shows them).
        self.notes: list[dict] = []
        # Not read anywhere in the current code.
        self._cache: dict = {}

    # ---------------- ledger ----------------
    def open(self, env, doc_id):
        """Open and analyse a document (via Agent.open) and file it in the ledger the first time it is seen."""
        new = doc_id not in self.seen
        info = super().open(env, doc_id)
        if info is not None and new:
            self.ingest(info)
        return info

    def ingest(self, info: DocInfo) -> None:
        """File a document's claim units: corrections invalidate the documents they cite, denials are indexed by setting
        or hypothesis, and assertions and hearsay go under their hypotheses."""
        # Coverage of other provinces, generic health items and routine seasonal coverage are not evidence either way.
        if info.polarity in ("external", "generic", "seasonal"):
            return
        # A correction invalidates the documents it cites (the corrected story). Copies of that story are not cited
        # by the correction; they are invalidated through their origin cluster when the hypothesis is scored (see
        # clusters). A correction that cites nothing invalidates nothing (the generator's corrections always cite
        # the story they correct).
        if info.polarity == "correction":
            self.invalid_docs.update(info.citations)
            self.note(f"correction {info.doc_id} invalidates {', '.join(info.citations) or 'uncited original'}")
        for u in info.units:
            # Counter-evidence counts only when it comes from an institution: a setting unit (the setting's notice
            # or a report of its statement; indexed by setting name) or an official unit (indexed under every district
            # and syndrome the document names). Denials by residents, clinicians or unattributed text are dropped.
            if u.polarity in ("deny", "stale", "correction"):
                if u.kind == "setting" and u.setting:
                    self.setting_denials[u.setting].append((u, info))
                elif u.kind == "official":
                    for s in info.syndromes or ():
                        for d in info.districts:
                            self.official_denials[(d, s)].append((u, info))
                continue
            if u.polarity not in ("assert", "hearsay"):
                continue
            # Hearsay units are filed too: they add no weight (see clusters) but can link other units into a cluster.
            for k in self._keys_for_unit(u, info):
                self.ledger[k].append((u, info))

    def _keys_for_unit(self, u: Unit, info: DocInfo) -> list[tuple]:
        """Return the hypotheses a claim unit bears on, using its setting's district when known."""
        if not info.syndromes:
            return []
        if u.setting and u.setting in self.ex.place_to_district:
            ds = [self.ex.place_to_district[u.setting]]
        else:
            ds = sorted(info.districts)
        return [(d, s) for d in ds for s in sorted(info.syndromes)]

    # ---------------- clustering & scoring ----------------
    def clusters(self, k: tuple) -> list[dict]:
        """Group a hypothesis's claim units into origin clusters and weight each cluster once (one cluster per document
        when provenance is ablated)."""
        items = self.ledger.get(k, [])
        n = len(items)
        uf = _UF(n)
        # Union every pair of units that public signals tie to the same origin (all pairs are compared).
        # Linking is transitive: if a copy shares a quote with the original and a forum post cites the copy, all
        # three end up in one cluster.
        if self.provenance:
            for i in range(n):
                ui, di = items[i]
                for j in range(i):
                    uj, dj = items[j]
                    if self._linked(ui, di, uj, dj):
                        uf.union(i, j)
        # Ablation (provenance=False): only units from the same document are merged, so every document is its own
        # origin and ten reprints count as ten sources.
        else:
            by_doc = {}
            for i, (u, d) in enumerate(items):
                if d.doc_id in by_doc:
                    uf.union(i, by_doc[d.doc_id])
                else:
                    by_doc[d.doc_id] = i
        groups = defaultdict(list)
        for i in range(n):
            groups[uf.find(i)].append(items[i])
        out = []
        for members in groups.values():
            # A cluster counts once, at the weight of its strongest asserting unit (a max, not a sum), so repeating a
            # claim adds nothing. Hearsay units carry no weight: a cluster made only of hearsay has weight 0.
            # (Clinic, resident and unattributed units always take the first weight, which equals their second one.)
            w = 0.0
            for u, d in members:
                if u.polarity != "assert":
                    continue
                prim, sec = WEIGHTS[u.kind]
                w = max(w, prim if (u.primary or u.kind in ("clinic", "resident", "unattributed")) else sec)
            docs = sorted({d.doc_id for _, d in members})
            # One corrected document invalidates its whole cluster, including uncorrected copies linked to it.
            invalid = self.corrections and any(x in self.invalid_docs for x in docs)
            kinds = Counter(u.kind for u, _ in members)
            # The document cited as evidence for this origin: the first one filed with a primary unit, else the
            # first id in sorted order.
            primary_doc = next((d.doc_id for u, d in members if u.primary), docs[0])
            out.append({"weight": w, "docs": docs, "invalid": invalid, "kind": kinds.most_common(1)[0][0],
                        "primary_doc": primary_doc, "first_day": min(d.pub_day for _, d in members),
                        "witnesses": sorted({u.witness for u, _ in members if u.witness})[:3]})
        # Strongest origins first; ties go to the earliest.
        out.sort(key=lambda c: (-c["weight"], c["first_day"]))
        return out

    def _linked(self, ui: Unit, di: DocInfo, uj: Unit, dj: DocInfo) -> bool:
        """Decide whether two claim units share an origin from public signals: witness, quotation, institution,
        citation, attribution, text reuse."""
        # Hard links, from who is speaking. The same named witness, or the same quotation, means one origin
        # however many outlets repeat it. These signals survive in uncited copies (the loud_uncited variant and the
        # few sources, many copies stress setting), where there is no citation to follow.
        if ui.witness and ui.witness == uj.witness:
            return True
        if ui.quote_key and ui.quote_key == uj.quote_key:
            return True
        # One institution is one origin: every report of the same setting's statement, and every health office
        # unit filed under this hypothesis.
        if ui.kind == uj.kind == "setting" and ui.setting and ui.setting == uj.setting:
            return True
        if ui.kind == uj.kind == "official":
            return True
        # Soft links, from document metadata. They apply only to "soft" pairs: one side is unattributed or hearsay,
        # or both are the same kind and neither names a witness. A document that cites another but quotes its own
        # named witness is therefore not merged by the citation alone.
        soft = ui.kind in ("unattributed",) or uj.kind in ("unattributed",) or "hearsay" in (ui.polarity, uj.polarity) \
            or (ui.kind == uj.kind and not ui.witness and not uj.witness)
        # A public citation in either direction.
        if soft and (dj.doc_id in di.citations or di.doc_id in dj.citations):
            return True
        # An "According to the X," attribution naming the other document's source.
        if soft and (di.according_to == dj.source_name or dj.according_to == di.source_name):
            return True
        # Near-verbatim text reuse between different documents (body shingle Jaccard, same 0.5 cutoff as the
        # pipeline's deduplication).
        if ui.kind == uj.kind and di.doc_id != dj.doc_id and jaccard(di.shingles, dj.shingles) >= 0.5:
            return True
        return False

    def hyp_state(self, k: tuple) -> dict:
        """Score a hypothesis as valid cluster weights minus denial penalties; also return evidence, counter-evidence
        and a rationale."""
        cl = self.clusters(k)
        valid = [c for c in cl if not c["invalid"]]
        # The hypothesis's setting is the one its units name most often (reported with the alert).
        settings = Counter(u.setting for u, _ in self.ledger.get(k, []) if u.setting)
        setting = settings.most_common(1)[0][0] if settings else None
        # Denial penalty (disabled with corrections=False). A setting denial applies to every hypothesis whose units
        # name that setting, whatever the syndrome. The denying documents become counter-evidence for a retraction.
        penalty, counter = 0.0, []
        if self.corrections:
            for s in settings:
                if self.setting_denials.get(s):
                    penalty += DENY_PENALTY["setting"]
                    counter += [d.doc_id for _, d in self.setting_denials[s]]
            if self.official_denials.get(k):
                penalty += DENY_PENALTY["official"]
                counter += [d.doc_id for _, d in self.official_denials[k]]
        # Score: one weight per independent, uncorrected origin, minus the penalty. Agent.decide compares it with
        # the threshold, so a correction or denial that arrives after an alert can push the score below half the
        # threshold and trigger a retraction.
        score = sum(c["weight"] for c in valid) - penalty
        # The evidence submitted with an alert is one document per valid supporting origin, not every copy.
        return {"score": score, "clusters": cl, "setting": setting, "penalty": penalty, "counter_evidence": counter,
                "evidence": [c["primary_doc"] for c in valid if c["weight"] > 0],
                "rationale": (f"{len([c for c in valid if c['weight'] > 0])} independent origin(s): "
                              + ", ".join(f"{c['kind']}({c['weight']:.1f})" for c in valid if c["weight"] > 0)
                              if any(c["weight"] > 0 for c in valid) else "no valid supporting origin")
                             + (f"; {len(cl) - len(valid)} invalidated by correction" if len(cl) > len(valid) else "")
                             + (f"; denial penalty {penalty:.1f}" if penalty else "")}

    def scores(self):
        """Return the state of every hypothesis in the ledger."""
        return {k: self.hyp_state(k) for k in list(self.ledger)}

    def snapshot(self, day, sc):
        """Return the day's top hypotheses with clusters, rationale and investigation notes (for the dashboard)."""
        hyps = []
        # Highest score first, skipping hypotheses with no clusters; the top 6 are kept.
        for k, v in sorted(sc.items(), key=lambda kv: -kv[1]["score"]):
            if not v["clusters"]:
                continue
            hyps.append({"district": k[0], "syndrome": k[1], "score": round(v["score"], 2), "setting": v["setting"],
                         "status": self.status.get(k, "idle"), "penalty": v["penalty"], "rationale": v["rationale"],
                         "clusters": [{"weight": c["weight"], "kind": c["kind"], "docs": c["docs"], "invalid": c["invalid"],
                                       "witnesses": c["witnesses"]} for c in v["clusters"]]})
        return {"day": day, "hypotheses": hyps[:6], "notes": [n for n in self.notes if n["day"] == day]}

    def note(self, text: str) -> None:
        """Append an investigation note for the current day."""
        self.notes.append({"day": self.env.day, "text": text})

    # ---------------- investigation policy ----------------
    def _query(self, env, q: str, top_k: int = 6) -> list[dict]:
        """Run a search at most once per query per day; a repeated query returns no results."""
        if (q, env.day) in self.queries:
            return []
        self.queries.add((q, env.day))
        return env.search(q, top_k=top_k)

    def step(self, env, feed):
        """Screen the feed, trace citations to origins, then run targeted follow-ups for the top open hypotheses (or the
        fixed search when adaptive retrieval is ablated)."""
        # Every tool call below can raise BudgetExceeded; Agent.run catches it, ends the day's investigation, and
        # still runs decide().
        # Screen the feed: open each unseen card that passes card_relevant (a syndrome word plus a local place or
        # source). Opening a document files it in the ledger (see open).
        opened = []
        for card in feed:
            if self.card_relevant(card) and card["doc_id"] not in self.seen:
                info = self.open(env, card["doc_id"])
                if info:
                    opened.append(info)
        if not self.adaptive:
            self._fixed_search(env, opened)
            return
        # 1) trace origins of newly opened supporting documents
        # Follow each new asserting document's citations once and open what it cites, so that a copy's original
        # (and its witness, quote and setting) enters the ledger and the two link into one cluster. Only the "cites"
        # direction is opened, and the documents opened here are not traced in turn.
        if self.provenance:
            for info in list(opened):
                if info.citations and info.doc_id not in self.followed and any(u.polarity == "assert" for u in info.units):
                    self.followed.add(info.doc_id)
                    fc = env.follow_citations(info.doc_id)
                    for c in fc["cites"]:
                        if c["doc_id"] not in self.seen:
                            self.open(env, c["doc_id"])
                            self.note(f"traced {info.doc_id} to origin {c['doc_id']} ({c['source_name']})")
        # 2) targeted follow-up for the most promising open hypotheses
        # Rank once, before the follow-ups; decide() rescores afterwards, so documents opened below still count in
        # today's decision. Each of the top max_hyp hypotheses gets the checks that address its own uncertainty.
        states = {k: self.hyp_state(k) for k in self.ledger}
        ranked = sorted((k for k in states if states[k]["clusters"]), key=lambda k: -states[k]["score"])
        for k in ranked[: self.max_hyp]:
            st = states[k]
            setting = st["setting"]
            alerted = self.status.get(k) == "alerted"
            # (a) Already alerted: only monitor. Search the setting's name and open anything new from yesterday or
            # today, which is how a later denial or correction gets found and can lead to a retraction.
            if alerted:
                if setting:
                    for r in self._query(env, f"{setting}", top_k=6):
                        if r["pub_day"] >= env.day - 1 and r["doc_id"] not in self.seen:
                            self.open(env, r["doc_id"])
                continue
            # (b) The support names a setting but the setting's own notice has not been read: look for it. Notices
            # never appear in the feed, so search is the only way to reach them. A notice confirming illness raises
            # the setting's origin from its second-hand weight to its primary weight; a notice denying it adds the
            # setting denial penalty.
            has_primary_setting = any(u.kind == "setting" and u.primary for u, _ in self.ledger[k])
            if setting and not has_primary_setting:
                self.note(f"{setting}: seeking primary notice to verify ({st['rationale']})")
                for r in self._query(env, f"{setting} notice families statement", top_k=6):
                    if r["doc_id"] not in self.seen and (r["source_name"] == f"{setting} notices" or setting in r["title"]):
                        self.open(env, r["doc_id"])
            # (c) Below the threshold with at most one valid origin: search for independent corroboration and open
            # up to 4 unseen results that name the setting or district or come from a forum or a notice.
            n_valid = len([c for c in st["clusters"] if not c["invalid"] and c["weight"] > 0])
            if st["score"] < self.threshold and n_valid <= 1:
                where = setting or self.district_name(k[0])
                self.note(f"{where}: single origin so far, searching for independent corroboration")
                n = 0
                for r in self._query(env, f"{where} {SYN_QUERY[k[1]]} clinic", top_k=12):
                    if r["doc_id"] in self.seen or n >= 4:
                        continue
                    txt = r["title"] + " " + r["snippet"]
                    if (setting and setting in txt) or self.district_name(k[0]) in txt or r["source_type"] in ("forum", "notice"):
                        self.open(env, r["doc_id"])
                        n += 1
            # (d) Support from news or aggregators (stories a paper may correct, and their reprints): look for a
            # correction, or for a setting notice titled "<setting>: about recent reports", which says the reported
            # illnesses happened long ago.
            if self.corrections and any(d.source_type in ("news", "aggregator") for _, d in self.ledger[k]):
                for r in self._query(env, f"correction {setting or self.district_name(k[0])}", top_k=5):
                    if r["doc_id"] not in self.seen and (r["title"].startswith("Correction") or "about recent reports" in r["title"]):
                        self.open(env, r["doc_id"])
                        self.note(f"found correction {r['doc_id']}: {r['title'][:60]}")

    def _fixed_search(self, env, opened):
        """Ablation: run one fixed district + syndrome search per candidate hypothesis and open the top results."""
        # Same search as FixedWorkflowAgent; no citation tracing and no hypothesis-specific follow-ups.
        cands = set()
        for info in opened:
            if info.polarity in ("assert", "hearsay"):
                cands.update(self.keys_of(info))
        for k in sorted(cands):
            for r in self._query(env, f"{self.district_name(k[0])} {SYN_QUERY[k[1]]}", top_k=5):
                self.open(env, r["doc_id"])
