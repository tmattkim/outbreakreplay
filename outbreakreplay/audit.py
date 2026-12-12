"""Benchmark audits: factual consistency, temporal leakage, hidden-field leakage, label leakage.

Label leakage is tested with leave-one-family-out classifiers that try to predict whether an
episode contains an outbreak from features that *should not* carry the answer:
  (a) metadata  : document volume, source-type mix, feed size, text length
  (b) ordinary  : bag-of-words of documents that carry no outbreak/distractor claims
  (c) claims    : (positive control) bag-of-words of all claim-bearing documents, which *should* be predictive
                  because that is where the evidence is.
If (a) or (b) were well above chance, systems could score by exploiting generator artifacts.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np

from .env import OutbreakEnv
from .episode import PUBLIC_DOC_FIELDS, Episode
from .validate import validate_episode

# Fixed order of source types, so each type's share is always the same column of the metadata feature vector.
SOURCE_TYPES = ["news", "forum", "notice", "health_office", "aggregator", "national"]


def factual_consistency(eps: list[Episode]) -> dict:
    """Run the validator over all episodes and return pass and checked counts per check."""
    # validate_episode returns a Counter of "<check>_pass" / "<check>_checked" keys; sum them over episodes.
    tot = Counter()
    for ep in eps:
        tot += validate_episode(ep)
    out = {k: {"pass": tot[f"{k}_pass"], "checked": tot[f"{k}_checked"]}
           for k in ("location", "syndrome", "witness", "count", "polarity", "no_hidden_vocab")}
    out["docs_all_pass"] = tot["docs_all_pass"]
    out["docs"] = tot["docs"]
    out["docs_with_claims"] = tot["docs_with_claims"]
    return out


def temporal_leakage(eps: list[Episode], n_queries: int = 30, seed: int = 0) -> dict:
    """Property test: no tool ever returns a document published after the current day.

    Every day of every episode, it checks the feed, random two-word searches (n_queries // 10 per day), attempts to
    open the three latest-published documents early, and, for up to 5 published documents, open_document (which must
    return only public fields), follow_citations and source_history. Returns the number of checks, time-leak
    violations, blocked future opens, and opened documents that carried a non-public field.
    """
    rng = random.Random(seed)
    words = ["illness", "stomach", "cough", "rash", "school", "notice", "correction", "outbreak", "cases", "fever",
             "health", "statement", "council", "weather"]
    checks = violations = future_opens_blocked = 0
    hidden_field_violations = 0
    for ep in eps:
        env = OutbreakEnv(ep)
        # Lift the daily budget so the test can call tools as often as it likes.
        env.budget.tool_calls_per_day = 10**6
        env.budget.docs_opened_per_day = 10**6
        # Latest-published documents first: the ones still in the future for most of the episode.
        future = sorted(ep.docs, key=lambda d: -d.pub_day)
        while not env.done():
            feed = env.advance()
            # Every feed item must have been published today, not earlier or later.
            for f in feed:
                checks += 1
                violations += f["pub_day"] != env.day
            for _ in range(n_queries // 10):
                for r in env.search(" ".join(rng.sample(words, 2)), top_k=20):
                    checks += 1
                    violations += r["pub_day"] > env.day
            # Opening a not-yet-published document by id must fail (return None).
            for d in future[:3]:
                if d.pub_day > env.day:
                    checks += 1
                    got = env.open_document(d.doc_id)
                    future_opens_blocked += got is None
                    violations += got is not None
            # Up to 5 already published documents: their full view and every document reachable from them.
            sample = rng.sample([d.doc_id for d in ep.docs if d.pub_day <= env.day], k=min(5, sum(1 for d in ep.docs if d.pub_day <= env.day)))
            for did in sample:
                got = env.open_document(did)
                checks += 1
                # Any key outside PUBLIC_DOC_FIELDS (claims, copy_of, about, ...) would leak hidden truth.
                hidden_field_violations += bool(set(got) - set(PUBLIC_DOC_FIELDS))
                fc = env.follow_citations(did)
                for c in fc["cites"] + fc["cited_by"]:
                    checks += 1
                    violations += c["pub_day"] > env.day
                hist = env.source_history(got["source_id"])
                for c in hist["recent"]:
                    checks += 1
                    violations += c["pub_day"] > env.day
    return {"checks": checks, "violations": violations, "future_opens_blocked": future_opens_blocked,
            "hidden_field_violations": hidden_field_violations}


def _metadata_features(ep: Episode) -> list[float]:
    """Episode-level metadata features that should not reveal the label: volume, feed size, length, source mix, citation
    and reply rates."""
    docs = ep.docs
    c = Counter(d.source_type for d in docs)
    # 11 features: document count, feed items per day, mean body length, the share of each source type, the share
    # of documents with citations, and the share of forum replies ("Re:" titles).
    feats = [len(docs), sum(d.in_feed for d in docs) / ep.world.n_days, np.mean([len(d.body) for d in docs])]
    feats += [c[s] / len(docs) for s in SOURCE_TYPES]
    feats += [sum(1 for d in docs if d.citations) / len(docs), sum(1 for d in docs if d.title.startswith("Re:")) / len(docs)]
    return feats


def _bow(texts: list[str], vocab: dict[str, int]) -> np.ndarray:
    """Return a normalised bag-of-words vector for the texts over a fixed vocabulary (counts divided by their total,
    so the vector does not grow with the number or length of documents)."""
    from .textutil import tokenize
    v = np.zeros(len(vocab))
    for t in texts:
        for w in tokenize(t):
            if w in vocab:
                v[vocab[w]] += 1
    s = v.sum()
    return v / s if s else v


# _QUIET_BLAS: with some numpy 2.x builds on macOS (Accelerate BLAS), matmul inside scikit-learn's logistic regression
# emits spurious divide/overflow/invalid RuntimeWarnings on standardized inputs; results are unaffected, so the fits below
# run under np.errstate to keep the output readable.


def label_leakage(eps: list[Episode]) -> dict:
    """Leave-one-family-out logistic-regression AUC and accuracy for predicting the label from metadata, ordinary text,
    and (positive control) claim text."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    from .textutil import tokenize
    # Label: does the episode's world contain a real outbreak? Folds are by family (world), so every reporting
    # variant of a world is held out together and the classifier cannot recognize a world it was trained on.
    y = np.array([1 if e.world.label == "positive" else 0 for e in eps])
    fams = np.array([e.family_id for e in eps])

    def texts(ep, which):
        """Return an episode's ordinary (claim-free) or claim-bearing document texts."""
        if which == "ordinary":
            return [f"{d.title} {d.body}" for d in ep.docs if not d.claims]
        return [f"{d.title} {d.body}" for d in ep.docs if d.claims]

    results = {}
    for name in ("metadata", "ordinary_bow", "claim_bow_positive_control"):
        if name == "metadata":
            X = np.array([_metadata_features(e) for e in eps])
        else:
            which = "ordinary" if name == "ordinary_bow" else "claims"
            # Vocabulary: the 2000 words found in the most documents, dropping words found in fewer than 3. It is
            # built from all episodes' text without labels.
            cnt = Counter(w for e in eps for t in texts(e, which) for w in set(tokenize(t)))
            vocab = {w: i for i, (w, n) in enumerate(cnt.most_common(2000)) if n >= 3}
            X = np.array([_bow(texts(e, which), vocab) for e in eps])
        # Leave-one-family-out predictions: fit the scaler and classifier on all other families, predict this one.
        probs = np.zeros(len(eps))
        for f in sorted(set(fams)):
            tr, te = fams != f, fams == f
            sc = StandardScaler().fit(X[tr])
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # see _QUIET_BLAS
                clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr]), y[tr])
                probs[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        results[name] = {"auc": float(roc_auc_score(y, probs)), "accuracy": float(((probs > 0.5) == y).mean())}
    return results


def leakage_permutation_test(eps: list[Episode], n_perm: int = 200, seed: int = 0) -> dict:
    """Family-level permutation test for the metadata classifier: is its AUC above chance?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    X = np.array([_metadata_features(e) for e in eps])
    fams = np.array([e.family_id for e in eps])
    fam_label = {e.family_id: int(e.world.label == "positive") for e in eps}

    def lofo_auc(y):
        """Leave-one-family-out AUC of the metadata classifier for a given label vector."""
        probs = np.zeros(len(eps))
        for f in sorted(set(fams)):
            tr, te = fams != f, fams == f
            sc = StandardScaler().fit(X[tr])
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # see _QUIET_BLAS
                clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
                probs[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        return roc_auc_score(y, probs)

    y = np.array([fam_label[f] for f in fams])
    observed = lofo_auc(y)
    rng = np.random.default_rng(seed)
    keys = sorted(fam_label)
    # Null distribution: shuffle labels between families (all variants of a family keep a shared label) and refit.
    null = []
    for _ in range(n_perm):
        perm = dict(zip(keys, rng.permutation([fam_label[k] for k in keys])))
        null.append(lofo_auc(np.array([perm[f] for f in fams])))
    null = np.array(null)
    # One-sided p-value with the +1 correction, so it is never exactly 0.
    return {"observed_auc": float(observed), "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
            "p_value": float((1 + (null >= observed).sum()) / (1 + n_perm))}
