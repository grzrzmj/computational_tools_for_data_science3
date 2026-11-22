



"""MinHash + Locality-Sensitive Hashing (LSH):
Find Wikipedia accounts that edit almost the same pages.

Usage:
    from src.load import load_edits
    from src.lsh import run_lsh, score_accounts, find_groups

    edits = load_edits()
    out = run_lsh(edits)

    out["scores"]
    out["groups"]
    out["pairs"]

Pipeline:
    1. Build shingles for each account.
    2. Generate MinHash signatures.
    3. Divide signatures into bands and rows.
    4. Find candidate pairs using LSH.
    5. Calculate estimated and exact Jaccard similarity.
    6. Keep pairs using exact Jaccard threshold.
    7. Generate groups and account scores.

Labels are not used in candidate generation.
They are only used for evaluation.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import mmh3
import numpy as np
import pandas as pd


# ======================================================
# PARAMETERS
# ======================================================

NUM_HASHES = 100
BANDS = 25
ROWS = 4

THRESHOLD = 0.40
MIN_SHINGLES = 3


# ======================================================
# SHINGLES
# ======================================================

def shingle(q, sequence):
    """Create a set of q-consecutive page shingles."""

    if q < 1:
        raise ValueError("q must be at least 1")

    sequence = list(sequence)

    return {
        " | ".join(sequence[i:i + q])
        for i in range(len(sequence) - q + 1)
    }


def build_docs(
    edits,
    q=1,
    min_shingles=MIN_SHINGLES,
    namespaces=(0,),
    drop_temp=False
):
    """Build a dictionary: user -> set of page shingles."""

    if q < 1 or min_shingles < 1:
        raise ValueError("q and min_shingles must be at least 1")

    df = edits.copy()

    # Keep selected namespaces
    if namespaces is not None:
        df = df[df["namespace"].isin(namespaces)]

    # Remove temporary accounts if requested
    if drop_temp:
        if "is_temp" not in df.columns:
            raise ValueError("Missing is_temp column")

        df = df[~df["is_temp"].fillna(False)]

    # Remove missing users and titles
    df = df.dropna(subset=["user", "title"])

    docs = {}

    for user, titles in df.groupby("user", sort=False)["title"]:

        shingles = shingle(q, titles)

        if len(shingles) >= min_shingles:
            docs[user] = shingles

    return docs


# ======================================================
# MINHASH
# ======================================================

def minhash(shingles, seed):
    """Calculate one MinHash value for a set of shingles."""

    if not shingles:
        raise ValueError("Cannot hash an empty set")

    return min(
        mmh3.hash(str(s), seed)
        for s in shingles
    )


def minhash_signature(shingles, k=NUM_HASHES):
    """Generate a MinHash signature for one account."""

    if k < 1:
        raise ValueError("k must be at least 1")

    return np.array(
        [
            minhash(shingles, seed)
            for seed in range(1, k + 1)
        ],
        dtype=np.int64
    )


def build_signatures(docs, k=NUM_HASHES):
    """Generate MinHash signatures for all accounts."""

    if k < 1:
        raise ValueError("k must be at least 1")

    users = list(docs)

    # Inverted index: shingle -> account positions
    inverted = defaultdict(list)

    for j, user in enumerate(users):

        for s in docs[user]:
            inverted[s].append(j)

    # Initialise signature matrix
    sig = np.full(
        (k, len(users)),
        np.iinfo(np.int64).max,
        dtype=np.int64
    )

    # Hash each distinct shingle
    for s, cols in inverted.items():

        h = np.fromiter(
            (
                mmh3.hash(str(s), seed)
                for seed in range(1, k + 1)
            ),
            dtype=np.int64,
            count=k
        )

        sig[:, cols] = np.minimum(
            sig[:, cols],
            h[:, None]
        )

    return {
        user: sig[:, j]
        for j, user in enumerate(users)
    }


# ======================================================
# JACCARD SIMILARITY
# ======================================================

def jaccard(set_a, set_b):
    """Calculate exact Jaccard similarity."""

    union = len(set_a | set_b)

    if union == 0:
        return 0.0

    return len(set_a & set_b) / union


def estimated_jaccard(sig_a, sig_b):
    """Estimate Jaccard similarity from MinHash signatures."""

    return float(np.mean(sig_a == sig_b))


# ======================================================
# LSH PROBABILITY
# ======================================================

def s_curve(s, bands=BANDS, rows=ROWS):
    """Probability that two accounts become LSH candidates."""

    return 1 - (1 - s ** rows) ** bands



# ======================================================
# EFFICIENCY COMPARISON
# ======================================================


def comparison_efficiency(n_accounts, candidate_pairs):
    """Compare LSH comparisons with brute-force comparisons."""

    brute_force_pairs = n_accounts * (n_accounts - 1) // 2

    lsh_comparisons = candidate_pairs

    if brute_force_pairs == 0:
        comparison_ratio = 0.0
        reduction_percent = 0.0
    else:
        comparison_ratio = lsh_comparisons / brute_force_pairs

        reduction_percent = (
            1 - comparison_ratio
        ) * 100

    return {
        "brute_force_pairs": brute_force_pairs,
        "lsh_comparisons": lsh_comparisons,
        "comparison_ratio": comparison_ratio,
        "reduction_percent": reduction_percent,
    }


# ======================================================
# LSH CANDIDATES
# ======================================================

def lsh_candidates(signatures, bands=BANDS, rows=ROWS):
    """Find account pairs matching in at least one band."""

    if not signatures:
        return set()

    if bands < 1 or rows < 1:
        raise ValueError("bands and rows must be at least 1")

    k = len(next(iter(signatures.values())))

    if bands * rows != k:
        raise ValueError(
            "bands * rows must equal signature length"
        )

    buckets = defaultdict(list)

    for user, sig in signatures.items():

        for band in range(bands):

            start = band * rows
            end = start + rows

            key = (band, tuple(sig[start:end]))

            buckets[key].append(user)

    candidates = set()

    # Accounts in the same bucket become candidate pairs
    for users in buckets.values():

        if len(users) > 1:

            candidates.update(
                itertools.combinations(users, 2)
            )

    return candidates


# ======================================================
# SIMILAR PAIRS
# ======================================================

def similar_lsh(
    docs,
    signatures,
    threshold=THRESHOLD,
    bands=BANDS,
    rows=ROWS,
    stats=None
):
    """Find similar account pairs using LSH and exact Jaccard."""

    candidates = lsh_candidates(
        signatures,
        bands,
        rows
    )

    results = []

    n_estimated = 0

    for a, b in candidates:

        # Estimated Jaccard
        est = estimated_jaccard(
            signatures[a],
            signatures[b]
        )

        if est >= threshold:
            n_estimated += 1

        # Exact Jaccard for every candidate
        exact = jaccard(
            docs[a],
            docs[b]
        )

        # Exact similarity determines whether pair is retained
        if exact >= threshold:

            results.append(
                (a, b, est, exact)
            )

    # Highest exact similarity first
    results.sort(
        key=lambda x: x[3],
        reverse=True
    )

    if stats is not None:

        stats.update(
            candidates=len(candidates),
            estimated_above_threshold=n_estimated,
            pass_exact=len(results)
        )

    return results


# ======================================================
# GROUPS
# ======================================================

def groups_from_pairs(pairs):
    """Find connected groups of similar accounts."""

    parent = {}

    def find(x):

        parent.setdefault(x, x)

        while parent[x] != x:

            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    def union(a, b):

        parent[find(a)] = find(b)

    for a, b, *_ in pairs:
        union(a, b)

    groups = defaultdict(set)

    for node in parent:
        groups[find(node)].add(node)

    return sorted(
        (g for g in groups.values() if len(g) > 1),
        key=len,
        reverse=True
    )


# ======================================================
# ACCOUNT SCORES
# ======================================================


def account_scores(pairs, accounts):
    """Highest exact Jaccard similarity for each account."""

    best = defaultdict(float)

    for pair in pairs:
        if len(pair) == 4:
            a, b, _est, exact = pair
        elif len(pair) == 3:
            a, b, exact = pair
        else:
            raise ValueError("Each pair must contain 3 or 4 values")

        best[a] = max(best[a], exact)
        best[b] = max(best[b], exact)

    scores = pd.Series(
        {account: best[account] for account in accounts},
        name="lsh_score",
        dtype=float
    )

    return scores


# ======================================================
# MAIN PIPELINE
# ======================================================

def run_lsh(
    edits,
    q=1,
    threshold=THRESHOLD,
    min_shingles=MIN_SHINGLES,
    namespaces=(0,),
    drop_temp=False,
    bands=BANDS,
    rows=ROWS
):
    """Complete MinHash + LSH pipeline."""

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    if bands < 1 or rows < 1:
        raise ValueError("bands and rows must be at least 1")

    k = bands * rows

    # Build documents
    docs = build_docs(
        edits,
        q=q,
        min_shingles=min_shingles,
        namespaces=namespaces,
        drop_temp=drop_temp
    )

    stats = {
        "candidates": 0,
        "estimated_above_threshold": 0,
        "pass_exact": 0
    }

    signatures = {}
    pairs = []

    if len(docs) >= 2:

        # Generate MinHash signatures
        signatures = build_signatures(
            docs,
            k=k
        )

        # Find similar pairs using LSH
        pairs = similar_lsh(
            docs,
            signatures,
            threshold=threshold,
            bands=bands,
            rows=rows,
            stats=stats
        )

    return {
        "documents": docs,
        "signatures": signatures,
        "pairs": pairs,
        "groups": groups_from_pairs(pairs),
        "scores": account_scores(
            pairs,
            edits["user"].dropna().unique()
        ),
        "scorable": set(docs),
        "stats": stats,
        "bands": bands,
        "rows": rows,
        "num_hashes": k,
        "threshold": threshold
    }


# ======================================================
# SIMPLE FUNCTIONS FOR OTHER MODULES
# ======================================================

def score_accounts(edits, **kwargs):
    """Return a suspiciousness score for every account."""

    return run_lsh(edits, **kwargs)["scores"]


def find_groups(edits, **kwargs):
    """Return groups of similar accounts."""

    return run_lsh(edits, **kwargs)["groups"]


# ======================================================
# EVALUATION AGAINST LABELS
# ======================================================

def harmful_set(lab):
    """Return accounts blocked for harmful reasons."""

    from .labels import NOT_HARMFUL

    mask = (
        lab["blocked"]
        & ~lab["block_category"].isin(NOT_HARMFUL)
    )

    return set(lab.index[mask])


def check_pairs(pairs, lab):
    """Evaluate detected pairs against known account labels."""

    n = len(pairs)

    if n == 0:
        return {}

    bots = set(lab.index[lab["is_bot"]])
    harmful = harmful_set(lab)
    socks = lab["sockmaster"].dropna().to_dict()

    def frac(f):

        return sum(
            f(a, b)
            for a, b, *_ in pairs
        ) / n

    users = {
        u
        for a, b, *_ in pairs
        for u in (a, b)
    }

    p_bot = np.mean([
        u in bots for u in users
    ])

    p_harm = np.mean([
        u in harmful for u in users
    ])

    both_harm = frac(
        lambda a, b:
        a in harmful and b in harmful
    )

    return {
        "pairs": n,

        "both_bots": frac(
            lambda a, b:
            a in bots and b in bots
        ),

        "any_bot": frac(
            lambda a, b:
            a in bots or b in bots
        ),

        "both_harmful": both_harm,

        "any_harmful": frac(
            lambda a, b:
            a in harmful or b in harmful
        ),

        "harmful_no_bot": frac(
            lambda a, b:
            a not in bots and b not in bots
            and (a in harmful or b in harmful)
        ),

        "same_sockmaster": frac(
            lambda a, b:
            a in socks and b in socks
            and socks[a] == socks[b]
        ),

        "baseline_both_bots": p_bot ** 2,

        "baseline_both_harmful": p_harm ** 2,

        "lift_both_harmful": (
            both_harm / p_harm ** 2
            if p_harm > 0
            else float("nan")
        )
    }


def sockpuppet_recall(pairs, docs, lab):
    """Evaluate detected pairs against known sockpuppet accounts."""

    socks = {
        u: m
        for u, m in lab["sockmaster"].dropna().items()
        if u in docs
    }

    by_master = defaultdict(list)

    for u, m in socks.items():
        by_master[m].append(u)

    true_pairs = {
        tuple(sorted(p))
        for group in by_master.values()
        if len(group) > 1
        for p in itertools.combinations(group, 2)
    }

    found = {
        tuple(sorted((a, b)))
        for a, b, *_ in pairs
    }

    labelled = [
        (a, b)
        for a, b, *_ in pairs
        if a in socks and b in socks
    ]

    return {
        "true_sock_pairs": len(true_pairs),

        "found": len(true_pairs & found),

        "recall": (
            len(true_pairs & found) / len(true_pairs)
            if true_pairs
            else float("nan")
        ),

        "labelled_pairs": len(labelled),

        "precision": (
            sum(
                socks[a] == socks[b]
                for a, b in labelled
            ) / len(labelled)
            if labelled
            else float("nan")
        )
    }


def score_auc(scores, lab, common=None):
    """Calculate ROC AUC for identifying harmful accounts."""

    from sklearn.metrics import roc_auc_score

    idx = (
        lab.index
        if common is None
        else lab.index.intersection(list(common))
    )

    y = idx.isin(
        list(harmful_set(lab))
    ).astype(int)

    s = scores.reindex(idx).fillna(0)

    if 0 < y.sum() < len(y):
        return roc_auc_score(y, s)

    return float("nan")


# ======================================================
# COMMAND LINE
# ======================================================

if __name__ == "__main__":

    import argparse

    from .labels import build_labels
    from .load import load_blocks, load_edits

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--sample",
        action="store_true",
        help="Use sample data"
    )

    ap.add_argument(
        "--q",
        type=int,
        default=1,
        help="Number of consecutive pages per shingle"
    )

    ap.add_argument(
        "--t",
        type=float,
        default=THRESHOLD,
        help="Minimum exact Jaccard similarity"
    )

    ap.add_argument(
        "--drop-temp",
        action="store_true",
        help="Remove temporary accounts"
    )

    args = ap.parse_args()

    edits = load_edits(sample=args.sample)
    blocks = load_blocks(sample=args.sample)

    # Labels are used only for evaluation
    lab = build_labels(edits, blocks)

    # Run MinHash + LSH
    out = run_lsh(
        edits,
        q=args.q,
        threshold=args.t,
        drop_temp=args.drop_temp
    )

    print("\nLSH results")

    print(
        f"Accounts: {len(out['documents']):,}"
    )

    print("Stages:", out["stats"])

    # Compare LSH with brute-force pair comparison
    efficiency = comparison_efficiency(
        len(out["documents"]),
        out["stats"]["candidates"]
    )

    print("\nEfficiency comparison:")

    print(
        "Brute-force comparisons:",
        f"{efficiency['brute_force_pairs']:,}"
    )

    print(
        "LSH candidate comparisons:",
        f"{efficiency['lsh_comparisons']:,}"
    )

    print(
        "Reduction in pairwise comparisons:",
        f"{efficiency['reduction_percent']:.6f}%"
    )

    print(
        "Brute-force / LSH comparison ratio:",
        f"{efficiency['comparison_ratio']:,.0f}x"
    )


    print(
        f"LSH probability at similarity {args.t}: "
        f"{s_curve(args.t, out['bands'], out['rows']):.3f}"
    )

    print(
        f"\nNumber of similar pairs: {len(out['pairs'])}"
    )

    print(
        f"Number of groups: {len(out['groups'])}"
    )

    # Evaluation
    print("\nPairs vs labels:")

    for key, value in check_pairs(out["pairs"], lab).items():
        print(f"{key}: {value}")

    print("\nSockpuppet evaluation:")

    print(
        sockpuppet_recall(
            out["pairs"],
            out["documents"],
            lab
        )
    )

    print("\nAUC vs harmful:")

    print(
        score_auc(out["scores"], lab)
    )

    print("\nAUC vs harmful (scorable accounts):")

    print(
        score_auc(
            out["scores"],
            lab,
            out["scorable"]
        )
    )
