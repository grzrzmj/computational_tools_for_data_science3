"""One shared way to judge every method against the labels.

    from src import labels, evaluate
    lab = labels.read_labels()

    # methods that give a score per account (higher = more suspicious)
    evaluate.score_report({"Isolation Forest": iso_scores,
                           "LSH": lsh_out["scores"],
                           "Graph": graph_scores["score"]}, lab)

    # methods that give groups of accounts
    evaluate.group_report({"LSH groups": lsh_out["groups"],
                           "Louvain": louvain_groups}, lab)

    # accounts a method finds most suspicious but nobody has labelled: check them by hand
    evaluate.top_unlabelled(iso_scores, lab)

Accounts a method gives no score (for example LSH skips accounts with few pages) are
counted as "not suspicious", so every method is judged on all labelled accounts. The
`coverage` column says how many accounts the method actually scored.
"""
import numpy as np
import pandas as pd

from .config import PROCESSED

TARGETS = ("bot", "harmful")


# ---------- saving and reading results (one file per method in data/processed) ----------

def save_scores(name, scores):
    """Save a score per account to data/processed/scores_<name>.csv."""
    s = pd.Series(scores, name="score").rename_axis("user")
    s.to_csv(PROCESSED / f"scores_{name}.csv")
    print(f"Saved {len(s):,} scores to data/processed/scores_{name}.csv")


def read_scores(name):
    return pd.read_csv(PROCESSED / f"scores_{name}.csv", index_col="user")["score"]


def save_groups(name, groups):
    """Save groups (a list of sets of accounts) to data/processed/groups_<name>.csv."""
    rows = [(user, i) for i, g in enumerate(groups) for user in g]
    pd.DataFrame(rows, columns=["user", "group"]).to_csv(PROCESSED / f"groups_{name}.csv", index=False)
    print(f"Saved {len(groups):,} groups ({len(rows):,} accounts) to data/processed/groups_{name}.csv")


def read_groups(name):
    df = pd.read_csv(PROCESSED / f"groups_{name}.csv")
    return [set(g["user"]) for _, g in df.groupby("group")]


# ---------- metrics, written with numpy so we need no extra package ----------

def roc_auc(y, s):
    """Chance that a random positive account scores higher than a random negative one.
    0.5 = no better than guessing, 1.0 = perfect."""
    y = np.asarray(y, dtype=bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(s).rank().to_numpy()          # ties get their average rank
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def expected_cumulative_hits(y, s):
    """Expected number of positives among the k highest scores, for k = 1..n.
    Accounts with equal scores are treated as being in random order, so ties do not
    favour any method (many accounts share a score, e.g. every account LSH does not score)."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    starts = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]      # first position of each tie group
    ends = np.r_[starts[1:], len(ss)]
    hits = np.empty(len(ss))
    done = 0.0
    for a, b in zip(starts, ends):
        rate = ys[a:b].mean()
        hits[a:b] = done + rate * np.arange(1, b - a + 1)
        done += ys[a:b].sum()
    return hits


def average_precision(y, s):
    """Area under the precision-recall curve, with one point per distinct score.
    Equals the share of positives for a random ranking, 1.0 = perfect."""
    y = np.asarray(y, dtype=bool)
    if y.sum() == 0:
        return np.nan
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]   # last position of each tie group
    tp = np.cumsum(ys)[ends]
    precision = tp / (ends + 1)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def precision_at_k(y, s, k):
    """Share of positives among the k highest-scoring accounts (ties in random order)."""
    return float(expected_cumulative_hits(y, s)[k - 1] / k)


# ---------- methods that score accounts ----------

def score_report(scores, lab, targets=TARGETS, ks=(50, 100, 500)):
    """One row per method and target (bot / harmful).

    scores : {method name: pd.Series indexed by account, higher = more suspicious}
    lab    : labels table (labels.read_labels()), with a 'label' column
    """
    rows = []
    for name, s in scores.items():
        s = s[~s.index.duplicated()]
        covered = s.index.intersection(lab.index)
        full = s.reindex(lab.index)
        full = full.fillna(full.min())               # unscored = least suspicious
        for target in targets:
            y = (lab["label"] == target).to_numpy()
            row = {"method": name, "target": target, "coverage": len(covered),
                   "positives": int(y.sum()), "base_rate": y.mean(),
                   "roc_auc": roc_auc(y, full), "avg_precision": average_precision(y, full)}
            for k in ks:
                row[f"precision@{k}"] = precision_at_k(y, full, k)
            rows.append(row)
    return pd.DataFrame(rows).set_index(["method", "target"]).round(3)


def rank_average(scores):
    """Combine several methods: average of each account's rank (0 = lowest, 1 = highest)."""
    ranked = pd.DataFrame({n: s.rank(pct=True) for n, s in scores.items()})
    return ranked.fillna(0).mean(axis=1).rename("combined")


# ---------- methods that find groups ----------

def _same_group_share(groups_of, accounts):
    """Share of pairs among `accounts` that are in the same group."""
    g = pd.Series(groups_of).reindex(accounts).dropna().to_numpy()
    n = len(g)
    if n < 2:
        return np.nan, 0
    pairs = n * (n - 1) / 2
    same = (pd.Series(g).value_counts().map(lambda c: c * (c - 1) / 2)).sum()
    return same / pairs, int(pairs)


def group_report(methods, lab, min_size=2):
    """One row per method.

    methods : {method name: list of groups (sets of accounts)}

    Columns:
      groups, accounts            groups with at least min_size accounts, and accounts in them
      harmful_share, bot_share    share of those accounts with each label
      harmful_lift, bot_lift      that share divided by the share among all accounts (1 = chance)
      sock_pairs                  pairs of accounts with the same known sockmaster, both in a group
      sock_together               share of those pairs placed in the same group
      random_together             same share for random pairs of grouped accounts (the baseline)
    """
    base = lab["label"].value_counts(normalize=True)
    socks = lab["sockmaster"].dropna() if "sockmaster" in lab else pd.Series(dtype=object)
    rows = []
    for name, groups in methods.items():
        groups = [g for g in groups if len(g) >= min_size]
        group_of = {a: i for i, g in enumerate(groups) for a in g}
        members = pd.Index(list(group_of))
        labs = lab["label"].reindex(members).fillna("normal")
        row = {"method": name, "groups": len(groups), "accounts": len(members)}
        for t in TARGETS:
            share = (labs == t).mean() if len(labs) else np.nan
            row[f"{t}_share"] = share
            row[f"{t}_lift"] = share / base.get(t, np.nan)

        same = pairs = 0
        grouped_socks = socks[socks.index.isin(members)]
        for _, accts in grouped_socks.groupby(grouped_socks):
            if len(accts) < 2:
                continue
            g = pd.Series(group_of).reindex(accts.index).to_numpy()
            pairs += len(g) * (len(g) - 1) // 2
            same += sum(g[i] == g[j] for i in range(len(g)) for j in range(i + 1, len(g)))
        row["sock_pairs"] = pairs
        row["sock_together"] = same / pairs if pairs else np.nan
        row["random_together"] = _same_group_share(group_of, members)[0]
        rows.append(row)
    return pd.DataFrame(rows).set_index("method").round(3)


# ---------- for checking by hand ----------

def top_unlabelled(score, lab, k=20):
    """The k highest-scoring accounts labelled 'normal', with a link to their edits.
    Look at these on Wikipedia and report how many look automated or harmful.
    In the report, describe them; don't name or accuse specific people."""
    normal = lab.index[lab["label"] == "normal"]
    top = score.reindex(normal).dropna().sort_values(ascending=False).head(k)
    out = top.rename("score").to_frame()
    out["n_edits"] = lab["n_edits"].reindex(out.index) if "n_edits" in lab else np.nan
    out["edits_url"] = ["https://en.wikipedia.org/wiki/Special:Contributions/" + u.replace(" ", "_")
                        for u in out.index]
    return out
