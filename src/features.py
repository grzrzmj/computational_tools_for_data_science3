"""Per-account behavioural features extracted strictly from edit activity.

Usage:
    from src.load import load_edits
    from src.features import build_features, BEHAVIOR_FEATURES, ALL_FEATURES

    edits = load_edits()
    feats = build_features(edits)

Design notes:
- Zero label leakage: never reads the `bot` column, block logs, or `labels.py`.
- Zero NaNs: every feature is naturally defined even for single-edit accounts.
- Returns raw, interpretable values; `LOG_FEATURES` marks heavy-tailed columns
  that should be log1p-transformed before feeding into Isolation Forest.
"""
import re

import numpy as np
import pandas as pd

# Regexes matching Wikipedia's standard revert summaries (same pattern as labels.py,
# kept self-contained here so features.py has zero dependency on labels.py).
REVERT_RE = re.compile(r"(?i)\b(?:undid|revert)")
REVERTED_USER_RE = re.compile(r"by \[\[Special:Contrib(?:utions|s)/([^|\]]+)")

# 1. Pure self-behaviour features ("how much", "how fast", "where", and edit style)
BEHAVIOR_FEATURES = [
    # How much (volume & edit size)
    "n_edits",
    "mean_abs_delta",
    "net_delta_ratio",
    "frac_neg_delta",
    "frac_large_del",
    "frac_new_page",
    # How fast (speed, burstiness & schedule)
    "active_span_hours",
    "n_active_hours",
    "edits_per_active_hour",
    "max_edits_per_min",
    "frac_rapid_edits",
    "n_unique_utc_hours",
    # Where (pages & namespaces)
    "n_unique_pages",
    "edits_per_page",
    "n_namespaces",
    "frac_main_ns",
    "frac_talk_ns",
    "frac_user_draft_ns",
    # Edit style
    "frac_minor",
    "frac_empty_comment",
    "mean_comment_len",
    "comment_uniqueness",
]

# 2. Additional observable signals from the edit stream (for ablation experiments)
EXTRA_FEATURES = [
    "is_temp",        # temporary account (~2026-...) visible on every edit
    "reverted_rate",  # how often OTHER users' edit comments mention reverting this user
]

ALL_FEATURES = BEHAVIOR_FEATURES + EXTRA_FEATURES

# Right-skewed, non-negative columns that benefit from log1p(x) before Isolation Forest
LOG_FEATURES = [
    "n_edits",
    "mean_abs_delta",
    "active_span_hours",
    "n_active_hours",
    "edits_per_active_hour",
    "max_edits_per_min",
    "n_unique_pages",
    "edits_per_page",
    "mean_comment_len",
    "reverted_rate",
]


def _count_reverted(edits: pd.DataFrame) -> pd.Series:
    """Count how many times each user is named in another edit's revert comment."""
    rev_comments = edits.loc[edits["comment"].str.contains(REVERT_RE), "comment"]
    reverted_users = (
        rev_comments.str.extract(REVERTED_USER_RE, expand=False)
        .dropna()
        .str.replace("_", " ", regex=False)
    )
    return reverted_users.value_counts()


def build_features(edits: pd.DataFrame) -> pd.DataFrame:
    """Compute one row of numerical behavioural features per account.

    Parameters
    ----------
    edits : pd.DataFrame
        Output of `src.load.load_edits()`.

    Returns
    -------
    pd.DataFrame
        Indexed by `user`, containing all columns in `ALL_FEATURES` with no NaNs.
    """
    if edits.empty:
        return pd.DataFrame(columns=ALL_FEATURES, index=pd.Index([], name="user"))

    # Work on a lightweight temporary table so we never mutate the caller's DataFrame.
    # Sorting by (user, dt) lets us compute inter-edit gaps cleanly with .shift(1).
    df = pd.DataFrame(index=edits.index)
    df["user"] = edits["user"]
    df["dt_sec"] = (edits["dt"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    df["delta"] = edits["delta"].astype(float)
    df["abs_delta"] = df["delta"].abs()
    df["is_neg_delta"] = (df["delta"] < 0).astype(float)
    df["is_large_del"] = (df["delta"] <= -500).astype(float)
    df["is_new"] = (edits["type"] == "new").astype(float)
    df["title"] = edits["title"]
    df["namespace"] = edits["namespace"]
    df["is_main_ns"] = (edits["namespace"] == 0).astype(float)
    # In MediaWiki, every odd namespace (1, 3, 5, 7, ...) is a Talk namespace
    df["is_talk_ns"] = ((edits["namespace"] % 2) == 1).astype(float)
    # User (2), User talk (3), Draft (118), Draft talk (119)
    df["is_user_draft_ns"] = edits["namespace"].isin([2, 3, 118, 119]).astype(float)
    df["minor"] = edits["minor"].astype(float)
    df["is_temp"] = edits["is_temp"].astype(float)
    df["comment"] = edits["comment"]
    df["is_empty_comment"] = (edits["comment"] == "").astype(float)
    df["comment_len"] = edits["comment"].str.len().astype(float)
    df["hour_bucket"] = (df["dt_sec"] // 3600).astype(np.int64)
    df["min_bucket"] = (df["dt_sec"] // 60).astype(np.int64)
    df["utc_hour"] = edits["dt"].dt.hour

    df = df.sort_values(["user", "dt_sec"], kind="mergesort")

    # Inter-edit gap within the same account; rapid = consecutive edits <= 60s apart
    same_user = df["user"].eq(df["user"].shift(1))
    gap_sec = df["dt_sec"] - df["dt_sec"].shift(1)
    df["is_rapid"] = (same_user & (gap_sec <= 60.0)).astype(float)

    # Single vectorized groupby pass for almost all features
    g = df.groupby("user", sort=True)
    agg = g.agg(
        n_edits=("dt_sec", "size"),
        sum_delta=("delta", "sum"),
        sum_abs_delta=("abs_delta", "sum"),
        mean_abs_delta=("abs_delta", "mean"),
        frac_neg_delta=("is_neg_delta", "mean"),
        frac_large_del=("is_large_del", "mean"),
        frac_new_page=("is_new", "mean"),
        min_dt=("dt_sec", "min"),
        max_dt=("dt_sec", "max"),
        n_active_hours=("hour_bucket", "nunique"),
        n_rapid_edits=("is_rapid", "sum"),
        n_unique_utc_hours=("utc_hour", "nunique"),
        n_unique_pages=("title", "nunique"),
        n_namespaces=("namespace", "nunique"),
        frac_main_ns=("is_main_ns", "mean"),
        frac_talk_ns=("is_talk_ns", "mean"),
        frac_user_draft_ns=("is_user_draft_ns", "mean"),
        frac_minor=("minor", "mean"),
        frac_empty_comment=("is_empty_comment", "mean"),
        mean_comment_len=("comment_len", "mean"),
        n_unique_comments=("comment", "nunique"),
        is_temp=("is_temp", "first"),
    )

    # Derived ratio & peak-rate features (all safe from division by zero)
    agg["net_delta_ratio"] = agg["sum_delta"] / (agg["sum_abs_delta"] + 1.0)
    agg["active_span_hours"] = (agg["max_dt"] - agg["min_dt"]) / 3600.0
    agg["edits_per_active_hour"] = agg["n_edits"] / agg["n_active_hours"]
    agg["frac_rapid_edits"] = agg["n_rapid_edits"] / np.maximum(agg["n_edits"] - 1, 1)
    agg["edits_per_page"] = agg["n_edits"] / agg["n_unique_pages"]
    agg["comment_uniqueness"] = agg["n_unique_comments"] / agg["n_edits"]

    # Peak burst rate: max number of edits in any single 1-minute clock bucket
    max_per_min = df.groupby(["user", "min_bucket"], sort=False).size().groupby(level=0).max()
    agg["max_edits_per_min"] = max_per_min.reindex(agg.index)

    # Community revert signal (observable from edit comments alone, no block data)
    n_reverted = _count_reverted(edits).reindex(agg.index).fillna(0.0)
    agg["reverted_rate"] = n_reverted / agg["n_edits"]

    return agg[ALL_FEATURES].astype(float)