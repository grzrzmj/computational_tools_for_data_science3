"""From-scratch Isolation Forest (Liu, Ting & Zhou, 2008) in NumPy.

Usage:
    from src.load import load_edits
    from src.features import build_features
    from src.isoforest import score_accounts

    edits = load_edits()
    feats = build_features(edits)
    scores = score_accounts(feats)   # pd.Series indexed by user, higher = more anomalous
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROCESSED

from .features import ALL_FEATURES, BEHAVIOR_FEATURES, LOG_FEATURES, build_features

EULER_GAMMA = 0.5772156649015329


def average_path_length(n: int) -> float:
    """Average path length c(n) of an unsuccessful search in a BST of size n."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return float(2.0 * (np.log(n - 1) + EULER_GAMMA) - 2.0 * (n - 1) / n)


class _ITreeNode:
    """Node in a single Isolation Tree (either an internal split or a leaf)."""

    __slots__ = ("feature", "threshold", "size", "left", "right")

    def __init__(
        self,
        size: int,
        feature: int = -1,
        threshold: float = 0.0,
        left: _ITreeNode | None = None,
        right: _ITreeNode | None = None,
    ):
        self.size = size
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right


def _build_tree(
    X: np.ndarray,
    depth: int,
    max_depth: int,
    rng: np.random.Generator,
) -> _ITreeNode:
    """Recursively partition a subsample X with random axis-aligned cuts."""
    n = X.shape[0]
    if n <= 1 or depth >= max_depth:
        return _ITreeNode(size=n)

    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    valid_features = np.flatnonzero(maxs > mins)
    if valid_features.size == 0:
        return _ITreeNode(size=n)

    q = int(rng.choice(valid_features))
    p = float(rng.uniform(mins[q], maxs[q]))
    left_mask = X[:, q] < p

    # Guard against floating-point edge case where p rounds to mins[q]
    if not left_mask.any() or left_mask.all():
        return _ITreeNode(size=n)

    left = _build_tree(X[left_mask], depth + 1, max_depth, rng)
    right = _build_tree(X[~left_mask], depth + 1, max_depth, rng)
    return _ITreeNode(size=n, feature=q, threshold=p, left=left, right=right)


def _path_lengths(
    node: _ITreeNode,
    X: np.ndarray,
    idx: np.ndarray,
    depth: int,
    out: np.ndarray,
) -> None:
    """Vectorized traversal: write path length h(x) for every row in `idx` into `out`."""
    if node.left is None or node.right is None:
        out[idx] = depth + average_path_length(node.size)
        return

    go_left = X[idx, node.feature] < node.threshold
    if go_left.any():
        _path_lengths(node.left, X, idx[go_left], depth + 1, out)
    if (~go_left).any():
        _path_lengths(node.right, X, idx[~go_left], depth + 1, out)


class IsolationForest:
    """Unsupervised anomaly detector using an ensemble of random Isolation Trees.

    Parameters
    ----------
    n_trees : int, default=200
        Number of Isolation Trees in the forest.
    sample_size : int, default=256
        Subsample size (psi) drawn without replacement per tree.
    random_state : int | None, default=42
        Seed for reproducible subsampling and split selection.
    """

    def __init__(
        self,
        n_trees: int = 200,
        sample_size: int = 256,
        random_state: int | None = 42,
    ):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees_: list[_ITreeNode] = []
        self.psi_: int = 0

    def fit(self, X: np.ndarray) -> IsolationForest:
        """Fit `n_trees` Isolation Trees on feature matrix X of shape (n_samples, n_features)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array")

        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        self.psi_ = min(self.sample_size, n)
        max_depth = int(np.ceil(np.log2(max(self.psi_, 2))))

        self.trees_ = []
        for _ in range(self.n_trees):
            sub_idx = rng.choice(n, size=self.psi_, replace=False)
            self.trees_.append(_build_tree(X[sub_idx], 0, max_depth, rng))
        return self

    def mean_path_length(self, X: np.ndarray) -> np.ndarray:
        """Compute average path length E[h(x)] across all trees for each row of X."""
        if not self.trees_:
            raise RuntimeError("Call fit() before scoring")
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        all_idx = np.arange(n)
        total = np.zeros(n, dtype=float)
        buf = np.empty(n, dtype=float)

        for tree in self.trees_:
            _path_lengths(tree, X, all_idx, 0, buf)
            total += buf
        return total / len(self.trees_)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Return normalized anomaly scores in (0, 1]; higher means more anomalous."""
        c_psi = average_path_length(self.psi_)
        if c_psi == 0.0:
            return np.full(len(X), 0.5, dtype=float)
        mean_h = self.mean_path_length(X)
        return np.power(2.0, -mean_h / c_psi)

    def fit_score(self, X: np.ndarray) -> np.ndarray:
        """Fit on X and return anomaly scores for every row in X."""
        return self.fit(X).anomaly_scores(X)


def prepare_matrix(
    feats: pd.DataFrame,
    cols: list[str] | None = None,
    log_transform: bool = True,
) -> np.ndarray:
    """Select columns and optionally apply log1p to heavy-tailed non-negative features."""
    use_cols = list(ALL_FEATURES if cols is None else cols)
    df = feats[use_cols].copy()
    if log_transform:
        for col in LOG_FEATURES:
            if col in df.columns:
                df[col] = np.log1p(df[col].clip(lower=0.0))
    return df.to_numpy(dtype=float)


def score_accounts(
    feats: pd.DataFrame,
    cols: list[str] | None = None,
    n_trees: int = 200,
    sample_size: int = 256,
    log_transform: bool = True,
    random_state: int | None = 42,
) -> pd.Series:
    """Run Isolation Forest on a per-account feature table.

    Returns
    -------
    pd.Series
        Anomaly score in (0, 1] indexed by `user` (higher = more anomalous).
    """
    if feats.empty:
        return pd.Series(dtype=float, index=feats.index, name="iso_score")
    X = prepare_matrix(feats, cols=cols, log_transform=log_transform)
    model = IsolationForest(
        n_trees=n_trees,
        sample_size=sample_size,
        random_state=random_state,
    )
    scores = model.fit_score(X)
    return pd.Series(scores, index=feats.index, name="iso_score")


def run_and_save(edits):
    """Score every account and save to data/processed for final.ipynb.
    Main result uses behaviour features only; "isoforest_all" adds is_temp and reverted_rate."""
    from .evaluate import save_scores
    feats = build_features(edits)
    feats.to_csv(PROCESSED / "features.csv")
    scores = score_accounts(feats, cols=BEHAVIOR_FEATURES)
    save_scores("isoforest", scores)
    save_scores("isoforest_all", score_accounts(feats))
    return scores
