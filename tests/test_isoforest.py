import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest as SklearnIF

from src.features import ALL_FEATURES, build_features
from src.isoforest import IsolationForest, average_path_length, score_accounts


def _make_edit(user, dt, title="Article", namespace=0, delta=20, minor=False,
               comment="fix", edit_type="edit", bot=False, is_temp=False):
    return {
        "event_id": f"{user}-{dt}-{title}",
        "dt": pd.Timestamp(dt, tz="UTC"),
        "type": edit_type,
        "namespace": namespace,
        "title": title,
        "user": user,
        "bot": bot,
        "is_temp": is_temp,
        "minor": minor,
        "len_old": 100.0 if edit_type == "edit" else np.nan,
        "len_new": 100.0 + delta,
        "delta": float(delta),
        "rev_old": 1.0 if edit_type == "edit" else np.nan,
        "rev_new": 2.0,
        "comment": comment,
    }


def test_build_features_no_nans_and_no_bot_leakage():
    edits = pd.DataFrame([
        _make_edit("SingleEditUser", "2026-11-10T10:00:00Z"),
        _make_edit("FastBot", "2026-11-10T10:00:00Z", title="P1", minor=True, bot=True, comment="bot task"),
        _make_edit("FastBot", "2026-11-10T10:00:10Z", title="P2", minor=True, bot=True, comment="bot task"),
        _make_edit("FastBot", "2026-11-10T10:00:20Z", title="P3", minor=True, bot=True, comment="bot task"),
        _make_edit("Vandal", "2026-11-10T11:00:00Z", delta=-800, comment="", is_temp=True),
        _make_edit("Patroller", "2026-11-10T11:01:00Z",
                   comment="Reverted edits by [[Special:Contributions/Vandal|Vandal]]"),
    ])

    f1 = build_features(edits)
    assert list(f1.columns) == ALL_FEATURES
    assert int(f1.isna().sum().sum()) == 0
    assert f1.loc["SingleEditUser", "frac_rapid_edits"] == 0.0
    assert f1.loc["FastBot", "frac_rapid_edits"] == 1.0
    assert f1.loc["FastBot", "max_edits_per_min"] == 3.0
    assert f1.loc["Vandal", "frac_large_del"] == 1.0
    assert f1.loc["Vandal", "reverted_rate"] == 1.0

    # Flipping the bot flag must produce bit-for-bit identical features
    edits_flipped = edits.copy()
    edits_flipped["bot"] = ~edits_flipped["bot"]
    f2 = build_features(edits_flipped)
    pd.testing.assert_frame_equal(f1, f2)


def test_average_path_length_properties():
    assert average_path_length(0) == 0.0
    assert average_path_length(1) == 0.0
    assert average_path_length(2) == 1.0
    assert average_path_length(256) > average_path_length(64) > average_path_length(10)


def test_isoforest_isolates_outliers_and_matches_sklearn():
    rng = np.random.default_rng(0)
    normal = rng.normal(loc=0.0, scale=1.0, size=(400, 4))
    outliers = rng.normal(loc=8.0, scale=0.5, size=(15, 4))
    X = np.vstack([normal, outliers])

    ours = IsolationForest(n_trees=200, sample_size=128, random_state=42).fit_score(X)
    assert np.all((ours > 0.0) & (ours <= 1.0))
    assert ours[400:].mean() > ours[:400].mean() + 0.15

    # Reproducibility check
    ours_repeat = IsolationForest(n_trees=200, sample_size=128, random_state=42).fit_score(X)
    np.testing.assert_array_equal(ours, ours_repeat)

    # Sanity check against scikit-learn (negate sklearn score_samples so higher = more anomalous)
    sk = SklearnIF(n_estimators=200, max_samples=128, random_state=42).fit(X)
    sk_scores = -sk.score_samples(X)
    rho = spearmanr(ours, sk_scores).statistic
    assert rho > 0.95


def test_score_accounts_interface():
    rng = np.random.default_rng(7)
    users = [f"u{i}" for i in range(60)]
    df = pd.DataFrame(rng.exponential(1.0, size=(60, 3)), index=pd.Index(users, name="user"),
                      columns=["n_edits", "mean_abs_delta", "frac_minor"])
    df.loc["u0"] = [500.0, 5000.0, 1.0]

    scores = score_accounts(df, cols=list(df.columns), n_trees=100, sample_size=32, random_state=0)
    assert scores.index.equals(df.index)
    assert scores.idxmax() == "u0"